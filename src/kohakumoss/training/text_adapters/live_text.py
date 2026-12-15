"""Experimental live Qwen 3.5 text forward with checkpointed layer copies."""
import torch
from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask
from .streamed_layer import streamed_layer


def stream_qwen(model, input_ids, device, attention_mask=None):
    """Single or padded batch, preserving gradients to resident adapter parameters."""
    device = torch.device(device)
    if input_ids.ndim != 2:
        raise ValueError('input_ids must be [batch, tokens]')
    storage = list(model.embed_tokens.parameters()) + list(model.embed_tokens.buffers())
    if not storage:
        raise ValueError('Token embedding has no accessible storage')
    embedding_device = storage[0].device
    hidden = model.embed_tokens(input_ids.to(embedding_device)).to(device)
    if torch.is_grad_enabled() and not hidden.requires_grad:
        hidden = hidden.detach().requires_grad_(True)
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)
    positions = torch.arange(hidden.shape[1], device=device).view(1, 1, -1).expand(4, hidden.shape[0], -1)
    text_positions, rotary_positions = positions[0], positions[1:]
    args = {'config': model.config, 'inputs_embeds': hidden, 'attention_mask': attention_mask,
            'cache': None, 'position_ids': text_positions}
    masks = {'full_attention': create_causal_mask(**args),
             'linear_attention': create_recurrent_attention_mask(**args)}
    model.rotary_emb.to(device)
    rope = model.rotary_emb(hidden, rotary_positions)
    for i, layer in enumerate(model.layers[:model.config.num_hidden_layers]):
        hidden = streamed_layer(layer, hidden, device=device, checkpointed=True,
                 position_embeddings=rope, attention_mask=masks[model.config.layer_types[i]],
                 position_ids=text_positions, cache=None, use_cache=False)
    model.norm.to(device)
    return model.norm(hidden)
