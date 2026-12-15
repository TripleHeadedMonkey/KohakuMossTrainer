"""Live gradient-bearing Qwen prompts for the experimental edit trainer."""
import torch
from .text_lora import attach_text_lora, adapter_state, load_adapter_state
from .live_text import stream_qwen


class TrainableTextEncoder:
    def __init__(self, encoder, device, rank=8, alpha=8, algo='lora'):
        if encoder.plan.memory != 'cpu':
            raise ValueError('Live text training requires TEXT_DEVICE=cpu for backward-safe streaming')
        self.encoder = encoder
        self.model = encoder.model
        self.device = torch.device(device)
        self.rank = rank
        self.alpha = alpha
        self.algo = algo
        # The host inference placement may attach layer hooks for temporary dtype
        # casting. They cannot run inside our independent per-layer checkpoint
        # recomputation; leave the frozen host tensors intact and detach only hooks.
        streamer = getattr(encoder.placement, 'streamer', None)
        if streamer is not None:
            streamer.close()
            for handle in streamer.handles:
                handle.remove()
            streamer.handles.clear()
        self.names = attach_text_lora(self.model, rank=rank, alpha=alpha, algo=algo)
        for p in self.model.parameters():
            if p.requires_grad:
                p.data = p.data.to(self.device)
        self.model.train()

    def trainable_params(self):
        return [p for p in self.model.parameters() if p.requires_grad]

    def encode(self, prompts):
        outputs = []
        for row in self.encoder.token_ids(prompts):
            ids = torch.tensor([row], dtype=torch.long)
            with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16,
                                enabled=self.device.type == 'cuda', cache_enabled=False):
                outputs.append(stream_qwen(self.model, ids, self.device)[0])
        return outputs

    def state_dict(self):
        return adapter_state(self.model)

    def empty(self):
        return self.encode([''])[0]

    def load_state_dict(self, state):
        load_adapter_state(self.model, state)
