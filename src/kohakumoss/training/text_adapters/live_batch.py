"""Gradient-bearing replacement for OnlineText when Qwen adapters train."""
import torch
from kohakumoss.training.step import cap_text


class LiveText:
    def __init__(self, encoder):
        self.encoder = encoder

    def __call__(self, batch, device):
        if batch.prompts is None or batch.text is not None:
            raise ValueError('Text encoder training requires live prompts and no text embedding cache')
        parts = cap_text(self.encoder.encode(batch.prompts), batch.text_limit)
        if any(p.ndim != 2 or (torch.is_grad_enabled() and not p.requires_grad) for p in parts):
            raise RuntimeError('Live text embeddings must retain their gradient graph')
        lengths = torch.tensor([p.shape[0] for p in parts], dtype=torch.int32)
        batch.text_len = lengths
        return torch.cat(parts, 0).to(device, non_blocking=True), lengths
