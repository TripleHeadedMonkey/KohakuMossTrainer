"""Experimental frozen MOSS 2B Plato projection; not yet integrated into Kohaku."""
from pathlib import Path
import torch
import torch.nn.functional as F
from safetensors import safe_open


class MossPlatoProjection:
    def __init__(self, path):
        self.path = Path(path)
        with safe_open(str(path), framework='pt', device='cpu') as f:
            meta = f.metadata() or {}
            expected = {'plato.source_model': 'Qwen/Qwen3.5-2B',
                        'plato.target_model': 'Qwen/Qwen3.5-9B',
                        'plato.source_layer': 'last', 'plato.source_layer_norm': 'true'}
            if any(meta.get(k) != v for k, v in expected.items()):
                raise ValueError('Projection metadata does not match the expected frozen MOSS 2B route')
            self.weight, self.mu_x, self.mu_y = (f.get_tensor(k).float() for k in ('weight', 'mu_x', 'mu_y'))
        if self.weight.shape != (4096, 2048) or self.mu_x.shape != (2048,) or self.mu_y.shape != (4096,):
            raise ValueError('Unexpected projection tensor dimensions')

    @torch.no_grad()
    def __call__(self, x):
        if x.shape[-1] != 2048:
            raise ValueError(f'Expected 2048-dimensional 2B text embeddings, got {x.shape[-1]}')
        y = F.linear(x.float() - self.mu_x.to(x.device), self.weight.to(x.device)) + self.mu_y.to(x.device)
        return y.to(x.dtype)

