"""Backward-safe layer streaming using functional parameter copies.

Frozen parameters/buffers remain on the host; each
checkpointed forward and recomputation makes independent device copies, while
trainable adapter parameters remain resident on the compute device.
"""
import torch
from torch.func import functional_call
from torch.utils.checkpoint import checkpoint


def streamed_layer(module, *args, device, checkpointed=True, **kwargs):
    device = torch.device(device)
    if device.type == 'cuda' and device.index is None:
        device = torch.device('cuda', torch.cuda.current_device())
    for name, p in module.named_parameters():
        if p.requires_grad and p.device != device:
            raise ValueError(f'trainable parameter {name} must be resident on {device}')

    def call(*inputs):
        params = {name: p if p.requires_grad else p.to(device, non_blocking=True)
                  for name, p in module.named_parameters()}
        buffers = {name: b.to(device, non_blocking=True) for name, b in module.named_buffers()}
        return functional_call(module, (params, buffers), inputs, kwargs, strict=True)

    if checkpointed and torch.is_grad_enabled():
        return checkpoint(call, *args, use_reentrant=True)
    return call(*args)
