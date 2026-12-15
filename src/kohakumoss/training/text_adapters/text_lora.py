"""Gradient-enabled LoRA and LoHa adapters for a Hugging Face text model."""
import math
import torch
from torch import nn
from kohakumoss.quant.convert import QuantLinear
from kohakumoss.quant.text import GroupQuantLinear

SUPPORTED_LINEAR = (nn.Linear, QuantLinear, GroupQuantLinear)


class TextLoRALinear(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        if not isinstance(base, SUPPORTED_LINEAR):
            raise TypeError('Unsupported text projection type')
        if rank < 1 or not math.isfinite(alpha) or alpha <= 0:
            raise ValueError('rank and alpha must be positive')
        self.base = base
        self.base.requires_grad_(False)
        tensors = list(base.parameters()) + list(base.buffers())
        if not tensors:
            raise ValueError('Text projection has no weight storage')
        device = tensors[0].device
        self.down = nn.Linear(base.in_features, rank, bias=False, device=device, dtype=torch.float32)
        self.up = nn.Linear(rank, base.out_features, bias=False, device=device, dtype=torch.float32)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)
        self.scale = alpha / rank

    def forward(self, x):
        original = self.base(x)
        adapter = self.up(self.down(x.to(self.down.weight.dtype)))
        return original + (adapter * self.scale).to(original.dtype)


class TextLoHaLinear(nn.Module):
    """LoHa over a frozen dense or quantized base, using ComfyUI's factor layout."""
    def __init__(self, base, rank, alpha):
        super().__init__()
        if not isinstance(base, SUPPORTED_LINEAR):
            raise TypeError('Unsupported text projection type')
        if rank < 1 or not math.isfinite(alpha) or alpha <= 0:
            raise ValueError('rank and alpha must be positive')
        self.base = base.requires_grad_(False)
        tensors = list(base.parameters()) + list(base.buffers())
        if not tensors:
            raise ValueError('Text projection has no weight storage')
        kw = {'device': tensors[0].device, 'dtype': torch.float32}
        self.hada_w1_a = nn.Parameter(torch.empty(base.out_features, rank, **kw))
        self.hada_w1_b = nn.Parameter(torch.empty(rank, base.in_features, **kw))
        self.hada_w2_a = nn.Parameter(torch.zeros(base.out_features, rank, **kw))
        self.hada_w2_b = nn.Parameter(torch.empty(rank, base.in_features, **kw))
        for p in (self.hada_w1_a, self.hada_w1_b, self.hada_w2_b):
            nn.init.kaiming_uniform_(p, a=math.sqrt(5))
        self.scale = alpha / rank

    def forward(self, x):
        original = self.base(x)
        a = self.hada_w1_a @ self.hada_w1_b
        b = self.hada_w2_a @ self.hada_w2_b
        delta = (a * b) * self.scale
        return original + torch.nn.functional.linear(x.to(delta.dtype), delta).to(original.dtype)


def attach_text_lora(model, rank=8, alpha=8, targets=('q_proj', 'k_proj', 'v_proj', 'o_proj'), algo='lora'):
    if algo not in ('lora', 'loha'):
        raise ValueError('Text adapter algorithm must be lora or loha')
    model.requires_grad_(False)
    selected = [(name, module) for name, module in model.named_modules()
                if name.rsplit('.', 1)[-1] in targets and isinstance(module, SUPPORTED_LINEAR)]
    if not selected:
        raise ValueError('No supported text-encoder projection layers found')
    for name, module in selected:
        parent, _, leaf = name.rpartition('.')
        cls = TextLoRALinear if algo == 'lora' else TextLoHaLinear
        model.get_submodule(parent).add_module(leaf, cls(module, rank, alpha))
    return tuple(name for name, _ in selected)


def adapter_state(model):
    return {name: p.detach().cpu().clone() for name, p in model.named_parameters() if p.requires_grad}


def load_adapter_state(model, values):
    params = {name: p for name, p in model.named_parameters() if p.requires_grad}
    if set(params) != set(values):
        raise ValueError('Text adapter keys do not match')
    if any(params[k].shape != v.shape for k, v in values.items()):
        raise ValueError('Text adapter shape mismatch')
    with torch.no_grad():
        for name, p in params.items():
            p.copy_(values[name])


def encode_live(model, input_ids, attention_mask=None):
    if not torch.is_grad_enabled():
        raise RuntimeError('Text adapter training requires gradients enabled')
    return model(input_ids=input_ids, attention_mask=attention_mask,
                 use_cache=False, return_dict=True).last_hidden_state
