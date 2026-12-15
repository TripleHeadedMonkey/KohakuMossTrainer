"""ComfyUI generic text-encoder LoRA key export for Qwen 3.5."""
from pathlib import Path
import torch
from safetensors.torch import save_file
from .text_lora import TextLoRALinear, TextLoHaLinear


def comfy_tensors(model):
    result = {}
    for name, module in model.named_modules():
        if not isinstance(module, (TextLoRALinear, TextLoHaLinear)):
            continue
        key = f'text_encoders.transformer.model.{name}'
        if isinstance(module, TextLoHaLinear):
            for part in ('hada_w1_a', 'hada_w1_b', 'hada_w2_a', 'hada_w2_b'):
                result[key + '.' + part] = getattr(module, part).detach().cpu().contiguous()
            rank = module.hada_w1_b.shape[0]
        else:
            result[key + '.lora_down.weight'] = module.down.weight.detach().cpu().contiguous()
            result[key + '.lora_up.weight'] = module.up.weight.detach().cpu().contiguous()
            rank = module.down.out_features
        result[key + '.alpha'] = torch.tensor(module.scale * rank)
    if not result:
        raise ValueError('No text adapters to export')
    return result


def export_comfy(model, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(comfy_tensors(model), str(path), metadata={'format': 'pt', 'model': 'qwen3.5'})
    return path
