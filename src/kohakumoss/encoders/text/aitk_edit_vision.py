"""Standalone Qwen3.5 vision features for the AI Toolkit MOSS edit path.

This module does not turn on multimodal training on its own. The caller still
needs reference-aware language positions, batch keys and edit attention.
"""
from dataclasses import dataclass
from collections.abc import Sequence
from pathlib import Path
from math import sqrt

import torch
from PIL import Image, ImageOps
from safetensors import safe_open

from kohakumoss.quant.comfy_format import comfy_layers, layer_base
from kohakumoss_kernels.dtypes import SAFETENSORS
from kohakumoss.encoders.text.comfy_files import ASSETS


@dataclass(frozen=True)
class VisionFeatures:
    hidden: torch.Tensor
    grid_thw: tuple[int, int, int]


def reference_size(width: int, height: int, budget: int, *, match: bool, stride: int = 16) -> tuple[int,int]:
    """Aspect-preserving AITK latent sizing, snapped to the model grid."""
    if any(type(v) is not int or v <= 0 for v in (width,height,budget,stride)):
        raise ValueError('Reference dimensions, area and stride must be positive integers')
    scale = sqrt(budget / (width * height)) if match or width * height > budget else 1.0
    snap = lambda side: max(stride, round(side * scale / stride) * stride)
    return snap(width),snap(height)


def vision_size(width: int, height: int, budget: int) -> tuple[int,int]:
    """Qwen reference preprocessing: only shrink to the requested area cap."""
    if width <= 0 or height <= 0 or budget <= 0:
        raise ValueError('Reference dimensions and area must be positive')
    scale = min(1.,sqrt(budget/(width*height)))
    return max(32,round(width*scale)),max(32,round(height*scale))


def _vision_keys(handle):
    for prefix in ('model.visual.','visual.'):
        keys={key[len(prefix):]:key for key in handle.keys() if key.startswith(prefix)}
        if keys:
            return keys
    raise ValueError('The selected encoder does not contain a Qwen vision tower')


@torch.no_grad()
def _load_vision_weights(model, path, dtype):
    """Read the vision subset only; reconstruct ConvRot linears with Kohaku."""
    with safe_open(str(path),framework='pt',device='cpu') as handle:
        keys=_vision_keys(handle)
        get=lambda key:handle.get_tensor(keys[key])
        formats=lambda key:SAFETENSORS.get(handle.get_slice(keys[key]).get_dtype())
        layers=comfy_layers(keys,get,formats)
        expected=set(model.state_dict())
        if not expected.issubset(keys):
            raise ValueError('Missing Qwen vision weights: '+', '.join(sorted(expected-set(keys))[:10]))
        out={}
        for name in expected:
            parent=name.removesuffix('.weight')
            if name.endswith('.weight') and parent in layers:
                tensor=layer_base(layers[parent],get).materialize()
            else:
                tensor=get(name)
            target=dtype if tensor.is_floating_point() else tensor.dtype
            out[name]=tensor.to(dtype=target)
        model.load_state_dict(out,strict=True,assign=True)


class QwenEditVision:
    """Frozen reference-image encoder over the local 9B vision weights."""
    def __init__(self, path: str|Path, *, device='cpu', dtype=None, area_cap=384**2):
        from transformers import Qwen2VLImageProcessor
        from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5VisionConfig
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel
        import json

        self.device=torch.device(device)
        self.dtype=dtype or (torch.float32 if self.device.type=='cpu' else torch.bfloat16)
        if type(area_cap) is not int or area_cap<1024:
            raise ValueError('Vision area cap must be an integer of at least 1024 pixels')
        self.area_cap=area_cap
        config=json.loads((ASSETS/'config.json').read_text(encoding='utf-8'))['vision_config']
        cfg=Qwen3_5VisionConfig(**config)
        cfg._attn_implementation='sdpa'
        self.model=Qwen3_5VisionModel(cfg)
        _load_vision_weights(self.model,path,self.dtype)
        self.model.to(self.device,self.dtype).eval().requires_grad_(False)
        self.processor=Qwen2VLImageProcessor(
            size={'shortest_edge':65536,'longest_edge':16777216},
            patch_size=cfg.patch_size, temporal_patch_size=cfg.temporal_patch_size,
            merge_size=cfg.spatial_merge_size, image_mean=[.5,.5,.5], image_std=[.5,.5,.5],
        )

    @torch.inference_mode()
    def encode(self, images: Sequence[Image.Image]) -> list[VisionFeatures]:
        if not images:
            return []
        prepared=[]
        for item in images:
            image=ImageOps.exif_transpose(item).convert('RGB')
            dims=vision_size(*image.size,self.area_cap)
            if dims!=image.size:
                image=image.resize(dims,Image.Resampling.BICUBIC)
            prepared.append(image)
        inputs=self.processor(images=prepared,return_tensors='pt')
        grid=inputs['image_grid_thw']
        lengths=(grid.prod(dim=-1)//self.model.spatial_merge_unit).tolist()
        result=self.model(inputs['pixel_values'].to(self.device,self.dtype),grid.to(self.device)).pooler_output
        return [VisionFeatures(t, tuple(int(i) for i in shape)) for t,shape in zip(result.split(lengths),grid.tolist(),strict=True)]
