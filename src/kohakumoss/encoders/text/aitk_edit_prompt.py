"""Image-conditioned Qwen language rows for the official MOSS edit path."""
from dataclasses import dataclass
from types import SimpleNamespace

import torch
from kohakumoss_kernels.hardware.current import on_device

from kohakumoss.encoders.text.comfy_files import packaged_config
from kohakumoss.encoders.text.forward import KernelForward, make_pack
from kohakumoss.encoders.text.aitk_edit_vision import VisionFeatures


@dataclass(frozen=True)
class ReferencePrompt:
    ids: list[int]
    positions: torch.Tensor
    image_slots: torch.Tensor
    image_features: torch.Tensor


def prepare_reference_prompt(encoder, text: str, refs: list[VisionFeatures], *, max_tokens=4096) -> ReferencePrompt:
    """Build Qwen's interleaved image/text sequence, with its actual mRoPE coordinates."""
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Model

    if not refs or len(refs)>4:
        raise ValueError('An image-conditioned MOSS prompt needs one to four references')
    config=packaged_config()
    prefix=''.join(f'Picture {i}: <|vision_start|>'+('<|image_pad|>'*len(item.hidden))+'<|vision_end|>'
                   for i,item in enumerate(refs,1))
    ids=encoder.tokenizer(encoder.format(prefix+text),truncation=False)['input_ids']
    if len(ids)>max_tokens:
        raise ValueError('The image-conditioned prompt exceeds the token limit; shorten its text or references')
    row=torch.tensor(ids,dtype=torch.long)[None,:]
    types=row.eq(config.image_token_id).int()
    slots=torch.nonzero(types[0],as_tuple=False).flatten()
    sizes=torch.tensor([item.grid_thw for item in refs],dtype=torch.long)
    image_features=torch.cat([item.hidden for item in refs],dim=0)
    if slots.numel()!=len(image_features):
        raise ValueError('Reference placeholder count does not match the encoded Qwen vision features')
    # RoPE methods use only config and grid geometry. Reuse them without
    # constructing a redundant 9B Transformers model or replacing Kohaku placement.
    proxy=SimpleNamespace(config=config)
    from types import MethodType
    proxy.get_vision_position_ids=MethodType(Qwen3_5Model.get_vision_position_ids,proxy)
    positions,_=Qwen3_5Model.get_rope_index(proxy,row,types,image_grid_thw=sizes)
    return ReferencePrompt(ids,positions,slots,image_features)


@torch.inference_mode()
def encode_reference_prompt(encoder, text: str, refs: list[VisionFeatures], *, max_tokens=4096) -> torch.Tensor:
    """Use the installed placed language encoder, not a second copy of its weights."""
    if not refs:
        return encoder.encode([text])[0]
    if not isinstance(encoder.forward,KernelForward) or encoder.plato_projection is not None:
        raise ValueError('MOSS image-conditioned prompts need the native Qwen3.5 9B kernel forward')
    batch=prepare_reference_prompt(encoder,text,refs,max_tokens=max_tokens)
    pack=make_pack([batch.ids],encoder.device,encoder.pad_id,False)
    with on_device(torch.device(encoder.device)):
        encoder.placement.begin()
        try:
            return encoder.forward.conditioned(pack,batch.image_slots,batch.image_features,batch.positions).to(encoder.output_device)
        finally:
            encoder.placement.end()
