"""Single-sample MOSS edit forward for a Kohaku backbone."""
import torch
from kohakumoss_kernels.reference_attention import moss_sdpa
from torch.utils.checkpoint import checkpoint
from dataclasses import dataclass

from kohakumoss.types.context import (
    SHIFT_ATTN, SCALE_ATTN, GATE_ATTN, SHIFT_FFN, SCALE_FFN, GATE_FFN,
)
from kohakumoss.types.seqinfo import build_seqinfo


def _qkv(block, x, positions, bands, slots, seg=None):
    if seg is None:
        seg = torch.zeros(x.shape[0], dtype=torch.int32, device=x.device)
    ops = block.ops
    y = block._cast(ops.rms_norm_mod(x, block.norm1.weight,
                     slots[SHIFT_ATTN], slots[SCALE_ATTN], seg, block.norm1.eps))
    q, k = block._qk(y, block.q_norm.weight, block.k_norm.weight,
                     positions, bands, block.q_norm.eps)
    v = block.proj['v'](y).unflatten(-1, (block.heads, -1))
    return q, k, v, seg


def _attend(q, k, v):
    # Tokens, heads, channels -> SDPA's batch, heads, tokens, channels.
    out = moss_sdpa(q.transpose(0, 1).unsqueeze(0),
            k.transpose(0, 1).unsqueeze(0), v.transpose(0, 1).unsqueeze(0))
    return out.squeeze(0).transpose(0, 1).flatten(1)


def _finish(block, x, attended, slots, seg, residual_scale, tap_start=None):
    previous = x
    x = block._post(block._attn_out(attended, x, slots[GATE_ATTN], seg, residual_scale))
    if tap_start is not None:
        block._tap_attn(x[tap_start:], previous[tap_start:], residual_scale)
    y = block._cast(block.ops.rms_norm_mod(x, block.norm2.weight,
                    slots[SHIFT_FFN], slots[SCALE_FFN], seg, block.norm2.eps))
    out = block._post(block._ffn_out(block._situ(y), x, slots[GATE_FFN], seg, 1.0))
    if tap_start is not None:
        block._tap_ffn(out[tap_start:], x[tap_start:], 1.0)
    return out


def reference_positions(grids, frame, device):
    """Independent centered grids, one reference index per source image."""
    parts=[]
    for index,(height,width) in enumerate(grids,1):
        if type(height) is not int or type(width) is not int or min(height,width)<1:
            raise ValueError('Reference grids must have positive integer dimensions')
        y,x=torch.meshgrid(torch.arange(height,device=device),torch.arange(width,device=device),indexing='ij')
        parts.append(torch.stack((torch.full_like(y,index),torch.full_like(y,frame),
                                  y.float()-(height-1)/2,x.float()-(width-1)/2),-1).reshape(-1,4))
    if not parts:
        raise ValueError('At least one reference grid is required')
    return torch.cat(parts)


def reference_attention(rq, bq, rk, bk, rv, bv, isolate):
    keys,values=torch.cat((rk,bk)),torch.cat((rv,bv))
    return (_attend(rq,rk,rv) if isolate else _attend(rq,keys,values),_attend(bq,keys,values))


def edit_block(block, ref, body, ref_pos, body_pos, bands, ref_mod, body_mod, scale=1.0, isolate_refs=True,capture=None):
    """The body sees both groups; the reference group follows the selected policy."""
    n = len(ref)
    slots = tuple(torch.cat((r, b), dim=0) for r, b in zip(ref_mod.unbind(1), body_mod.unbind(1)))
    seg = torch.cat((torch.zeros(n, dtype=torch.int32, device=ref.device),
                     torch.ones(len(body), dtype=torch.int32, device=body.device)))
    joined = torch.cat((ref, body))
    q, k, v, _ = _qkv(block, joined, torch.cat((ref_pos, body_pos)), bands, slots, seg)
    rq, bq = q.split((n, len(body)))
    rk, bk = k.split((n, len(body)))
    rv, bv = v.split((n, len(body)))
    if capture is not None:
        capture(rk,rv)
    ra, ba = reference_attention(rq, bq, rk, bk, rv, bv, isolate_refs)
    result = _finish(block, joined, torch.cat((ra, ba)), slots, seg, scale, tap_start=n)
    return result.split((n, len(body)))


@dataclass
class EditContext:
    ref_count: int
    ref_pos: torch.Tensor
    body_pos: torch.Tensor
    bands: torch.Tensor
    ref_mod: torch.Tensor
    body_mod: torch.Tensor
    skip_layers: tuple[int, ...] = ()
    isolate_refs: bool = True
    reference_cache: object | None = None
    cache_stream: tuple = ()


class EditRunnerBlock(torch.nn.Module):
    """Expose an edit block through the normal tensor-in/tensor-out runner API."""
    def __init__(self, block, scale, index):
        super().__init__()
        self.block = block
        self.scale = scale
        self.index = index

    def forward(self, combined, ctx):
        if self.index in ctx.skip_layers:
            return combined * self.scale
        ref, body = combined.split((ctx.ref_count, combined.shape[0] - ctx.ref_count))
        cache=ctx.reference_cache
        if cache is None:
            ref, body = edit_block(self.block, ref, body, ctx.ref_pos, ctx.body_pos,
                                   ctx.bands, ctx.ref_mod, ctx.body_mod, self.scale, ctx.isolate_refs)
            return torch.cat((ref, body))
        cached=cache.get(ctx.cache_stream,self.index)
        if cached is not None:
            slots=ctx.body_mod.unbind(1)
            bq,bk,bv,seg=_qkv(self.block,body,ctx.body_pos,ctx.bands,slots)
            rk,rv=cached
            attended=_attend(bq,torch.cat((rk,bk)),torch.cat((rv,bv)))
            body=_finish(self.block,body,attended,slots,seg,self.scale,tap_start=0)
            return torch.cat((ref,body))
        def capture(rk,rv):
            cache.put(ctx.cache_stream,self.index,rk,rv)
        ref, body = edit_block(self.block, ref, body, ctx.ref_pos, ctx.body_pos,
                               ctx.bands, ctx.ref_mod, ctx.body_mod, self.scale, True,capture)
        return torch.cat((ref,body))


def bind_edit_runner(model):
    """Bind one edit callable per existing block without replacing the model layers."""
    layers = tuple(EditRunnerBlock(layer, model.residual_scale[i], i)
                   for i, layer in enumerate(model.layers))
    model.runner.bind(layers)
    return layers


def edit_forward(model, target, reference, text, sigma, target_hw, reference_hw, *, gradient_checkpointing=False, edit_layers=None, skip_layers=(), observe=None, official_layout=False, isolate_refs=True, reference_cache=None):
    """Return target velocity; arguments are packed token matrices for one pair."""
    if reference_cache is not None and (
            torch.is_grad_enabled() or not official_layout or not isolate_refs or edit_layers is None):
        raise ValueError('Reference K/V cache requires isolated official edit inference under no_grad')
    if sigma.numel() != 1 or text.ndim != 2:
        raise ValueError('single-sample sigma and packed text are required')
    th, tw = target_hw
    grids = [reference_hw] if len(reference_hw)==2 and type(reference_hw[0]) is int else list(reference_hw)
    if not official_layout and len(grids)!=1:
        raise ValueError('Multiple reference grids need the official MOSS edit layout')
    if target.shape[0] != th * tw or reference.shape[0] != sum(h*w for h,w in grids):
        raise ValueError('latent token counts must match grid dimensions')
    device = target.device
    seq = build_seqinfo(torch.tensor([[th, tw]]), torch.tensor([len(text)])).to(device)
    body = model.embed(target, text, seq)
    ref = model._video_in(model.video_embedder(reference.to(model.video_embedder.weight.dtype)))
    # Existing native adapters retain their historical reference frame 0;
    # AI Toolkit uses the conditioned text length as the image frame.
    ref_pos = reference_positions(grids, len(text) if official_layout else 0, device)
    ref_mod, _ = model.conditioning(torch.zeros_like(sigma))
    body_mod, head = model.conditioning(sigma)
    if edit_layers is not None:
        cache_stream=(len(text),tuple(sorted(set(skip_layers))))
        ctx = EditContext(len(ref), ref_pos, seq.pos_joint, model.rope.bands, ref_mod, body_mod,
                          tuple(skip_layers), isolate_refs,reference_cache,cache_stream)
        joined = torch.cat((ref, body))
        for index, layer in enumerate(edit_layers):
            joined = model.runner.run(index, layer, joined, ctx)
            if observe is not None:
                observe(index, joined[len(ref):])
        if reference_cache is not None:
            reference_cache.finish(cache_stream,sum(i not in skip_layers for i in range(len(edit_layers))))
        body = joined[len(ref):]
        return model.head(body, head, seq)
    for index, block in enumerate(model.layers):
        def run(r, b, *, layer=block, scale=model.residual_scale[index]):
            return edit_block(layer, r, b, ref_pos, seq.pos_joint,
                              model.rope.bands, ref_mod, body_mod, scale, isolate_refs)
        if gradient_checkpointing and torch.is_grad_enabled():
            ref, body = checkpoint(run, ref, body, use_reentrant=False)
        else:
            ref, body = run(ref, body)
    return model.head(body, head, seq)
