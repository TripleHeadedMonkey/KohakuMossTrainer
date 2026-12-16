# Modified for THM Kohaku Toolkit compatibility; see THM_RUNTIME.md.
"""TrainStep (driver-independent) and the HostBatch -> DeviceBatch transfer.

An online cache hit arrives with `latents` / `text` set and is used as is; a miss
arrives with `pixels` / `prompts` and is encoded.
"""

import contextlib
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from kohakumoss.diffusion.objective import TokenNormalizer, noise_latents
from kohakumoss.types.batch import DeviceBatch
from kohakumoss.types.seqinfo import build_seqinfo
from kohakumoss.types.step import StepOut
from kohakumoss_common.calls import nothing
from kohakumoss_data.seeds import seed_of


def _move(t: Tensor, device) -> Tensor:
    return t.to(device, non_blocking=True)


def image_fixed_noise(batch, seed: int, device, stream: str = 'primary') -> Tensor:
    """Per-catalog-image noise, independent of batch order, rank and step."""
    ids = batch.ids.detach().cpu().tolist()
    bounds = batch.seq.cu_img.detach().cpu().tolist()
    if len(bounds) != len(ids) + 1 or bounds[-1] != batch.latents.shape[0]:
        raise ValueError('Fixed image noise needs a matching ID and token grid for each image')
    chunks = []
    for image_id, lo, hi in zip(ids, bounds, bounds[1:]):
        generator = torch.Generator(device=device).manual_seed(
            seed_of('fixed_image_noise', seed, int(image_id), stream))
        chunks.append(torch.randn((hi - lo, *batch.latents.shape[1:]),
                                  generator=generator, device=device, dtype=torch.float32))
    return torch.cat(chunks, dim=0)


class ImportedNoise:
    """One exact ComfyUI noise tensor, repeated without resizing or renormalizing."""
    def __init__(self, path: str, fit: str = 'strict'):
        from safetensors.torch import load_file
        values = load_file(path, device='cpu')
        if set(values) != {'noise'}:
            raise ValueError('Static noise file must contain exactly one tensor named noise')
        noise = values['noise']
        if noise.ndim != 4 or noise.shape[0] != 1 or not noise.is_floating_point():
            raise ValueError('Static noise must have shape [1, channels, height, width]')
        if not torch.isfinite(noise).all():
            raise ValueError('Static noise contains non-finite values')
        if fit not in ('strict', 'center_crop'):
            raise ValueError('Static noise fit must be strict or center_crop')
        self.fit = fit
        self.noise = noise.float().contiguous()

    def for_batch(self, batch, device):
        noise = self.noise
        channels = batch.latents.shape[1]
        if noise.shape[1] * 4 == channels:
            from kohakumoss.encoders.vae import patchify
            if noise.shape[2] % 2 or noise.shape[3] % 2:
                raise ValueError('Unpacked noise dimensions must be even')
            noise = patchify(noise)
        if noise.shape[1] != channels:
            raise ValueError(f'Static noise channels {noise.shape[1]} do not match training channels {channels}')
        h, w = noise.shape[-2:]
        sizes = batch.seq.hw.detach().cpu().tolist()
        bounds = batch.seq.cu_img.detach().cpu().tolist()
        parts = []
        for i, (y, x) in enumerate(sizes):
            y, x = int(y), int(x)
            if (y <= 0 or x <= 0 or y > h or x > w or
                (self.fit == 'strict' and (y, x) != (h, w)) or
                bounds[i+1] - bounds[i] != y*x):
                raise ValueError(f'Static noise has latent grid {h}x{w}; incompatible image grid {y}x{x} for {self.fit}')
            top, left = (h-y)//2, (w-x)//2
            cropped = noise[0, :, top:top+y, left:left+x]
            parts.append(cropped.flatten(1).transpose(0, 1).contiguous().to(device))
        return torch.cat(parts, 0)

    def for_sizes(self, sizes, channels, device):
        """Return the same packed noise for preview image sizes (in pixels)."""
        from types import SimpleNamespace
        if any(h <= 0 or w <= 0 or h % 16 or w % 16 for h, w in sizes):
            raise ValueError('Preview sizes must be positive multiples of 16')
        hw = torch.tensor([(h // 16, w // 16) for h, w in sizes], dtype=torch.int64)
        counts = hw[:, 0] * hw[:, 1]
        bounds = torch.cat((torch.zeros(1, dtype=torch.int64), counts.cumsum(0)))
        batch = SimpleNamespace(latents=torch.empty((0, channels)),
                                seq=SimpleNamespace(hw=hw, cu_img=bounds))
        packed = self.for_batch(batch, device)
        return list(packed.split(counts.tolist(), dim=0))


def _mask_move(hb, device) -> Tensor:
    return hb.loss_mask.to(device, non_blocking=True)


def _cached_text(hb, device) -> tuple[Tensor, Tensor]:
    return _move(hb.text, device), hb.text_len


def _cached_latents(hb, device) -> tuple[Tensor, None]:
    return _move(hb.latents, device), None


def cap_text(parts: list[Tensor], limits: list[int]) -> list[Tensor]:
    """Keep the first `limits[i]` rows of sample i (0 or no limits = all rows)."""
    if not limits:
        return parts
    return [p[: limit or None] for p, limit in zip(parts, limits)]


def _as_is(x, *args):
    return x


def _encode_prompts(encode: Callable, hb) -> list[Tensor]:
    return encode(hb.prompts)


def encode_without_text_adapter(encoder, prompts):
    """Reference Qwen encodings with text LoRA/LoHa temporarily disabled."""
    from kohakumoss.training.text_adapters.text_lora import TextLoRALinear, TextLoHaLinear
    adapters = [module for module in encoder.model.modules()
                if isinstance(module, (TextLoRALinear, TextLoHaLinear))]
    if not adapters:
        raise ValueError('DOP expected trainable text adapters but found none')
    scales = [module.scale for module in adapters]
    try:
        for module in adapters:
            module.scale = 0.0
        with torch.no_grad():
            return encoder.encode(prompts)
    finally:
        for module, scale in zip(adapters, scales):
            module.scale = scale


class FrozenDopEncoder:
    """Cache frozen trigger-free embeddings per process without holding GPU memory."""
    def __init__(self, encode):
        self.encode = encode
        self.cache = {}

    def __call__(self, prompts):
        missing = list(dict.fromkeys(prompt for prompt in prompts if prompt not in self.cache))
        if missing:
            with torch.no_grad():
                values = self.encode(missing)
            if len(values) != len(missing):
                raise ValueError('DOP encoder returned the wrong number of embeddings')
            self.cache.update({prompt: value.detach().to('cpu') for prompt, value in zip(missing, values)})
        return [self.cache[prompt] for prompt in prompts]


class OnlineText:
    """A cache hit's `hb.text`, else `hb.prompts` encoded, rounded as the cache stores it
    (`as_cached`, an online cache's `texts.as_cached`; identity with no cache) and
    capped to `hb.text_limit`; the kept lengths become `text_len` and fill
    `hb.text_len`. `source(hb)` gives the encodings (default: EncodeText on
    `hb.prompts`; encode-ahead hands over a pass made earlier)."""

    def __init__(
        self,
        encode: Callable,
        as_cached: Callable = _as_is,
        source: Callable | None = None,
    ):
        self.encode = encode
        self.as_cached = as_cached
        self.source = source or partial(_encode_prompts, encode)

    @torch.no_grad()
    def __call__(self, hb, device) -> tuple[Tensor, Tensor]:
        if hb.text is not None:
            return _cached_text(hb, device)
        parts = cap_text(self.as_cached(self.source(hb)), hb.text_limit)
        lens = torch.tensor([p.shape[0] for p in parts], dtype=torch.int32)
        hb.text_len = lens
        return _move(torch.cat(parts, 0), device), lens


def gather_kept(latents: Tensor, hw: Tensor, img_keep) -> Tensor:
    """Packed full-grid latents -> only the kept tokens of each sample (`img_keep`)."""
    if img_keep is None:
        return latents
    sizes = (hw[:, 0] * hw[:, 1]).tolist()
    parts = latents.split(sizes, 0)
    return torch.cat(
        [
            p if keep is None else p.index_select(0, _move(keep, p.device))
            for p, keep in zip(parts, img_keep)
        ],
        0,
    )


class OnlineLatents:
    """A cache hit's `hb.latents` (already the kept tokens), else `hb.pixels` encoded at
    the planned latent grid `hb.hw` (EncodeImages), rounded as the cache stores it
    (`as_cached(full, hw)`, an online cache's `latents.as_cached`; identity with no
    cache) and gathered to the token-drop subset `hb.img_keep`. Returns (kept latents,
    the raw full-grid encoding or None for a hit). `source(pixels, hw)` gives the
    encoding (default: `encode`; encode-ahead hands over a pass made earlier)."""

    def __init__(
        self,
        encode: Callable,
        as_cached: Callable = _as_is,
        source: Callable | None = None,
    ):
        self.encode = encode
        self.as_cached = as_cached
        self.source = source or encode

    @torch.no_grad()
    def __call__(self, hb, device) -> tuple[Tensor, Tensor | None]:
        if hb.latents is not None:
            return _cached_latents(hb, device)
        full = _move(self.source(hb.pixels, hb.hw), device)
        kept = gather_kept(self.as_cached(full, hb.hw), hb.hw, hb.img_keep)
        return kept, full


class LayoutTransform:
    """Loader transform (runs in the worker): sets the batch's `layout` field to its
    SeqInfo when its text lengths are final (text already encoded: offline cache or
    online hit); batches whose prompts are encoded on the device keep None."""

    def __init__(self, rope_axes: int = 4):
        self.rope_axes = rope_axes

    def __call__(self, hb):
        if hb.prompts is None:
            hb.layout = build_seqinfo(
                hb.hw, hb.text_len, self.rope_axes, img_keep=hb.img_keep
            )
        return hb


class DeviceBatcher:
    """HostBatch -> DeviceBatch: text / latent strategy, mask transfer and cache
    write-back are bound at construction. `on_encoded(hb, full_latents, text,
    text_len)` sees the full-grid latents of an encoded batch (None for a cache hit)
    and the kept text rows. A batch carrying `layout` (LayoutTransform) uses it; the
    others get their SeqInfo built here."""

    def __init__(
        self,
        device: torch.device,
        rope_axes: int = 4,
        text: Callable = _cached_text,
        latents: Callable = _cached_latents,
        on_encoded: Callable = nothing,
        masked: bool = False,
        reference_encode: Callable | None = None,
        reference_round: Callable | None = None,
        reference_write: Callable | None = None,
        dop_encode: Callable | None = None,
        dop_reference_encode: Callable | None = None,
        priority_encode: Callable | None = None,
    ):
        self.device = device
        self.rope_axes = rope_axes
        self.text = text
        self.latents = latents
        self.on_encoded = on_encoded
        self.mask = _mask_move if masked else nothing
        self.reference_encode = reference_encode
        self.reference_round = reference_round
        self.reference_write = reference_write
        self.dop_encode = dop_encode
        self.dop_reference_encode = dop_reference_encode
        self.priority_encode = priority_encode

    def __call__(self, hb) -> DeviceBatch:
        text, text_len = self.text(hb, self.device)
        latents, full = self.latents(hb, self.device)
        self.on_encoded(hb, full, text, text_len)
        layout = hb.layout
        if layout is None:
            layout = build_seqinfo(
                hb.hw, text_len, self.rope_axes, img_keep=hb.img_keep
            )
        seq = layout.to(self.device)
        priority_text = {}
        if getattr(hb, 'priority_prompts', None):
            if self.priority_encode is None:
                raise ValueError('Caption priority requires a frozen online text encoder')
            for name, prompts in hb.priority_prompts.items():
                with torch.no_grad():
                    parts = cap_text(self.priority_encode(prompts), hb.text_limit)
                lengths = torch.tensor([part.shape[0] for part in parts], dtype=torch.int32)
                encoded = _move(torch.cat(parts, 0), self.device)
                pseq = build_seqinfo(hb.hw, lengths, self.rope_axes, img_keep=hb.img_keep).to(self.device)
                priority_text[name] = (encoded, pseq)
        dop_text = dop_reference_text = dop_seq = dop_hits = None
        if getattr(hb, 'dop_prompts', None) is not None:
            if self.dop_encode is None:
                raise ValueError('DOP requires an online text encoder')
            parts = cap_text(self.dop_encode(hb.dop_prompts), hb.text_limit)
            lengths = torch.tensor([part.shape[0] for part in parts], dtype=torch.int32)
            dop_text = _move(torch.cat(parts, 0), self.device)
            if self.dop_reference_encode is None:
                dop_reference_text = dop_text.detach()
            else:
                reference = cap_text(self.dop_reference_encode(hb.dop_prompts), hb.text_limit)
                if [part.shape[0] for part in reference] != lengths.tolist():
                    raise ValueError('DOP text reference token lengths differ from student')
                dop_reference_text = _move(torch.cat(reference, 0), self.device)
            dop_seq = build_seqinfo(hb.hw, lengths, self.rope_axes, img_keep=hb.img_keep).to(self.device)
            dop_hits = _move(hb.dop_hits, self.device)
        references = _move(hb.reference_latents, self.device) if hb.reference_latents is not None else None
        if references is None and hb.reference_pixels is not None:
            if self.reference_encode is None:
                raise ValueError('Edit reference images require an online VAE encoder')
            with torch.no_grad():
                references = _move(self.reference_encode(hb.reference_pixels, hb.hw), self.device)
                if self.reference_write is not None:
                    self.reference_write(hb, references)
                if self.reference_round is not None:
                    references = self.reference_round(references, hb.hw)
        return DeviceBatch(
            ids=hb.ids,
            seq=seq,
            latents=latents,
            text=text,
            text_drop=_move(hb.text_drop, self.device),
            weight=_move(hb.weight, self.device),
            loss_mask=self.mask(hb, self.device),
            outside_mask=_move(hb.outside_mask, self.device) if getattr(hb, 'outside_mask', None) is not None else None,
            dop_text=dop_text,
            dop_reference_text=dop_reference_text,
            dop_seq=dop_seq,
            dop_hits=dop_hits,
            priority_text=priority_text,
            pixels=hb.pixels,
            prompts=hb.prompts,
            reference_latents=references,
        )


def image_tokens_per_sample(hb) -> list[int]:
    """Image tokens of each sample after token drop (`img_keep`)."""
    full = (hb.hw[:, 0] * hb.hw[:, 1]).tolist()
    keeps = hb.img_keep or [None] * len(full)
    return [n if k is None else int(k.numel()) for n, k in zip(full, keeps)]


def image_token_count(hb) -> int:
    """Image tokens of a host batch (kept tokens only)."""
    return sum(image_tokens_per_sample(hb))


def mask_token_count(hb) -> int:
    """Loss-mask weight of a host batch (masked losses)."""
    return int(hb.loss_mask.sum())


def token_counter(masked: bool) -> Callable:
    """The host-side loss-token count for the configured loss."""
    return image_token_count


def _batch_mask(batch: DeviceBatch) -> Tensor:
    return batch.loss_mask


def _image_count(batch: DeviceBatch) -> int:
    return batch.seq.n_img


def _mask_count(batch: DeviceBatch) -> Tensor:
    return batch.loss_mask.sum()


@dataclass
class Prepared:
    """A noised batch: model inputs (z, text, sigma, seq), target, weight, mask."""

    z: Tensor
    text: Tensor
    sigma: Tensor
    seq: object
    target: Tensor
    weight: Tensor
    mask: Tensor | None
    reference_latents: Tensor | None = None


def comfy_positive_conditioning(text: Tensor, contrast: float, blend: float,
                                left: float = 0.15, right: float = 0.35) -> Tensor:
    """ComfyUI positive graph: contrast -> 0.75 -> 0.9 -> two blends -> final blend.

    blend is the final average's conditioning_to_strength. Operations intentionally
    remain separate to follow ComfyUI's tensor dtype and intermediate rounding.
    """
    curved = text.sign() * text.abs().pow(contrast)
    intermediate = torch.zeros_like(text) * 0.25 + curved * 0.75
    intermediate = intermediate * 0.9
    a = intermediate * left + text * (1.0 - left)
    b = intermediate * right + text * (1.0 - right)
    return a * blend + b * (1.0 - blend)


class TrainStep:
    """sigma ~ sampler; z_sigma = (1-sigma) z0 + sigma eps; v = backbone; token loss.

    `__call__(batch, denom, step)` takes the global token denominator of the optimiser
    step; `denominator(batch)` gives the one of a lone batch (validation, tests). The
    sigma and noise generators are seeded from `(seed, rank)`. `keep(prepared, denom)`
    sees every prepared micro-batch (the non-finite recorder's last one).

    The training step's loss is `hard_weight` x the data loss, plus with a `teacher`
    (prepared batch -> its velocity, no grad) `distill_weight` x the same token loss
    against the teacher's velocity under `distill_weighting`, plus the stream
    `penalty`.
    """

    def __init__(
        self,
        backbone: nn.Module,
        loss_fn: Callable,
        weighting: Callable,
        sampler,
        normalizer: TokenNormalizer,
        autocast: Callable,
        device: torch.device,
        seed: int = 0,
        masked: bool = False,
        pre_forward: Callable | None = None,
        rank: int = 0,
        keep: Callable | None = None,
        penalty=None,
        probe=None,
        teacher: Callable | None = None,
        hard_weight: float = 1.0,
        distill_weight: float = 0.0,
        distill_weighting: Callable | None = None,
        positive_contrast_enabled: bool = False,
        positive_contrast: float = 1.5,
        positive_contrast_blend: float = 0.25,
        positive_contrast_blend_left: float = 0.15,
        positive_contrast_blend_right: float = 0.35,
        sda_enabled: bool = False,
        sda_anchor_weight: float = 1.0,
        sda_diversity_weight: float = 0.1,
        sda_huber_delta: float = 0.08,
        sda_pool_kernel: int = 8,
        sda_skip_threshold: float = 0.15,
        blank_preserve_weight: float = 0.0,
        blank_embed: Tensor | None = None,
        mask_prior_weight: float = 0.0,
        mask_prior_adapter=None,
        dop_weight: float = 0.0,
        dop_adapter=None,
        edit_forward: Callable | None = None,
        fixed_image_noise: bool = False,
        static_noise_file: str = '',
        static_noise_fit: str = 'strict',
        caption_priority_schedule=None,
        positive_contrast_schedule=None,
    ):
        from kohakumoss.training.caption_priority import PrioritySchedule
        self.caption_priority = PrioritySchedule(caption_priority_schedule) if caption_priority_schedule else None
        self._priority_state = None
        self.fixed_image_noise = fixed_image_noise
        self.fixed_noise_seed = seed
        self.static_noise = ImportedNoise(static_noise_file, static_noise_fit) if static_noise_file else None
        self.blank_preserve_weight = float(blank_preserve_weight)
        self.mask_prior_weight = float(mask_prior_weight)
        self.mask_prior_adapter = mask_prior_adapter
        self.dop_weight = float(dop_weight)
        self.dop_adapter = dop_adapter
        if self.dop_weight and not hasattr(dop_adapter, 'set_multiplier'):
            raise ValueError('DOP requires a disableable transformer adapter')
        if self.mask_prior_weight and not hasattr(mask_prior_adapter, 'set_multiplier'):
            raise ValueError('Mask prior requires a disableable transformer adapter')
        self.edit_forward = edit_forward
        self.blank_embed = blank_embed
        if self.blank_preserve_weight > 0 and (teacher is None or blank_embed is None):
            raise ValueError('Blank preservation requires a frozen teacher and encoded empty prompt')
        self.sda_enabled = sda_enabled
        self.sda_anchor_weight = sda_anchor_weight
        self.sda_diversity_weight = sda_diversity_weight
        self.sda_huber_delta = sda_huber_delta
        self.sda_pool_kernel = sda_pool_kernel
        self.sda_skip_threshold = sda_skip_threshold
        if sda_enabled and teacher is None:
            raise ValueError('SDA requires a frozen teacher')
        self.positive_contrast_enabled = positive_contrast_enabled
        self.positive_contrast = positive_contrast
        self.positive_contrast_schedule = positive_contrast_schedule
        self.positive_contrast_blend = positive_contrast_blend
        self.positive_contrast_blend_left = positive_contrast_blend_left
        self.positive_contrast_blend_right = positive_contrast_blend_right
        self.penalty = penalty
        self.probe = probe
        self.teacher = teacher
        self.hard_weight = float(hard_weight)
        self.distill_weight = float(distill_weight)
        self.distill_weighting = distill_weighting or weighting
        self.composite = (
            penalty is not None or teacher is not None or self.hard_weight != 1.0 or self.mask_prior_weight > 0 or self.dop_weight > 0
        )
        self.pre_forward = pre_forward or nothing
        self.keep = keep or nothing
        self.backbone = backbone
        self.loss_fn = loss_fn
        self.weighting = weighting
        self.sample_sigma = sampler.sample
        self.clean_end_policy = getattr(sampler, 'policy', None)
        self.normalizer = normalizer
        self.autocast = autocast
        self.device = device
        self.mask_of = _batch_mask if masked else nothing
        self.count_of = _image_count
        self.sigma_gen = torch.Generator().manual_seed(seed_of("sigma", seed, rank))
        self.noise_gen = torch.Generator(device=device).manual_seed(
            seed_of("noise", seed, rank)
        )

    def denominator(self, batch: DeviceBatch) -> Tensor:
        return self.normalizer.denominator(self.count_of(batch), self.device)

    def prepare(self, batch: DeviceBatch, step: int) -> Prepared:
        """Noise the batch (`noise`) and install its adapter step state
        (`pre_forward`) for the forward that follows."""
        p = self.noise(batch, step)
        self.pre_forward(p.sigma, p.seq, step)
        return p

    def contrast_recipe(self):
        schedule = self.positive_contrast_schedule
        return schedule.identity(self.positive_contrast_blend, self.positive_contrast_blend_left,
                                 self.positive_contrast_blend_right) if schedule is not None else None

    def contrast_at(self, completed_step):
        schedule = self.positive_contrast_schedule
        return self.positive_contrast if schedule is None else schedule.at(completed_step)

    def noise(self, batch: DeviceBatch, step: int) -> Prepared:
        """Model inputs, velocity target, per-sample loss weight; the adapter step
        state is left to the caller (pipelines install it per micro-batch)."""
        seq = batch.seq
        z0 = batch.latents.float()
        sigma = _move(self.sample_sigma(seq.batch, self.sigma_gen, step), self.device)
        eps = (self.static_noise.for_batch(batch, self.device) if self.static_noise is not None else
               image_fixed_noise(batch, self.fixed_noise_seed, self.device)
               if self.fixed_image_noise else
               torch.randn(z0.shape, generator=self.noise_gen, device=self.device, dtype=torch.float32))
        z_sigma, target = noise_latents(z0, eps, sigma, seq)
        weight = self.weighting(sigma, batch.weight.float())
        text = batch.text
        if self.positive_contrast_enabled:
            text = comfy_positive_conditioning(text, self.contrast_at(step), self.positive_contrast_blend,
                                               self.positive_contrast_blend_left, self.positive_contrast_blend_right)
        return Prepared(z_sigma, text, sigma, seq, target, weight, self.mask_of(batch), getattr(batch, 'reference_latents', None))

    def _predict(self, p):
        if self.edit_forward is not None:
            return self.edit_forward(p)
        return self.backbone(p.z, p.text, p.sigma, p.seq)

    def loss(self, pred: Tensor, p: Prepared, denom: Tensor) -> Tensor:
        """Token loss of `pred` for prepared batch `p`, over the step's denominator."""
        loss_sum = self.loss_fn(pred, p.target, p.seq.seg_img, p.weight, p.mask)
        return self.normalizer(loss_sum, denom)

    def __call__(self, batch: DeviceBatch, denom: Tensor, step: int = 0) -> StepOut:
        p = self.prepare(batch, step)
        self.keep(p, denom)
        weights = self.caption_priority.at(step) if self.caption_priority else None
        self._priority_state = (batch, p, denom, step, weights) if weights else None
        if self.composite:
            out = self._composite(batch, p, denom, step)
        else:
            with self.autocast():
                pred = self._predict(p)
            task = self.loss(pred, p, denom)
            out = StepOut(task * (weights['full'] if weights else 1.0), denom, {"sigma_mean": p.sigma.mean()})
        if self.positive_contrast_schedule is not None:
            out.metrics['positive_contrast_strength'] = p.sigma.new_tensor(self.contrast_at(step))
        return out

    def priority_losses(self):
        """Yield each additional caption's loss for immediate backward, reusing z/sigma."""
        state = self._priority_state
        self._priority_state = None
        if state is None:
            return
        batch, original, denom, step, weights = state
        for name in ('condensed', 'tags', 'trigger'):
            coefficient = weights[name]
            if coefficient <= 0:
                continue
            if not batch.priority_text or name not in batch.priority_text:
                raise ValueError(f'Missing encoded caption priority variant {name}')
            text, seq = batch.priority_text[name]
            if self.positive_contrast_enabled:
                text = comfy_positive_conditioning(text, self.positive_contrast, self.positive_contrast_blend,
                                                   self.positive_contrast_blend_left, self.positive_contrast_blend_right)
            p = replace(original, text=text, seq=seq)
            self.pre_forward(p.sigma, p.seq, step)
            with self.autocast():
                pred = self._predict(p)
            yield name, self.loss(pred, p, denom) * (self.hard_weight * coefficient)

    def _composite(
        self, batch: DeviceBatch, p: Prepared, denom: Tensor, step: int
    ) -> StepOut:
        """hard x data loss + distill x teacher loss + the stream penalty, the penalty
        weighted by this micro-batch's share of the step's loss tokens (the step total
        is the token-weighted mean); `loss_task` / `loss_distill` are this
        micro-batch's own means. On probe steps, the per-term gradient metrics
        (STREAM_LOSS_PROBE)."""
        collect = (
            self.penalty.collecting()
            if self.penalty is not None
            else contextlib.nullcontext()
        )
        prior_base = None
        if self.mask_prior_weight and batch.outside_mask is not None and bool(batch.outside_mask.any()):
            previous = self.mask_prior_adapter.multiplier
            try:
                self.mask_prior_adapter.set_multiplier(0.0)
                with torch.no_grad(), self.autocast():
                    prior_base = self._predict(p).detach()
            finally:
                self.mask_prior_adapter.set_multiplier(previous)
        with collect, self.autocast():
            pred = self._predict(p)
        share = self.count_of(batch) / denom
        task = self.loss(pred, p, denom)
        priority_weight = self.caption_priority.at(step)['full'] if self.caption_priority else 1.0
        loss = task * self.hard_weight * priority_weight
        probed = {"task": task}
        parts = {"sigma_mean": p.sigma.mean(), "loss_task": (task / share).detach()}
        if prior_base is not None:
            # FizGig's outside prior is MSE even if the main task uses another loss.
            error = (pred.float() - prior_base.float()).square().mean(-1)
            prior_sum = (error * batch.outside_mask.float() * p.weight.float().index_select(0, p.seq.seg_img)).sum()
            prior = self.normalizer(prior_sum, denom)
            loss = loss + self.mask_prior_weight * prior
            probed['mask_prior'] = prior
            parts['loss_mask_prior'] = (prior / share).detach()
        if self.teacher is not None and self.distill_weight > 0:
            distill = self.distill_loss(pred, batch, p, denom)
            loss = loss + distill * self.distill_weight
            probed["distill"] = distill
            parts["loss_distill"] = (distill / share).detach()
        if self.sda_enabled:
            anchor, diversity = self.sda_losses(batch, p, pred)
            sda = self.sda_anchor_weight * anchor + self.sda_diversity_weight * diversity
            loss = loss + sda * share
            probed['sda'] = sda * share
            parts['loss_sda_anchor'] = anchor.detach()
            parts['loss_sda_diversity'] = diversity.detach()
        if self.blank_preserve_weight > 0:
            blank_loss = self.blank_preservation_loss(p, denom)
            loss = loss + self.blank_preserve_weight * blank_loss
            probed['blank_preserve'] = blank_loss
            parts['loss_blank_preserve'] = (blank_loss / share).detach()
        if self.dop_weight and batch.dop_text is not None:
            dop = self.dop_loss(batch, step, denom)
            loss = loss + self.dop_weight * dop
            probed['dop'] = dop
            parts['loss_dop'] = (dop / share).detach()
        if self.penalty is not None:
            penalty, stream, terms = self.penalty.take(p, step)
            loss = loss + penalty * share
            probed.update({name: value * share for name, value in terms.items()})
            parts.update(stream)
        if self.probe is not None and self.probe.due(step):
            parts.update(self.probe.measure(probed))
        return StepOut(loss, denom, parts)

    def dop_loss(self, batch: DeviceBatch, step: int, denom: Tensor) -> Tensor:
        """Match the original main model on freshly noised trigger-free captions."""
        p = self.noise(batch, step)
        text = batch.dop_text
        if self.positive_contrast_enabled:
            text = comfy_positive_conditioning(text, self.positive_contrast, self.positive_contrast_blend,
                                               self.positive_contrast_blend_left, self.positive_contrast_blend_right)
        p = replace(p, text=text, seq=batch.dop_seq)
        reference_text = batch.dop_reference_text
        if self.positive_contrast_enabled:
            reference_text = comfy_positive_conditioning(reference_text, self.positive_contrast, self.positive_contrast_blend,
                                                         self.positive_contrast_blend_left, self.positive_contrast_blend_right)
        reference = replace(p, text=reference_text)
        previous = self.dop_adapter.multiplier
        try:
            self.dop_adapter.set_multiplier(0.0)
            with torch.no_grad(), self.autocast():
                target = self._predict(reference).detach()
        finally:
            self.dop_adapter.set_multiplier(previous)
        with self.autocast():
            pred = self._predict(p)
        error = (pred.float() - target.float()).square().mean(-1)
        token_hits = batch.dop_hits.index_select(0, p.seq.seg_img)
        return self.normalizer((error * token_hits).sum(), denom)

    def blank_preservation_loss(self, p: Prepared, denom: Tensor) -> Tensor:
        """Match the frozen teacher under an independently encoded empty prompt."""
        hw = p.seq.hw.detach().cpu()
        bounds = p.seq.cu_img.detach().cpu()
        if any(int(bounds[i+1] - bounds[i]) != int(h * w) for i, (h, w) in enumerate(hw.tolist())):
            raise ValueError('Blank preservation needs full image token grids; disable token dropping')
        blank = self.blank_embed() if callable(self.blank_embed) else self.blank_embed
        blank = blank.to(device=p.text.device, dtype=p.text.dtype)
        if self.positive_contrast_enabled:
            blank = comfy_positive_conditioning(blank, self.positive_contrast, self.positive_contrast_blend,
                                                self.positive_contrast_blend_left, self.positive_contrast_blend_right)
        lengths = torch.full((p.seq.batch,), blank.shape[0], dtype=torch.int64)
        seq = build_seqinfo(hw, lengths, rope_axes=p.seq.pos_joint.shape[-1]).to(self.device)
        blank_p = replace(p, text=torch.cat([blank] * p.seq.batch, dim=0), seq=seq)
        with torch.no_grad():
            teacher = self.teacher(blank_p).float()
        with self.autocast():
            student = self._predict(blank_p).float()
        loss_sum = self.loss_fn(student, teacher, seq.seg_img, p.weight,
                                torch.ones_like(p.mask) if p.mask is not None else None)
        return self.normalizer(loss_sum, denom)

    def sda_losses(self, batch: DeviceBatch, p: Prepared, pred: Tensor):
        """Frozen-teacher SDA: same image and sigma, independent alternate noise.

        The anchor uses Huber; diversity aligns pooled teacher/student response
        differences. Teacher predictions are detached and never use student LoHa.
        """
        with torch.no_grad():
            eps = (image_fixed_noise(batch, self.fixed_noise_seed, self.device, 'sda')
                   if self.fixed_image_noise else
                   torch.randn(batch.latents.shape, generator=self.noise_gen,
                               device=self.device, dtype=torch.float32))
            z_alt, _ = noise_latents(batch.latents.float(), eps, p.sigma, p.seq)
            alt = replace(p, z=z_alt)
            base = self.teacher(p).float()
            teacher_alt = None
            use_diversity = self.sda_diversity_weight > 0 and float(p.sigma.float().mean()) >= self.sda_skip_threshold
            if use_diversity:
                teacher_alt = self.teacher(alt).float()
        anchor = F.huber_loss(pred.float(), base, delta=self.sda_huber_delta)
        if not use_diversity:
            return anchor, pred.new_zeros((), dtype=torch.float32)
        with self.autocast():
            pred_alt = self._predict(alt)
        student_delta = pred_alt.float() - pred.float()
        teacher_delta = teacher_alt - base
        bounds = p.seq.cu_img.detach().cpu().tolist()
        shapes = p.seq.hw.detach().cpu().tolist()
        similarities = []
        for i, (height, width) in enumerate(shapes):
            start, end = bounds[i:i+2]
            if end - start != height * width:
                raise ValueError('SDA requires full image token grids; disable token dropping')
            def pooled(x):
                x = x[start:end].T.reshape(1, -1, height, width)
                if min(height, width) < self.sda_pool_kernel:
                    raise ValueError('SDA_POOL_KERNEL is larger than an image token grid')
                return F.avg_pool2d(x, self.sda_pool_kernel).flatten(1)
            similarities.append(F.cosine_similarity(pooled(student_delta), pooled(teacher_delta), dim=1, eps=1e-8))
        return anchor, (1.0 - torch.cat(similarities)).mean()

    def distill_loss(
        self, pred: Tensor, batch: DeviceBatch, p: Prepared, denom: Tensor
    ) -> Tensor:
        """Token loss of `pred` against the teacher's velocity at the same inputs, per
        sample weighted by `distill_weighting`, over the step's denominator."""
        target = self.teacher(p).to(pred.dtype)
        weight = self.distill_weighting(p.sigma, batch.weight.float())
        loss_sum = self.loss_fn(pred, target, p.seq.seg_img, weight, p.mask)
        return self.normalizer(loss_sum, denom)

    def rng_state(self) -> dict:
        return {
            "sigma_gen": self.sigma_gen.get_state(),
            "noise_gen": self.noise_gen.get_state(),
        }

    def load_rng_state(self, state: dict) -> None:
        self.sigma_gen.set_state(state["sigma_gen"])
        self.noise_gen.set_state(state["noise_gen"])
