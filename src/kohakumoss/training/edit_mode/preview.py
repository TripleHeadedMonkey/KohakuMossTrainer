"""Paired-edit previews via Kohaku's sampler and training reference branch."""
from types import SimpleNamespace
import numpy as np
from PIL import Image, ImageOps
import torch

from kohakumoss.diffusion.sampling import sample_latents, unpack
from kohakumoss.inference.pipeline import to_pil
from kohakumoss.training.step import comfy_positive_conditioning


class _Proxy:
    def __init__(self, model, forward, reference):
        self.cfg, self.forward, self.reference = model.cfg, forward, reference

    def bind_forward(self, skip_layers=(), **kwargs):
        if kwargs.get('segment_skip_layers'):
            raise ValueError('Edit previews use two-pass CFG')
        def run(img, text, sigma, seq):
            return self.forward(SimpleNamespace(z=img, text=text, sigma=sigma, seq=seq,
                                reference_latents=self.reference), skip_layers=skip_layers)
        return run


class EditPreview:
    def __init__(self, built, device, images, contrast=None, static_noise=None):
        self.built, self.device, self.images, self.contrast = built, device, list(images), contrast
        self.static_noise = static_noise

    @torch.no_grad()
    def __call__(self, prompts, negative_prompts, sizes, steps, cfg, shift,
                 skip_layers, seeds, batch=1, prompt_embeds=None, negative_embeds=None, **kwargs):
        if not self.images:
            raise ValueError('EDIT_SAMPLE_IMAGES must include at least one reference path')
        if len(self.images) not in (1, len(prompts)):
            raise ValueError('EDIT_SAMPLE_IMAGES must contain one image or one per prompt')
        encoder, vae = self.built.text_encoder, self.built.vae
        pos = prompt_embeds if prompt_embeds is not None else encoder.encode(prompts)
        neg = negative_embeds if negative_embeds is not None else encoder.encode(negative_prompts)
        if self.contrast is not None:
            pos = [comfy_positive_conditioning(t, *self.contrast) for t in pos]
        output = []
        for i, positive in enumerate(pos):
            h, w = sizes
            with Image.open(self.images[0 if len(self.images) == 1 else i]) as im:
                im = ImageOps.exif_transpose(im).convert('RGB').resize((w, h), Image.Resampling.LANCZOS)
                pixels = np.array(im, dtype=np.uint8, copy=True)
            hw = torch.tensor([[h // 16, w // 16]], dtype=torch.int32)
            reference = vae.encode_images([pixels], hw).to(self.device)
            proxy = _Proxy(self.built.backbone, self.built.edit_forward, reference)
            with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16,
                                enabled=self.device.type == 'cuda'):
                sampled = sample_latents(proxy, [positive], [neg[i]], size=(h, w),
                    steps=steps, cfg=cfg, shift=shift, skip_layers=skip_layers,
                    seeds=[seeds[i]], device=self.device, cfg_mode='two_pass',
                    noise=None if self.static_noise is None else self.static_noise.for_sizes(
                        [(h, w)], self.built.backbone.cfg.latent_channels, self.device)[0])
            latent = unpack(sampled.latents, sampled.hw)[0]
            output.append(to_pil(vae.decode(latent)))
        return output
