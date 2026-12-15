"""Apply the paired-edit forward to Kohaku's packed batches."""
import torch
from .forward import edit_forward, bind_edit_runner


class EditBatchForward:
    def __init__(self, model):
        self.model = model
        self.layers = bind_edit_runner(model)
        self.penalty = None
        self.fused_full_single_sample = False

    def __call__(self, p, skip_layers=()):
        if p.reference_latents is None:
            raise ValueError('Edit training requires reference latents for every sample')
        seq = p.seq
        img_bounds = seq.cu_img.detach().cpu().tolist()
        txt_bounds = seq.cu_txt.detach().cpu().tolist()
        hw = seq.hw.detach().cpu().tolist()
        if self.fused_full_single_sample and len(hw) != 1:
            raise ValueError('Full-model edit training with a fused optimizer requires one sample per batch; use gradient accumulation for larger effective batches')
        if p.reference_latents.shape[0] != p.z.shape[0]:
            raise ValueError('Edit references must have complete matching latent grids')
        outputs = []
        penalty = self.penalty
        observed = [[] for _ in self.layers] if penalty is not None and penalty.on else None
        def observe(index, body):
            observed[index].append(body)
        for i, (h, w) in enumerate(hw):
            lo, hi = img_bounds[i:i+2]
            tl, tr = txt_bounds[i:i+2]
            if hi - lo != h * w:
                raise ValueError('Edit training does not support token dropping')
            outputs.append(edit_forward(self.model, p.z[lo:hi], p.reference_latents[lo:hi],
                p.text[tl:tr], p.sigma[i:i+1], (h, w), (h, w), edit_layers=self.layers,
                skip_layers=skip_layers, observe=observe if observed is not None else None))
        if observed is not None:
            penalty.outs.extend(torch.cat(parts, dim=0) for parts in observed)
            # The edit forward visits all layers of each sample in turn. Combine
            # write energies by layer, as the packed standard forward does.
            for part, energies in penalty.writes.items():
                if energies:
                    if len(energies) != len(hw) * len(self.layers):
                        raise RuntimeError('Unexpected edit stream write count')
                    by_sample = torch.stack(energies).reshape(len(hw), len(self.layers), -1)
                    penalty.writes[part] = list(by_sample.sum(dim=0).unbind(0))
        return torch.cat(outputs)
