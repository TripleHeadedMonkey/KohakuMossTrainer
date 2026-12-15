"""Bundle for Automagic3's upstream post-accumulate update hooks.

The optimizer updates parameters during backward; the upstream algorithm cannot
roll them back on non-finite loss/gradients and bypasses global clipping. Config
validation rejects incompatible multi-backward, scaler and clipping options.
"""
import torch
from kohakumoss.training.optim.bundle.base import Bundle


class Automagic3FusedBundle(Bundle):
    def step(self):
        self.before()
        loss = float(self._loss.detach())
        self.optimizer.step()  # Finalize the pooled per-group adaptive LR vote.
        self.after()
        self.schedule.step()
        self.optimizer.zero_grad(set_to_none=True)
        self._loss = torch.zeros((), device=self.device)
        self.last_loss = loss
        self.last_norm = float('nan')  # Gradients were consumed in backward.
        self.last_ok = bool(torch.isfinite(torch.tensor(loss)))
        if not self.last_ok:
            self.nonfinite += 1
            raise RuntimeError('Automagic3 fused applied updates before a non-finite loss was detected; restore a checkpoint')
        return True
