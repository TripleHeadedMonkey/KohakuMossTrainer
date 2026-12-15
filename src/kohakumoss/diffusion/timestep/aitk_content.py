"""AI Toolkit's sigmoid-table and cubic content/style index selection."""
import torch


class AitkSigmoidTimestep:
    def __init__(self, content_or_style='content', num_timesteps=1000, min_index=0, max_index=999):
        if content_or_style not in ('content', 'style', 'balanced'):
            raise ValueError('content_or_style must be content, style or balanced')
        if num_timesteps < 2 or not 0 <= min_index <= max_index < num_timesteps:
            raise ValueError('invalid timestep table or index range')
        self.mode, self.n, self.lo, self.hi = content_or_style, num_timesteps, min_index, max_index

    def sample(self, batch, generator, step):
        table = (1 - torch.sigmoid(torch.randn(self.n, generator=generator))).sort(descending=True).values
        if self.mode == 'balanced':
            indices = (torch.full((batch,), self.lo, dtype=torch.long) if self.lo == self.hi
                       else torch.randint(self.lo, self.hi, (batch,), generator=generator))
        else:
            u = torch.rand(batch, generator=generator)
            value = u.pow(3) if self.mode == 'content' else 1 - u.pow(3)
            indices = (value * self.n * (self.hi - self.lo) / (self.n - 1) + self.lo).long().clamp(self.lo, self.hi)
        return table[indices]
