"""FizGig-compatible clean-end shares and epoch-based Slide policy."""
import math
from dataclasses import dataclass

from kohakumoss.diffusion.timestep.moss import MossTimestep


def _cdf(x, mu):
    return 1.0 - 0.5 * math.erfc(-((math.log((1 - x) / x) - mu) / .95) / math.sqrt(2))


def mu_for_share(percent):
    """FizGig's truncated logit-normal calibration, including the 1% uniform mix."""
    want = min(max((float(percent) / 100. - .005) / .99, 1e-4), 1 - 1e-4)
    lo, hi = -12., 12.
    for _ in range(80):
        mid = (lo + hi) / 2
        if _cdf(.475, mid) / _cdf(.95, mid) < want:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


@dataclass(frozen=True)
class CleanEndPolicy:
    parts: tuple
    steps_per_epoch: int

    @classmethod
    def parse(cls, spec, steps_per_epoch):
        try:
            parts = tuple(float(x.strip().replace('%', '')) for x in str(spec).split(':'))
        except (ValueError, AttributeError) as exc:
            raise ValueError('Clean-end share must be P, A:N:B, A:H:B:E, or A:H:B:E:R') from exc
        if len(parts) not in (1, 3, 4, 5) or any(not math.isfinite(x) for x in parts):
            raise ValueError('Clean-end share must be P, A:N:B, A:H:B:E, or A:H:B:E:R')
        if isinstance(steps_per_epoch, bool) or not isinstance(steps_per_epoch, int) or steps_per_epoch < 1:
            raise ValueError('CLEAN_END_STEPS_PER_EPOCH must be a positive integer')
        shares = (parts[0],) if len(parts) == 1 else (parts[0], parts[2])
        if any(p < 0 or p > 100 for p in shares):
            raise ValueError('Clean-end percentages must be between 0 and 100')
        if len(parts) > 1 and (parts[1] < 1 or not parts[1].is_integer()):
            raise ValueError('Clean-end hinge epoch must be a positive integer')
        if len(parts) >= 4 and (parts[3] < parts[1] or not parts[3].is_integer()):
            raise ValueError('Clean-end final epoch must be an integer at or after the hinge')
        if len(parts) == 5 and (parts[4] < 1 or not parts[4].is_integer()):
            raise ValueError('Clean-end refresh interval must be a positive integer')
        return cls(parts, steps_per_epoch)

    def at_step(self, step):
        if step < 0:
            raise ValueError('Step must be nonnegative')
        e = step // self.steps_per_epoch + 1
        if len(self.parts) == 1:
            return self.parts[0], 1.0
        a, hinge, b = self.parts[:3]
        end = self.parts[3] if len(self.parts) >= 4 else hinge
        every = int(self.parts[4]) if len(self.parts) == 5 else 0
        share = a if e <= hinge else b if e >= end else a + (b - a) * (e - hinge) / (end - hinge)
        half = False
        if every and e > end:
            refresh = (e - end) % every == 0
            share = min(a, b) if refresh else max(a, b)
            half = a != b and refresh
        return round(share, 2), .5 if half else 1.0


class CleanEndTimestep:
    def __init__(self, policy):
        self.policy = policy
        self._samplers = {}

    def sample(self, batch, generator, step):
        share, _ = self.policy.at_step(step)
        if share not in self._samplers:
            self._samplers[share] = MossTimestep(mu=mu_for_share(share), s=.95, cutoff=.95,
                                                 shift=1., uniform_mix=.01, p_full=0.)
        return self._samplers[share].sample(batch, generator, step)
