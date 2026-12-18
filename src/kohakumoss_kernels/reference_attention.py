"""Reference MOSS training attention with bounded query tiles."""
import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import checkpoint


def reference_sdpa(q, k, v, *, scale=None):
    """Full unmasked attention, tiling query rows and recomputing each tile.

    This is the opt-in repeatable path for MOSS Base and Base Edit training.
    Frozen/inference paths must use their normal attention implementation.
    """
    if any(t.ndim != 4 for t in (q, k, v)):
        raise ValueError("MOSS reference attention expects [batch, heads, tokens, dim]")

    def attend(part, key, value):
        with sdpa_kernel(SDPBackend.MATH):
            return F.scaled_dot_product_attention(part, key, value, scale=scale)

    return torch.cat(
        [
            checkpoint(attend, part, k, v, use_reentrant=False, preserve_rng_state=False)
            for part in q.split(256, dim=-2)
        ],
        dim=-2,
    )

from contextlib import contextmanager
from threading import Lock

_ACTIVE = False
_REFERENCE_RUN = Lock()


@contextmanager
def training_reference_attention(enabled):
    """Reference kernels must remain selected during autograd worker recomputation."""
    if not enabled:
        yield
        return
    global _ACTIVE
    if not _REFERENCE_RUN.acquire(blocking=False):
        raise RuntimeError("Concurrent MOSS reference training in one process is not supported")
    _ACTIVE = True
    try:
        yield
    finally:
        _ACTIVE = False
        _REFERENCE_RUN.release()


def moss_sdpa(q, k, v, *, scale=None):
    if _ACTIVE and torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v)):
        return reference_sdpa(q, k, v, scale=scale)
    return F.scaled_dot_product_attention(q, k, v, scale=scale)
