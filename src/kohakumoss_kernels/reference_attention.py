"""Reference MOSS training attention with bounded query tiles."""
from contextlib import contextmanager
from threading import Lock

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

ATTENTION_POLICY_KEY = "thm_training_attention_backend"
ATTENTION_POLICIES = ("preset", "auto", "math", "efficient", "efficient_strict", "cudnn")
_ACTIVE = "auto"
_REFERENCE_RUN = Lock()


def attention_policy(k):
    selected = k.get("TRAIN_ATTENTION_BACKEND", "preset")
    if selected != "preset":
        return selected
    return "math" if k.get("OPTIMIZER") == "adafactor_bf16_full" and k.get("STREAM") == "swap" else "auto"


def checkpoint_attention_tag(k):
    selected = k.get("TRAIN_ATTENTION_BACKEND", "preset")
    return None if selected == "preset" else selected


def check_checkpoint_attention(k, state):
    saved = state.get(ATTENTION_POLICY_KEY)
    requested = checkpoint_attention_tag(k)
    if saved is not None and saved not in ATTENTION_POLICIES[1:]:
        raise ValueError("Invalid training attention backend in the checkpoint")
    if saved == requested:
        return None
    if k.get("ALLOW_RESUME_ATTENTION_CHANGE") is not True:
        raise ValueError("Resume with the checkpoint's original training attention backend, "
                         "or explicitly allow the backend change for this resume.")
    return (saved or "preset", requested or "preset")


@contextmanager
def training_attention(policy):
    """Reference kernels must remain selected during autograd worker recomputation."""
    if policy == "auto":
        yield
        return
    global _ACTIVE
    if not _REFERENCE_RUN.acquire(blocking=False):
        raise RuntimeError("Concurrent MOSS reference training in one process is not supported")
    _ACTIVE = policy
    try:
        yield
    finally:
        _ACTIVE = "auto"
        _REFERENCE_RUN.release()


def training_reference_attention(enabled):
    return training_attention("math" if enabled else "auto")


@contextmanager
def deterministic_attention_step():
    if _ACTIVE != "efficient_strict":
        yield
        return
    previous = torch.are_deterministic_algorithms_enabled()
    warn = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True, warn_only=False)
        yield
    finally:
        torch.use_deterministic_algorithms(previous, warn_only=warn)


def moss_sdpa(q, k, v, *, scale=None):
    if _ACTIVE != "auto" and torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v)):
        if _ACTIVE == "math":
            return reference_sdpa(q, k, v, scale=scale)
        if q.device.type != "cuda":
            raise ValueError("Locked Efficient and cuDNN attention require a compatible CUDA PyTorch build.")
        selected = SDPBackend.CUDNN_ATTENTION if _ACTIVE == "cudnn" else SDPBackend.EFFICIENT_ATTENTION
        with sdpa_kernel(selected):
            return F.scaled_dot_product_attention(q, k, v, scale=scale)
    return F.scaled_dot_product_attention(q, k, v, scale=scale)
