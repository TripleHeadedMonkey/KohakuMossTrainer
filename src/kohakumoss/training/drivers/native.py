# Modified for THM Kohaku Toolkit compatibility; see THM_RUNTIME.md.
"""Native driver: the plain training loop (the default driver)."""

from collections.abc import Callable

from kohakumoss.diffusion.objective import TokenNormalizer
from kohakumoss.training.callbacks.runner import CallbackRunner
from kohakumoss.training.checkpoint import CheckpointManager
from kohakumoss.training.drivers.common import (
    Parts,
    finish_step,
    grouped,
    last_flags,
    loss_count,
    micro_steps,
    no_accumulate,
)
from kohakumoss.training.state import TrainState
from kohakumoss.training.step import image_token_count
from kohakumoss_common.calls import nothing


def apply_clean_lr(bundle, policy, step):
    """Scale the scheduler's current LR for this optimizer step only."""
    factor = policy.at_step(step)[1]
    optimizer = getattr(bundle, 'optimizer', None)
    if optimizer is None:
        raise RuntimeError('Clean-end Slide needs an optimizer with parameter groups (fused backward is not supported)')
    for group in optimizer.param_groups:
        if hasattr(group['lr'], 'mul_'):
            group['lr'].mul_(factor)
        else:
            group['lr'] *= factor


class NativeDriver:
    """GRAD_ACC host batches per optimiser step, normalised by their global token count.
    `end_step` runs after the step's last backward (the adapter set's `end_step`)."""

    def __init__(
        self,
        steps: int,
        grad_acc: int,
        batcher: Callable,
        normalizer: TokenNormalizer,
        device,
        runner: CallbackRunner,
        checkpoints: CheckpointManager,
        parts: Parts,
        accumulate: Callable = no_accumulate,
        count_fn: Callable = image_token_count,
        end_step: Callable[[], None] = nothing,
        equal_view_loss: bool = False,
    ):
        self.end_step = end_step
        self.equal_view_loss = equal_view_loss
        self.steps = steps
        self.grad_acc = grad_acc
        self.batcher = batcher
        self.normalizer = normalizer
        self.device = device
        self.runner = runner
        self.checkpoints = checkpoints
        self.parts = parts
        self.accumulate = accumulate
        self.count_fn = count_fn
        self.lasts = last_flags(grad_acc)

    def run(self, step, loader, bundle, ema, state: TrainState) -> TrainState:
        groups = grouped(loader, self.grad_acc)
        self.runner.reset(state.step)
        self.runner.start(state)
        out = None
        while state.step < self.steps:
            group = next(groups)
            count = loss_count(group, self.count_fn)
            policy = getattr(step, 'clean_end_policy', None)
            if policy is not None:
                apply_clean_lr(bundle, policy, state.step)
                lr_setting = float(bundle.optimizer.param_groups[0]['lr'])
            from kohakumoss_kernels.reference_attention import deterministic_attention_step

            with deterministic_attention_step():
                out = self.run_group(step, group, count, bundle, state, ema)
            if policy is not None:
                share, factor = policy.at_step(state.step)
                out.metrics['clean_end_share'] = share
                out.metrics['clean_end_lr_factor'] = factor
                out.metrics['clean_end_lr_setting'] = lr_setting
            self.end_step()
            finish_step(state, group, bundle, ema, self.runner, out)
        self.checkpoints.finish(state.step, self.parts(state))
        return state

    def run_group(
        self, step, group: list, count: int, bundle, state: TrainState, ema=None
    ):
        """Forward + backward of one optimiser step's micro-batches; the last StepOut."""
        denom = self.normalizer.denominator(count, self.device)
        if self.equal_view_loss:
            from kohakumoss.training.grouped_view_loss import view_denominators
            denom = view_denominators(group, self.count_fn, self.normalizer, self.device)
        return micro_steps(
            step,
            self.batcher,
            self.accumulate,
            self.lasts,
            bundle,
            group,
            denom,
            state.step,
            ema,
        )
