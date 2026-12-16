# Fixed positive-conditioning contrast schedule

Set `POSITIVE_CONTRAST_ENABLED = True` and, for example,
`POSITIVE_CONTRAST_SCHEDULE = [(0, 1.5), (50, 1.0)]` in the native trainer.
The strength is linearly interpolated between explicit step keyframes and held at
the last strength thereafter. An empty schedule keeps the existing scalar
`POSITIVE_CONTRAST` setting and behavior. The three existing blend values still
apply. A strength of 1.0 is not the same as turning contrast off.

The axis is the absolute trainer checkpoint counter. Before the first update its
value is zero. A preview of the model at checkpoint 50 and the first attempted
update after restoring checkpoint 50 both use the strength at 50. Skipped
updates follow the trainer's existing checkpoint counter semantics. The diffusion
sampler's internal denoising index does not change contrast. Extending the total
train steps does not stretch the existing schedule.

Scheduled checkpoints require the same normalized keyframes, interpolation
version, and blend when resuming; changing, enabling or disabling the recipe on an
existing checkpoint is rejected. Start a new run to test a different recipe.
Preview receipts record effective strength and blend, without modifying the raw
positive embedding cache or the negative conditioning.

Support is scoped to ordinary single-device native BF16 MOSS Base LoRA using
non-fused AdamW and MSE. It does not establish support with Edit, validation,
caption schedules, resolution schedules, teacher or preservation objectives, or
compiled training. No quality claims follow from the CPU regression.

## Verified profile

One isolated Windows GPU check passed with a synthetic 128 px square on an
RTX 3090 using single-device BF16 compute, weight-only INT8 frozen-base
streaming, ConvRot text encoding, and LoRA with AdamW/MSE at batch and
accumulation one and zero loader workers. With keyframes
`[[0,1.5],[4,1.0]]`, regular preview receipts at checkpoint steps 0, 2 and
4 recorded strengths 1.5, 1.25 and 1.0. The first update after restarting
from step 2 used 1.25. Checkpoints retained the same schedule recipe,
all 504 optimizer histories advanced from step 2 to 4, and the 756 finite
export tensors matched the final checkpoint export. This is a scoped
execution and resume check, not an image-quality or broad compatibility claim.
