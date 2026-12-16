"""Opt-in deterministic contrast keyframes indexed by the persisted trainer checkpoint step."""
from bisect import bisect_right
from dataclasses import dataclass, field
from math import isfinite

KEY = 'positive_contrast_schedule_v1'
DISALLOWED = (
    'EDIT_TRAINING', 'TRAIN_QWEN_TEXT', 'QWEN_TEXT_ONLY', 'VALIDATE_EVERY',
    'TEACHER', 'DISTILL_WEIGHT', 'SDA_ENABLED', 'BLANK_PRESERVE_WEIGHT', 'DOP_ENABLED',
    'MASKED_TRAINING', 'MASK_PRIOR_WEIGHT', 'ELEMENT_BOOST', 'CAPTION_PRIORITY_SCHEDULE',
    'RESOLUTION_SCHEDULE', 'KANDINSKY_UPSCALE', 'CONCENTRATION_LOSS', 'STREAM_LOSS',
    'FUSED_STEP', 'GRAD_OFFLOAD',
)


@dataclass(frozen=True)
class ContrastSchedule:
    points: tuple
    starts: tuple = field(init=False, repr=False)

    def __init__(self, raw):
        if not isinstance(raw, (list, tuple)) or not 1 <= len(raw) <= 64:
            raise ValueError('contrast schedule requires 1 to 64 [completed_step, strength] rows')
        points = []
        for row in raw:
            if not isinstance(row, (list, tuple)) or len(row) != 2:
                raise ValueError('each contrast keyframe is [completed_step, strength]')
            step, strength = row
            if (type(step) is not int or step < 0 or (not points and step != 0)
                    or (points and step <= points[-1][0])):
                raise ValueError('contrast keyframes must start at 0 and strictly increase')
            if type(strength) not in (int, float) or not 0 <= strength <= 10 or not isfinite(strength):
                raise ValueError('contrast strength must be a finite number from 0 to 10')
            points.append((step, float(strength)))
        object.__setattr__(self, 'points', tuple(points))
        object.__setattr__(self, 'starts', tuple(step for step, _ in points))

    def at(self, completed_step):
        if type(completed_step) is not int or completed_step < 0:
            raise ValueError('contrast schedule needs a nonnegative trainer checkpoint step')
        index = bisect_right(self.starts, completed_step) - 1
        left, a = self.points[index]
        if index + 1 == len(self.points):
            return a
        right, b = self.points[index + 1]
        return a + (b - a) * ((completed_step - left) / (right - left))

    def identity(self, blend, left, right):
        return {'version': 1, 'axis': 'trainer_checkpoint_step', 'interpolation': 'linear_hold',
                'keyframes': [[step, strength] for step, strength in self.points],
                'blend': [float(blend), float(left), float(right)]}


def from_knobs(k):
    raw = k.get('POSITIVE_CONTRAST_SCHEDULE')
    return None if raw is None or (isinstance(raw, (list, tuple)) and not raw) else ContrastSchedule(raw)


def schedule_problems(k):
    try:
        schedule = from_knobs(k)
    except ValueError as exc:
        return [f'POSITIVE_CONTRAST_SCHEDULE: {exc}']
    if schedule is None:
        return []
    p = []
    if not k.get('POSITIVE_CONTRAST_ENABLED'):
        p.append('POSITIVE_CONTRAST_SCHEDULE requires POSITIVE_CONTRAST_ENABLED')
    devices = k.get('DEVICES')
    if (k.get('VARIANT') != 'base' or k.get('ALGO') != 'lora' or k.get('OPTIMIZER') != 'adamw'
            or k.get('PRECISION') != 'bf16' or k.get('LOSS') != 'mse'
            or k.get('PARALLEL', 'none') != 'none' or k.get('DRIVER', 'native') != 'native'
            or not isinstance(devices, (list, tuple)) or len(devices) != 1 or k.get('ENCODE_DEVICES')):
        p.append('POSITIVE_CONTRAST_SCHEDULE requires single-device native BF16 Base LoRA with AdamW and MSE')
    active = [key for key in DISALLOWED if k.get(key)]
    if k.get('COMPILE', 'off') != 'off':
        active.append('COMPILE')
    if active:
        p.append('POSITIVE_CONTRAST_SCHEDULE does not support: ' + ', '.join(active))
    return p


def require_same_recipe(saved, current):
    if saved != current:
        raise ValueError('Positive contrast schedule differs from the checkpoint recipe. '
                         'Restore the original keyframes and blend or start a new run.')
