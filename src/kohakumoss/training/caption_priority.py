"""Experimental Prompt Poker caption variants and priority scheduling.

These helpers are not connected to the training loop or text caches yet.
"""
import json
import math
import re

FIELDS = ('Mode', 'Era', 'Theme', 'Fashion', 'Additional Tags', 'Scene', 'Subjects',
          'Objects', 'Relationships', 'Geometry', 'Materials and Colour', 'Lighting',
          'Text and UI', 'Visible Effects', 'Prompt')
HEAD = re.compile(r'(?im)^(' + '|'.join(re.escape(x) for x in FIELDS) + r')\s*:\s*')
NAMES = ('full', 'condensed', 'tags', 'trigger')


def sections(caption):
    text = caption.strip()
    if text.startswith('{'):
        parsed = json.loads(text)
        if not isinstance(parsed, dict):
            raise ValueError('Prompt Poker JSON must be an object')
        def value_text(value):
            if isinstance(value, str):
                return value.strip()
            if isinstance(value, list):
                return ', '.join(value_text(x) for x in value if x is not None)
            if isinstance(value, dict):
                return '; '.join(f'{key}: {value_text(v)}' for key, v in value.items() if v is not None)
            return str(value)
        return {str(k).casefold().replace('_', ' '): value_text(v) for k, v in parsed.items() if v is not None}
    matches = list(HEAD.finditer(text))
    if not matches:
        raise ValueError('Expected labelled Prompt Poker caption fields')
    return {match.group(1).casefold(): text[match.end():matches[i+1].start() if i+1 < len(matches) else len(text)].strip()
            for i, match in enumerate(matches)}


def first_paragraph(value):
    return re.split(r'\n\s*\n', value.strip(), maxsplit=1)[0]


def condensed_field(value):
    return re.split(r'(?<=[.!?])\s+', first_paragraph(value), maxsplit=1)[0]


def variants(caption, trigger=''):
    f = sections(caption)
    if 'prompt' not in f or not f['prompt']:
        raise ValueError('Prompt Poker caption has no Prompt field')
    # Condensation is deterministic extraction, not a semantic LLM summary.
    condensed = '\n'.join(f'{field}: {(first_paragraph if field in ("Mode", "Era", "Theme", "Prompt") else condensed_field)(f[field.casefold()])}'
                          for field in ('Mode', 'Era', 'Theme', 'Scene', 'Subjects', 'Objects', 'Relationships', 'Geometry', 'Materials and Colour', 'Lighting', 'Visible Effects', 'Prompt')
                          if f.get(field.casefold()))
    tags = ', '.join(f[field] for field in ('mode', 'era', 'theme', 'fashion', 'additional tags') if f.get(field))
    if not tags:
        raise ValueError('Caption has no explicit fields suitable for the tags variant')
    return {'full': caption.strip(), 'condensed': condensed, 'tags': tags, 'trigger': trigger.strip()}


class PrioritySchedule:
    """Hold explicit non-negative ratios from each starting optimizer step."""
    def __init__(self, phases):
        self.phases = []
        for step, values in phases:
            if isinstance(step, bool) or not isinstance(step, int) or step < 0 or (self.phases and step <= self.phases[-1][0]):
                raise ValueError('phase steps must be strictly increasing non-negative integers')
            if set(values) - set(NAMES):
                raise ValueError('unknown caption variant')
            weights = {key: float(values.get(key, 0)) for key in NAMES}
            if any(not math.isfinite(v) or v < 0 for v in weights.values()) or sum(weights.values()) <= 0:
                raise ValueError('caption weights must be finite, non-negative, and not all zero')
            total = sum(weights.values())
            self.phases.append((step, {k: v / total for k, v in weights.items()}))
        if not self.phases or self.phases[0][0] != 0:
            raise ValueError('priority schedule must begin at step 0')

    def at(self, step):
        if step < 0:
            raise ValueError('step cannot be negative')
        return next(weights for start, weights in reversed(self.phases) if start <= step).copy()


def weighted_losses(losses, weights):
    """One aggregate for backward; caller supplies losses from same latent/noise/sigma."""
    active = [key for key, weight in weights.items() if weight > 0]
    if any(key not in losses for key in active):
        raise ValueError('Missing a caption loss with nonzero priority')
    return sum(losses[key] * weights[key] for key in active)
