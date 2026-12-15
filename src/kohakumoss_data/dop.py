"""Trigger replacement for optional differential output preservation."""
import re


def pairs_of(triggers, classes):
    trigger_list = [t.strip() for t in str(triggers or '').split(',') if t.strip()]
    replacements = [c.strip() for c in str(classes or '').split(',')]
    if not trigger_list:
        raise ValueError('DOP_TRIGGER must contain at least one trigger')
    if len(replacements) == 1:
        replacements *= len(trigger_list)
    if len(replacements) != len(trigger_list):
        raise ValueError('DOP_CLASS must contain one replacement or one per trigger')
    return tuple(zip(trigger_list, replacements))


def without_trigger(caption, pairs):
    if not caption:
        return None
    out, hit = caption, False
    for trigger, replacement in pairs:
        pattern = re.compile(r'(?<!\w)' + re.escape(trigger) + r'(?!\w)', re.I)
        if pattern.search(out):
            hit = True
            out = pattern.sub(lambda _m, value=replacement: value, out)
    if not hit:
        return None
    out = re.sub(r'\s*,\s*(?:,\s*)+', ', ', out)
    out = re.sub(r'^\s*,\s*|\s*,\s*$', '', out)
    return re.sub(r'\s{2,}', ' ', out).strip()
