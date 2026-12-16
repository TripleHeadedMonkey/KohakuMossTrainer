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



# Preserve literal phrases rather than trying to infer visual attributes.
_SUBJECT_CUE = re.compile(
    r"\b(?:subject|person|woman|man|child|people|figure|she|he|they|"
    r"hair|eyes|face|skin|wears?|wearing|dressed|clad|hairstyle|"
    r"jacket|coat|dress|shirt|trousers|boots|kneel\w*|sitt\w*|stand\w*)\b",
    re.IGNORECASE,
)
_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+|\n\s*\n")

def _ordered_unique(values):
    result = {}
    for value in values:
        value = value.strip()
        if value:
            result.setdefault(value.casefold(), value)
    return list(result.values())


# Small, local Booru-style vocabulary. No model calls or inferred colours.
_BOORU_COLOURS = r"black|white|brown|blonde|blond|red|auburn|orange|yellow|green|blue|purple|pink|gray|grey|silver|gold|teal|beige"
_BOORU_RULES = [
    (r"\b(?:1girl|(?:one|a single|a)\s+(?:young\s+|adult\s+)?(?:woman|girl))\b", "1girl"),
    (r"\b(?:1boy|(?:one|a single|a)\s+(?:young\s+|adult\s+)?(?:man|boy))\b", "1boy"),
    (r"\b(?:2girls|two\s+(?:young\s+|adult\s+)?(?:women|girls))\b", "2girls"),
    (r"\b(?:2boys|two\s+(?:young\s+|adult\s+)?(?:men|boys))\b", "2boys"),
    (r"\b(?:kneel(?:s|ing)?|on (?:her|his|their|both) knees)\b", "kneeling"),
    (r"\bsit(?:s|ting)?\b", "sitting"),
    (r"\bstand(?:s|ing)?\b", "standing"),
    (r"\b(?:crouch(?:es|ing)?|squat(?:s|ting)?)\b", "crouching"),
    (r"\b(?:lying|lies) (?:on (?:her|his|their) (?:side|back|stomach)|down)\b", "lying"),
    (r"\b(?:looking at (?:the )?(?:viewer|camera)|looks (?:directly )?(?:at|into) (?:the )?camera)\b", "looking at viewer"),
    (r"\bseptum (?:ring|piercing)\b", "septum piercing"),
    (r"\b(?:looking|looks) (?:directly )?(?:toward|towards) (?:the )?viewer\b", "looking at viewer"),
    (r"\b(?:smiling|smiles?|smile)\b", "smile"),
    (r"\b(short|long|medium[ -]length|very long)(?:[\w ,'-]{0,34})\s+hair\b", "length"),
    (rf"\b({_BOORU_COLOURS})(?:\s+(?:straight|wavy|curly|short|long|braided)){{0,2}}\s+hair\b", "hair"),
    (rf"\b({_BOORU_COLOURS})\s+eyes\b", "eyes"),
    (r"\b(straight|wavy|curly|braided)\s+hair\b", "literal"),
    (r"\b(ponytail|twintails|bangs|sideburns|freckles|eyeliner|lipstick|glasses|earrings|necklace|bracelet|choker|barefoot|blush|ribbon|hairclip)\b", "literal"),
    (rf"\b(?:(?P<colour>{_BOORU_COLOURS})\s+)?(?P<garment>jacket|cardigan|blazer|coat|dress|skirt|shirt|blouse|sweater|sweatshirt|hoodie|vest|jeans|shorts|trousers|leggings|socks|boots|sneakers|gloves|hat|scarf|belt)\b", "garment"),
]
_BOORU_RULES = [(re.compile(pattern, re.IGNORECASE), kind) for pattern, kind in _BOORU_RULES]
_BOORU_QUOTED = re.compile(r'"[^"\n]*"|\u201c[^\u201d\n]*\u201d')
_BOORU_NEGATED = re.compile(r"\b(?:not|no|without|never|neither)\s+(?:(?:a|an|any|wearing|have|has|is|with)\s+){0,3}$", re.IGNORECASE)

def _booru_tags(text):
    # Do not tag words just because they occur in quoted lettering.
    text = _BOORU_QUOTED.sub(lambda match: " " * len(match[0]), text)
    found = []
    for pattern, kind in _BOORU_RULES:
        for match in pattern.finditer(text):
            if _BOORU_NEGATED.search(text[max(0, match.start() - 60):match.start()]):
                continue
            if kind == "length":
                tag = match[1].lower().replace("medium-length", "medium length") + " hair"
            elif kind in ("hair", "eyes"):
                colour = {"grey": "gray", "blond": "blonde"}.get(match[1].lower(), match[1].lower())
                tag = colour + " " + kind
            elif kind == "garment":
                tag = match[0].lower()
            elif kind == "literal":
                tag = match[0].lower()
            else:
                tag = kind
            found.append((match.start(), tag))
    return _ordered_unique(tag for _, tag in sorted(found, key=lambda item: item[0]))



# A short literal clause can preserve relationships that isolated tags lose.
_EXTENDED_RELATION = re.compile(
    r"\b(?:beside|next to|near|by|between|behind|in front of|"
    r"under|beneath|above|against|across from|lean(?:s|ing)? (?:on|against)|"
    r"hold(?:s|ing)?|carr(?:ies|ying)|reach(?:es|ing)? (?:for|toward)|"
    r"look(?:s|ing)? (?:toward|over)|fac(?:es|ing))\b", re.IGNORECASE)
_EXTENDED_EXCLUDE = re.compile(r"\b(?:not|no|never|without|neither|nor)\b", re.IGNORECASE)
_EXTENDED_WORDS = re.compile(r"[\w]+(?:[-'][\w]+)*")


_CLAUSE_BREAK = re.compile(r",\s*|\s+(?:while|and)\s+(?=(?:her|his|their|she|he|they)\b)", re.IGNORECASE)
_EXTRA_VISUAL = re.compile(r"\b(?:hands?|legs?|arms?|septum|makeup|sweatshirt|streak|eyebrows|lashes|ring|necklace|looking|leaning)\b", re.IGNORECASE)
_EXTRA_ACTION = re.compile(r"\b(?:lean(?:s|ing)?|look(?:s|ing)?|rest(?:s|ing)?|wear(?:s|ing)?|visible|streak|ring)\b", re.IGNORECASE)

def _hybrid_tags(text):
    pieces, candidates = [], []
    for index, raw in enumerate(_SENTENCE_BREAK.split(text)):
        sentence = " ".join(raw.split())
        if not sentence:
            continue
        plain = sentence.rstrip(".!?")
        pieces.extend((index, tag) for tag in _booru_tags(sentence))
        if _EXTENDED_EXCLUDE.search(plain) or _BOORU_QUOTED.search(plain):
            continue
        for clause in _CLAUSE_BREAK.split(plain):
            clause = clause.strip(" ,;")
            if not (5 <= len(_EXTENDED_WORDS.findall(clause)) <= 14 and len(clause) <= 105):
                continue
            if not (_SUBJECT_CUE.search(clause) or _EXTRA_VISUAL.search(clause)):
                continue
            relation = _EXTENDED_RELATION.search(clause)
            if not relation and not _EXTRA_ACTION.search(clause):
                continue
            score = int(bool(relation)) * 2 + int(bool(_EXTRA_VISUAL.search(clause)))
            candidates.append((score, index, clause))
    selected = sorted(candidates, key=lambda item: -item[0])[:3]
    pieces.extend((index, clause) for _, index, clause in selected)
    return _ordered_unique(value for _, value in sorted(pieces, key=lambda item: item[0]))


def _subject_first(f):
    # Keep explicit fields authoritative. For compact Prompt Poker captions,
    # use source sentences so that attributes found later can still survive.
    prompt = f["prompt"]
    sentences = _ordered_unique(_SENTENCE_BREAK.split(prompt))
    evidence = _ordered_unique(
        ([sentences[0]] if sentences else []) +
        [sentence for sentence in sentences[1:] if _SUBJECT_CUE.search(sentence)]
    )[:4]
    # Decide what to retain above; render by source-field order below.
    condensed_fields = {"subjects": f.get("subjects", ""),
                        "fashion": f.get("fashion", ""),
                        "prompt": " ".join(evidence)}
    condensed_fields.update((key, condensed_field(f[key]))
                            for key in ("mode", "era", "theme", "scene") if f.get(key))
    label = {field.casefold(): field for field in FIELDS}
    condensed = "\n".join(f"{label[key]}: {condensed_fields[key]}" for key in f
                          if condensed_fields.get(key))

    tag_fields = {"subjects", "fashion", "additional tags", "mode", "era", "theme"}
    tag_parts = []
    for key, value in f.items():
        if key in {"subjects", "prompt"}:
            tag_parts.extend(_hybrid_tags(value))
        elif key in tag_fields and value:
            tag_parts.append(value.rstrip(".") if key == "fashion" else value)
    tags = ", ".join(_ordered_unique(tag_parts))
    return condensed, tags


def variants(caption, trigger='', *, profile='legacy'):
    f = sections(caption)
    if 'prompt' not in f or not f['prompt']:
        raise ValueError('Prompt Poker caption has no Prompt field')
    if profile == 'subject_first_v1':
        condensed, tags = _subject_first(f)
        return {'full': caption.strip(), 'condensed': condensed, 'tags': tags, 'trigger': trigger.strip()}
    if profile != 'legacy':
        raise ValueError('Unknown caption variant profile')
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
