"""Opt-in same-image caption/resolution training plan."""
from typing import NamedTuple


class View(NamedTuple):
    resolution: int
    caption: str


class Occurrence(NamedTuple):
    source_id: int
    view: View
    loss_weight: float


CAPTIONS = frozenset(("original", "condensed", "tags"))


def parse_views(config, size_step=16):
    if type(size_step) is not int or size_step < 1:
        raise ValueError("size_step must be a positive integer")
    if config is None:
        return ()
    if not isinstance(config, dict) or set(config) != {"enabled", "views"}:
        raise ValueError("Expected enabled and views for multi-resolution captions")
    if type(config["enabled"]) is not bool:
        raise ValueError("Enabled must be a boolean")
    if not config["enabled"]:
        return ()
    rows = config["views"]
    if not isinstance(rows, list) or not 2 <= len(rows) <= 3:
        raise ValueError("Choose two or three resolution/caption pairs")
    result = []
    for row in rows:
        if not isinstance(row, dict) or set(row) != {"resolution", "caption"}:
            raise ValueError("Each view needs a resolution and one caption variant")
        size, caption = row["resolution"], row["caption"]
        if type(size) is not int or size <= 0 or size % size_step:
            raise ValueError(f"Resolution must be a positive multiple of {size_step}")
        if not isinstance(caption, str) or caption not in CAPTIONS:
            raise ValueError("Choose Original, Condensed or Tags for each view")
        if result and size <= result[-1].resolution:
            raise ValueError("Enter distinct resolutions from lowest to highest")
        result.append(View(size, caption))
    return tuple(result)


def same_image_views(source_id, views):
    """One source image's contribution, split equally across all its views."""
    if not views:
        raise ValueError("No enabled views")
    return tuple(Occurrence(source_id, view, 1 / len(views)) for view in views)


def resolve_captions(raw_caption, views, parser):
    """Use the approved preview parser; never substitute a missing branch silently."""
    derived = parser(raw_caption, profile="subject_first_v1")
    results = []
    for view in views:
        name = "full" if view.caption == "original" else view.caption
        caption = derived[name]
        if not caption.strip():
            raise ValueError(f"No {view.caption} caption at {view.resolution}px")
        results.append((view, caption))
    return tuple(results)
