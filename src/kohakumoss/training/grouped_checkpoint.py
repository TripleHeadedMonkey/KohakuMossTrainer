"""Strict checkpoint recipe for grouped caption views."""
from kohakumoss.training.grouped_caption_plan import parse_views

KEY = "thm_grouped_caption_views_v1"
HISTORY = "thm_grouped_caption_changes"


def grouped_recipe(spec, size_step=16):
    views = parse_views(spec, size_step)
    if not views:
        return None
    return {
        "views": [[view.resolution, view.caption] for view in views],
        "caption_parser": "subject_hybrid_v1",
        "crop": "shared_square",
        "loss": "equal_per_view",
    }


def require_same_grouped_recipe(saved, current, *, allow_reassign=False):
    """Return True for an explicitly authorised remap of unchanged geometry."""
    if saved == current:
        return False
    if (allow_reassign is not True or not isinstance(saved, dict)
            or not isinstance(current, dict)):
        raise ValueError("Cannot resume: the saved multi-resolution caption assignments differ.")
    if set(saved) != set(current) or any(saved[key] != current[key] for key in current if key != "views"):
        raise ValueError("Cannot resume: the grouped caption recipe changed beyond caption assignment.")
    old_rows, new_rows = saved["views"], current["views"]
    if (not isinstance(old_rows, list) or not isinstance(new_rows, list)
            or any(not isinstance(row, list) or len(row) != 2 for row in old_rows + new_rows)
            or [r[0] for r in old_rows] != [r[0] for r in new_rows]):
        raise ValueError("Cannot resume: grouped resolutions or view count changed.")
    return True
