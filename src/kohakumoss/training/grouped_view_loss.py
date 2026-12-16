"""Equal-view loss denominators for a single-image, single-device group."""


def view_denominators(group, count_fn, normalizer, device):
    group = tuple(group)
    if not group:
        raise ValueError("A grouped update must contain at least one view")
    ids = [batch.ids.tolist() for batch in group]
    if len(ids[0]) != 1 or any(source != ids[0] for source in ids):
        raise ValueError("A grouped update must contain only views of one source image")
    counts = [count_fn(batch) for batch in group]
    if any(count <= 0 for count in counts):
        raise ValueError("Grouped views require nonempty training targets")
    return tuple(normalizer.denominator(len(group) * count, device) for count in counts)
