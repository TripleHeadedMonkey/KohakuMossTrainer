"""Step-based selection of independently planned datasets."""
from bisect import bisect_right


def validate_schedule(schedule, size_step=16):
    """Return (start step, square-root-of-area resolution) pairs."""
    if not isinstance(schedule, (list, tuple)) or not schedule:
        raise ValueError('Resolution schedule must be a non-empty list')
    result = []
    for item in schedule:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError('Each resolution phase must be (start_step, resolution)')
        start, size = item
        if (isinstance(start, bool) or not isinstance(start, int) or start < 0 or
            isinstance(size, bool) or not isinstance(size, int) or size < size_step or size % size_step):
            raise ValueError('Start must be non-negative and resolution a positive size-step multiple')
        if result and start <= result[-1][0]:
            raise ValueError('Resolution phase starts must be strictly increasing')
        result.append((start, size))
    if result[0][0] != 0:
        raise ValueError('Resolution schedule must begin at optimizer step 0')
    return tuple(result)


class ScheduledDataset:
    """Dispatches batches by global optimizer update; resume follows loader index."""
    def __init__(self, schedule, datasets, grad_acc):
        self.schedule = validate_schedule(schedule)
        if grad_acc < 1 or set(size for _, size in self.schedule) != set(datasets):
            raise ValueError('Missing dataset size or invalid gradient accumulation')
        self.datasets = datasets
        self.grad_acc = grad_acc
        self.starts = tuple(start for start, _ in self.schedule)
        self.primary = datasets[max(datasets)]

    def __getattr__(self, name):
        # Avoid recursion while multiprocessing unpickles this proxy.
        if name == 'primary':
            raise AttributeError(name)
        return getattr(self.primary, name)

    def size_at_batch(self, batch_index):
        if batch_index < 0:
            raise ValueError('batch index cannot be negative')
        step = batch_index // self.grad_acc
        return self.schedule[bisect_right(self.starts, step) - 1][1]

    def materialize(self, index, rank=0, world=1):
        return self.datasets[self.size_at_batch(index)].materialize(index, rank, world)
