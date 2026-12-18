"""Read individual tensors from native safetensors checkpoints without bulk loads."""
from collections.abc import Mapping
from pathlib import Path

from safetensors import safe_open


class LazyCheckpointTensors(Mapping):
    """Materialize only tensors the destination copies, one key at a time."""

    def __init__(self, path):
        self.path = Path(path)
        with safe_open(str(self.path), framework="pt", device="cpu") as f:
            self._keys = tuple(f.keys())
        self._keyset = frozenset(self._keys)

    def __len__(self):
        return len(self._keys)

    def __iter__(self):
        return iter(self._keys)

    def __getitem__(self, key):
        if key not in self._keyset:
            raise KeyError(key)
        with safe_open(str(self.path), framework="pt", device="cpu") as f:
            return f.get_tensor(key)
