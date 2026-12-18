import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from kohakumoss.training.checkpoint.lazy import LazyCheckpointTensors
from kohakumoss_kernels.reference_attention import reference_sdpa


class RuntimeCandidateTests(unittest.TestCase):
    def test_reader_round_trip(self):
        tensors = {"normal": torch.arange(12).reshape(3, 4).bfloat16(),
                   "empty": torch.empty(0), "scalar": torch.tensor(17)}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "checkpoint.safetensors"
            save_file(tensors, str(path))
            lazy = LazyCheckpointTensors(path)
            self.assertEqual(set(lazy), set(tensors))
            for key in lazy:
                torch.testing.assert_close(lazy[key], tensors[key], rtol=0, atol=0)
            with self.assertRaises(KeyError):
                lazy["missing"]
            del lazy

    def test_reference_attention_forward_and_backward(self):
        torch.manual_seed(42)
        tensors = [torch.randn(1, 2, n, 16, requires_grad=True) for n in (289, 303, 303)]
        actual = reference_sdpa(*tensors, scale=0.2)
        with sdpa_kernel(SDPBackend.MATH):
            expected = F.scaled_dot_product_attention(*tensors, scale=0.2)
        torch.testing.assert_close(actual, expected)
        grad = torch.randn_like(actual)
        for got, want in zip(torch.autograd.grad(actual, tensors, grad),
                             torch.autograd.grad(expected, tensors, grad), strict=True):
            torch.testing.assert_close(got, want, atol=2e-6, rtol=2e-5)


if __name__ == "__main__":
    unittest.main()
