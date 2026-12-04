"""GPU (TorchPuzzle) operations must match the NumPy Puzzle exactly.
Skipped where PyTorch is not installed; on Colab it runs on CPU and CUDA."""
import unittest

import numpy as np

try:
    import torch
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False

from cube.cube import _parity, is_valid
from learned.puzzle import Cube2, Cube3


def devices():
    out = ["cpu"]
    if HAVE_TORCH and torch.cuda.is_available():
        out.append("cuda")
    return out


@unittest.skipUnless(HAVE_TORCH, "PyTorch not installed")
class TestTorchPuzzle(unittest.TestCase):
    def setUp(self):
        from learned.torch_puzzle import TorchPuzzle
        self.TP = TorchPuzzle

    def _states(self, pz, n=2000):
        s, _ = pz.random_walks(n, 30, np.random.default_rng(0))
        return s

    def test_children_apply_encode_match_numpy(self):
        for dev in devices():
            for pz in (Cube3(), Cube2()):
                tp, s = self.TP(pz, torch.device(dev)), self._states(pz)
                st = torch.as_tensor(s, dtype=torch.long, device=dev)
                self.assertTrue(np.array_equal(tp.children(st).cpu().numpy(), pz.children(s)),
                                f"children {pz.name} {dev}")
                m = np.random.default_rng(1).integers(0, pz.n_moves, len(s))
                got = tp.apply(st, torch.as_tensor(m, device=dev)).cpu().numpy()
                self.assertTrue(np.array_equal(got, pz.apply(s, m)), f"apply {pz.name} {dev}")
                self.assertTrue(np.array_equal(tp.encode(st).cpu().numpy(), pz.encode(s)),
                                f"encode {pz.name} {dev}")
                self.assertTrue(np.array_equal(tp.is_solved(st).cpu().numpy(), pz.is_solved(s)))

    def test_random_walks(self):
        for dev in devices():
            pz = Cube3()
            tp = self.TP(pz, torch.device(dev))
            gen = torch.Generator(device=dev); gen.manual_seed(0)
            s, L = tp.random_walks(3000, 30, gen)
            s, L = s.cpu().numpy(), L.cpu().numpy()
            self.assertTrue(L.min() >= 1 and L.max() <= 30)
            for row, k in zip(s[:300], L[:300]):
                t = tuple(int(v) for v in row)
                self.assertTrue(is_valid(t))
                self.assertEqual(_parity(list(t[0:8])), k % 2)     # parity follows length
            # length-1 walks are exactly one move from solved
            one = s[L == 1]
            kids = pz.children(pz.solved[None].astype(np.int64))[0]
            for row in one[:50]:
                self.assertTrue((kids == row).all(axis=1).any())


if __name__ == "__main__":
    unittest.main()
