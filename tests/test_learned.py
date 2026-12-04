"""Tests for learned/ that need no PyTorch: vectorized moves, encoding, data
generation, and the batched search algorithms (with non-neural heuristics)."""
import os
import random
import unittest

import numpy as np

from cube.cube import SOLVED, apply_move, apply_moves, is_valid
from cube.encoding import one_hot
from cube.scramble import random_state, random_walk
from learned.puzzle import Cube2, Cube3, corner_index
from learned.search import BatchWeightedAStar, BeamSearch
from solvers.bfs import BFSSolver
from solvers.heuristics import misplaced_cubies

TABLE = os.path.join("learned", "data", "cube2_dist.npy")


class ArrayHeuristic:
    """Wraps a one-state heuristic as a batched one."""
    def __init__(self, f):
        self.f = f
    def batch(self, states):
        return np.array([self.f(tuple(int(v) for v in s)) for s in states], dtype=np.float32)


class TableHeuristic:
    def __init__(self, table):
        self.t = table
    def batch(self, states):
        return self.t[corner_index(states)].astype(np.float32)


class TestPuzzle(unittest.TestCase):
    def test_cube3_children_match_simulator(self):
        pz, rng = Cube3(), random.Random(0)
        states = [random_state(rng) for _ in range(50)]
        kids = pz.children(np.array(states, dtype=np.int8))
        for i, s in enumerate(states):
            for m in range(12):
                self.assertEqual(tuple(int(v) for v in kids[i, m]), apply_move(s, m))

    def test_apply_matches_children(self):
        pz, rng = Cube3(), np.random.default_rng(1)
        s, _ = pz.random_walks(100, 20, rng)
        m = rng.integers(0, 12, 100)
        self.assertTrue(np.array_equal(pz.apply(s, m), pz.children(s)[np.arange(100), m]))

    def test_encoding_matches_cube_encoding(self):
        pz, rng = Cube3(), random.Random(2)
        states = [random_state(rng) for _ in range(30)]
        x = pz.encode(np.array(states, dtype=np.int8))
        self.assertEqual(x.shape, (30, 324))
        for i, s in enumerate(states):
            self.assertTrue(np.array_equal(x[i], one_hot(s)))

    def test_random_walks_valid(self):
        pz, rng = Cube3(), np.random.default_rng(3)
        s, lengths = pz.random_walks(500, 30, rng)
        self.assertTrue(lengths.min() >= 1 and lengths.max() <= 30)
        for row in s[:100]:
            self.assertTrue(is_valid(tuple(int(v) for v in row)))
        # parity: distance parity equals corner-permutation parity = walk-length parity
        from cube.cube import _parity
        for row, L in zip(s[:100], lengths[:100]):
            self.assertEqual(_parity(row[0:8].tolist()), L % 2)

    def test_cube2_is_corner_part_of_cube3(self):
        p2, rng = Cube2(), np.random.default_rng(4)
        s3 = np.repeat(np.array(SOLVED, dtype=np.int8)[None], 20, axis=0)
        for _ in range(15):
            m = rng.integers(0, 6, 20)
            s3 = Cube3().apply(s3, m)
        kids2 = p2.children(s3[:, :16])
        kids3 = Cube3().children(s3)[:, :6, :16]
        self.assertTrue(np.array_equal(kids2, kids3))
        self.assertTrue((s3[:, 6] == 6).all() and (s3[:, 14] == 0).all())   # DBL never moves
        self.assertEqual(p2.encode(s3[:, :16]).shape, (20, 144))

    @unittest.skipUnless(os.path.exists(TABLE), "run python3 -m learned.cube2_bfs first")
    def test_cube2_table(self):
        t = np.load(TABLE)
        counts = np.bincount(t[t != 255])
        self.assertEqual(counts.tolist(), [1, 6, 27, 120, 534, 2256, 8969, 33058, 114149,
                                           360508, 930588, 1350852, 782536, 90280, 276])


class TestBatchedSearch(unittest.TestCase):
    def test_batch1_pop_equals_weighted_astar_optimal(self):
        rng, bfs = random.Random(5), BFSSolver(max_depth=6)
        h = ArrayHeuristic(misplaced_cubies)
        for k in (2, 3, 4, 5):
            for _ in range(3):
                _, s = random_walk(k, rng)
                r = BatchWeightedAStar(h, weight=1, batch_size=1, goal_test="pop").solve(s)
                self.assertTrue(r.solved)
                self.assertEqual(r.length, bfs.solve(s).length)

    def test_batched_solves_and_replays(self):
        rng = random.Random(6)
        h = ArrayHeuristic(misplaced_cubies)
        for k in (4, 6):
            _, s = random_walk(k, rng)
            r = BatchWeightedAStar(h, weight=2, batch_size=64).solve(s)
            self.assertTrue(r.solved)                    # solve() replays the moves

    def test_beam_solves_shallow(self):
        _, s = random_walk(5, random.Random(7))
        r = BeamSearch(ArrayHeuristic(misplaced_cubies), width=200, max_depth=12).solve(s)
        self.assertTrue(r.solved)

    def test_memory_limit(self):
        _, s = random_walk(14, random.Random(8))
        r = BatchWeightedAStar(ArrayHeuristic(lambda x: 0), batch_size=100, max_stored=5000).solve(s)
        self.assertEqual(r.status, "memory_limit")

    @unittest.skipUnless(os.path.exists(TABLE), "run python3 -m learned.cube2_bfs first")
    def test_perfect_heuristic_cube2(self):
        t, p2 = np.load(TABLE), Cube2()
        h = TableHeuristic(t)
        states, _ = p2.random_walks(30, 14, np.random.default_rng(9))
        for s in states:
            opt = int(t[corner_index(s[None])[0]])
            for solver in (BatchWeightedAStar(h, batch_size=8, puzzle=p2),
                           BeamSearch(h, width=10, puzzle=p2)):
                moves = solver._search(tuple(int(v) for v in s))
                end = s[None]
                for m in moves:
                    end = p2.apply(end, np.array([m]))
                self.assertTrue(p2.is_solved(end)[0])
                self.assertEqual(len(moves), opt)        # perfect h -> optimal


if __name__ == "__main__":
    unittest.main()
