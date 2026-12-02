import random
import unittest

from cube.cube import SOLVED, apply_moves
from cube.scramble import random_walk
from solvers.bfs import BFSSolver
from solvers.heuristics import misplaced_cubies, zero
from solvers.ida_star import IDAStarSolver
from solvers.weighted_astar import WeightedAStarSolver


class TestSolvers(unittest.TestCase):
    def setUp(self):
        rng = random.Random(42)
        self.cases = [random_walk(k, rng)[1] for k in (1, 2, 3, 4, 5) for _ in range(4)]
        self.bfs = BFSSolver(max_depth=6)

    def test_solved_input(self):
        for solver in (self.bfs, IDAStarSolver(zero), WeightedAStarSolver(zero)):
            r = solver.solve(SOLVED)
            self.assertTrue(r.solved)
            self.assertEqual(r.moves, [])

    def test_ida_star_matches_bfs(self):
        ida = IDAStarSolver(misplaced_cubies)
        for s in self.cases:
            opt = self.bfs.solve(s)
            r = ida.solve(s)
            self.assertTrue(opt.solved and r.solved)
            self.assertEqual(r.length, opt.length)

    def test_weighted_astar_bound(self):
        for w in (1, 1.5, 2, 3, 5):
            solver = WeightedAStarSolver(misplaced_cubies, weight=w)
            for s in self.cases:
                opt = self.bfs.solve(s).length
                r = solver.solve(s)
                self.assertTrue(r.solved)
                self.assertLessEqual(r.length, w * opt)
                if w == 1:
                    self.assertEqual(r.length, opt)

    def test_heuristic_admissible_on_shallow_states(self):
        for s in self.cases:
            self.assertLessEqual(misplaced_cubies(s), self.bfs.solve(s).length)

    def test_limits_reported(self):
        _, s = random_walk(14, random.Random(9))
        r = IDAStarSolver(zero, node_limit=1000).solve(s)
        self.assertEqual(r.status, "node_limit")
        self.assertFalse(r.solved)


if __name__ == "__main__":
    unittest.main()
