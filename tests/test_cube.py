import random
import unittest

from cube.cube import (SOLVED, MOVE_NAMES, apply_move, apply_moves, format_moves,
                       from_facelets, inverse_sequence, is_valid, parse_moves,
                       to_facelets)
from cube.scramble import random_state, random_walk
from cube.encoding import one_hot
from cube.coords import (CORNER_PDB_SIZE, EDGE6_PDB_SIZE, corner_index, edge_index)
from solvers.bfs import distance_counts


class TestMoves(unittest.TestCase):
    def test_move_then_inverse_is_identity(self):
        rng = random.Random(0)
        for _ in range(50):
            _, s = random_walk(20, rng)
            for m in range(12):
                self.assertEqual(apply_move(apply_move(s, m), m ^ 1), s)

    def test_four_quarter_turns_is_identity(self):
        for m in range(12):
            self.assertEqual(apply_moves(SOLVED, [m] * 4), SOLVED)

    def test_every_move_changes_state(self):
        for m in range(12):
            self.assertNotEqual(apply_move(SOLVED, m), SOLVED)

    def test_known_orders(self):
        # Well-known element orders: sexy move (R U R' U') = 6, R U = 105.
        def order(seq):
            s, n = apply_moves(SOLVED, seq), 1
            while s != SOLVED:
                s, n = apply_moves(s, seq), n + 1
            return n
        self.assertEqual(order(parse_moves("R U R' U'")), 6)
        self.assertEqual(order(parse_moves("R U")), 105)

    def test_qtm_distance_counts(self):
        # Published QTM counts of positions at distance 0..4.
        self.assertEqual(distance_counts(4), [1, 12, 114, 1068, 10011])

    def test_states_stay_valid(self):
        rng = random.Random(1)
        for _ in range(100):
            _, s = random_walk(30, rng)
            self.assertTrue(is_valid(s))

    def test_scramble_has_no_immediate_reversal(self):
        rng = random.Random(2)
        for _ in range(100):
            moves, _ = random_walk(14, rng)
            self.assertTrue(all(b != a ^ 1 for a, b in zip(moves, moves[1:])))

    def test_notation_roundtrip(self):
        seq = parse_moves("R U2 F' L D B'")
        self.assertEqual(format_moves(seq), "R U U F' L D B'")
        self.assertEqual(apply_moves(apply_moves(SOLVED, seq), inverse_sequence(seq)), SOLVED)


class TestFacelets(unittest.TestCase):
    def test_solved_facelets(self):
        self.assertEqual(to_facelets(SOLVED), "".join(c * 9 for c in "URFDLB"))

    def test_U_move_stickers(self):
        # Clockwise U (viewed from above) carries the R face's top row onto F.
        f = to_facelets(apply_move(SOLVED, MOVE_NAMES.index("U")))
        self.assertEqual(f[18:21], "RRR")    # F top row
        self.assertEqual(f[9:12], "BBB")     # R top row came from B
        self.assertEqual(f[0:9], "U" * 9)

    def test_R_move_stickers(self):
        # Clockwise R carries the F face's right column up to U.
        f = to_facelets(apply_move(SOLVED, MOVE_NAMES.index("R")))
        self.assertEqual(f[2] + f[5] + f[8], "FFF")

    def test_facelet_roundtrip(self):
        rng = random.Random(3)
        for _ in range(200):
            s = random_state(rng)
            self.assertEqual(from_facelets(to_facelets(s)), s)

    def test_sticker_counts(self):
        rng = random.Random(4)
        for _ in range(50):
            f = to_facelets(random_state(rng))
            for c in "URFDLB":
                self.assertEqual(f.count(c), 9)

    def test_one_hot(self):
        x = one_hot(random_state(random.Random(5)))
        self.assertEqual(x.shape, (324,))
        self.assertEqual(x.sum(), 54)


class TestScrambleAndCoords(unittest.TestCase):
    def test_random_state_valid(self):
        rng = random.Random(6)
        for _ in range(500):
            self.assertTrue(is_valid(random_state(rng)))

    def test_coords_solved_is_zero(self):
        self.assertEqual(corner_index(SOLVED), 0)
        self.assertEqual(edge_index(SOLVED), 0)

    def test_coords_in_range_and_consistent(self):
        rng = random.Random(7)
        seen_c, seen_e = {}, {}
        for _ in range(3000):
            s = random_state(rng)
            ci, ei = corner_index(s), edge_index(s)
            self.assertTrue(0 <= ci < CORNER_PDB_SIZE)
            self.assertTrue(0 <= ei < EDGE6_PDB_SIZE)
            # same index <=> same abstract (projected) state
            ckey = s[0:16]
            ekey = tuple((s[16:28].index(c), s[28 + s[16:28].index(c)]) for c in range(6))
            self.assertEqual(seen_c.setdefault(ci, ckey), ckey)
            self.assertEqual(seen_e.setdefault(ei, ekey), ekey)


if __name__ == "__main__":
    unittest.main()
