"""Is the network underestimating deep states?

For random walks of exactly L moves (L = 10, 14, ..., 30), compares the
network's prediction with the PDB value. The PDB never overestimates, so
wherever the network is BELOW the PDB it is certainly underestimating.

    python3 -m learned.check_deep --checkpoint checkpoints/cube3/iter_70000.pt

Uses its own seed (4,000,037), separate from training and evaluation states.
"""
import argparse
import time

import numpy as np

from .heuristic import NeuralHeuristic
from .puzzle import Cube3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--n", type=int, default=300, help="states per walk length")
    ap.add_argument("--lengths", type=int, nargs="+", default=[10, 14, 18, 22, 26, 30])
    ap.add_argument("--seed", type=int, default=4_000_037)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    from solvers.pdb import PatternDatabaseHeuristic
    pdb = PatternDatabaseHeuristic("pdb")
    nh = NeuralHeuristic(args.checkpoint, device=args.device)
    pz, rng = Cube3(), np.random.default_rng(args.seed)
    print(f"checkpoint {args.checkpoint} on {nh.device}, {args.n} states per walk length\n")
    print(f"{'walk':>4}  {'neural mean':>11}  {'PDB mean':>8}  {'neural - PDB':>12}  "
          f"{'neural < PDB':>12}  {'neural min..max':>15}")
    for L in args.lengths:
        states, _ = pz.random_walks(args.n, L, rng, min_len=L)
        nn = nh.batch(states)
        t = time.perf_counter()
        lb = np.array([pdb(tuple(int(v) for v in s)) for s in states], dtype=float)
        print(f"{L:>4}  {nn.mean():>11.2f}  {lb.mean():>8.2f}  {(nn - lb).mean():>+12.2f}  "
              f"{(nn < lb).mean():>12.1%}  {nn.min():>6.1f} .. {nn.max():<6.1f}", flush=True)
    print(f"\nneural inference: {nh.calls} states, {nh.seconds / nh.calls * 1e6:.1f} us per state")


if __name__ == "__main__":
    main()
