"""Exact distance of every 2x2x2 state (DBL fixed, QTM), by vectorized BFS.

    python3 -m learned.cube2_bfs          # writes learned/data/cube2_dist.npy (~88 MB)

The table is indexed by corner_index(state); unreachable entries are 255.
Used to check that training works before spending compute on the 3x3.
"""
import os
import time

import numpy as np

from .puzzle import Cube2, corner_index

OUT = os.path.join(os.path.dirname(__file__), "data", "cube2_dist.npy")


def build():
    pz = Cube2()
    dist = np.full(40320 * 2187, 255, dtype=np.uint8)
    frontier = pz.solved[None].copy()
    dist[corner_index(frontier)] = 0
    counts, d = [1], 0
    while len(frontier):
        kids = pz.children(frontier).reshape(-1, pz.D)
        idx = corner_index(kids)
        new = dist[idx] == 255
        kids, idx = kids[new], idx[new]
        idx, first = np.unique(idx, return_index=True)
        frontier = kids[first]
        d += 1
        dist[idx] = d
        if len(frontier):
            counts.append(len(frontier))
    return dist, counts


def load():
    if not os.path.exists(OUT):
        raise FileNotFoundError(f"{OUT} missing: run python3 -m learned.cube2_bfs")
    return np.load(OUT)


def lookup(dist, states):
    return dist[corner_index(states)].astype(np.int64)


if __name__ == "__main__":
    t = time.time()
    dist, counts = build()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    np.save(OUT, dist)
    print("states at each distance:", counts)
    print(f"total {sum(counts):,} states, max distance {len(counts) - 1}, {time.time() - t:.0f} s")
    print(f"saved {OUT}")
