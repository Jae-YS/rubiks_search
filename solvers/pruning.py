"""Move-sequence pruning that never removes an optimal (QTM) solution.

Rules for the next move m given the path so far:
  * no immediate inverse (R R')
  * opposite faces commute, so only one order is allowed (R L ok, L R pruned)
  * X' X' == X X, so double turns are only generated as X X
  * no X X X (== X', which is shorter)
"""
from typing import List, Sequence

_ALL = list(range(12))


def successors(path: Sequence[int]) -> List[int]:
    if not path:
        return _ALL
    last = path[-1]
    lf = last >> 1
    out = []
    for m in _ALL:
        f = m >> 1
        if m == last ^ 1:
            continue
        if f != lf and f % 3 == lf % 3 and f < lf:
            continue
        if m == last and (m & 1 or (len(path) >= 2 and path[-2] == last)):
            continue
        out.append(m)
    return out
