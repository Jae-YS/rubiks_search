"""Index tables that turn moves and the sticker encoding into a few array
operations (gather + modulo, gather + one-hot). Built once in NumPy, used by
both the NumPy check in the tests and the GPU code in torch_puzzle.py.
"""
import numpy as np

BIG = 1 << 20    # modulus for permutation entries (never reached)


def tables(pz):
    """Everything needed to move and encode states with plain array ops."""
    mods = np.full(pz.D, BIG, dtype=np.int64)
    mods[8:16] = 3
    if pz.D == 40:
        mods[28:40] = 2

    # One row per non-fixed sticker: which slot it belongs to, which facelet
    # of that slot (j), and the color table to read from.
    c_slot, c_j, c_stk, e_slot, e_j, e_stk = [], [], [], [], [], []
    for p in range(8):
        for j in range(3):
            c_slot.append(p); c_j.append(j); c_stk.append(pz._cf[p][j])
    if pz.D == 40:
        for p in range(12):
            for j in range(2):
                e_slot.append(p); e_j.append(j); e_stk.append(pz._ef[p][j])

    fixed = np.zeros(pz.n_stickers, dtype=np.int64)
    for i, c in pz._fixed_stickers:
        fixed[i] = c
    return {
        "P": pz.P.astype(np.int64), "A": pz.A.astype(np.int64), "mods": mods,
        "solved": pz.solved.astype(np.int64), "fixed": fixed,
        "c_slot": np.array(c_slot), "c_j": np.array(c_j), "c_stk": np.array(c_stk),
        "cc": pz._cc.astype(np.int64).reshape(-1),                       # [cubie * 3 + n]
        "e_slot": np.array(e_slot, dtype=np.int64), "e_j": np.array(e_j, dtype=np.int64),
        "e_stk": np.array(e_stk, dtype=np.int64),
        "ec": (pz._ec.astype(np.int64).reshape(-1) if pz.D == 40 else np.zeros(1, np.int64)),
    }


def colors_with_tables(t, states):
    """NumPy reference of the GPU sticker computation (same ops, same tables)."""
    s = states.astype(np.int64)
    col = np.repeat(t["fixed"][None], len(s), axis=0)
    cub, ori = s[:, t["c_slot"]], s[:, 8 + t["c_slot"]]
    col[:, t["c_stk"]] = t["cc"][cub * 3 + (t["c_j"] - ori + 3) % 3]
    if len(t["e_slot"]):
        cub, ori = s[:, 16 + t["e_slot"]], s[:, 28 + t["e_slot"]]
        col[:, t["e_stk"]] = t["ec"][cub * 2 + (t["e_j"] - ori + 2) % 2]
    return col


def children_with_tables(t, states):
    s = states.astype(np.int64)
    return (s[:, t["P"]] + t["A"][None]) % t["mods"]
