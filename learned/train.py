"""Train a cost-to-go network by approximate value iteration (DeepCubeA / DAVI).

Each iteration:
  1. sample B states by random walks of length 1..K from solved (fresh every time)
  2. target y(s) = min over moves a of [1 + h_target(T(s, a))], with
     h_target(solved) = 0 and y(s) = 0 if s itself is solved
  3. one gradient step on MSE(h_theta(s), y)
  4. copy theta into the target network theta' ("sync"):
       --sync-loss X   when the mean loss of the last 100 iterations is below X
                       (DeepCubeA-style), but no sooner than --sync-min iterations
                       and no later than --update-every iterations
       otherwise       every --update-every iterations

    python3 -m learned.train --puzzle cube2 --iters 20000           # sanity run (needs cube2_bfs)
    python3 -m learned.train --puzzle cube3 --iters 100000 --val learned/data/val_cube3.json

Outputs in --out (default checkpoints/<puzzle>/):
  latest.pt, iter_<n>.pt   checkpoints; continue with --resume
  log.csv                  learning curve: loss, syncs, targets, eval error, mean h by walk length
  config.json              every setting, for the report

With --resume the network size is taken from the checkpoint, so a run always
continues with the architecture it started with.

Training data (walks, neighbors, encoding) is generated on the GPU by
learned/torch_puzzle.py, which tests/test_learned_torch.py checks against the
NumPy version. Training states use their own seed (default 1_000_003),
separate from the evaluation seeds in scripts/make_testsets.py.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from .model import build_model, pick_device
from .puzzle import PUZZLES
from .torch_puzzle import TorchPuzzle

DEFAULTS = {
    "cube2": dict(max_walk=14, batch=10000, hidden=512, width=256, blocks=2,
                  update_every=500, sync_loss=None),
    "cube3": dict(max_walk=30, batch=10000, hidden=2000, width=1000, blocks=4,
                  update_every=5000, sync_loss=0.06),
}
ARCH = ("hidden", "width", "blocks")
WALK_LENGTHS = (10, 14, 18, 22, 26, 30)


@torch.no_grad()
def targets(tp, target_net, states):
    """y(s) = min_a [1 + h'(T(s,a))], 0 for goal children and goal states.
    Everything stays on the device (tp is a TorchPuzzle)."""
    B, M, D = states.shape[0], tp.n_moves, tp.D
    kids = tp.children(states)                              # (B, M, D)
    flat = kids.reshape(-1, D)
    hk = target_net(tp.encode(flat)).float().clamp_min(0).view(B, M)
    hk = hk.masked_fill(tp.is_solved(kids), 0.0)
    y = (1.0 + hk).min(dim=1).values
    return y.masked_fill(tp.is_solved(states), 0.0)


class Evaluator:
    """Held-out checks, run every --eval-every iterations.

    exact error (MAE, bias, overestimation) against true distances:
        cube2  BFS table, on (a) walks like the training data and (b) 100-move
               walks, which are close to uniformly random states
        cube3  --val states (learned/make_val.py), if given
    mean h by walk length (cube3, always): fixed walks of length 10..30. Deep
        lengths should keep rising; if they flatten, deep states have stalled.
    """

    def __init__(self, pz, args):
        self.pz, self.exact, self.walks = pz, {}, None
        rng = np.random.default_rng(args.eval_seed)
        if pz.name == "cube2":
            from .cube2_bfs import load, lookup
            table = load()
            s1, _ = pz.random_walks(args.eval_n, args.max_walk, rng)
            s2, _ = pz.random_walks(args.eval_n, 100, rng, min_len=100)
            self.exact = {"": (s1, lookup(table, s1)), "_uniform": (s2, lookup(table, s2))}
        else:
            if args.val:
                from cube.cube import from_facelets
                items = [it for it in json.load(open(args.val)) if it.get("optimal_length") is not None]
                st = np.array([from_facelets(it["facelets"]) for it in items], dtype=np.int8)
                self.exact = {"": (st, np.array([it["optimal_length"] for it in items]))}
            self.walks = {L: pz.random_walks(1000, L, rng, min_len=L)[0] for L in WALK_LENGTHS}

    @torch.no_grad()
    def _predict(self, net, device, states):
        out = []
        for i in range(0, len(states), 8192):
            x = torch.from_numpy(self.pz.encode(states[i:i + 8192])).to(device)
            out.append(net(x).float().clamp_min(0).cpu().numpy())
        return np.concatenate(out)

    def __call__(self, net, device):
        net.eval()
        res = {}
        for suffix, (states, true) in self.exact.items():
            pred = self._predict(net, device, states)
            err = pred - true
            res[f"eval_mae{suffix}"] = float(np.abs(err).mean())
            res[f"eval_bias{suffix}"] = float(err.mean())
            res[f"eval_over_frac{suffix}"] = float((err > 1e-6).mean())
            res[f"eval_over1_frac{suffix}"] = float((err >= 1.0).mean())
        if self.walks:
            res["eval_mean_h_by_walk_len"] = json.dumps(
                {L: round(float(self._predict(net, device, s).mean()), 2) for L, s in self.walks.items()})
        net.train()
        return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--puzzle", choices=sorted(PUZZLES), default="cube2")
    ap.add_argument("--iters", type=int, default=20000)
    ap.add_argument("--batch", type=int)
    ap.add_argument("--max-walk", type=int)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr-decay", type=float, default=0.9999993, help="multiplied in every iteration")
    ap.add_argument("--update-every", type=int, help="fixed sync interval, or the maximum with --sync-loss")
    ap.add_argument("--sync-loss", type=float, help="sync when recent loss < this (cube3 default 0.06)")
    ap.add_argument("--no-sync-loss", action="store_true", help="fixed-interval syncs only")
    ap.add_argument("--sync-min", type=int, default=500, help="minimum iterations between syncs")
    ap.add_argument("--hidden", type=int)
    ap.add_argument("--width", type=int)
    ap.add_argument("--blocks", type=int)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=1_000_003)
    ap.add_argument("--eval-seed", type=int, default=2_000_003)
    ap.add_argument("--eval-n", type=int, default=20000)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--ckpt-every", type=int, default=1000)
    ap.add_argument("--keep-every", type=int, default=10000, help="keep iter_<n>.pt snapshots this often")
    ap.add_argument("--val", help="JSON with facelets + optimal_length (cube3); NOT an evaluation test set")
    ap.add_argument("--out")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    for k, v in DEFAULTS[args.puzzle].items():
        if getattr(args, k) is None:
            setattr(args, k, v)
    if args.no_sync_loss:
        args.sync_loss = None
    args.out = args.out or os.path.join("checkpoints", args.puzzle)
    os.makedirs(args.out, exist_ok=True)
    latest = os.path.join(args.out, "latest.pt")

    device = pick_device(args.device)
    ck = None
    if args.resume and os.path.exists(latest):
        ck = torch.load(latest, map_location=device, weights_only=False)
        for k in ARCH:                                   # never change size mid-run
            if getattr(args, k) != ck["cfg"][k]:
                print(f"--resume: using {k}={ck['cfg'][k]} from the checkpoint (not {getattr(args, k)})")
                setattr(args, k, ck["cfg"][k])

    pz = PUZZLES[args.puzzle]()
    tp = TorchPuzzle(pz, device)                     # walks, moves, encoding on the GPU
    cfg = {**vars(args), "input_dim": pz.input_dim, "device": str(device)}
    torch.manual_seed(args.seed)

    def make_gen(seed):
        g = torch.Generator(device=device)
        g.manual_seed(int(seed))
        return g

    gen = make_gen(args.seed)

    net = build_model(cfg).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=args.lr_decay)
    target = copy.deepcopy(net).eval()
    start_it, elapsed, syncs, since_sync = 0, 0.0, 0, 0
    if ck is not None:
        net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        target.load_state_dict(ck["target"])
        gen = make_gen(ck["rng_seed_next"])
        start_it, elapsed = ck["iter"], ck["elapsed"]
        syncs, since_sync = ck.get("syncs", 0), ck.get("since_sync", 0)
        print(f"resumed from {latest} at iteration {start_it} ({syncs} syncs so far)")
    json.dump(cfg, open(os.path.join(args.out, "config.json"), "w"), indent=1)

    evaluator = Evaluator(pz, args)
    log_path = os.path.join(args.out, "log.csv")
    fields = ["iter", "loss", "syncs", "target_mean", "target_max", "lr", "train_seconds",
              "eval_mae", "eval_bias", "eval_over_frac", "eval_over1_frac",
              "eval_mae_uniform", "eval_bias_uniform", "eval_over_frac_uniform",
              "eval_over1_frac_uniform", "eval_mean_h_by_walk_len"]
    new_log = not os.path.exists(log_path) or os.path.getsize(log_path) == 0
    log_f = open(log_path, "a", newline="")
    writer = csv.DictWriter(log_f, fieldnames=fields, extrasaction="ignore")
    if new_log:
        writer.writeheader()

    def save(it):
        state = {"model": net.state_dict(), "target": target.state_dict(), "opt": opt.state_dict(),
                 "sched": sched.state_dict(), "cfg": cfg, "iter": it, "elapsed": elapsed,
                 "syncs": syncs, "since_sync": since_sync,
                 "rng_seed_next": int(torch.randint(0, 2**62, (1,), generator=gen, device=device).item())}
        torch.save(state, latest + ".tmp")
        os.replace(latest + ".tmp", latest)
        if it % args.keep_every == 0:
            torch.save(state, os.path.join(args.out, f"iter_{it}.pt"))

    rule = (f"loss < {args.sync_loss} (min {args.sync_min}, max {args.update_every} iters)"
            if args.sync_loss is not None else f"every {args.update_every} iters")
    print(f"training {pz.name} on {device}: {sum(p.numel() for p in net.parameters()):,} parameters "
          f"(hidden {args.hidden}, width {args.width}, blocks {args.blocks}), batch {args.batch}, "
          f"walks 1..{args.max_walk}, sync {rule}", flush=True)

    net.train()
    t_last = time.perf_counter()
    t_session, it_session0 = time.perf_counter(), start_it
    window, recent = [], []
    for it in range(start_it + 1, args.iters + 1):
        states, _ = tp.random_walks(args.batch, args.max_walk, gen)
        y = targets(tp, target, states)
        pred = net(tp.encode(states))
        loss = F.mse_loss(pred, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        lv = loss.item()
        window.append(lv)
        recent = (recent + [lv])[-100:]

        since_sync += 1
        if args.sync_loss is None:
            do_sync = since_sync >= args.update_every
        else:
            do_sync = since_sync >= args.sync_min and (
                np.mean(recent) < args.sync_loss or since_sync >= args.update_every)
        if do_sync:
            target.load_state_dict(net.state_dict())
            syncs += 1
            since_sync = 0

        if it % args.log_every == 0 or it == args.iters:
            now = time.perf_counter()
            elapsed += now - t_last
            t_last = now
            row = {"iter": it, "loss": float(np.mean(window)), "syncs": syncs,
                   "target_mean": float(y.mean()), "target_max": float(y.max()),
                   "lr": sched.get_last_lr()[0], "train_seconds": round(elapsed, 1)}
            window = []
            if it % args.eval_every == 0 or it == args.iters:
                row.update(evaluator(net, device))
                t_last = time.perf_counter()            # evaluation time is not training time
            writer.writerow(row)
            log_f.flush()
            msg = (f"it {it:>7}  loss {row['loss']:.4f}  syncs {syncs:3d}  "
                   f"target mean {row['target_mean']:.2f} max {row['target_max']:.1f}")
            if "eval_mae" in row:
                msg += (f"  | val MAE {row['eval_mae']:.3f} bias {row['eval_bias']:+.3f} "
                        f"over {row['eval_over_frac']:.0%} over>=1 {row['eval_over1_frac']:.1%}")
            if "eval_mae_uniform" in row:
                msg += f"  | uniform MAE {row['eval_mae_uniform']:.3f} over>=1 {row['eval_over1_frac_uniform']:.1%}"
            if "eval_mean_h_by_walk_len" in row:
                walks = json.loads(row["eval_mean_h_by_walk_len"])
                msg += "  | h by walk " + " ".join(f"{k}:{v:.1f}" for k, v in walks.items())
            rate = (it - it_session0) / (time.perf_counter() - t_session)
            msg += f"  [{it / args.iters:.1%}, {rate:.2f} it/s, ETA {(args.iters - it) / rate / 3600:.1f} h]"
            print(msg, flush=True)

        if it % args.ckpt_every == 0 or it == args.iters:
            save(it)

    log_f.close()
    print(f"done: {latest}  ({elapsed / 60:.1f} min of training, {syncs} syncs)")


if __name__ == "__main__":
    main()