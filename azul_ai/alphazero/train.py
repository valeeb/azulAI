"""AlphaZero-style training: Rust self-play with round-bounded search, PyTorch updates, regular benchmarks.

Each iteration:
  1. self-play `games` games with the current network (policy target: search visit distribution; value target:
     final win/draw/loss; auxiliary target: final score margin),
  2. add the samples to a replay buffer of the latest `buffer_samples` positions and train for `epochs_per_iter`
     passes' worth of minibatches over the new samples (AdamW, cosine learning rate over the run's time budget),
  3. every `eval_every` iterations: paired arena against earlier snapshots (Rust) and, in a background process,
     against heuristic-v2 on the Python engine with fresh seeds.

With the defaults, 45 minutes on a 12-core Apple M-series laptop trains a network like the bundled alphazero-v1:

    python -m azul_ai.alphazero.train --run runs/v1 --hours 0.75
    python -m azul_ai.alphazero.train --run runs/v1 --hours 4 --resume
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import torch

import azul_fast
from .model import AzulNet, export_bytes


@dataclass
class Config:
    hidden: int = 256
    blocks: int = 3
    games: int = 4000
    sims: int = 512
    fast_sims: int = 64
    p_full: float = 0.25
    temp_moves: int = 12
    c_puct: float = 1.5
    fpu: float = 0.2
    dir_alpha_total: float = 10.0
    dir_eps: float = 0.25
    buffer_samples: int = 700_000
    epochs_per_iter: float = 4.0
    batch: int = 1024
    lr: float = 1e-3
    lr_min: float = 1e-4
    weight_decay: float = 1e-4
    margin_weight: float = 0.5
    eval_every: int = 20
    eval_pairs: int = 200
    eval_sims: int = 128
    eval_processes: int = 4
    threads: int = 8
    parallel: int = 128
    seed: int = 20261211


def log(run: Path, rec: dict) -> None:
    rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), **rec}
    with open(run / "log.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)


def to_arrays(d: dict):
    n, F = d["n"], azul_fast.FEATURE_SIZE
    return dict(
        x=np.frombuffer(d["x"], dtype="<f4").reshape(n, F),
        pi=np.frombuffer(d["pi"], dtype="<f4").reshape(n, 180),
        mask=np.frombuffer(d["mask"], dtype=np.uint8).reshape(n, 180).astype(bool),
        z=np.frombuffer(d["z"], dtype="<f4"),
        margin=np.frombuffer(d["margin"], dtype="<f4"),
        after=np.frombuffer(d["after"], dtype=np.uint8).astype(bool),
    )


class Ring:
    """Preallocated replay buffer (no per-iteration concatenation)."""

    def __init__(self, cap: int) -> None:
        self.cap, self.n, self.pos, self.a = cap, 0, 0, None

    def add(self, arr: dict) -> None:
        m = len(arr["z"])
        if self.a is None:
            self.a = {k: np.zeros((self.cap,) + v.shape[1:], v.dtype) for k, v in arr.items()}
        for k, v in arr.items():
            first = min(m, self.cap - self.pos)
            self.a[k][self.pos:self.pos + first] = v[:first]
            if first < m:
                self.a[k][:m - first] = v[first:]
        self.pos = (self.pos + m) % self.cap
        self.n = min(self.cap, self.n + m)

    def take(self, idx):
        return {k: v[idx] for k, v in self.a.items()}

    def save(self, path) -> None:
        np.savez(path, **{k: v[:self.n] for k, v in self.a.items()}, pos=np.array([self.pos]))

    def load(self, path) -> None:
        z = np.load(path)
        arr = {k: z[k] for k in z.files if k != "pos"}
        self.add(arr)


def train_steps(model, opt, ring: Ring, n_new: int, cfg: Config, gen: np.random.Generator, lr: float) -> dict:
    for g in opt.param_groups:
        g["lr"] = lr
    steps = max(1, int(cfg.epochs_per_iter * n_new / cfg.batch))
    model.train()
    tot = {"policy": 0.0, "value": 0.0, "margin": 0.0}
    for _ in range(steps):
        b = ring.take(gen.integers(0, ring.n, cfg.batch))
        x = torch.from_numpy(b["x"])
        pi = torch.from_numpy(b["pi"])
        mask = torch.from_numpy(b["mask"])
        z = torch.from_numpy(b["z"])
        mt = torch.from_numpy(b["margin"])
        has_pol = torch.from_numpy(~b["after"]).float()
        logits, v, m = model(x)
        logp = torch.log_softmax(logits.masked_fill(~mask, -1e9), dim=-1)
        pol = -(pi * logp.masked_fill(~mask, 0.0)).sum(-1)
        pol = (pol * has_pol).sum() / has_pol.sum().clamp(min=1)
        val = ((v - z) ** 2).mean()
        mar = torch.nn.functional.smooth_l1_loss(m, mt)
        loss = pol + val + cfg.margin_weight * mar
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        tot["policy"] += pol.item(); tot["value"] += val.item(); tot["margin"] += mar.item()
    model.eval()
    return {k: v / steps for k, v in tot.items()} | {"steps": steps, "buffer": ring.n, "lr": lr}


def arena_summary(rows) -> dict:
    outs = [r[2] for r in rows]
    margins = [r[3] for r in rows]
    pairs = {}
    for seed, seat, o, m in rows:
        pairs.setdefault(seed, []).append(o)
    po = [sum(v) / 2 for v in pairs.values() if len(v) == 2]
    mo = sum(po) / len(po)
    sd = float(np.std(po, ddof=1)) if len(po) > 1 else float("nan")
    return {"win_rate": (sum(o == 1 for o in outs) + 0.5 * sum(o == 0 for o in outs)) / len(outs),
            "mean_outcome": mo, "ci95": [mo - 1.96 * sd / math.sqrt(len(po)), mo + 1.96 * sd / math.sqrt(len(po))],
            "mean_margin": sum(margins) / len(margins)}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True)
    p.add_argument("--hours", type=float, default=1.0)
    p.add_argument("--iters", type=int, default=10**9)
    p.add_argument("--resume", action="store_true")
    for f in fields(Config):
        p.add_argument("--" + f.name.replace("_", "-"), type=type(f.default), default=None)
    a = p.parse_args(argv)
    run = Path(a.run); run.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(min(8, os.cpu_count() or 8))

    cfg = Config()
    state_path = run / "state.pt"
    start_iter = 0
    if a.resume and state_path.exists():
        st = torch.load(state_path, weights_only=False)
        cfg = Config(**st["config"])
    for f in fields(Config):
        v = getattr(a, f.name)
        if v is not None:
            setattr(cfg, f.name, v)
    torch.manual_seed(cfg.seed)
    model = AzulNet(azul_fast.FEATURE_SIZE, cfg.hidden, cfg.blocks)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    if a.resume and state_path.exists():
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"])
        start_iter = st["iter"]
    else:
        (run / "snapshots").mkdir(exist_ok=True)
        (run / "snapshots" / "iter0000.azn").write_bytes(export_bytes(model))
    (run / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    log(run, {"event": "start", "iter": start_iter, "config": asdict(cfg)})
    gen = np.random.default_rng(cfg.seed + start_iter)
    ring = Ring(cfg.buffer_samples)
    if a.resume and (run / "buffer.npz").exists():
        ring.load(run / "buffer.npz")
    pending_evals = []

    t_start = time.time()
    deadline = t_start + a.hours * 3600
    it = start_iter
    while time.time() < deadline and it < start_iter + a.iters:
        it += 1
        t0 = time.time()
        net = azul_fast.AzNet(export_bytes(model))
        seeds = [cfg.seed * 1000 + it * 100_000 + k for k in range(cfg.games)]
        d = azul_fast.selfplay(net, seeds, threads=cfg.threads, sims=cfg.sims, fast_sims=cfg.fast_sims, p_full=cfg.p_full,
                               temp_moves=cfg.temp_moves, c_puct=cfg.c_puct, fpu=cfg.fpu,
                               dir_alpha_total=cfg.dir_alpha_total, dir_eps=cfg.dir_eps, rng_seed=it,
                               parallel=cfg.parallel)
        t_play = time.time() - t0
        ring.add(to_arrays(d))
        t1 = time.time()
        frac = min(1.0, (time.time() - t_start) / max(1.0, deadline - t_start))
        lr = cfg.lr_min + (cfg.lr - cfg.lr_min) * 0.5 * (1 + math.cos(math.pi * frac))   # cosine over the run's time budget
        losses = train_steps(model, opt, ring, d["n"], cfg, gen, lr)
        rec = {"event": "iter", "iter": it, "games": d["games"], "samples": d["n"], "mean_score": round(d["mean_score"], 2),
               "moves_per_game": round(d["moves"] / d["games"], 1), "draws": d["draws"], "truncated": d["truncated"], "max_len": d["max_len"],
               "selfplay_s": round(t_play, 1), "train_s": round(time.time() - t1, 1), "cache_hits": d["cache_hits"],
               "evals_per_game": round(d["evals"] / d["games"]),
               **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in losses.items()}}
        log(run, rec)
        (run / "latest.azn").write_bytes(export_bytes(model))
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "iter": it, "config": asdict(cfg)}, state_path)
        if it % cfg.eval_every == 0:
            snap = run / "snapshots" / f"iter{it:04d}.azn"
            snap.write_bytes(export_bytes(model))
            pending_evals.append(evaluate_iteration(run, it, cfg))
        pending_evals = [p for p in pending_evals if not collect_eval(run, p)]
    for p in pending_evals:
        p["proc"].wait()
        collect_eval(run, p)
    ring.save(run / "buffer.npz")
    log(run, {"event": "stop", "iter": it})
    return 0


# Seed ranges: self-play uses seed*1000 + iter*100000 + k (about 2e13), evaluations use fresh ranges per evaluation,
# and 3_000_000_000+ is reserved for the final held-out benchmark (never used while training or selecting).
EVAL_V2_BASE = 1_000_000_000
EVAL_LADDER_BASE = 2_000_000_000
HELD_OUT_BASE = 3_000_000_000


def evaluate_iteration(run: Path, it: int, cfg: Config) -> dict:
    """Self-play ladder now (fast, Rust), heuristic-v2 match in a background process (fresh seeds each time)."""
    import subprocess
    import sys

    snap = run / "snapshots" / f"iter{it:04d}.azn"
    cur = azul_fast.AzNet(snap.read_bytes())
    snaps = sorted((run / "snapshots").glob("iter*.azn"))
    ladder = {}
    seeds = [EVAL_LADDER_BASE + it * 1000 + k for k in range(cfg.eval_pairs)]
    for s in [x for x in snaps if x.stem != snap.stem][-1:] + snaps[:1]:
        rows = azul_fast.arena(cur, azul_fast.AzNet(s.read_bytes()), seeds, sims_a=cfg.eval_sims, sims_b=cfg.eval_sims,
                               threads=cfg.threads)
        ladder[s.stem] = arena_summary(rows)
    log(run, {"event": "ladder", "iter": it, "seeds_from": seeds[0], "vs_snapshots": ladder})
    (run / "evals").mkdir(exist_ok=True)
    out = run / "evals" / f"iter{it:04d}_heuristic-v2.json"
    proc = subprocess.Popen([sys.executable, "-m", "azul_ai.alphazero.evaluate", "--weights", str(snap), "--opponent", "heuristic-v2",
                             "--pairs", str(cfg.eval_pairs), "--seed", str(EVAL_V2_BASE + it * 1000), "--sims", str(cfg.eval_sims),
                             "--processes", str(cfg.eval_processes), "--out", str(out)],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return {"iter": it, "proc": proc, "out": out, "snap": snap}


def collect_eval(run: Path, p: dict) -> bool:
    if p["proc"].poll() is None:
        return False
    if not p["out"].exists():
        log(run, {"event": "eval_failed", "iter": p["iter"]})
        return True
    r = json.loads(p["out"].read_text())
    keep = ("wins", "draws", "losses", "win_rate", "mean_outcome", "outcome_ci95", "mean_score_difference", "mean_score",
            "opponent_mean_score", "seed", "elapsed_seconds")
    log(run, {"event": "eval", "iter": p["iter"], "heuristic-v2": {k: r[k] for k in keep}})
    best = run / "best.json"
    prev = json.loads(best.read_text()) if best.exists() else None
    if prev is None or r["mean_outcome"] > prev["mean_outcome"]:
        best.write_text(json.dumps({"iter": p["iter"], "mean_outcome": r["mean_outcome"], "win_rate": r["win_rate"]}))
        (run / "best.azn").write_bytes(p["snap"].read_bytes())
    return True


if __name__ == "__main__":
    raise SystemExit(main())
