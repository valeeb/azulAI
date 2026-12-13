"""Paired, seat-swapped evaluation of the search bot against heuristic-v2 / heuristic / random, in parallel.

Uses the same seeding scheme as ``azul_ai.evaluation.evaluate_matchup`` (tile seed per pair, both seat orders,
agent seeds game_seed*4+k) and the pure-Python engine, so results are directly comparable with upstream reports.

    python -m azul_ai.alphazero.evaluate --opponent heuristic-v2 --pairs 400 --sims 1024     # bundled alphazero-v1
    python -m azul_ai.alphazero.evaluate --weights runs/x/latest.azn --opponent heuristic-v2
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from ..agents import HeuristicAgent, RandomAgent
from ..evaluation import play_game
from ..game import Action, GameState
from ..heuristic_v2 import StrategicHeuristicAgent

_NET = None
DEFAULT_WEIGHTS = Path(__file__).with_name("alphazero-v1.azn")


class AlphaZeroAgent:
    """Search bot on the Rust engine: rebuilds the position from the public GameState and runs a short search."""

    def __init__(self, net, sims: int = 128) -> None:
        azul_fast = _fast_extension()

        self.net = net
        self.sims = sims
        self.bot = azul_fast.Bot(net, sims=sims)   # keeps an exact evaluation cache across moves of a round

    def select_action(self, state: GameState, actions: Sequence[Action]) -> Action:
        azul_fast = _fast_extension()

        if len(actions) == 1:
            return actions[0]
        game = azul_fast.FastGame.from_state(state)
        (source, color, destination), _, _ = self.bot.choose(game)
        return Action(source, color, destination)


def load_net(path_or_bytes):
    azul_fast = _fast_extension()

    data = (
        path_or_bytes
        if isinstance(path_or_bytes, (bytes, bytearray))
        else Path(path_or_bytes).read_bytes()
    )
    return azul_fast.AzNet(bytes(data))


def _fast_extension():
    import azul_fast

    required = ("AzNet", "Bot", "FastGame")
    if any(not callable(getattr(azul_fast, name, None)) for name in required):
        raise ImportError(
            "the compiled azul_fast extension is unavailable; install it with "
            "`pip install ./azul_fast`"
        )
    return azul_fast


def opponent_factory(name: str):
    if name == "heuristic-v2":
        return lambda seed: StrategicHeuristicAgent(seed=seed)
    if name == "heuristic":
        return lambda seed: HeuristicAgent(seed=seed)
    if name == "random":
        return lambda seed: RandomAgent(seed=seed)
    raise ValueError("unknown opponent: " + name)


def _init(weights: bytes) -> None:
    global _NET
    _NET = load_net(weights)


def _pair(args) -> Dict[str, object]:
    game_seed, opponent, sims = args
    opp = opponent_factory(opponent)
    first = play_game(AlphaZeroAgent(_NET, sims), opp(game_seed * 4 + 1), seed=game_seed, starting_player=0)
    second = play_game(opp(game_seed * 4 + 2), AlphaZeroAgent(_NET, sims), seed=game_seed, starting_player=0)
    out = []
    for record, seat in ((first, 0), (second, 1)):
        r = record.result
        out.append((r.outcome(seat) if r else None, (record.final_scores[seat] - record.final_scores[1 - seat]) if r else None,
                    record.final_scores[seat], record.final_scores[1 - seat]))
    return {"seed": game_seed, "games": out}


def _ci(values: List[float]):
    n = len(values)
    m = sum(values) / n
    sd = math.sqrt(sum((v - m) ** 2 for v in values) / (n - 1)) if n > 1 else float("nan")
    return m, (m - 1.96 * sd / math.sqrt(n), m + 1.96 * sd / math.sqrt(n))


def evaluate(weights: bytes, opponent: str = "heuristic-v2", pairs: int = 200, seed: int = 930_000_000,
             sims: int = 128, processes: Optional[int] = None) -> Dict[str, object]:
    t0 = time.perf_counter()
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes or mp.cpu_count(), initializer=_init, initargs=(bytes(weights),)) as pool:
        rows = pool.map(_pair, [(seed + i, opponent, sims) for i in range(pairs)], chunksize=4)
    games = [g for r in rows for g in r["games"]]
    wins = sum(g[0] == 1 for g in games)
    losses = sum(g[0] == -1 for g in games)
    draws = sum(g[0] == 0 for g in games)
    paired_outcome = [(r["games"][0][0] + r["games"][1][0]) / 2 for r in rows]
    paired_margin = [(r["games"][0][1] + r["games"][1][1]) / 2 for r in rows]
    mo, mo_ci = _ci(paired_outcome)
    mm, mm_ci = _ci(paired_margin)
    return {
        "opponent": opponent, "pairs": pairs, "games": len(games), "seed": seed, "sims": sims,
        "wins": wins, "draws": draws, "losses": losses, "win_rate": (wins + 0.5 * draws) / len(games),
        "mean_outcome": mo, "outcome_ci95": mo_ci, "mean_score_difference": mm, "score_difference_ci95": mm_ci,
        "mean_score": sum(g[2] for g in games) / len(games), "opponent_mean_score": sum(g[3] for g in games) / len(games),
        "elapsed_seconds": time.perf_counter() - t0,
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", default=str(DEFAULT_WEIGHTS), help="AZN1 weights (default: bundled alphazero-v1)")
    p.add_argument("--opponent", default="heuristic-v2", choices=("heuristic-v2", "heuristic", "random"))
    p.add_argument("--pairs", type=int, default=400)
    p.add_argument("--seed", type=int, default=930_000_000)
    p.add_argument("--sims", type=int, default=1024)
    p.add_argument("--processes", type=int, default=None)
    p.add_argument("--out", help="also write the result JSON here")
    a = p.parse_args(argv)
    res = evaluate(open(a.weights, "rb").read(), a.opponent, a.pairs, a.seed, a.sims, a.processes)
    print(json.dumps(res, indent=2))
    if a.out:
        from pathlib import Path
        Path(a.out).write_text(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
