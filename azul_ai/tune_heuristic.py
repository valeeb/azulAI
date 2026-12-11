"""CPU-only, resumable weight tuning for the public-information heuristic."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from dataclasses import asdict, fields
from pathlib import Path
from typing import Callable, Dict, Optional, Sequence, Tuple

from .agents import HeuristicAgent
from .evaluation import MatchupSummary, evaluate_matchup
from .heuristic_v2 import HeuristicWeights, StrategicHeuristicAgent, load_weights


# These seed ranges are intentionally disjoint from tuning and final evaluation.
TRAIN_SEEDS = 300000000
VALIDATION_SEEDS = 600000000
SELECTION_SEEDS = 900000000


def _atomic_json(path: str, data: object) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(str(temporary), str(destination))


def _factory(weights: HeuristicWeights):
    return lambda seed: StrategicHeuristicAgent(seed=seed, weights=weights)


def _checkpoint_factory(path: Optional[str]):
    if not path:
        return None
    try:
        from .training import PolicyAgent, load_policy_checkpoint, torch
        if torch is None:
            raise RuntimeError("PyTorch is unavailable")
        torch.set_num_threads(1)
        model, _ = load_policy_checkpoint(path, device="cpu")
        return lambda seed: PolicyAgent(model, deterministic=True, device="cpu")
    except (ImportError, OSError, RuntimeError, ValueError, KeyError) as error:
        print(json.dumps({"event": "checkpoint_opponent_unavailable", "reason": str(error)}), flush=True)
        return None


def _evaluate(weights: HeuristicWeights, opponent: Callable, pairs: int, seed: int) -> MatchupSummary:
    return evaluate_matchup(_factory(weights), opponent, paired_seeds=pairs, seed=seed)


def _outcome(summary: MatchupSummary) -> float:
    if summary.truncations or summary.mean_outcome is None:
        raise RuntimeError("a tuning matchup truncated or produced no outcome")
    return summary.mean_outcome


def _mutate(incumbent: HeuristicWeights, iteration: int, seed: int) -> HeuristicWeights:
    rng = random.Random(seed + iteration * 982451653)
    defaults = HeuristicWeights()
    base = asdict(defaults if iteration % 13 == 0 else incumbent)
    names = [item.name for item in fields(HeuristicWeights)]
    # Keep exploration alive while slowly refining near good candidates.
    spread = max(0.12, 0.9 / math.sqrt(1.0 + iteration / 50.0))
    changed = rng.sample(names, rng.randint(2, min(7, len(names))))
    for name in changed:
        upper = 2.0 if name == "reply" else 5.0
        base[name] = round(max(0.0, min(upper, base[name] + rng.gauss(0.0, spread))), 6)
    return HeuristicWeights(**base)


def _initial_state(seed: int) -> Dict[str, object]:
    defaults = asdict(HeuristicWeights())
    return {
        "format_version": 1,
        "seed": seed,
        "iteration": 0,
        "accepted": 0,
        "incumbent": defaults,
        "initial": defaults,
        "archive": [defaults],
        "total_games": 0,
        "elapsed_training_seconds": 0.0,
    }


def _load_state(path: str, seed: int) -> Dict[str, object]:
    if not Path(path).exists():
        return _initial_state(seed)
    state = json.loads(Path(path).read_text(encoding="utf-8"))
    if state.get("format_version") != 1 or state.get("seed") != seed:
        raise ValueError("tuning state has a different format or seed")
    HeuristicWeights(**state["incumbent"])
    return state


def _save(state_path: str, best_path: str, state: Dict[str, object]) -> None:
    _atomic_json(state_path, state)
    _atomic_json(best_path, {"weights": state["incumbent"], "iteration": state["iteration"],
                             "accepted": state["accepted"]})


def train(state_path: str, best_path: str, seconds: float, seed: int,
          checkpoint: Optional[str] = None) -> Dict[str, object]:
    if seconds <= 0:
        raise ValueError("seconds must be positive")
    state = _load_state(state_path, seed)
    checkpoint_opponent = _checkpoint_factory(checkpoint)
    deadline = time.monotonic() + seconds
    started = time.monotonic()
    _save(state_path, best_path, state)
    print(json.dumps({"event": "start", "iteration": state["iteration"],
                      "seconds": seconds, "checkpoint_opponent": checkpoint_opponent is not None}), flush=True)
    while time.monotonic() < deadline:
        iteration = int(state["iteration"])
        incumbent = HeuristicWeights(**state["incumbent"])
        candidate = _mutate(incumbent, iteration, seed)
        archive = state["archive"]
        archive_weights = HeuristicWeights(**archive[iteration % len(archive)])
        base_seed = TRAIN_SEEDS + iteration * 1000
        scenarios = [
            (0.65, lambda agent_seed: HeuristicAgent(seed=agent_seed), 24, 0),
            (0.20 if checkpoint_opponent else 0.35, _factory(archive_weights), 8, 100),
        ]
        if checkpoint_opponent is not None:
            scenarios.append((0.15, checkpoint_opponent, 5, 200))
        delta = 0.0
        games = 0
        for weight, opponent, pairs, offset in scenarios:
            candidate_result = _evaluate(candidate, opponent, pairs, base_seed + offset)
            incumbent_result = _evaluate(incumbent, opponent, pairs, base_seed + offset)
            delta += weight * (_outcome(candidate_result) - _outcome(incumbent_result))
            games += candidate_result.games_played + incumbent_result.games_played
        duel = _evaluate(candidate, _factory(incumbent), 8, base_seed + 300)
        games += duel.games_played
        preliminary = 0.8 * delta + 0.2 * _outcome(duel)
        accepted = False
        validation = None
        if preliminary > 0.015 and _outcome(duel) > -0.25:
            validation_seed = VALIDATION_SEEDS + iteration * 1000
            candidate_baseline = _evaluate(candidate, lambda s: HeuristicAgent(seed=s), 64, validation_seed)
            incumbent_baseline = _evaluate(incumbent, lambda s: HeuristicAgent(seed=s), 64, validation_seed)
            direct = _evaluate(candidate, _factory(incumbent), 48, validation_seed + 200)
            games += candidate_baseline.games_played + incumbent_baseline.games_played + direct.games_played
            baseline_delta = _outcome(candidate_baseline) - _outcome(incumbent_baseline)
            direct_outcome = _outcome(direct)
            accepted = baseline_delta >= -0.04 and 0.65 * baseline_delta + 0.35 * direct_outcome > 0.01
            validation = {"baseline_delta": baseline_delta, "direct_outcome": direct_outcome}
        state["total_games"] = int(state["total_games"]) + games
        state["iteration"] = iteration + 1
        if accepted:
            state["archive"] = (list(archive) + [asdict(incumbent)])[-8:]
            state["incumbent"] = asdict(candidate)
            state["accepted"] = int(state["accepted"]) + 1
        state["elapsed_training_seconds"] = float(state["elapsed_training_seconds"]) + (time.monotonic() - started)
        started = time.monotonic()
        _save(state_path, best_path, state)
        if accepted or iteration % 10 == 0:
            print(json.dumps({"event": "iteration", "iteration": iteration,
                              "games": state["total_games"], "accepted": accepted,
                              "preliminary": preliminary, "validation": validation,
                              "seconds_remaining": max(0, deadline - time.monotonic())}), flush=True)
    print(json.dumps({"event": "finished", "iteration": state["iteration"],
                      "games": state["total_games"], "accepted": state["accepted"]}), flush=True)
    return state


def select(state_path: str, selected_path: str, report_path: str, pairs: int) -> None:
    if pairs < 2:
        raise ValueError("selection requires at least two paired seeds")
    state = json.loads(Path(state_path).read_text(encoding="utf-8"))
    initial = HeuristicWeights(**state["initial"])
    candidate = HeuristicWeights(**state["incumbent"])
    initial_vs_baseline = _evaluate(initial, lambda s: HeuristicAgent(seed=s), pairs, SELECTION_SEEDS)
    candidate_vs_baseline = _evaluate(candidate, lambda s: HeuristicAgent(seed=s), pairs, SELECTION_SEEDS)
    candidate_vs_initial = _evaluate(candidate, _factory(initial), pairs, SELECTION_SEEDS + 100000)
    _outcome(initial_vs_baseline)
    _outcome(candidate_vs_baseline)
    _outcome(candidate_vs_initial)
    # Select before looking at final seeds. Require a direct edge, without
    # allowing an apparent drop of more than two percentage points vs v1.
    choose_candidate = (candidate != initial and candidate_vs_initial.mean_outcome > 0.0
                        and candidate_vs_baseline.mean_outcome >= initial_vs_baseline.mean_outcome - 0.04)
    chosen = candidate if choose_candidate else initial
    report = {"selected": "tuned" if choose_candidate else "initial",
              "selection_seed": SELECTION_SEEDS,
              "pairs_per_matchup": pairs,
              "initial_vs_baseline": asdict(initial_vs_baseline),
              "candidate_vs_baseline": asdict(candidate_vs_baseline),
              "candidate_vs_initial": asdict(candidate_vs_initial)}
    _atomic_json(selected_path, {"weights": asdict(chosen), "selection": report["selected"]})
    _atomic_json(report_path, report)
    print(json.dumps(report, indent=2), flush=True)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    tune = sub.add_parser("train")
    tune.add_argument("--state", required=True)
    tune.add_argument("--best", required=True)
    tune.add_argument("--seconds", type=float, required=True)
    tune.add_argument("--seed", type=int, default=20261211)
    tune.add_argument("--checkpoint")
    selection = sub.add_parser("select")
    selection.add_argument("--state", required=True)
    selection.add_argument("--selected", required=True)
    selection.add_argument("--report", required=True)
    selection.add_argument("--pairs", type=int, default=200)
    args = parser.parse_args(argv)
    if args.command == "train":
        train(args.state, args.best, args.seconds, args.seed, args.checkpoint)
    else:
        select(args.state, args.selected, args.report, args.pairs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
