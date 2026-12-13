"""Outcome-driven policy search starting from heuristic-v2.

This lightweight trainer uses game outcomes as reinforcement signals to tune
the v2 action-value weights and its bounded reply search. It requires no ML
framework and keeps training/evaluation seeds separate.
"""

from __future__ import annotations

import json
import math
import os
import random
import time
from dataclasses import asdict, fields
from pathlib import Path
from typing import Callable, Dict, Optional

from .agents import HeuristicAgent
from .evaluation import MatchupSummary, evaluate_matchup
from .heuristic_v2 import HeuristicWeights, StrategicHeuristicAgent


TRAIN_SEEDS = 300000000
VALIDATION_SEEDS = 600000000


def _atomic_json(path: str, payload: object) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(str(temporary), str(destination))


def _default_genome() -> Dict[str, object]:
    return {
        "weights": asdict(HeuristicWeights()),
        # A broader late-round reply search is the warm start. The action
        # preferences themselves are copied directly from heuristic-v2.
        "search": {"tiles": 15, "depth": 9, "width": 3, "model_opponent": True},
    }


def _normalize_genome(genome: Dict[str, object]) -> Dict[str, object]:
    raw_weights = genome.get("weights")
    raw_search = genome.get("search")
    if not isinstance(raw_weights, dict) or not isinstance(raw_search, dict):
        raise ValueError("policy genome must contain weights and search objects")
    allowed_weights = {field.name for field in fields(HeuristicWeights)}
    if set(raw_weights) != allowed_weights:
        raise ValueError("policy genome has an incomplete heuristic weight set")
    weights = {}
    for name, value in raw_weights.items():
        number = float(value)
        maximum = 1.5 if name == "reply" else 5.0
        if not math.isfinite(number) or not 0.0 <= number <= maximum:
            raise ValueError("weight {} is outside the training bounds".format(name))
        weights[name] = number
    model_opponent = raw_search.get("model_opponent", False)
    if not isinstance(model_opponent, bool):
        raise ValueError("search model_opponent must be a boolean")
    search = {
        "tiles": int(raw_search["tiles"]),
        "depth": int(raw_search["depth"]),
        "width": int(raw_search["width"]),
        "model_opponent": model_opponent,
    }
    if not 7 <= search["tiles"] <= 15:
        raise ValueError("search tiles must be between 7 and 15")
    if not 3 <= search["depth"] <= 10:
        raise ValueError("search depth must be between 3 and 10")
    if not 2 <= search["width"] <= 3:
        raise ValueError("search width must be 2 or 3")
    return {"weights": weights, "search": search}


def _factory(genome: Dict[str, object]):
    normalized = _normalize_genome(genome)
    weights = HeuristicWeights(**normalized["weights"])
    search = normalized["search"]
    return lambda seed: StrategicHeuristicAgent(
        seed=seed,
        weights=weights,
        search_tiles=search["tiles"],
        search_depth=search["depth"],
        search_width=search["width"],
        model_opponent=search["model_opponent"],
    )


def _baseline_factory(seed: int):
    return StrategicHeuristicAgent(seed=seed)


def _score(summary: MatchupSummary) -> float:
    if summary.truncations or summary.mean_outcome is None:
        raise RuntimeError("policy-search matchup truncated or had no completed games")
    return summary.mean_outcome


def _mutate(incumbent: Dict[str, object], iteration: int, seed: int) -> Dict[str, object]:
    rng = random.Random(seed + iteration * 982451653)
    genome = _normalize_genome(incumbent)
    weights = dict(genome["weights"])
    search = dict(genome["search"])
    names = list(weights)
    spread = max(0.08, 0.75 / math.sqrt(1.0 + iteration / 30.0))
    for name in rng.sample(names, rng.randint(1, 4)):
        maximum = 1.5 if name == "reply" else 5.0
        weights[name] = round(max(0.0, min(maximum, weights[name] + rng.gauss(0.0, spread))), 5)

    if rng.random() < 0.45:
        key = rng.choice(("tiles", "depth", "width"))
        choices = {
            "tiles": (10, 11, 12, 13, 14, 15),
            "depth": (8, 9, 10),
            "width": (2, 3),
        }
        alternatives = tuple(value for value in choices[key] if value != search[key])
        search[key] = rng.choice(alternatives)
    if rng.random() < 0.02:
        search["model_opponent"] = not search["model_opponent"]
    if rng.random() < 0.10:
        # Keep a little exploration near the documented v2 starting point.
        defaults = asdict(HeuristicWeights())
        for name in rng.sample(names, rng.randint(1, 3)):
            weights[name] = defaults[name]
    return _normalize_genome({"weights": weights, "search": search})


def _initial_state(seed: int) -> Dict[str, object]:
    default = _normalize_genome(_default_genome())
    return {
        "format_version": 1,
        "seed": seed,
        "iteration": 0,
        "accepted": 0,
        "incumbent": default,
        "archive": [default, _normalize_genome({
            "weights": asdict(HeuristicWeights()),
            "search": {"tiles": 7, "depth": 3, "width": 2, "model_opponent": False},
        })],
        "best_validation_win_rate": 0.0,
        "best_validation_iteration": 0,
        "best_validation_genome": default,
        "total_games": 0,
    }


def _load_state(path: str, seed: int) -> Dict[str, object]:
    if not Path(path).exists():
        return _initial_state(seed)
    state = json.loads(Path(path).read_text(encoding="utf-8"))
    if state.get("format_version") != 1 or state.get("seed") != seed:
        raise ValueError("RL policy-search state has a different format or seed")
    state["incumbent"] = _normalize_genome(state["incumbent"])
    state["archive"] = [_normalize_genome(genome) for genome in state.get("archive", [])]
    state["best_validation_genome"] = _normalize_genome(
        state.get("best_validation_genome", state["incumbent"])
    )
    state.setdefault("best_validation_win_rate", 0.0)
    state.setdefault("best_validation_iteration", int(state.get("iteration", 0)))
    return state


def _save(state_path: str, best_path: str, state: Dict[str, object]) -> None:
    _atomic_json(state_path, state)
    best_genome = _normalize_genome(
        state.get("best_validation_genome", state["incumbent"])
    )
    _atomic_json(best_path, {
        "format_version": 1,
        "algorithm": "outcome-driven heuristic-v2 policy search",
        "weights": best_genome["weights"],
        "search": best_genome["search"],
        "training": {
            "iteration": state["iteration"],
            "accepted": state["accepted"],
            "best_validation_win_rate": state["best_validation_win_rate"],
            "best_validation_iteration": state["best_validation_iteration"],
        },
    })


def train_policy_search(
    state_path: str,
    best_path: str,
    seconds: float = 600.0,
    seed: int = 20261212,
    paired_seeds: int = 6,
    target_win_rate: float = 0.8,
    progress_callback: Optional[Callable[[Dict[str, object]], None]] = None,
) -> Dict[str, object]:
    """Use paired game outcomes to tune weights/search against v2 and self-play.

    Each challenger is evaluated against the fixed heuristic-v2 opponent and
    an archived self-play opponent. A challenger replaces the incumbent only
    when its paired improvement clears a small noise margin. Every fifth
    iteration checks the incumbent on held-out seeds.
    """
    if seconds <= 0.0 or paired_seeds < 2:
        raise ValueError("seconds must be positive and paired_seeds at least 2")
    if not 0.5 <= target_win_rate <= 1.0:
        raise ValueError("target_win_rate must be between 0.5 and 1.0")

    state = _load_state(state_path, seed)
    started = time.monotonic()
    deadline = started + seconds
    _save(state_path, best_path, state)
    last_validation = None

    while time.monotonic() < deadline:
        iteration = int(state["iteration"])
        incumbent = _normalize_genome(state["incumbent"])
        candidate = _mutate(incumbent, iteration, seed)
        train_seed = TRAIN_SEEDS + iteration * 2000

        candidate_v2 = evaluate_matchup(
            _factory(candidate), _baseline_factory,
            paired_seeds=paired_seeds, seed=train_seed,
        )
        incumbent_v2 = evaluate_matchup(
            _factory(incumbent), _baseline_factory,
            paired_seeds=paired_seeds, seed=train_seed,
        )
        archive = state["archive"]
        self_opponent = _factory(archive[iteration % len(archive)]) if archive else _factory(incumbent)
        self_duel = evaluate_matchup(
            _factory(candidate), self_opponent,
            paired_seeds=max(2, paired_seeds // 2), seed=train_seed + 500,
        )
        delta_v2 = _score(candidate_v2) - _score(incumbent_v2)
        self_score = _score(self_duel)
        reinforcement_signal = 0.8 * delta_v2 + 0.2 * self_score
        accepted = (
            delta_v2 >= 0.0
            and reinforcement_signal > max(0.005, 0.025 / math.sqrt(1.0 + iteration / 20.0))
        )

        state["iteration"] = iteration + 1
        state["total_games"] = int(state["total_games"]) + (
            candidate_v2.games_played + incumbent_v2.games_played + self_duel.games_played
        )
        if accepted:
            state["archive"] = (list(archive) + [incumbent])[-6:]
            state["incumbent"] = candidate
            state["accepted"] = int(state["accepted"]) + 1

        event: Dict[str, object] = {
            "phase": "rl_policy_search",
            "iteration": state["iteration"],
            "accepted": accepted,
            "reinforcement_signal": reinforcement_signal,
            "candidate_vs_v2": {
                "wins": candidate_v2.wins,
                "draws": candidate_v2.draws,
                "losses": candidate_v2.losses,
                "mean_outcome": candidate_v2.mean_outcome,
            },
            "incumbent_vs_v2": {
                "wins": incumbent_v2.wins,
                "draws": incumbent_v2.draws,
                "losses": incumbent_v2.losses,
                "mean_outcome": incumbent_v2.mean_outcome,
            },
            "candidate_vs_self_play": self_duel.mean_outcome,
            "search": candidate["search"],
            "seconds_elapsed": time.monotonic() - started,
        }

        if state["iteration"] % 5 == 0:
            validation = evaluate_matchup(
                _factory(state["incumbent"]), _baseline_factory,
                paired_seeds=max(50, paired_seeds * 8),
                seed=VALIDATION_SEEDS + state["iteration"] * 100,
            )
            _score(validation)
            win_rate = validation.wins / max(1, validation.games_played - validation.truncations)
            last_validation = {
                "wins": validation.wins,
                "draws": validation.draws,
                "losses": validation.losses,
                "truncations": validation.truncations,
                "games_played": validation.games_played,
                "win_rate": win_rate,
                "mean_outcome": validation.mean_outcome,
                "outcome_ci95": validation.outcome_ci95,
                "search": state["incumbent"]["search"],
            }
            if win_rate > float(state["best_validation_win_rate"]):
                state["best_validation_win_rate"] = win_rate
                state["best_validation_iteration"] = state["iteration"]
                state["best_validation_genome"] = _normalize_genome(state["incumbent"])
            event["validation"] = last_validation
            if win_rate >= target_win_rate and validation.truncations == 0:
                state["target_reached"] = True

        _save(state_path, best_path, state)
        if progress_callback is not None:
            progress_callback(event)
        if state.get("target_reached"):
            break

    summary = {
        "iterations": state["iteration"],
        "accepted": state["accepted"],
        "games_simulated": state["total_games"],
        "elapsed_seconds": time.monotonic() - started,
        "best_validation_win_rate": state["best_validation_win_rate"],
        "target_reached": bool(state.get("target_reached")),
        "last_validation": last_validation,
        "best_path": best_path,
        "state_path": state_path,
        "policy": state["incumbent"],
    }
    return summary
