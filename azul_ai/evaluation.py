"""Seeded game execution, replay files, and paired baseline evaluation."""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

from .agents import Agent, observe_transition
from .game import Action, GameResult, GameState, legal_actions, new_game, step


@dataclass(frozen=True)
class GameRecord:
    seed: int
    starting_player: int
    actions: Tuple[Action, ...]
    final_scores: Tuple[int, int]
    result: Optional[GameResult]
    truncated: bool
    final_state: GameState


@dataclass(frozen=True)
class MatchupSummary:
    paired_seeds: int
    games_played: int
    elapsed_seconds: float
    games_per_second: float
    wins: int
    draws: int
    losses: int
    truncations: int
    mean_outcome: Optional[float]
    outcome_ci95: Optional[Tuple[float, float]]
    mean_score_difference: Optional[float]
    score_difference_ci95: Optional[Tuple[float, float]]


def play_game(
    agent0: Agent,
    agent1: Agent,
    seed: int,
    starting_player: int = 0,
    max_actions: int = 1000,
) -> GameRecord:
    """Play one seeded game; preserve watchdog hits as truncations."""
    if max_actions < 1:
        raise ValueError("max_actions must be positive")
    state = new_game(seed=seed, starting_player=starting_player)
    agents = (agent0, agent1)
    actions: List[Action] = []
    while not state.game_over and len(actions) < max_actions:
        available = legal_actions(state)
        if not available:
            raise RuntimeError("nonterminal state has no legal actions")
        action = agents[state.current_player].select_action(state, available)
        if action not in available:
            raise ValueError("agent returned an action that is not legal")
        actions.append(action)
        transition = step(state, action)
        observe_transition(agents[0], state, transition)
        if agents[1] is not agents[0]:
            observe_transition(agents[1], state, transition)
        state = transition.state
    return GameRecord(
        seed=seed,
        starting_player=starting_player,
        actions=tuple(actions),
        final_scores=state.scores,
        result=state.result,
        truncated=not state.game_over,
        final_state=state,
    )


def _mean_and_ci(values: Sequence[float]) -> Tuple[Optional[float], Optional[Tuple[float, float]]]:
    if not values:
        return None, None
    mean = sum(values) / len(values)
    if len(values) < 2:
        return mean, None
    variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    half_width = 1.96 * math.sqrt(variance / len(values))
    return mean, (mean - half_width, mean + half_width)


def evaluate_matchup(
    agent_a_factory: Callable[[int], Agent],
    agent_b_factory: Callable[[int], Agent],
    paired_seeds: int = 10,
    seed: int = 0,
    max_actions: int = 1000,
) -> MatchupSummary:
    """Evaluate both seat assignments for every tile seed.

    Each factory receives a distinct deterministic seed for its agent's own
    random choices. Tile seeds are held constant across the two seat swaps.
    """
    if paired_seeds < 1:
        raise ValueError("paired_seeds must be positive")
    wins = draws = losses = truncations = games_played = 0
    paired_outcomes = []
    paired_score_differences = []
    evaluation_started_at = time.perf_counter()

    for pair_index in range(paired_seeds):
        game_seed = seed + pair_index
        first = play_game(
            agent_a_factory(game_seed * 4 + 0),
            agent_b_factory(game_seed * 4 + 1),
            seed=game_seed,
            starting_player=0,
            max_actions=max_actions,
        )
        second = play_game(
            agent_b_factory(game_seed * 4 + 2),
            agent_a_factory(game_seed * 4 + 3),
            seed=game_seed,
            starting_player=0,
            max_actions=max_actions,
        )
        outcomes = []
        score_differences = []
        for record, a_seat in ((first, 0), (second, 1)):
            games_played += 1
            if record.truncated or record.result is None:
                truncations += 1
                continue
            outcome = record.result.outcome(a_seat)
            outcomes.append(outcome)
            score_differences.append(
                record.final_scores[a_seat] - record.final_scores[1 - a_seat]
            )
            if outcome > 0:
                wins += 1
            elif outcome < 0:
                losses += 1
            else:
                draws += 1
        if len(outcomes) == 2:
            paired_outcomes.append(sum(outcomes) / 2.0)
            paired_score_differences.append(sum(score_differences) / 2.0)

    mean_outcome, outcome_ci = _mean_and_ci(paired_outcomes)
    mean_score_difference, score_ci = _mean_and_ci(paired_score_differences)
    elapsed_seconds = time.perf_counter() - evaluation_started_at
    return MatchupSummary(
        paired_seeds=paired_seeds,
        games_played=games_played,
        elapsed_seconds=elapsed_seconds,
        games_per_second=games_played / max(elapsed_seconds, 1e-12),
        wins=wins,
        draws=draws,
        losses=losses,
        truncations=truncations,
        mean_outcome=mean_outcome,
        outcome_ci95=outcome_ci,
        mean_score_difference=mean_score_difference,
        score_difference_ci95=score_ci,
    )


def save_replay(
    path: str,
    seed: int,
    starting_player: int,
    actions: Sequence[Action],
) -> None:
    """Write a compact seed-and-actions replay as JSON."""
    replay = {
        "seed": seed,
        "starting_player": starting_player,
        "actions": [
            {
                "source": action.source,
                "color": action.color,
                "destination": action.destination,
            }
            for action in actions
        ],
    }
    Path(path).write_text(json.dumps(replay, indent=2) + "\n", encoding="utf-8")


def load_replay(path: str) -> Tuple[int, int, Tuple[Action, ...]]:
    """Read a replay JSON file and return its seed, starter and actions."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    actions = tuple(
        Action(
            source=int(item["source"]),
            color=int(item["color"]),
            destination=int(item["destination"]),
        )
        for item in data["actions"]
    )
    return int(data["seed"]), int(data.get("starting_player", 0)), actions


def replay_file(path: str) -> GameState:
    """Replay a JSON record to its final state, validating every action."""
    from .game import replay_actions

    seed, starting_player, actions = load_replay(path)
    return replay_actions(seed, actions, starting_player=starting_player)
