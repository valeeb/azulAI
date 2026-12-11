"""Random and lightweight heuristic players for the Azul rules engine."""

from __future__ import annotations

import random
from typing import Dict, Optional, Protocol, Sequence, Tuple

from .game import (
    EMPTY,
    FLOOR_DESTINATION,
    FLOOR_PENALTIES,
    GameState,
    StepResult,
    Action,
    legal_actions,
    placement_score,
)


class Agent(Protocol):
    """Minimal interface implemented by game-playing agents."""

    def select_action(
        self, state: GameState, actions: Sequence[Action]
    ) -> Action:
        ...


class RandomAgent:
    """Choose a uniformly random legal action using a local seeded RNG."""

    def __init__(self, seed: int = 0) -> None:
        self.rng = random.Random(seed)

    def select_action(
        self, state: GameState, actions: Sequence[Action]
    ) -> Action:
        del state
        if not actions:
            raise ValueError("no legal actions are available")
        return self.rng.choice(tuple(actions))


class HeuristicAgent:
    """A simple placement-first baseline with floor and opponent-help costs."""

    def __init__(self, seed: int = 0) -> None:
        self.rng = random.Random(seed)

    def select_action(
        self, state: GameState, actions: Sequence[Action]
    ) -> Action:
        if not actions:
            raise ValueError("no legal actions are available")
        best_score = None
        best_actions = []
        opponent_help: Dict[Tuple[int, int], int] = {}
        for action in actions:
            value = self._action_value(state, action, opponent_help)
            if best_score is None or value > best_score + 1e-9:
                best_score = value
                best_actions = [action]
            elif abs(value - best_score) <= 1e-9:
                best_actions.append(action)
        return self.rng.choice(best_actions)

    def _action_value(
        self, state: GameState, action: Action,
        opponent_help: Optional[Dict[Tuple[int, int], int]] = None,
    ) -> float:
        player_index = state.current_player
        player = state.players[player_index]
        opponent = state.players[1 - player_index]
        source = (
            state.center if action.source == 5 else state.factories[action.source]
        )
        picked = source[action.color]
        marker_taken = action.source == 5 and state.first_player_marker_in_center
        floor_before = min(
            len(FLOOR_PENALTIES),
            len(player.floor_tiles) + int(player.marker_on_floor),
        )
        floor_added_by_marker = int(marker_taken)

        if action.destination == FLOOR_DESTINATION:
            placed = 0
            overflow = picked
            value = 0.0
        else:
            line = player.pattern_lines[action.destination]
            capacity = action.destination + 1
            room = capacity - len(line)
            placed = min(room, picked)
            overflow = picked - placed
            after_count = len(line) + placed
            completion_fraction = float(after_count) / capacity
            value = 1.15 * placed + 0.35 * completion_fraction
            if after_count == capacity:
                wall = [list(row) for row in player.wall]
                completed = []
                for row_index, existing_line in enumerate(player.pattern_lines):
                    candidate_line = existing_line
                    if row_index == action.destination:
                        candidate_line = line + (action.color,) * placed
                    if len(candidate_line) == row_index + 1:
                        color = candidate_line[0]
                        column = (color + row_index) % 5
                        points = placement_score(
                            tuple(tuple(row) for row in wall), row_index, column
                        )
                        wall[row_index][column] = color
                        completed.append(points)
                value += 1.0 + sum(completed) * 0.65
                value += 0.8 if player.wall[action.destination].count(EMPTY) == 1 else 0.0

        floor_after = min(
            len(FLOOR_PENALTIES),
            floor_before + floor_added_by_marker + overflow,
        )
        floor_cost = sum(FLOOR_PENALTIES[floor_before:floor_after]) * -1
        value -= 1.35 * floor_cost
        if marker_taken:
            value += 0.25

        if action.source != 5:
            key = (action.source, action.color)
            if opponent_help is not None and key in opponent_help:
                useful_for_opponent = opponent_help[key]
            else:
                leftovers = state.factories[action.source]
                useful_for_opponent = 0
                for color, count in enumerate(leftovers):
                    if color == action.color or not count:
                        continue
                    for row, line in enumerate(opponent.pattern_lines):
                        can_use = (
                            len(line) < row + 1
                            and (not line or line[0] == color)
                            and opponent.wall[row][(color + row) % 5] == EMPTY
                        )
                        if can_use:
                            useful_for_opponent += count
                            break
                if opponent_help is not None:
                    opponent_help[key] = useful_for_opponent
            value -= 0.10 * useful_for_opponent
        return value


def observe_transition(agent: Agent, before: GameState, result: StepResult) -> None:
    """Deliver a public move event to agents that maintain history."""
    observer = getattr(agent, "observe_transition", None)
    if observer is not None:
        observer(before, result)


def choose_action(agent: Agent, state: GameState) -> Action:
    """Ask an agent to choose from the engine's current legal actions."""
    actions = legal_actions(state)
    if not actions:
        raise ValueError("no legal actions are available")
    action = agent.select_action(state, actions)
    if action not in actions:
        raise ValueError("agent returned an action that is not legal")
    return action
