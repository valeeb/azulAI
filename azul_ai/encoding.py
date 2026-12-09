"""Stable fixed-size observation and action encodings for learned agents."""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

from .game import (
    Action,
    CENTER_SOURCE,
    EMPTY,
    FLOOR_DESTINATION,
    GameState,
    legal_actions,
)


NUM_SOURCES = 6
NUM_COLORS = 5
NUM_DESTINATIONS = 6
ACTION_SIZE = NUM_SOURCES * NUM_COLORS * NUM_DESTINATIONS
FEATURE_SIZE = 421
_COLOR_FEATURES = tuple(
    tuple(1.0 if category == index else 0.0 for index in range(6))
    for category in range(6)
)


def action_to_index(action: Action) -> int:
    """Map a source/color/destination triple to one of 180 stable slots."""
    return (
        action.source * NUM_COLORS + action.color
    ) * NUM_DESTINATIONS + action.destination


def index_to_action(index: int) -> Action:
    """Invert action_to_index."""
    if index < 0 or index >= ACTION_SIZE:
        raise ValueError("action index must be in the range 0-179")
    source_color, destination = divmod(index, NUM_DESTINATIONS)
    source, color = divmod(source_color, NUM_COLORS)
    return Action(source, color, destination)


def encode_observation(state: GameState, player: int) -> Tuple[float, ...]:
    """Encode visible state from one player's perspective, hiding draw order."""
    if player not in (0, 1):
        raise ValueError("player must be 0 or 1")
    values: List[float] = []
    for player_index in (player, 1 - player):
        board = state.players[player_index]
        for row in board.wall:
            for color in row:
                category = 0 if color == EMPTY else color + 1
                values.extend(_COLOR_FEATURES[category])
        for row_index, line in enumerate(board.pattern_lines):
            category = 0 if not line else line[0] + 1
            values.extend(_COLOR_FEATURES[category])
            values.append(float(len(line)) / float(row_index + 1))
        floor_counts = [0] * NUM_COLORS
        for color in board.floor_tiles:
            floor_counts[color] += 1
        values.extend(float(count) / 7.0 for count in floor_counts)
        values.append(float(board.marker_on_floor))
        values.append(
            min(7, len(board.floor_tiles) + int(board.marker_on_floor)) / 7.0
        )

    values.extend(float(state.players[p].score) / 150.0 for p in (player, 1 - player))
    for factory in state.factories:
        values.extend(float(count) / 4.0 for count in factory)
    values.extend(float(count) / 20.0 for count in state.center)
    values.append(float(state.first_player_marker_in_center))
    values.append(float(state.starting_player == player))
    values.append(float(state.current_player == player))
    values.append(min(state.round_number, 50) / 50.0)
    values.append((len(state.bag) + len(state.discard)) / 100.0)

    if len(values) != FEATURE_SIZE:
        raise AssertionError(
            "observation feature count changed: expected {}, got {}".format(
                FEATURE_SIZE, len(values)
            )
        )
    return tuple(values)


def legal_action_mask(
    state: GameState, actions: Optional[Sequence[Action]] = None
) -> Tuple[bool, ...]:
    """Return a boolean mask aligned to the fixed 180-slot action space."""
    mask = [False] * ACTION_SIZE
    for action in actions if actions is not None else legal_actions(state):
        mask[action_to_index(action)] = True
    return tuple(mask)
