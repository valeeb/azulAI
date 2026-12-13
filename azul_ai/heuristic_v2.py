"""A tunable two-player Azul heuristic using only public information.

The simulator contains the shuffled bag and RNG state.  This agent never reads
those fields: the tracker derives supply counts from observed public moves and
round refills, and search stops when the current round ends.
"""

from __future__ import annotations

import json
import math
import random
import copy
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from .agents import HeuristicAgent
from .game import (
    Action,
    CENTER_SOURCE,
    EMPTY,
    FLOOR_DESTINATION,
    FLOOR_PENALTIES,
    GameState,
    NUM_COLORS,
    PATTERN_LINE_CAPACITIES,
    PlayerBoard,
    StepResult,
    TILES_PER_COLOR,
    legal_actions,
    placement_score,
    step,
)


@dataclass(frozen=True)
class HeuristicWeights:
    """Weights are deliberately small and bounded by the tuner."""

    center: float = 0.8
    adjacency: float = 0.45
    column: float = 0.55
    color_set: float = 0.45
    long_line_risk: float = 0.7
    supply: float = 0.45
    first_player: float = 1.25
    center_source: float = 0.2
    denial: float = 0.8
    endgame: float = 2.5
    incomplete_endgame: float = 0.9
    reply: float = 0.5


def load_weights(path: Optional[str] = None) -> HeuristicWeights:
    """Load a weights JSON file, or return the documented starting weights."""
    if path is None:
        return HeuristicWeights()
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("heuristic weights must be a JSON object")
    values = payload.get("weights", payload)
    if not isinstance(values, dict):
        raise ValueError("weights must be a JSON object")
    names = {field.name for field in fields(HeuristicWeights)}
    unknown = set(values) - names
    if unknown:
        raise ValueError("unknown heuristic weights: {}".format(", ".join(sorted(unknown))))
    result = {}
    for key, value in values.items():
        number = float(value)
        if not math.isfinite(number) or number < 0 or number > 10:
            raise ValueError("{} must be finite and between 0 and 10".format(key))
        result[key] = number
    return HeuristicWeights(**result)


def load_bot_config(path: Optional[str] = None) -> Tuple[HeuristicWeights, Dict[str, object]]:
    """Load policy weights and optional bounded-search settings.

    Weight-only JSON files remain supported. RL-tuned policy files may also
    include a ``search`` object with ``tiles``, ``depth`` and ``width``.
    """
    weights = load_weights(path)
    search = {"tiles": 7, "depth": 3, "width": 2, "model_opponent": False}
    if path is None:
        return weights, search
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    search_payload = payload.get("search", {}) if isinstance(payload, dict) else {}
    if not isinstance(search_payload, dict):
        raise ValueError("search settings must be a JSON object")
    bounds = {"tiles": (0, 20), "depth": (0, 12), "width": (1, 5)}
    for key, value in search_payload.items():
        if key == "model_opponent":
            if not isinstance(value, bool):
                raise ValueError("search.model_opponent must be a boolean")
            search[key] = value
            continue
        if key not in bounds:
            raise ValueError("unknown search setting: {}".format(key))
        number = int(value)
        minimum, maximum = bounds[key]
        if number != value or number < minimum or number > maximum:
            raise ValueError("search.{} must be an integer from {} to {}".format(key, minimum, maximum))
        search[key] = number
    return weights, search


def save_weights(path: str, weights: HeuristicWeights) -> None:
    Path(path).write_text(json.dumps({"weights": asdict(weights)}, indent=2) + "\n", encoding="utf-8")


def _visible_color_counts(state: GameState) -> List[int]:
    counts = [0] * NUM_COLORS
    for source in state.factories + (state.center,):
        for color, count in enumerate(source):
            counts[color] += count
    for player in state.players:
        for row in player.wall:
            for color in row:
                if color != EMPTY:
                    counts[color] += 1
        for line in player.pattern_lines:
            for color in line:
                counts[color] += 1
        for color in player.floor_tiles:
            counts[color] += 1
    return counts


class PublicTileTracker:
    """Count bag/discard colors from public events, without reading either pile.

    A fresh game has no discard, so visible tiles determine the bag counts.
    After each round the tracker adds publicly discarded tiles and subtracts
    the exposed factory refill.  It falls back to unseen totals when attached
    to a game without its complete history.
    """

    def __init__(self) -> None:
        self.bag: Optional[List[int]] = None
        self.discard: Optional[List[int]] = None
        self.expected_actions: Optional[int] = None
        self.initialized = False

    def initialize(self, state: GameState) -> None:
        if self.initialized:
            return
        self.initialized = True
        blank_boards = all(
            board.score == 0
            and all(tile == EMPTY for row in board.wall for tile in row)
            and not any(board.pattern_lines)
            and not board.floor_tiles
            and not board.marker_on_floor
            for board in state.players
        )
        if state.total_actions == 0 and state.round_number == 1 and blank_boards:
            visible = _visible_color_counts(state)
            inferred = [TILES_PER_COLOR - count for count in visible]
            if all(count >= 0 for count in inferred):
                self.bag = inferred
                self.discard = [0] * NUM_COLORS
                self.expected_actions = 0

    def observe_transition(self, before: GameState, result: StepResult) -> None:
        self.initialize(before)
        if self.bag is None or self.discard is None:
            return
        if self.expected_actions != before.total_actions:
            self.bag = None
            self.discard = None
            return
        action = result.action
        event = result.turn_event
        self.discard[action.color] += event.discarded_overflow
        if result.round_result is not None:
            for board in before.players:
                for color in board.floor_tiles:
                    self.discard[color] += 1
            self.discard[action.color] += event.placed_on_floor
            for player_index, rows in enumerate(result.round_result.completed_pattern_lines):
                for row in rows:
                    if player_index == event.player and row == action.destination:
                        color = action.color
                    else:
                        color = before.players[player_index].pattern_lines[row][0]
                    self.discard[color] += row  # all but the tile moved to the wall
            if not result.round_result.game_ended:
                drawn = [
                    sum(factory[color] for factory in result.state.factories)
                    for color in range(NUM_COLORS)
                ]
                if sum(self.bag) < sum(drawn):
                    self.bag = [
                        self.bag[color] + self.discard[color] - drawn[color]
                        for color in range(NUM_COLORS)
                    ]
                    self.discard = [0] * NUM_COLORS
                else:
                    self.bag = [self.bag[color] - drawn[color] for color in range(NUM_COLORS)]
                if any(count < 0 for count in self.bag):
                    self.bag = None
                    self.discard = None
                    self.expected_actions = None
                    return
        self.expected_actions = result.state.total_actions

    def expected_next_refill(self, state: GameState, color: int) -> float:
        """Expected color count in the next 20-tile refill, given public history."""
        self.initialize(state)
        if self.bag is None or self.discard is None:
            unseen = max(0, TILES_PER_COLOR - _visible_color_counts(state)[color])
            return min(4.0, unseen / 5.0)
        bag_size = sum(self.bag)
        from_bag = min(20, bag_size)
        expected = from_bag * self.bag[color] / bag_size if bag_size else 0.0
        discard_size = sum(self.discard)
        # Completed pattern lines and floor tiles have not yet entered the lid;
        # counting only already observed discards is a conservative estimate.
        from_discard = min(20 - from_bag, discard_size)
        if discard_size:
            expected += from_discard * self.discard[color] / discard_size
        return expected


def _projected_score(board: PlayerBoard, action: Optional[Action] = None,
                     picked: int = 0, marker: bool = False) -> Tuple[int, bool]:
    """Score all currently completed lines and bonuses, without future draws."""
    lines = [list(line) for line in board.pattern_lines]
    floor_count = len(board.floor_tiles) + int(board.marker_on_floor) + int(marker)
    if action is not None:
        if action.destination == FLOOR_DESTINATION:
            floor_count += picked
        else:
            row = action.destination
            placed = min(picked, row + 1 - len(lines[row]))
            lines[row].extend([action.color] * placed)
            floor_count += picked - placed
    wall = [list(row) for row in board.wall]
    score = board.score
    for row, line in enumerate(lines):
        if len(line) == row + 1:
            color = line[0]
            column = (color + row) % NUM_COLORS
            score += placement_score(tuple(tuple(cells) for cells in wall), row, column)
            wall[row][column] = color
    score = max(0, score + sum(FLOOR_PENALTIES[:min(floor_count, len(FLOOR_PENALTIES))]))
    rows = sum(all(tile != EMPTY for tile in row) for row in wall)
    columns = sum(all(wall[row][column] != EMPTY for row in range(NUM_COLORS))
                  for column in range(NUM_COLORS))
    colors = [sum(tile == color for row in wall for tile in row) for color in range(NUM_COLORS)]
    score += 2 * rows + 7 * columns + 10 * sum(count == NUM_COLORS for count in colors)
    return score, rows > 0


class StrategicHeuristicAgent:
    """A placement heuristic with public tile tracking and bounded reply search."""

    def __init__(self, seed: int = 0, weights: Optional[HeuristicWeights] = None,
                 search_tiles: int = 7, search_depth: int = 3,
                 search_width: int = 2, model_opponent: bool = False) -> None:
        self.rng = random.Random(seed)
        self.weights = weights or HeuristicWeights()
        self.tracker = PublicTileTracker()
        self.baseline = HeuristicAgent(seed=seed)
        self.search_tiles = search_tiles
        self.search_depth = search_depth
        self.search_width = search_width
        self.model_opponent = model_opponent
        self.opponent_model = (
            StrategicHeuristicAgent(
                seed=seed + 1,
                weights=HeuristicWeights(),
                search_tiles=7,
                search_depth=3,
                search_width=2,
            )
            if model_opponent
            else None
        )

    def observe_transition(self, before: GameState, result: StepResult) -> None:
        self.tracker.observe_transition(before, result)
        if self.opponent_model is not None:
            self.opponent_model.observe_transition(before, result)

    def _context(self, state: GameState) -> Dict[str, object]:
        player = state.players[state.current_player]
        opponent = state.players[1 - state.current_player]
        supply = [sum(source[color] for source in state.factories + (state.center,))
                  for color in range(NUM_COLORS)]
        wall = player.wall
        columns = [sum(wall[row][column] != EMPTY for row in range(NUM_COLORS))
                   for column in range(NUM_COLORS)]
        colors = [sum(tile == color for row in wall for tile in row)
                  for color in range(NUM_COLORS)]
        opponent_score, opponent_closes = _projected_score(opponent)
        player_score, player_closes = _projected_score(player)
        return {
            "player": player, "opponent": opponent, "supply": supply,
            "columns": columns, "colors": colors, "opponent_score": opponent_score,
            "player_score": player_score, "closes": opponent_closes or player_closes,
            "opponent_help": {},
        }

    def _action_value(self, state: GameState, action: Action, context: Dict[str, object]) -> float:
        player = context["player"]
        opponent = context["opponent"]
        supply = context["supply"]
        weights = self.weights
        value = self.baseline._action_value(state, action, context["opponent_help"])
        source = state.center if action.source == CENTER_SOURCE else state.factories[action.source]
        picked = source[action.color]
        marker = action.source == CENTER_SOURCE and state.first_player_marker_in_center
        is_last_round = bool(context["closes"])

        if marker:
            value += weights.first_player * (0.0 if is_last_round else max(0.25, 1.0 - 0.12 * (state.round_number - 1)))
        elif action.source == CENTER_SOURCE:
            value += weights.center_source

        if action.destination != FLOOR_DESTINATION:
            row = action.destination
            line = player.pattern_lines[row]
            capacity = row + 1
            placed = min(picked, capacity - len(line))
            after = len(line) + placed
            column = (action.color + row) % NUM_COLORS
            progress = placed / capacity
            center_preference = (0.0, 0.55, 1.0, 0.55, 0.0)[column]
            neighbors = sum(
                0 <= rr < NUM_COLORS and 0 <= cc < NUM_COLORS and player.wall[rr][cc] != EMPTY
                for rr, cc in ((row - 1, column), (row + 1, column),
                               (row, column - 1), (row, column + 1))
            )
            value += progress * (
                weights.center * center_preference
                + weights.adjacency * neighbors
                + weights.column * context["columns"][column] / 4.0
                + weights.color_set * max(0, context["colors"][action.color] - 2) / 2.0
            )
            if row >= 3 and after < capacity:
                remaining = capacity - after
                available = max(0, supply[action.color] - picked)
                old_shortfall = max(0, capacity - len(line) - supply[action.color]) if line else 0
                new_shortfall = max(0, remaining - available)
                value -= weights.long_line_risk * max(0, new_shortfall - old_shortfall)
                expected = self.tracker.expected_next_refill(state, action.color)
                value -= weights.supply * max(0.0, remaining - available - expected) / capacity
            if is_last_round and after < capacity:
                value -= weights.incomplete_endgame * placed
            if after == capacity and player.wall[row].count(EMPTY) == 1:
                projected, _ = _projected_score(player, action, picked, marker)
                margin = projected - context["opponent_score"]
                value += weights.endgame * math.tanh(margin / 12.0)

        for row in (3, 4):
            line = opponent.pattern_lines[row]
            if not line or line[0] != action.color or len(line) == row + 1:
                continue
            need = row + 1 - len(line)
            before = supply[action.color]
            after = before - picked
            if before >= need and after < need:
                value += weights.denial * (0.6 + len(line) / (row + 1))
        return value

    def _ranked(self, state: GameState, actions: Sequence[Action]) -> List[Tuple[float, Action]]:
        context = self._context(state)
        return sorted(((self._action_value(state, action, context), action) for action in actions),
                      key=lambda pair: (-pair[0], pair[1]))

    def _search(self, state: GameState, depth: int) -> float:
        ranked = self._ranked(state, legal_actions(state))[:self.search_width]
        best = -float("inf")
        for immediate, action in ranked:
            result = step(state, action)
            if result.game_result is not None:
                outcome = result.game_result.outcome(state.current_player)
                margin = (result.game_result.final_scores[state.current_player]
                          - result.game_result.final_scores[1 - state.current_player])
                value = 100.0 * outcome + 0.05 * margin
            elif result.round_result is not None or depth <= 1:
                # Refills are hidden: never inspect the next round's factories.
                value = immediate
            else:
                value = immediate - self.weights.reply * self._search(result.state, depth - 1)
            best = max(best, value)
        return best if ranked else 0.0

    def _modeled_leaf_value(self, state: GameState, root_player: int) -> float:
        if state.result is not None:
            margin = state.scores[root_player] - state.scores[1 - root_player]
            return 100.0 * state.result.outcome(root_player) + 0.05 * margin

        own = state.players[root_player]
        opponent = state.players[1 - root_player]
        own_score, _ = _projected_score(own)
        opponent_score, _ = _projected_score(opponent)

        def partial_line_value(board: PlayerBoard) -> float:
            value = 0.0
            for row, line in enumerate(board.pattern_lines):
                if line and len(line) < row + 1:
                    fraction = float(len(line)) / float(row + 1)
                    value += 0.35 * fraction * fraction
            return value

        return (
            own_score - opponent_score
            + partial_line_value(own) - partial_line_value(opponent)
        )

    def _ranked_with_tracker(
        self, state: GameState, actions: Sequence[Action], tracker: PublicTileTracker
    ) -> List[Tuple[float, Action]]:
        original_tracker = self.tracker
        self.tracker = tracker
        try:
            return self._ranked(state, actions)
        finally:
            self.tracker = original_tracker

    def _modeled_search(
        self,
        state: GameState,
        depth: int,
        root_player: int,
        candidate_tracker: PublicTileTracker,
        opponent_model: "StrategicHeuristicAgent",
    ) -> float:
        if state.game_over or depth <= 0:
            return self._modeled_leaf_value(state, root_player)

        actions = legal_actions(state)
        if not actions:
            return self._modeled_leaf_value(state, root_player)

        if state.current_player != root_player:
            # Follow the known opponent policy exactly for its reply turn.
            action = opponent_model.select_action(state, actions)
            result = step(state, action)
            next_candidate_tracker = copy.deepcopy(candidate_tracker)
            next_opponent = copy.deepcopy(opponent_model)
            next_candidate_tracker.observe_transition(state, result)
            next_opponent.observe_transition(state, result)
            if result.round_result is not None:
                return self._modeled_leaf_value(result.state, root_player)
            return self._modeled_search(
                result.state, depth - 1, root_player,
                next_candidate_tracker, next_opponent,
            )

        ranked = self._ranked_with_tracker(state, actions, candidate_tracker)
        best = -float("inf")
        for _, action in ranked[:max(3, self.search_width)]:
            result = step(state, action)
            next_candidate_tracker = copy.deepcopy(candidate_tracker)
            next_opponent = copy.deepcopy(opponent_model)
            next_candidate_tracker.observe_transition(state, result)
            next_opponent.observe_transition(state, result)
            if result.round_result is not None:
                value = self._modeled_leaf_value(result.state, root_player)
            else:
                value = self._modeled_search(
                    result.state, depth - 1, root_player,
                    next_candidate_tracker, next_opponent,
                )
            best = max(best, value)
        return best if best != -float("inf") else self._modeled_leaf_value(state, root_player)

    def select_action(self, state: GameState, actions: Sequence[Action]) -> Action:
        if not actions:
            raise ValueError("no legal actions are available")
        self.tracker.initialize(state)
        ranked = self._ranked(state, actions)
        remaining_tiles = sum(sum(source) for source in state.factories + (state.center,))
        if (
            self.model_opponent
            and self.search_depth > 0
            and remaining_tiles <= self.search_tiles
            and len(actions) > 1
        ):
            assert self.opponent_model is not None
            root_player = state.current_player
            scored = []
            for _, action in ranked[:max(3, self.search_width)]:
                result = step(state, action)
                candidate_tracker = copy.deepcopy(self.tracker)
                opponent_model = copy.deepcopy(self.opponent_model)
                candidate_tracker.observe_transition(state, result)
                opponent_model.observe_transition(state, result)
                value = (
                    self._modeled_leaf_value(result.state, root_player)
                    if result.round_result is not None
                    else self._modeled_search(
                        result.state,
                        self.search_depth - 1,
                        root_player,
                        candidate_tracker,
                        opponent_model,
                    )
                )
                scored.append((value, action))
            best = max(value for value, _ in scored)
            return self.rng.choice([
                action for value, action in scored if abs(value - best) <= 1e-9
            ])
        if self.search_depth > 0 and remaining_tiles <= self.search_tiles and len(actions) > 1:
            scored = []
            for immediate, action in ranked[:max(3, self.search_width)]:
                result = step(state, action)
                if result.game_result is not None:
                    outcome = result.game_result.outcome(state.current_player)
                    margin = (result.game_result.final_scores[state.current_player]
                              - result.game_result.final_scores[1 - state.current_player])
                    value = 100.0 * outcome + 0.05 * margin
                elif result.round_result is not None:
                    value = immediate
                else:
                    value = immediate - self.weights.reply * self._search(result.state, self.search_depth - 1)
                scored.append((value, action))
            best = max(score for score, _ in scored)
            return self.rng.choice([action for score, action in scored if abs(score - best) <= 1e-9])
        best = ranked[0][0]
        return self.rng.choice([action for score, action in ranked if abs(score - best) <= 1e-9])
