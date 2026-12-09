"""Immutable rules engine for the original two-player colored-wall Azul."""

from __future__ import annotations

import random
from dataclasses import dataclass, replace
from typing import Optional, Tuple


NUM_PLAYERS = 2
NUM_COLORS = 5
NUM_FACTORIES = 5
TILES_PER_FACTORY = 4
CENTER_SOURCE = 5
FLOOR_DESTINATION = 5
EMPTY = -1
COLOR_NAMES = ("blue", "yellow", "red", "black", "teal")
PATTERN_LINE_CAPACITIES = (1, 2, 3, 4, 5)
FLOOR_PENALTIES = (-1, -1, -2, -2, -2, -3, -3)
TILES_PER_COLOR = 20

# Each row is a left rotation of the standard Azul wall-color arrangement.
WALL_PATTERN = tuple(
    tuple((column - row) % NUM_COLORS for column in range(NUM_COLORS))
    for row in range(NUM_COLORS)
)

ColorCounts = Tuple[int, int, int, int, int]
Factory = ColorCounts
Wall = Tuple[Tuple[int, ...], ...]
PatternLines = Tuple[Tuple[int, ...], ...]
RandomState = object


def _zero_counts() -> ColorCounts:
    return (0, 0, 0, 0, 0)


def _empty_wall() -> Wall:
    return tuple(tuple(EMPTY for _ in range(NUM_COLORS)) for _ in range(NUM_COLORS))


def _empty_pattern_lines() -> PatternLines:
    return tuple(() for _ in range(NUM_COLORS))


@dataclass(frozen=True, order=True)
class Action:
    """Take one color from a factory (0-4) or the center (5), then place it."""

    source: int
    color: int
    destination: int

    def __post_init__(self) -> None:
        if self.source < 0 or self.source > CENTER_SOURCE:
            raise ValueError("source must be a factory index (0-4) or center (5)")
        if self.color < 0 or self.color >= NUM_COLORS:
            raise ValueError("color must be an index from 0 to 4")
        if self.destination < 0 or self.destination > FLOOR_DESTINATION:
            raise ValueError("destination must be a pattern line (0-4) or floor (5)")


@dataclass(frozen=True)
class PlayerBoard:
    """One player's wall, pattern lines, floor and current score."""

    wall: Wall = _empty_wall()
    pattern_lines: PatternLines = _empty_pattern_lines()
    floor_tiles: Tuple[int, ...] = ()
    marker_on_floor: bool = False
    score: int = 0

    @classmethod
    def empty(cls) -> "PlayerBoard":
        return cls()


@dataclass(frozen=True)
class GameResult:
    """Final scores and winners after end-game bonuses and the tiebreaker."""

    scores_before_bonuses: Tuple[int, int]
    endgame_bonuses: Tuple[int, int]
    final_scores: Tuple[int, int]
    completed_rows: Tuple[int, int]
    winners: Tuple[int, ...]

    def outcome(self, player: int) -> float:
        """Return +1 for a win, -1 for a loss, and 0 for a shared victory."""
        if player not in (0, 1):
            raise ValueError("player must be 0 or 1")
        if len(self.winners) == 2:
            return 0.0
        return 1.0 if self.winners[0] == player else -1.0


@dataclass(frozen=True)
class RoundResult:
    """Scoring and cleanup details for one completed round."""

    round_number: int
    scores_before: Tuple[int, int]
    placement_points: Tuple[int, int]
    floor_penalties: Tuple[int, int]
    score_deltas: Tuple[int, int]
    scores_after_penalties: Tuple[int, int]
    completed_pattern_lines: Tuple[Tuple[int, ...], Tuple[int, ...]]
    placements: Tuple["WallPlacement", ...]
    next_starting_player: int
    game_ended: bool


@dataclass(frozen=True)
class WallPlacement:
    player: int
    row: int
    column: int
    color: int
    points: int


@dataclass(frozen=True)
class TurnEvent:
    player: int
    picked_count: int
    placed_in_pattern_line: int
    placed_on_floor: int
    discarded_overflow: int
    marker_taken: bool


@dataclass(frozen=True)
class StepResult:
    state: "GameState"
    action: Action
    turn_event: TurnEvent
    round_result: Optional[RoundResult] = None
    game_result: Optional[GameResult] = None


@dataclass(frozen=True)
class GameState:
    """Complete simulator state, including hidden supplies and explicit RNG."""

    seed: int
    rng_state: RandomState
    players: Tuple[PlayerBoard, PlayerBoard]
    factories: Tuple[Factory, ...]
    center: Factory
    first_player_marker_in_center: bool
    bag: Tuple[int, ...]
    discard: Tuple[int, ...]
    starting_player: int
    next_starting_player: int
    current_player: int
    round_number: int
    total_actions: int = 0
    result: Optional[GameResult] = None

    @property
    def game_over(self) -> bool:
        return self.result is not None

    @property
    def scores(self) -> Tuple[int, int]:
        return (self.players[0].score, self.players[1].score)


def new_game(seed: int = 0, starting_player: int = 0) -> GameState:
    """Create a seeded game and deal four tiles to each of five factories."""
    if starting_player not in (0, 1):
        raise ValueError("starting_player must be 0 or 1")
    rng = random.Random(seed)
    bag = [color for color in range(NUM_COLORS) for _ in range(TILES_PER_COLOR)]
    rng.shuffle(bag)
    factories = []
    for _ in range(NUM_FACTORIES):
        counts = [0] * NUM_COLORS
        for _ in range(TILES_PER_FACTORY):
            counts[bag.pop()] += 1
        factories.append(tuple(counts))
    state = GameState(
        seed=seed,
        rng_state=rng.getstate(),
        players=(PlayerBoard.empty(), PlayerBoard.empty()),
        factories=tuple(factories),
        center=_zero_counts(),
        first_player_marker_in_center=True,
        bag=tuple(bag),
        discard=(),
        starting_player=starting_player,
        next_starting_player=starting_player,
        current_player=starting_player,
        round_number=1,
    )
    validate_state(state)
    return state


def _wall_column_for_color(row: int, color: int) -> int:
    return (color + row) % NUM_COLORS


def _can_place_color(player: PlayerBoard, row: int, color: int) -> bool:
    line = player.pattern_lines[row]
    return (
        len(line) < PATTERN_LINE_CAPACITIES[row]
        and (not line or line[0] == color)
        and player.wall[row][_wall_column_for_color(row, color)] == EMPTY
    )


def legal_actions(state: GameState) -> Tuple[Action, ...]:
    """List all legal source/color/destination choices for the player to move."""
    if state.game_over:
        return ()
    player = state.players[state.current_player]
    actions = []
    destinations = [None] * NUM_COLORS
    sources = state.factories + (state.center,)
    for source_index, counts in enumerate(sources):
        for color, count in enumerate(counts):
            if count <= 0:
                continue
            if destinations[color] is None:
                destinations[color] = tuple(
                    row for row in range(NUM_COLORS)
                    if _can_place_color(player, row, color)
                )
            for row in destinations[color]:
                actions.append(Action(source_index, color, row))
            actions.append(Action(source_index, color, FLOOR_DESTINATION))
    return tuple(actions)


def placement_score(wall: Wall, row: int, column: int) -> int:
    """Score a tile placed on an otherwise valid wall position."""
    horizontal = 1
    column_cursor = column - 1
    while column_cursor >= 0 and wall[row][column_cursor] != EMPTY:
        horizontal += 1
        column_cursor -= 1
    column_cursor = column + 1
    while column_cursor < NUM_COLORS and wall[row][column_cursor] != EMPTY:
        horizontal += 1
        column_cursor += 1

    vertical = 1
    row_cursor = row - 1
    while row_cursor >= 0 and wall[row_cursor][column] != EMPTY:
        vertical += 1
        row_cursor -= 1
    row_cursor = row + 1
    while row_cursor < NUM_COLORS and wall[row_cursor][column] != EMPTY:
        vertical += 1
        row_cursor += 1

    has_horizontal = horizontal > 1
    has_vertical = vertical > 1
    if has_horizontal and has_vertical:
        return horizontal + vertical
    if has_horizontal:
        return horizontal
    if has_vertical:
        return vertical
    return 1


def _floor_penalty_for_count(count: int) -> int:
    return sum(FLOOR_PENALTIES[: min(max(count, 0), len(FLOOR_PENALTIES))])


def _score_endgame(player: PlayerBoard) -> Tuple[int, int]:
    completed_rows = sum(all(tile != EMPTY for tile in row) for row in player.wall)
    completed_columns = sum(
        all(player.wall[row][column] != EMPTY for row in range(NUM_COLORS))
        for column in range(NUM_COLORS)
    )
    color_counts = [0] * NUM_COLORS
    for row in player.wall:
        for color in row:
            if color != EMPTY:
                color_counts[color] += 1
    complete_color_sets = sum(count == NUM_COLORS for count in color_counts)
    bonus = 2 * completed_rows + 7 * completed_columns + 10 * complete_color_sets
    return bonus, completed_rows


def _finish_game(
    players: Tuple[PlayerBoard, PlayerBoard], scores_before_bonuses: Tuple[int, int]
) -> Tuple[Tuple[PlayerBoard, PlayerBoard], GameResult]:
    bonuses = []
    completed_rows = []
    for player in players:
        bonus, row_count = _score_endgame(player)
        bonuses.append(bonus)
        completed_rows.append(row_count)
    final_scores = tuple(
        players[index].score + bonuses[index] for index in range(NUM_PLAYERS)
    )
    final_players = tuple(
        replace(players[index], score=final_scores[index])
        for index in range(NUM_PLAYERS)
    )
    if final_scores[0] > final_scores[1]:
        winners = (0,)
    elif final_scores[1] > final_scores[0]:
        winners = (1,)
    elif completed_rows[0] > completed_rows[1]:
        winners = (0,)
    elif completed_rows[1] > completed_rows[0]:
        winners = (1,)
    else:
        winners = (0, 1)
    result = GameResult(
        scores_before_bonuses=scores_before_bonuses,
        endgame_bonuses=(bonuses[0], bonuses[1]),
        final_scores=(final_scores[0], final_scores[1]),
        completed_rows=(completed_rows[0], completed_rows[1]),
        winners=winners,
    )
    return (final_players[0], final_players[1]), result


def _add_tiles_to_discard(discard: list, color: int, count: int) -> None:
    if count > 0:
        discard.extend([color] * count)


def _refill_factories(
    state: GameState, discard: list
) -> Tuple[Tuple[Factory, ...], Tuple[int, ...], Tuple[int, ...], RandomState]:
    rng = random.Random()
    rng.setstate(state.rng_state)
    bag = list(state.bag)
    factories = []
    remaining_discard = list(discard)
    for _ in range(NUM_FACTORIES):
        counts = [0] * NUM_COLORS
        for _ in range(TILES_PER_FACTORY):
            if not bag and remaining_discard:
                bag = remaining_discard
                remaining_discard = []
                rng.shuffle(bag)
            if not bag:
                break
            counts[bag.pop()] += 1
        factories.append(tuple(counts))
    return (
        tuple(factories),
        tuple(bag),
        tuple(remaining_discard),
        rng.getstate(),
    )


def _round_is_empty(factories: Tuple[Factory, ...], center: Factory) -> bool:
    return not any(any(factory) for factory in factories) and not any(center)


def _finish_round(state: GameState) -> Tuple[GameState, RoundResult, Optional[GameResult]]:
    scores_before = state.scores
    players = list(state.players)
    discard = list(state.discard)
    placement_points = [0, 0]
    floor_penalties = [0, 0]
    completed_lines = [[], []]
    placements = []

    for player_index in range(NUM_PLAYERS):
        player = players[player_index]
        wall = [list(row) for row in player.wall]
        pattern_lines = [list(line) for line in player.pattern_lines]
        score = player.score
        for row, line in enumerate(pattern_lines):
            if len(line) != PATTERN_LINE_CAPACITIES[row]:
                continue
            color = line[0]
            column = _wall_column_for_color(row, color)
            if wall[row][column] != EMPTY:
                raise ValueError("completed pattern line targets an occupied wall cell")
            points = placement_score(tuple(tuple(cells) for cells in wall), row, column)
            wall[row][column] = color
            score += points
            placement_points[player_index] += points
            completed_lines[player_index].append(row)
            placements.append(WallPlacement(player_index, row, column, color, points))
            for extra_color in line[1:]:
                _add_tiles_to_discard(discard, extra_color, 1)
            pattern_lines[row] = []

        total_floor_items = len(player.floor_tiles) + int(player.marker_on_floor)
        penalty = _floor_penalty_for_count(total_floor_items)
        floor_penalties[player_index] = penalty
        score = max(0, score + penalty)
        for color in player.floor_tiles:
            _add_tiles_to_discard(discard, color, 1)
        players[player_index] = PlayerBoard(
            wall=tuple(tuple(row) for row in wall),
            pattern_lines=tuple(tuple(line) for line in pattern_lines),
            floor_tiles=(),
            marker_on_floor=False,
            score=score,
        )

    scores_after_penalties = (players[0].score, players[1].score)
    score_deltas = (
        scores_after_penalties[0] - scores_before[0],
        scores_after_penalties[1] - scores_before[1],
    )
    game_ended = any(
        all(tile != EMPTY for tile in player.wall[row])
        for player in players
        for row in range(NUM_COLORS)
    )
    next_starting_player = state.next_starting_player
    round_result = RoundResult(
        round_number=state.round_number,
        scores_before=scores_before,
        placement_points=(placement_points[0], placement_points[1]),
        floor_penalties=(floor_penalties[0], floor_penalties[1]),
        score_deltas=score_deltas,
        scores_after_penalties=scores_after_penalties,
        completed_pattern_lines=(
            tuple(completed_lines[0]),
            tuple(completed_lines[1]),
        ),
        placements=tuple(placements),
        next_starting_player=next_starting_player,
        game_ended=game_ended,
    )

    if game_ended:
        final_players, game_result = _finish_game(
            (players[0], players[1]), scores_after_penalties
        )
        next_state = replace(
            state,
            players=final_players,
            factories=tuple(_zero_counts() for _ in range(NUM_FACTORIES)),
            center=_zero_counts(),
            discard=tuple(discard),
            result=game_result,
        )
        return next_state, round_result, game_result

    factories, bag, remaining_discard, rng_state = _refill_factories(state, discard)
    next_state = replace(
        state,
        rng_state=rng_state,
        players=(players[0], players[1]),
        factories=factories,
        center=_zero_counts(),
        first_player_marker_in_center=True,
        bag=bag,
        discard=remaining_discard,
        starting_player=next_starting_player,
        next_starting_player=next_starting_player,
        current_player=next_starting_player,
        round_number=state.round_number + 1,
    )
    return next_state, round_result, None


def _source_counts(state: GameState, source: int) -> Factory:
    if source == CENTER_SOURCE:
        return state.center
    return state.factories[source]


def _transfer_factory_leftovers(
    factory: Factory, center: Factory
) -> Tuple[Factory, Factory]:
    merged = tuple(center[color] + factory[color] for color in range(NUM_COLORS))
    return _zero_counts(), merged


def _place_on_floor(
    player: PlayerBoard, color: int, count: int
) -> Tuple[PlayerBoard, int, int]:
    capacity = max(
        0,
        len(FLOOR_PENALTIES)
        - len(player.floor_tiles)
        - int(player.marker_on_floor),
    )
    placed = min(capacity, count)
    updated = (
        replace(player, floor_tiles=player.floor_tiles + (color,) * placed)
        if placed else player
    )
    return updated, placed, count - placed


def step(state: GameState, action: Action) -> StepResult:
    """Apply one legal action, resolving round and game scoring when needed."""
    if state.game_over:
        raise ValueError("cannot act after the game is over")
    if not isinstance(action, Action):
        raise ValueError("action is not legal in the current state")

    player_index = state.current_player
    player = state.players[player_index]
    counts = _source_counts(state, action.source)
    if counts[action.color] <= 0 or (
        action.destination != FLOOR_DESTINATION
        and not _can_place_color(player, action.destination, action.color)
    ):
        raise ValueError("action is not legal in the current state")
    picked_count = counts[action.color]
    factories = list(state.factories)
    center = state.center
    marker_taken = False

    if action.source == CENTER_SOURCE:
        updated_center = list(center)
        updated_center[action.color] -= picked_count
        center = tuple(updated_center)
        marker_taken = state.first_player_marker_in_center
    else:
        factory = list(counts)
        factory[action.color] = 0
        factory_tuple = tuple(factory)
        factories[action.source], center = _transfer_factory_leftovers(
            factory_tuple, center
        )

    if marker_taken:
        player = replace(player, marker_on_floor=True)

    placed_in_pattern_line = 0
    tiles_for_floor = picked_count
    if action.destination != FLOOR_DESTINATION:
        lines = list(player.pattern_lines)
        current_line = lines[action.destination]
        capacity = PATTERN_LINE_CAPACITIES[action.destination] - len(current_line)
        placed_in_pattern_line = min(capacity, picked_count)
        lines[action.destination] = current_line + (action.color,) * placed_in_pattern_line
        player = replace(player, pattern_lines=tuple(lines))
        tiles_for_floor = picked_count - placed_in_pattern_line

    player, placed_on_floor, discarded_overflow = _place_on_floor(
        player, action.color, tiles_for_floor
    )
    players = list(state.players)
    players[player_index] = player
    discard = list(state.discard)
    _add_tiles_to_discard(discard, action.color, discarded_overflow)

    next_starting_player = player_index if marker_taken else state.next_starting_player
    updated_state = replace(
        state,
        players=(players[0], players[1]),
        factories=tuple(factories),
        center=center,
        first_player_marker_in_center=(
            False if marker_taken else state.first_player_marker_in_center
        ),
        discard=tuple(discard),
        next_starting_player=next_starting_player,
        current_player=1 - player_index,
        total_actions=state.total_actions + 1,
    )
    turn_event = TurnEvent(
        player=player_index,
        picked_count=picked_count,
        placed_in_pattern_line=placed_in_pattern_line,
        placed_on_floor=placed_on_floor,
        discarded_overflow=discarded_overflow,
        marker_taken=marker_taken,
    )

    round_result = None
    game_result = None
    if _round_is_empty(updated_state.factories, updated_state.center):
        updated_state, round_result, game_result = _finish_round(updated_state)

    validate_state(updated_state)
    return StepResult(
        state=updated_state,
        action=action,
        turn_event=turn_event,
        round_result=round_result,
        game_result=game_result,
    )


def tile_counts(state: GameState) -> ColorCounts:
    """Count every colored tile across walls, lines, floor and supplies."""
    counts = [0] * NUM_COLORS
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
    for factory in state.factories:
        for color, count in enumerate(factory):
            counts[color] += count
    for color, count in enumerate(state.center):
        counts[color] += count
    for color in state.bag:
        counts[color] += 1
    for color in state.discard:
        counts[color] += 1
    return (counts[0], counts[1], counts[2], counts[3], counts[4])


def validate_state(state: GameState) -> None:
    """Raise ValueError if board structure or tile conservation is broken."""
    if len(state.players) != NUM_PLAYERS:
        raise ValueError("a game must have exactly two players")
    if len(state.factories) != NUM_FACTORIES:
        raise ValueError("a game must have exactly five factories")
    if state.starting_player not in (0, 1) or state.next_starting_player not in (0, 1):
        raise ValueError("starting player values must be 0 or 1")
    if state.current_player not in (0, 1):
        raise ValueError("current_player must be 0 or 1")
    if state.round_number < 1:
        raise ValueError("round_number must be positive")
    supplies = state.factories + (state.center,)
    for supply in supplies:
        if len(supply) != NUM_COLORS or any(count < 0 for count in supply):
            raise ValueError("factory and center supplies must be nonnegative color counts")
    for player in state.players:
        if len(player.wall) != NUM_COLORS or any(len(row) != NUM_COLORS for row in player.wall):
            raise ValueError("each wall must be 5 by 5")
        if len(player.pattern_lines) != NUM_COLORS:
            raise ValueError("each player must have five pattern lines")
        if player.score < 0:
            raise ValueError("scores cannot be negative")
        for row, wall_row in enumerate(player.wall):
            for column, color in enumerate(wall_row):
                if color != EMPTY and color != WALL_PATTERN[row][column]:
                    raise ValueError("wall tile is in a position reserved for another color")
        for row, line in enumerate(player.pattern_lines):
            if len(line) > PATTERN_LINE_CAPACITIES[row]:
                raise ValueError("pattern line exceeds its capacity")
            if line and (any(color != line[0] for color in line) or line[0] not in range(NUM_COLORS)):
                raise ValueError("a pattern line must contain one valid color")
            if line and player.wall[row][_wall_column_for_color(row, line[0])] != EMPTY:
                raise ValueError("pattern line color is already on that wall row")
        if len(player.floor_tiles) > len(FLOOR_PENALTIES):
            raise ValueError("colored floor tiles exceed the floor capacity")
        if any(color not in range(NUM_COLORS) for color in player.floor_tiles):
            raise ValueError("floor contains an invalid color")
    if any(color not in range(NUM_COLORS) for color in state.bag + state.discard):
        raise ValueError("bag or discard lid contains an invalid color")
    if tile_counts(state) != (20, 20, 20, 20, 20):
        raise ValueError("tile conservation failed; each color must have exactly 20 tiles")
    if state.game_over and not state.result:
        raise ValueError("finished games must contain a result")


def replay_actions(
    seed: int, actions: Tuple[Action, ...], starting_player: int = 0
) -> GameState:
    """Recreate a state by applying a recorded legal action sequence."""
    state = new_game(seed=seed, starting_player=starting_player)
    for action in actions:
        state = step(state, action).state
    return state
