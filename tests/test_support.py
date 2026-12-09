import random

from azul_ai.game import (
    EMPTY,
    GameState,
    PlayerBoard,
    TILES_PER_COLOR,
    _zero_counts,
    validate_state,
)


def state_with(
    factory_tiles=None,
    center_tiles=(),
    players=None,
    first_marker=True,
    current_player=0,
    starting_player=0,
    next_starting_player=None,
    discard=(),
    seed=17,
):
    factory_tiles = factory_tiles or []
    factory_tiles = list(factory_tiles) + [[] for _ in range(5 - len(factory_tiles))]
    players = players or (PlayerBoard.empty(), PlayerBoard.empty())
    counts = [0] * 5
    factories = []
    for tiles in factory_tiles:
        factory_counts = [0] * 5
        for color in tiles:
            factory_counts[color] += 1
            counts[color] += 1
        factories.append(tuple(factory_counts))
    center_counts = [0] * 5
    for color in center_tiles:
        center_counts[color] += 1
        counts[color] += 1
    for color in discard:
        counts[color] += 1
    for player in players:
        for row in player.wall:
            for color in row:
                if color != EMPTY:
                    counts[color] += 1
        for line in player.pattern_lines:
            for color in line:
                counts[color] += 1
        for color in player.floor_tiles:
            counts[color] += 1
    bag = []
    for color in range(5):
        remaining = TILES_PER_COLOR - counts[color]
        if remaining < 0:
            raise ValueError("test fixture uses too many tiles of one color")
        bag.extend([color] * remaining)
    state = GameState(
        seed=seed,
        rng_state=random.Random(seed).getstate(),
        players=players,
        factories=tuple(factories),
        center=tuple(center_counts),
        first_player_marker_in_center=first_marker,
        bag=tuple(bag),
        discard=tuple(discard),
        starting_player=starting_player,
        next_starting_player=(
            starting_player
            if next_starting_player is None
            else next_starting_player
        ),
        current_player=current_player,
        round_number=1,
    )
    validate_state(state)
    return state
