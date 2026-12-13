"""The Rust engine must reproduce azul_ai.game exactly: legal-action order, every state field, results."""
import random

import pytest

from azul_ai.game import Action, legal_actions, new_game, step

azul_fast = pytest.importorskip("azul_fast")


def same(fast, state):
    s = fast.snapshot()
    assert s["seed"] == state.seed
    for p, board in enumerate(state.players):
        q = s["players"][p]
        assert tuple(map(tuple, q["wall"])) == board.wall
        assert tuple(map(tuple, q["pattern_lines"])) == board.pattern_lines
        assert tuple(q["floor_tiles"]) == board.floor_tiles
        assert q["marker_on_floor"] == board.marker_on_floor
        assert q["score"] == board.score
    assert tuple(map(tuple, s["factories"])) == state.factories
    assert tuple(s["center"]) == state.center
    assert s["first_player_marker_in_center"] == state.first_player_marker_in_center
    assert tuple(s["bag"]) == state.bag
    assert tuple(s["discard"]) == state.discard
    for key in ("starting_player", "next_starting_player", "current_player", "round_number", "total_actions"):
        assert s[key] == getattr(state, key), key
    words, index = s["rng"]
    assert tuple(words) + (index,) == state.rng_state[1]


def play(seed, starting, policy_seed, floor_bias=0.0):
    rng = random.Random(policy_seed)
    state = new_game(seed=seed, starting_player=starting)
    fast = azul_fast.FastGame(seed, starting)
    same(fast, state)
    while not state.game_over:
        actions = legal_actions(state)
        assert [(a.source, a.color, a.destination) for a in actions] == fast.legal_actions()
        floors = [a for a in actions if a.destination == 5]
        action = rng.choice(floors) if floors and rng.random() < floor_bias else rng.choice(actions)
        result = step(state, action)
        round_done, game_done = fast.step((action.source, action.color, action.destination))
        assert round_done == (result.round_result is not None)
        assert game_done == (result.game_result is not None)
        state = result.state
        same(fast, state)
    r = fast.result()
    assert r["final_scores"] == state.result.final_scores
    assert tuple(r["winners"]) == state.result.winners
    assert r["endgame_bonuses"] == state.result.endgame_bonuses
    return state


@pytest.mark.parametrize("seed", list(range(0, 300)) + [2**31 + 5, 2**40 + 17, 920000000])
def test_random_games_match(seed):
    play(seed, seed % 2, seed * 7 + 1)


@pytest.mark.parametrize("seed", range(300, 400))
def test_floor_heavy_games_match(seed):
    # many voluntary floor moves: overflow, discard ordering, long games and bag refills from the lid
    play(seed, 0, seed, floor_bias=0.6)


def test_round_trip_conversion():
    state = new_game(seed=5)
    rng = random.Random(1)
    for _ in range(37):
        state = step(state, rng.choice(legal_actions(state))).state
    fast = azul_fast.FastGame.from_state(state)
    same(fast, state)
    back = azul_fast.to_game_state(fast)
    assert back.seed == state.seed
    assert back.players == state.players and back.bag == state.bag and back.rng_state == state.rng_state
    # continuing from the converted state stays identical, including refills
    while not state.game_over:
        a = rng.choice(legal_actions(state))
        state = step(state, a).state
        fast.step((a.source, a.color, a.destination))
        same(fast, state)


@pytest.mark.parametrize("seed", [-17, 0, 2**64 - 1])
def test_signed_seed_round_trip(seed):
    state = new_game(seed=seed)
    fast = azul_fast.FastGame.from_state(state)
    same(fast, state)
    assert azul_fast.to_game_state(fast).seed == seed
    if seed >= 0:
        same(azul_fast.FastGame(seed), state)


def test_illegal_action_rejected():
    fast = azul_fast.FastGame(0)
    with pytest.raises(ValueError):
        fast.step((5, 0, 0))  # empty center
