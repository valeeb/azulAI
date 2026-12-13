"""Fast Rust engine for azulAI. Bit-exact with ``azul_ai.game``: same seed and actions give the same game."""

from ._azul_fast import ACTION_SIZE, FEATURE_SIZE, AzNet, Bot, FastGame, arena, random_playouts, selfplay

__all__ = ["ACTION_SIZE", "FEATURE_SIZE", "AzNet", "Bot", "FastGame", "arena", "random_playouts", "selfplay", "to_game_state"]


def to_game_state(game: FastGame):
    """Convert a FastGame back into an immutable ``azul_ai.game.GameState`` (including RNG state)."""
    from azul_ai.game import GameResult, GameState, PlayerBoard

    s = game.snapshot()
    players = tuple(
        PlayerBoard(
            wall=tuple(tuple(r) for r in p["wall"]),
            pattern_lines=tuple(tuple(line) for line in p["pattern_lines"]),
            floor_tiles=tuple(p["floor_tiles"]),
            marker_on_floor=p["marker_on_floor"],
            score=p["score"],
        )
        for p in s["players"]
    )
    words, index = s["rng"]
    r = game.result()
    result = None
    if r is not None:
        result = GameResult(r["scores_before_bonuses"], r["endgame_bonuses"], r["final_scores"],
                            r["completed_rows"], tuple(r["winners"]))
    return GameState(
        seed=s["seed"], rng_state=(3, tuple(words) + (index,), None), players=players,
        factories=tuple(tuple(f) for f in s["factories"]), center=tuple(s["center"]),
        first_player_marker_in_center=s["first_player_marker_in_center"], bag=tuple(s["bag"]),
        discard=tuple(s["discard"]), starting_player=s["starting_player"],
        next_starting_player=s["next_starting_player"], current_player=s["current_player"],
        round_number=s["round_number"], total_actions=s["total_actions"], result=result,
    )
