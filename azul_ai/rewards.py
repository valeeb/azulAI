"""Built-in outcome and score reward schemes for PPO training."""

from __future__ import annotations

from typing import Optional, Tuple

from .game import GameResult, RoundResult


POTENTIAL_SCALE = 100.0
REWARD_OBJECTIVES = ("outcome", "round_score", "total_score")


def score_potential(scores: Tuple[int, int], player: int) -> float:
    """Use normalized score margin as a zero-sum state potential."""
    if player not in (0, 1):
        raise ValueError("player must be 0 or 1")
    return (scores[player] - scores[1 - player]) / POTENTIAL_SCALE


def shaped_round_rewards(
    round_result: RoundResult, game_result: Optional[GameResult] = None
) -> Tuple[float, float]:
    """Return both players' round rewards, including a terminal correction.

    For a completed game, the final correction includes the end-game-bonus
    potential change and subtracts final potential. Summed over the game,
    these terms telescope to exactly each player's win/draw/loss outcome.
    """
    after_round = round_result.scores_after_penalties
    rewards = []
    for player in (0, 1):
        reward = score_potential(after_round, player) - score_potential(
            round_result.scores_before, player
        )
        if game_result is not None:
            final_potential = score_potential(game_result.final_scores, player)
            round_potential = score_potential(after_round, player)
            reward += final_potential - round_potential
            reward += game_result.outcome(player) - final_potential
        rewards.append(reward)
    return (rewards[0], rewards[1])


def rewards_for_objective(
    round_result: RoundResult,
    game_result: Optional[GameResult] = None,
    objective: str = "outcome",
    score_scale: float = POTENTIAL_SCALE,
) -> Tuple[float, float]:
    """Return boundary rewards for one of the built-in training objectives.

    ``outcome`` keeps the official win/draw/loss goal and adds round score
    shaping. ``round_score`` pays each player's score change at every round
    boundary. ``total_score`` pays each player's final official score only
    when the game ends. Score rewards are divided by ``score_scale``.
    """
    if objective == "outcome":
        return shaped_round_rewards(round_result, game_result)
    if objective not in ("round_score", "total_score"):
        raise ValueError("unknown built-in reward objective: {}".format(objective))
    if score_scale <= 0.0:
        raise ValueError("score_scale must be positive")

    if objective == "round_score":
        bonuses = game_result.endgame_bonuses if game_result is not None else (0, 0)
        return (
            (round_result.score_deltas[0] + bonuses[0]) / score_scale,
            (round_result.score_deltas[1] + bonuses[1]) / score_scale,
        )

    if game_result is None:
        return (0.0, 0.0)
    return (
        game_result.final_scores[0] / score_scale,
        game_result.final_scores[1] / score_scale,
    )
