"""Two-player Azul rules engine and self-play tools."""

__version__ = "0.1.0"

from .game import (
    Action,
    GameResult,
    GameState,
    PlayerBoard,
    RoundResult,
    StepResult,
    new_game,
    legal_actions,
    replay_actions,
    step,
    validate_state,
)

__all__ = [
    "Action",
    "GameResult",
    "GameState",
    "PlayerBoard",
    "RoundResult",
    "StepResult",
    "new_game",
    "legal_actions",
    "replay_actions",
    "step",
    "validate_state",
]
