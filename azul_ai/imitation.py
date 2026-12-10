"""Heuristic behavior cloning and wall-clock-bounded PPO training."""

from __future__ import annotations

import argparse
import json
import random
import time
from array import array
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, Optional, Sequence

from .agents import HeuristicAgent
from .encoding import (
    ACTION_SIZE,
    FEATURE_SIZE,
    action_to_index,
    encode_observation,
    legal_action_mask,
)
from .game import legal_actions, new_game, step
from .training import ActorCritic, PPOConfig, _require_torch, save_checkpoint, train_self_play


ProgressCallback = Callable[[Dict[str, object]], None]


@dataclass(frozen=True)
class ImitationSummary:
    games: int
    completed_games: int
    truncated_games: int
    decisions: int
    epochs: int
    elapsed_seconds: float
    final_loss: float
    final_accuracy: float
    checkpoint_path: str


def pretrain_heuristic(
    checkpoint_path: str,
    games: int = 10000,
    epochs: int = 4,
    batch_size: int = 1024,
    learning_rate: float = 3e-4,
    seed: int = 0,
    hidden_size: int = 128,
    max_actions_per_game: int = 1000,
    max_collection_seconds: Optional[float] = None,
    torch_threads: int = 1,
    progress_callback: Optional[ProgressCallback] = None,
) -> ImitationSummary:
    """Clone heuristic decisions from seeded self-play games, then save a warm start.

    Observations and legal-action masks are kept in compact contiguous arrays,
    avoiding the large Python-object overhead of a list of feature tuples.
    If max_collection_seconds is set, collection stops after the current game
    and all collected examples are used for training.
    """
    if games < 1:
        raise ValueError("games must be positive")
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch_size must be positive")
    if learning_rate <= 0.0 or hidden_size < 1:
        raise ValueError("learning_rate and hidden_size must be positive")
    if max_actions_per_game < 1:
        raise ValueError("max_actions_per_game must be positive")
    if max_collection_seconds is not None and max_collection_seconds <= 0.0:
        raise ValueError("max_collection_seconds must be positive")
    if torch_threads < 1:
        raise ValueError("torch_threads must be positive")

    torch_module = _require_torch()
    torch_module.set_num_threads(torch_threads)
    torch_module.manual_seed(seed)
    random.seed(seed)

    observations = array("f")
    masks = array("B")
    action_indices = array("i")
    if observations.itemsize != 4 or action_indices.itemsize != 4:
        raise RuntimeError("this training path requires 32-bit float and int arrays")

    collection_started_at = time.perf_counter()
    completed_games = 0
    truncated_games = 0
    games_collected = 0
    for game_number in range(games):
        state = new_game(seed=seed + game_number)
        agents = (
            HeuristicAgent(seed=seed * 2 + game_number * 2),
            HeuristicAgent(seed=seed * 2 + game_number * 2 + 1),
        )
        actions_taken = 0
        while not state.game_over and actions_taken < max_actions_per_game:
            available = legal_actions(state)
            if not available:
                raise RuntimeError("nonterminal state has no legal actions")
            player = state.current_player
            observations.extend(encode_observation(state, player))
            masks.extend(legal_action_mask(state, available))
            action = agents[player].select_action(state, available)
            action_indices.append(action_to_index(action))
            state = step(state, action).state
            actions_taken += 1

        games_collected += 1
        if state.game_over:
            completed_games += 1
        else:
            truncated_games += 1

        elapsed = time.perf_counter() - collection_started_at
        if progress_callback is not None and (
            games_collected % 500 == 0
            or games_collected == games
            or (
                max_collection_seconds is not None
                and elapsed >= max_collection_seconds
            )
        ):
            progress_callback(
                {
                    "phase": "imitation_collection",
                    "games": games_collected,
                    "completed_games": completed_games,
                    "truncated_games": truncated_games,
                    "decisions": len(action_indices),
                    "elapsed_seconds": elapsed,
                }
            )

        if (
            max_collection_seconds is not None
            and elapsed >= max_collection_seconds
        ):
            break

    if not action_indices:
        raise RuntimeError("no teacher decisions were collected")

    model = ActorCritic(hidden_size=hidden_size)
    optimizer = torch_module.optim.Adam(model.parameters(), lr=learning_rate)
    observation_tensor = torch_module.frombuffer(
        observations, dtype=torch_module.float32
    ).reshape(-1, FEATURE_SIZE)
    mask_tensor = torch_module.frombuffer(masks, dtype=torch_module.uint8).reshape(
        -1, ACTION_SIZE
    )
    action_tensor = torch_module.frombuffer(
        action_indices, dtype=torch_module.int32
    ).to(dtype=torch_module.int64)
    example_count = len(action_indices)

    final_loss = 0.0
    final_accuracy = 0.0
    training_started_at = time.perf_counter()
    for epoch in range(epochs):
        permutation = torch_module.randperm(example_count)
        total_loss = 0.0
        correct = 0
        seen = 0
        for start in range(0, example_count, batch_size):
            indices = permutation[start : start + batch_size]
            batch_observations = observation_tensor.index_select(0, indices)
            batch_masks = mask_tensor.index_select(0, indices).to(dtype=torch_module.bool)
            batch_actions = action_tensor.index_select(0, indices)

            logits, _ = model(batch_observations)
            logits = logits.masked_fill(~batch_masks, -1e9)
            loss = torch_module.nn.functional.cross_entropy(logits, batch_actions)
            optimizer.zero_grad()
            loss.backward()
            torch_module.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            batch_count = len(indices)
            total_loss += float(loss.detach().item()) * batch_count
            correct += int(
                (logits.detach().argmax(dim=-1) == batch_actions).sum().item()
            )
            seen += batch_count

        final_loss = total_loss / max(seen, 1)
        final_accuracy = correct / max(seen, 1)
        if progress_callback is not None:
            progress_callback(
                {
                    "phase": "imitation_epoch",
                    "epoch": epoch + 1,
                    "epochs": epochs,
                    "decisions": example_count,
                    "loss": final_loss,
                    "accuracy": final_accuracy,
                    "elapsed_seconds": time.perf_counter() - training_started_at,
                }
            )

    model.eval()
    destination = Path(checkpoint_path)
    save_checkpoint(
        model,
        str(destination),
        config=PPOConfig(seed=seed, hidden_size=hidden_size),
        update=0,
    )
    elapsed_seconds = time.perf_counter() - collection_started_at
    return ImitationSummary(
        games=games_collected,
        completed_games=completed_games,
        truncated_games=truncated_games,
        decisions=example_count,
        epochs=epochs,
        elapsed_seconds=elapsed_seconds,
        final_loss=final_loss,
        final_accuracy=final_accuracy,
        checkpoint_path=str(destination),
    )


def train_ppo_for_seconds(
    initial_checkpoint: str,
    checkpoint_path: str,
    seconds: float,
    seed: int = 0,
    games_per_update: int = 32,
    self_play_fraction: float = 0.4,
    checkpoint_opponent_fraction: float = 0.2,
    torch_threads: int = 1,
    progress_callback: Optional[ProgressCallback] = None,
) -> Dict[str, object]:
    """Run PPO in resumable update-sized chunks until the wall-clock budget ends."""
    if seconds <= 0.0:
        raise ValueError("seconds must be positive")
    if games_per_update < 1 or torch_threads < 1:
        raise ValueError("games_per_update and torch_threads must be positive")
    if not 0.0 <= self_play_fraction <= 1.0:
        raise ValueError("self_play_fraction must be between 0 and 1")
    if not 0.0 <= checkpoint_opponent_fraction <= 1.0:
        raise ValueError("checkpoint_opponent_fraction must be between 0 and 1")
    if self_play_fraction + checkpoint_opponent_fraction > 1.0:
        raise ValueError("opponent fractions cannot exceed 1 in total")

    torch_module = _require_torch()
    torch_module.set_num_threads(torch_threads)
    destination = Path(checkpoint_path)
    warm_start = Path(initial_checkpoint)
    resume_path = destination if destination.is_file() else warm_start
    if not resume_path.is_file():
        raise FileNotFoundError("initial checkpoint not found: {}".format(resume_path))

    started_at = time.perf_counter()
    last_reported_at = 0.0
    chunks = 0
    games_this_call = 0
    updates_this_call = 0
    while time.perf_counter() - started_at < seconds:
        config = PPOConfig(
            total_games=games_per_update,
            games_per_update=games_per_update,
            seed=seed,
            self_play_fraction=self_play_fraction,
            checkpoint_opponent_fraction=checkpoint_opponent_fraction,
            hidden_size=128,
            device="cpu",
            reward_objective="outcome",
        )
        summary = train_self_play(
            config=config,
            checkpoint_path=str(destination),
            resume_from=str(resume_path),
        )
        resume_path = destination
        chunks += 1
        games_this_call += summary.games
        updates_this_call += summary.updates
        elapsed = time.perf_counter() - started_at
        if progress_callback is not None and (
            chunks == 1 or elapsed - last_reported_at >= 60.0 or elapsed >= seconds
        ):
            progress_callback(
                {
                    "phase": "ppo",
                    "chunks": chunks,
                    "games_this_call": games_this_call,
                    "updates_this_call": updates_this_call,
                    "total_games_trained": summary.total_games_trained,
                    "total_updates": summary.total_updates,
                    "elapsed_seconds": elapsed,
                    "budget_seconds": seconds,
                    "games_per_second": games_this_call / max(elapsed, 1e-12),
                    "last_batch_completed": summary.completed_games,
                    "last_batch_truncated": summary.truncated_games,
                }
            )
            last_reported_at = elapsed

    return {
        "chunks": chunks,
        "games": games_this_call,
        "updates": updates_this_call,
        "elapsed_seconds": time.perf_counter() - started_at,
        "checkpoint_path": str(destination),
    }


def _print_progress(event: Dict[str, object]) -> None:
    print(json.dumps(event, sort_keys=True), flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m azul_ai.imitation",
        description="Warm-start and time-bound an Azul PPO training run.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    pretrain = commands.add_parser(
        "pretrain", help="clone the heuristic policy from seeded self-play games"
    )
    pretrain.add_argument("--checkpoint", default="checkpoints/azul-agent-bc.pt")
    pretrain.add_argument("--games", type=int, default=10000)
    pretrain.add_argument("--epochs", type=int, default=4)
    pretrain.add_argument("--batch-size", type=int, default=1024)
    pretrain.add_argument("--learning-rate", type=float, default=3e-4)
    pretrain.add_argument("--seed", type=int, default=0)
    pretrain.add_argument("--hidden-size", type=int, default=128)
    pretrain.add_argument("--max-actions", type=int, default=1000)
    pretrain.add_argument("--max-collection-seconds", type=float)
    pretrain.add_argument("--torch-threads", type=int, default=1)

    ppo = commands.add_parser(
        "train-ppo", help="resume PPO in checkpointed chunks for a time budget"
    )
    ppo.add_argument("--initial-checkpoint", required=True)
    ppo.add_argument("--checkpoint", required=True)
    ppo.add_argument("--seconds", type=float, required=True)
    ppo.add_argument("--seed", type=int, default=0)
    ppo.add_argument("--games-per-update", type=int, default=32)
    ppo.add_argument("--self-play-fraction", type=float, default=0.4)
    ppo.add_argument("--checkpoint-opponent-fraction", type=float, default=0.2)
    ppo.add_argument("--torch-threads", type=int, default=1)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "pretrain":
        summary = pretrain_heuristic(
            checkpoint_path=args.checkpoint,
            games=args.games,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            seed=args.seed,
            hidden_size=args.hidden_size,
            max_actions_per_game=args.max_actions,
            max_collection_seconds=args.max_collection_seconds,
            torch_threads=args.torch_threads,
            progress_callback=_print_progress,
        )
    else:
        summary = train_ppo_for_seconds(
            initial_checkpoint=args.initial_checkpoint,
            checkpoint_path=args.checkpoint,
            seconds=args.seconds,
            seed=args.seed,
            games_per_update=args.games_per_update,
            self_play_fraction=args.self_play_fraction,
            checkpoint_opponent_fraction=args.checkpoint_opponent_fraction,
            torch_threads=args.torch_threads,
            progress_callback=_print_progress,
        )
    print(json.dumps(asdict(summary) if hasattr(summary, "__dataclass_fields__") else summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
