"""Command-line entry points for play, replay, evaluation, and training."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, replace
from pathlib import Path
from typing import Optional, Sequence

from .agents import HeuristicAgent, RandomAgent
from .heuristic_v2 import StrategicHeuristicAgent, load_bot_config
from .evaluation import (
    evaluate_matchup,
    load_replay,
    play_game,
    replay_file,
    save_replay,
)


def _agent_factory(name: str, checkpoint: Optional[str], device: str,
                   heuristic_weights: Optional[str] = None):
    if name == "random":
        return lambda seed: RandomAgent(seed=seed)
    if name == "heuristic":
        return lambda seed: HeuristicAgent(seed=seed)
    if name == "heuristic-v2":
        weights, search = load_bot_config(heuristic_weights)
        return lambda seed: StrategicHeuristicAgent(
            seed=seed,
            weights=weights,
            search_tiles=search["tiles"],
            search_depth=search["depth"],
            search_width=search["width"],
            model_opponent=search["model_opponent"],
        )
    if name == "trained-v2":
        policy_path = heuristic_weights or str(Path(__file__).with_name("rl_agent.json"))
        weights, search = load_bot_config(policy_path)
        return lambda seed: StrategicHeuristicAgent(
            seed=seed,
            weights=weights,
            search_tiles=search["tiles"],
            search_depth=search["depth"],
            search_width=search["width"],
            model_opponent=search["model_opponent"],
        )
    if name == "alphazero":
        from .alphazero.evaluate import DEFAULT_WEIGHTS, AlphaZeroAgent, load_net

        net = load_net(checkpoint or DEFAULT_WEIGHTS)
        sims = int(os.environ.get("AZUL_ALPHAZERO_SIMS", "1024"))
        return lambda seed: AlphaZeroAgent(net, sims=sims)
    if not checkpoint:
        raise ValueError("{} requires the matching --checkpoint flag".format(name))
    from .training import PolicyAgent, load_policy_checkpoint

    model, _ = load_policy_checkpoint(checkpoint, device=device)
    return lambda seed: PolicyAgent(model, deterministic=True, device=device)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="azul-ai",
        description="Play, evaluate, and train two-player Azul agents.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    play_parser = commands.add_parser("play", help="play one seeded game")
    play_parser.add_argument("--agent-a", choices=("random", "heuristic", "heuristic-v2", "trained-v2", "checkpoint", "alphazero"), default="heuristic")
    play_parser.add_argument("--agent-b", choices=("random", "heuristic", "heuristic-v2", "trained-v2", "checkpoint", "alphazero"), default="random")
    play_parser.add_argument("--weights-a", help="heuristic-v2 weights JSON for agent A")
    play_parser.add_argument("--weights-b", help="heuristic-v2 weights JSON for agent B")
    play_parser.add_argument("--checkpoint-a", help="PPO checkpoint for 'checkpoint'; .azn weights for 'alphazero' (default: bundled alphazero-v1)")
    play_parser.add_argument("--checkpoint-b", help="PPO checkpoint for 'checkpoint'; .azn weights for 'alphazero' (default: bundled alphazero-v1)")
    play_parser.add_argument("--seed", type=int, default=0)
    play_parser.add_argument("--starting-player", type=int, choices=(0, 1), default=0)
    play_parser.add_argument("--max-actions", type=int, default=1000)
    play_parser.add_argument("--device", default="cpu")
    play_parser.add_argument("--save-replay")

    replay_parser = commands.add_parser("replay", help="replay a saved seed-and-actions file")
    replay_parser.add_argument("path")

    evaluate_parser = commands.add_parser("evaluate", help="run paired, seat-swapped games")
    evaluate_parser.add_argument("--agent-a", choices=("random", "heuristic", "heuristic-v2", "trained-v2", "checkpoint", "alphazero"), default="heuristic")
    evaluate_parser.add_argument("--agent-b", choices=("random", "heuristic", "heuristic-v2", "trained-v2", "checkpoint", "alphazero"), default="random")
    evaluate_parser.add_argument("--weights-a", help="heuristic-v2 weights JSON for agent A")
    evaluate_parser.add_argument("--weights-b", help="heuristic-v2 weights JSON for agent B")
    evaluate_parser.add_argument("--checkpoint-a", help="PPO checkpoint for 'checkpoint'; .azn weights for 'alphazero' (default: bundled alphazero-v1)")
    evaluate_parser.add_argument("--checkpoint-b", help="PPO checkpoint for 'checkpoint'; .azn weights for 'alphazero' (default: bundled alphazero-v1)")
    evaluate_parser.add_argument(
        "--games",
        type=int,
        default=10,
        help="number of paired tile seeds; two seat-swapped games are played per seed",
    )
    evaluate_parser.add_argument("--seed", type=int, default=0)
    evaluate_parser.add_argument("--max-actions", type=int, default=1000)
    evaluate_parser.add_argument("--device", default="cpu")

    serve_parser = commands.add_parser(
        "serve", help="open the local browser game table"
    )
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8000)
    serve_parser.add_argument(
        "--bot", choices=("random", "heuristic", "heuristic-v2", "trained-v2", "checkpoint", "alphazero"), default="heuristic"
    )
    serve_parser.add_argument(
        "--checkpoint", help="load a trained policy so it can be selected in the UI"
    )
    serve_parser.add_argument("--device", default="cpu")
    serve_parser.add_argument("--heuristic-weights", help="heuristic-v2 weights JSON")
    serve_parser.add_argument("--max-actions", type=int, default=1000)

    train_parser = commands.add_parser("train", help="train a shared policy with masked PPO")
    train_parser.add_argument(
        "--games",
        type=int,
        default=1000,
        help="games for this run; additional games when --resume is used",
    )
    train_parser.add_argument("--games-per-update", type=int)
    train_parser.add_argument("--max-actions", type=int)
    train_parser.add_argument("--seed", type=int)
    train_parser.add_argument("--checkpoint", default="checkpoints/azul-ppo.pt")
    train_parser.add_argument("--device")
    train_parser.add_argument("--learning-rate", type=float)
    train_parser.add_argument("--update-epochs", type=int)
    train_parser.add_argument("--minibatch-size", type=int)
    train_parser.add_argument("--self-play-fraction", type=float)
    train_parser.add_argument("--checkpoint-opponent-fraction", type=float)
    train_parser.add_argument(
        "--reward-objective",
        choices=("outcome", "round_score", "total_score"),
        help="optimize win/loss, score earned by round, or final game score",
    )
    train_parser.add_argument("--score-reward-scale", type=float)
    train_parser.add_argument(
        "--resume",
        action="store_true",
        help="continue training from --checkpoint (games are additional)",
    )

    rl_parser = commands.add_parser(
        "train-rl",
        help="improve heuristic-v2 weights and search by game outcomes",
    )
    rl_parser.add_argument("--state", default="outputs/azul-rl-state.json")
    rl_parser.add_argument("--best", default="outputs/azul-rl-best.json")
    rl_parser.add_argument("--seconds", type=float, default=600.0)
    rl_parser.add_argument("--seed", type=int, default=20261212)
    rl_parser.add_argument("--pairs", type=int, default=6)
    rl_parser.add_argument("--target-win-rate", type=float, default=0.8)
    return parser


def _print_game_record(record) -> None:
    payload = {
        "seed": record.seed,
        "starting_player": record.starting_player,
        "actions": len(record.actions),
        "final_scores": record.final_scores,
        "truncated": record.truncated,
        "result": asdict(record.result) if record.result is not None else None,
    }
    print(json.dumps(payload, indent=2))


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "play":
        factory_a = _agent_factory(args.agent_a, args.checkpoint_a, args.device, args.weights_a)
        factory_b = _agent_factory(args.agent_b, args.checkpoint_b, args.device, args.weights_b)
        record = play_game(
            factory_a(args.seed * 4),
            factory_b(args.seed * 4 + 1),
            seed=args.seed,
            starting_player=args.starting_player,
            max_actions=args.max_actions,
        )
        if args.save_replay:
            save_replay(
                args.save_replay,
                seed=record.seed,
                starting_player=record.starting_player,
                actions=record.actions,
            )
        _print_game_record(record)
        return 0

    if args.command == "replay":
        state = replay_file(args.path)
        payload = {
            "game_over": state.game_over,
            "round_number": state.round_number,
            "total_actions": state.total_actions,
            "scores": state.scores,
            "result": asdict(state.result) if state.result is not None else None,
        }
        print(json.dumps(payload, indent=2))
        return 0

    if args.command == "evaluate":
        factory_a = _agent_factory(args.agent_a, args.checkpoint_a, args.device, args.weights_a)
        factory_b = _agent_factory(args.agent_b, args.checkpoint_b, args.device, args.weights_b)
        summary = evaluate_matchup(
            factory_a,
            factory_b,
            paired_seeds=args.games,
            seed=args.seed,
            max_actions=args.max_actions,
        )
        print(json.dumps(asdict(summary), indent=2))
        return 0

    if args.command == "serve":
        from .web import serve

        serve(
            host=args.host,
            port=args.port,
            bot=args.bot,
            checkpoint=args.checkpoint,
            device=args.device,
            max_actions=args.max_actions,
            heuristic_weights_path=args.heuristic_weights,
        )
        return 0

    if args.command == "train":
        from .training import PPOConfig, load_training_config, train_self_play

        if args.resume and not Path(args.checkpoint).is_file():
            raise FileNotFoundError(
                "cannot resume: checkpoint does not exist: {}".format(args.checkpoint)
            )
        config = (
            load_training_config(args.checkpoint)
            if args.resume
            else PPOConfig()
        )
        overrides = {"total_games": args.games}
        optional_overrides = {
            "games_per_update": args.games_per_update,
            "max_actions_per_game": args.max_actions,
            "seed": args.seed,
            "device": args.device,
            "learning_rate": args.learning_rate,
            "update_epochs": args.update_epochs,
            "minibatch_size": args.minibatch_size,
            "self_play_fraction": args.self_play_fraction,
            "checkpoint_opponent_fraction": args.checkpoint_opponent_fraction,
            "reward_objective": args.reward_objective,
            "score_reward_scale": args.score_reward_scale,
        }
        overrides.update(
            {key: value for key, value in optional_overrides.items() if value is not None}
        )
        config = replace(config, **overrides)

        def report(event):
            print(json.dumps(event))

        summary = train_self_play(
            config=config,
            checkpoint_path=args.checkpoint,
            progress_callback=report,
            resume_from=args.checkpoint if args.resume else None,
        )
        print(json.dumps(asdict(summary), indent=2))
        return 0

    if args.command == "train-rl":
        from .rl_training import train_policy_search

        summary = train_policy_search(
            state_path=args.state,
            best_path=args.best,
            seconds=args.seconds,
            seed=args.seed,
            paired_seeds=args.pairs,
            target_win_rate=args.target_win_rate,
            progress_callback=lambda event: print(json.dumps(event), flush=True),
        )
        print(json.dumps(summary, indent=2))
        return 0

    raise AssertionError("unhandled command")
