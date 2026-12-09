"""Export verified web games as human behavior-cloning examples."""

from __future__ import annotations

import argparse
import getpass
import json
import os
import sys
from pathlib import Path
from typing import Dict, Iterator, List, Sequence

from . import __version__
from .encoding import action_to_index, encode_observation, legal_action_mask
from .game import Action, legal_actions, new_game, step
from .storage import StorageError, SupabaseGameStore


def _completed_games(store: SupabaseGameStore, page_size: int) -> Iterator[Dict[str, object]]:
    offset = 0
    while True:
        page = store.list_completed_games(offset=offset, limit=page_size)
        yield from page
        if len(page) < page_size:
            return
        offset += len(page)


def _human_decisions(record: Dict[str, object]) -> List[Dict[str, object]]:
    if record.get("status") != "completed":
        raise ValueError("only completed games can be exported")
    try:
        seed = int(record["seed"])
        starting_player = int(record["starting_player"])
        human_player = int(record["human_player"])
        game_id = str(record["game_id"])
        bot_name = str(record["bot_name"])
        actions = record["actions"]
    except (KeyError, TypeError, ValueError):
        raise ValueError("game record is missing required fields") from None
    if human_player not in (0, 1) or starting_player not in (0, 1):
        raise ValueError("game record contains an invalid player index")
    if not isinstance(actions, list):
        raise ValueError("game record actions are not a list")

    state = new_game(seed=seed, starting_player=starting_player)
    examples = []
    for index, item in enumerate(actions):
        if not isinstance(item, dict) or not isinstance(item.get("action"), dict):
            raise ValueError("game record contains an invalid move")
        try:
            player = int(item["player"])
            actor = str(item["actor"])
            action = Action(
                source=int(item["action"]["source"]),
                color=int(item["action"]["color"]),
                destination=int(item["action"]["destination"]),
            )
        except (KeyError, TypeError, ValueError):
            raise ValueError("game record contains an invalid move") from None

        if player != state.current_player:
            raise ValueError("game record move order does not match the engine")
        expected_actor = "human" if player == human_player else "bot"
        if actor != expected_actor:
            raise ValueError("game record actor does not match the player")
        legal = legal_actions(state)
        if action not in legal:
            raise ValueError("game record contains an illegal move")

        if actor == "human":
            examples.append(
                {
                    "dataset_version": int(record.get("dataset_version", 1)),
                    "engine_version": str(record.get("engine_version", "unknown")),
                    "exporter_engine_version": __version__,
                    "game_id": game_id,
                    "decision_index": index,
                    "player": player,
                    "opponent": bot_name,
                    "observation": list(encode_observation(state, player)),
                    "legal_action_mask": list(legal_action_mask(state, legal)),
                    "action_index": action_to_index(action),
                    "action": {
                        "source": action.source,
                        "color": action.color,
                        "destination": action.destination,
                    },
                }
            )
        state = step(state, action).state

    if not state.game_over or state.result is None:
        raise ValueError("completed game replay did not end")
    if state.total_actions != int(record.get("total_actions", -1)):
        raise ValueError("stored action count does not match the replay")
    if list(state.result.final_scores) != record.get("final_scores"):
        raise ValueError("stored final scores do not match the replay")
    if list(state.result.winners) != record.get("winners"):
        raise ValueError("stored winner does not match the replay")

    outcome = state.result.outcome(human_player)
    score_margin = state.result.final_scores[human_player] - state.result.final_scores[1 - human_player]
    for example in examples:
        example["outcome"] = outcome
        example["score_margin"] = score_margin
    return examples


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="azul-ai-export-games",
        description="Export verified completed web games for behavior cloning.",
    )
    parser.add_argument(
        "--output",
        default="outputs/web-human-decisions.jsonl",
        help="destination JSONL file (default: outputs/web-human-decisions.jsonl)",
    )
    parser.add_argument(
        "--page-size",
        type=int,
        default=500,
        help="completed games to fetch per database request (1-1000)",
    )
    parser.add_argument(
        "--supabase-url",
        default=os.environ.get("SUPABASE_URL", ""),
        help="Supabase project URL (or set SUPABASE_URL)",
    )
    return parser


def main(argv: Sequence[str] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.page_size < 1 or args.page_size > 1000:
        raise SystemExit("--page-size must be between 1 and 1000")

    if not args.supabase_url:
        raise SystemExit("Pass --supabase-url or set SUPABASE_URL first.")
    service_key = os.environ.get("SUPABASE_SERVICE_ROLE_KEY", "")
    if not service_key:
        service_key = getpass.getpass("Supabase service key (input hidden): ")
    try:
        store = SupabaseGameStore(args.supabase_url, service_key)
    except ValueError as error:
        raise SystemExit(str(error)) from None

    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    game_count = decision_count = invalid_count = 0
    try:
        with destination.open("w", encoding="utf-8") as output:
            for record in _completed_games(store, args.page_size):
                game_count += 1
                try:
                    examples = _human_decisions(record)
                except (TypeError, ValueError) as error:
                    invalid_count += 1
                    print(
                        "Skipping an invalid completed game: {}".format(error),
                        file=sys.stderr,
                    )
                    continue
                for example in examples:
                    output.write(json.dumps(example, separators=(",", ":")) + "\n")
                    decision_count += 1
    except StorageError as error:
        raise SystemExit(str(error)) from None

    print(
        "Exported {} human decisions from {} completed games to {} ({} invalid games skipped).".format(
            decision_count, game_count, destination, invalid_count
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
