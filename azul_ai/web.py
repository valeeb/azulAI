"""Local browser UI for inspecting and playing two-player Azul games."""

from __future__ import annotations

import json
import logging
import mimetypes
import os
import re
import secrets
import threading
import uuid
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.parse import urlparse

from . import __version__
from .agents import Agent, HeuristicAgent, RandomAgent, observe_transition
from .heuristic_v2 import StrategicHeuristicAgent, load_bot_config
from .game import (
    COLOR_NAMES,
    FLOOR_DESTINATION,
    PATTERN_LINE_CAPACITIES,
    Action,
    GameState,
    StepResult,
    legal_actions,
    new_game,
    step,
)
from .storage import StorageError, SupabaseGameStore


DATASET_VERSION = 1
MAX_CACHED_SESSIONS = 256


class WebError(Exception):
    """An expected API error with an HTTP status code."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


@dataclass
class GameSession:
    game_id: str
    seed: int
    initial_starting_player: int
    state: GameState
    human_player: int
    bot_name: str
    bot_agent: Agent
    max_actions: int
    history: List[Dict[str, object]] = field(default_factory=list)
    actions: List[Dict[str, object]] = field(default_factory=list)
    abandoned: bool = False


def _action_json(action: Action) -> Dict[str, int]:
    return {
        "source": action.source,
        "color": action.color,
        "destination": action.destination,
    }


def _event_for_step(result: StepResult, human_player: int, bot_name: str) -> Dict[str, object]:
    action = result.action
    event = result.turn_event
    source_name = "Center" if action.source == 5 else "Factory {}".format(action.source + 1)
    if action.destination == FLOOR_DESTINATION:
        destination_name = "the floor"
    else:
        destination_name = "pattern line {}".format(action.destination + 1)
    bot_label = {
        "heuristic-v2": "Heuristic v2 bot",
        "trained-v2": "Trained v2 bot",
    }.get(bot_name, bot_name.title())
    actor = "You" if event.player == human_player else bot_label
    message = "{} (Player {}) took {} {} from {} to {}.".format(
        actor,
        event.player + 1,
        event.picked_count,
        COLOR_NAMES[action.color],
        source_name,
        destination_name,
    )
    if event.marker_taken:
        message += " The first-player marker went to the floor."
    if event.placed_on_floor:
        message += " {} tile(s) went to the floor.".format(event.placed_on_floor)
    if event.discarded_overflow:
        message += " {} overflow tile(s) were discarded.".format(
            event.discarded_overflow
        )

    round_result = result.round_result
    if round_result is not None:
        scores = round_result.scores_after_penalties
        placement = round_result.placement_points
        penalties = round_result.floor_penalties
        message += " Round {}: placement +{}–+{}, floor penalties {}–{}, scores {}–{}.".format(
            round_result.round_number,
            placement[0],
            placement[1],
            penalties[0],
            penalties[1],
            scores[0],
            scores[1],
        )
    if result.game_result is not None:
        winners = result.game_result.winners
        if len(winners) == 2:
            winner_text = "The game was a draw."
        else:
            winner_text = "Player {} won.".format(winners[0] + 1)
        message += " {} Final scores: {}–{}.".format(
            winner_text,
            result.game_result.final_scores[0],
            result.game_result.final_scores[1],
        )
    return {
        "player": event.player,
        "action": _action_json(action),
        "message": message,
    }


def public_game_state(session: GameSession) -> Dict[str, object]:
    """Build the browser view without bag, discard or random-generator data."""
    state = session.state
    human_turn = (
        not state.game_over
        and state.total_actions < session.max_actions
        and state.current_player == session.human_player
    )
    players = []
    for player_index, board in enumerate(state.players):
        players.append(
            {
                "index": player_index,
                "is_human": player_index == session.human_player,
                "score": board.score,
                "wall": [
                    [None if color < 0 else COLOR_NAMES[color] for color in row]
                    for row in board.wall
                ],
                "pattern_lines": [
                    {
                        "capacity": PATTERN_LINE_CAPACITIES[row],
                        "tiles": [COLOR_NAMES[color] for color in line],
                    }
                    for row, line in enumerate(board.pattern_lines)
                ],
                "floor_tiles": [COLOR_NAMES[color] for color in board.floor_tiles],
                "marker_on_floor": board.marker_on_floor,
            }
        )

    result = state.result
    game_result = None
    if result is not None:
        game_result = {
            "final_scores": list(result.final_scores),
            "scores_before_bonuses": list(result.scores_before_bonuses),
            "endgame_bonuses": list(result.endgame_bonuses),
            "completed_rows": list(result.completed_rows),
            "winners": list(result.winners),
        }

    return {
        "game_id": session.game_id,
        "round_number": state.round_number,
        "total_actions": state.total_actions,
        "current_player": state.current_player,
        "human_player": session.human_player,
        "bot_name": session.bot_name,
        "human_turn": human_turn,
        "game_over": state.game_over,
        "truncated": not state.game_over and state.total_actions >= session.max_actions,
        "max_actions": session.max_actions,
        "starting_player": state.starting_player,
        "first_player_marker_in_center": state.first_player_marker_in_center,
        "players": players,
        "factories": [list(factory) for factory in state.factories],
        "center": list(state.center),
        "legal_actions": (
            [_action_json(action) for action in legal_actions(state)] if human_turn else []
        ),
        "result": game_result,
        "history": session.history[-24:],
        "colors": list(COLOR_NAMES),
    }


class _WebApplication:
    def __init__(
        self,
        default_bot: str,
        checkpoint_path: Optional[str],
        device: str,
        max_actions: int,
        store: Optional[SupabaseGameStore] = None,
        heuristic_weights_path: Optional[str] = None,
    ) -> None:
        self.default_bot = default_bot
        self.device = device
        self.max_actions = max_actions
        self.sessions: Dict[str, GameSession] = {}
        self.lock = threading.RLock()
        self.store = store if store is not None else SupabaseGameStore.from_env()
        origins = os.environ.get(
            "AZUL_ALLOWED_ORIGINS",
            "https://valeeb.github.io,http://localhost:8000,http://127.0.0.1:8000",
        )
        self.allowed_origins = {
            origin.strip().rstrip("/") for origin in origins.split(",") if origin.strip()
        }
        self.checkpoint_model = None
        self.heuristic_weights, self.heuristic_search = load_bot_config(
            heuristic_weights_path
        )
        self.trained_v2_weights, self.trained_v2_search = load_bot_config(
            str(Path(__file__).with_name("rl_agent.json"))
        )
        self.bot_options = ["heuristic", "heuristic-v2", "trained-v2", "random"]
        if checkpoint_path:
            from .training import PolicyAgent, load_policy_checkpoint

            self.checkpoint_model, _ = load_policy_checkpoint(
                checkpoint_path, device=device
            )
            self.PolicyAgent = PolicyAgent
            self.bot_options.append("checkpoint")
        else:
            self.PolicyAgent = None
        self.alphazero_net = None
        try:  # optional: needs the azul_fast extension (pip install ./azul_fast)
            from .alphazero.evaluate import DEFAULT_WEIGHTS, load_net

            self.alphazero_net = load_net(DEFAULT_WEIGHTS)
        except ImportError:
            pass
        else:
            self.bot_options.append("alphazero")
        if default_bot not in self.bot_options:
            raise ValueError(
                "bot '{}' is unavailable; pass --checkpoint to enable a checkpoint bot".format(
                    default_bot
                )
            )

    def _make_bot(self, name: str, seed: int) -> Agent:
        if name == "random":
            return RandomAgent(seed=seed)
        if name == "heuristic":
            return HeuristicAgent(seed=seed)
        if name == "heuristic-v2":
            return StrategicHeuristicAgent(
                seed=seed,
                weights=self.heuristic_weights,
                search_tiles=self.heuristic_search["tiles"],
                search_depth=self.heuristic_search["depth"],
                search_width=self.heuristic_search["width"],
                model_opponent=self.heuristic_search["model_opponent"],
            )
        if name == "trained-v2":
            return StrategicHeuristicAgent(
                seed=seed,
                weights=self.trained_v2_weights,
                search_tiles=self.trained_v2_search["tiles"],
                search_depth=self.trained_v2_search["depth"],
                search_width=self.trained_v2_search["width"],
                model_opponent=self.trained_v2_search["model_opponent"],
            )
        if name == "alphazero" and self.alphazero_net is not None:
            from .alphazero.evaluate import AlphaZeroAgent

            return AlphaZeroAgent(self.alphazero_net, sims=int(os.environ.get("AZUL_ALPHAZERO_SIMS", "1024")))
        if name == "checkpoint" and self.checkpoint_model is not None:
            return self.PolicyAgent(
                self.checkpoint_model, deterministic=True, device=self.device
            )
        raise WebError(400, "That bot is not available on this server.")

    def _advance_to_human(self, session: GameSession) -> None:
        while (
            not session.state.game_over
            and session.state.current_player != session.human_player
            and session.state.total_actions < session.max_actions
        ):
            actions = legal_actions(session.state)
            if not actions:
                raise RuntimeError("nonterminal state has no legal actions")
            action = session.bot_agent.select_action(session.state, actions)
            if action not in actions:
                raise RuntimeError("bot selected an illegal action")
            result = step(session.state, action)
            observe_transition(session.bot_agent, session.state, result)
            session.state = result.state
            session.actions.append(
                {
                    "player": result.turn_event.player,
                    "actor": "bot",
                    "action": _action_json(action),
                }
            )
            session.history.append(
                _event_for_step(result, session.human_player, session.bot_name)
            )

    @staticmethod
    def _to_json_tree(value):
        if isinstance(value, tuple):
            return [_WebApplication._to_json_tree(item) for item in value]
        if isinstance(value, list):
            return [_WebApplication._to_json_tree(item) for item in value]
        return value

    @staticmethod
    def _to_tuple_tree(value):
        if isinstance(value, list):
            return tuple(_WebApplication._to_tuple_tree(item) for item in value)
        return value

    def _record_for_session(self, session: GameSession) -> Dict[str, object]:
        state = session.state
        if session.abandoned:
            status = "abandoned"
        elif state.game_over:
            status = "completed"
        elif state.total_actions >= session.max_actions:
            status = "truncated"
        else:
            status = "in_progress"

        result = state.result
        now = datetime.now(timezone.utc).isoformat()
        bot_rng = getattr(session.bot_agent, "rng", None)
        rng_state = bot_rng.getstate() if bot_rng is not None else None
        return {
            "game_id": session.game_id,
            "seed": session.seed,
            "starting_player": session.initial_starting_player,
            "human_player": session.human_player,
            # Keep the existing database enum compatible while distinguishing the
            # trained policy in bot_version for restore and analytics.
            "bot_name": (
                "heuristic-v2" if session.bot_name == "trained-v2" else session.bot_name
            ),
            "engine_version": __version__,
            "dataset_version": DATASET_VERSION,
            "bot_version": "{}:{}".format(__version__, session.bot_name),
            "status": status,
            "max_actions": session.max_actions,
            "total_actions": state.total_actions,
            "actions": session.actions,
            "bot_rng_state": self._to_json_tree(rng_state),
            "final_scores": list(result.final_scores) if result is not None else None,
            "winners": list(result.winners) if result is not None else None,
            "replay_valid": True,
            "updated_at": now,
            "completed_at": now if status in ("completed", "truncated", "abandoned") else None,
        }

    def _persist(self, session: GameSession) -> None:
        if self.store is None:
            return
        try:
            self.store.upsert_game(self._record_for_session(session))
        except StorageError as error:
            logging.warning("Game %s could not be saved: %s", session.game_id, error)
            raise WebError(503, "Game data could not be saved. Please try that move again.") from None

    def _remember(self, session: GameSession) -> None:
        self.sessions[session.game_id] = session
        while len(self.sessions) > MAX_CACHED_SESSIONS:
            oldest_id = next(iter(self.sessions))
            if oldest_id == session.game_id and len(self.sessions) > 1:
                oldest_id = next(iter(list(self.sessions)[1:]))
            self.sessions.pop(oldest_id, None)

    def _restore_session(self, record: Dict[str, object]) -> GameSession:
        try:
            seed = int(record["seed"])
            starting_player = int(record["starting_player"])
            human_player = int(record["human_player"])
            bot_name = str(record["bot_name"])
            bot_version = str(record.get("bot_version", ""))
            if bot_name == "heuristic-v2" and bot_version.endswith(":trained-v2"):
                bot_name = "trained-v2"
            game_id = str(record["game_id"])
            max_actions = int(record["max_actions"])
            action_records = record["actions"]
        except (KeyError, TypeError, ValueError):
            raise WebError(500, "The saved game record is incomplete.") from None
        if (
            human_player not in (0, 1)
            or starting_player not in (0, 1)
            or max_actions < 1
            or bot_name not in self.bot_options
            or not isinstance(action_records, list)
        ):
            raise WebError(500, "The saved game record is invalid.")

        session = GameSession(
            game_id=game_id,
            seed=seed,
            initial_starting_player=starting_player,
            state=new_game(seed=seed, starting_player=starting_player),
            human_player=human_player,
            bot_name=bot_name,
            bot_agent=self._make_bot(bot_name, seed * 4 + 1),
            max_actions=max_actions,
            abandoned=record.get("status") == "abandoned",
        )
        for item in action_records:
            if not isinstance(item, dict) or not isinstance(item.get("action"), dict):
                raise WebError(500, "The saved game contains an invalid move record.")
            try:
                player = int(item["player"])
                actor = str(item["actor"])
                action = Action(
                    source=int(item["action"]["source"]),
                    color=int(item["action"]["color"]),
                    destination=int(item["action"]["destination"]),
                )
            except (KeyError, TypeError, ValueError):
                raise WebError(500, "The saved game contains an invalid move record.") from None
            if player != session.state.current_player:
                raise WebError(500, "The saved game move order is invalid.")
            expected_actor = "human" if player == human_player else "bot"
            if actor != expected_actor or action not in legal_actions(session.state):
                raise WebError(500, "The saved game contains an illegal move.")
            result = step(session.state, action)
            observe_transition(session.bot_agent, session.state, result)
            session.state = result.state
            session.actions.append(
                {"player": player, "actor": actor, "action": _action_json(action)}
            )
            session.history.append(
                _event_for_step(result, human_player, bot_name)
            )

        if session.state.total_actions != int(record.get("total_actions", -1)):
            raise WebError(500, "The saved game action count is invalid.")
        rng_state = record.get("bot_rng_state")
        bot_rng = getattr(session.bot_agent, "rng", None)
        if rng_state is not None and bot_rng is not None:
            try:
                bot_rng.setstate(self._to_tuple_tree(rng_state))
            except (TypeError, ValueError):
                raise WebError(500, "The saved bot state is invalid.") from None
        return session

    def create_game(self, data: Dict[str, object]) -> Dict[str, object]:
        try:
            human_player = int(data.get("human_player", 0))
            starting_player = int(data.get("starting_player", 0))
            bot_name = str(data.get("bot", self.default_bot))
        except (TypeError, ValueError):
            raise WebError(400, "Seed, player and starting-player values must be integers.")
        if human_player not in (0, 1) or starting_player not in (0, 1):
            raise WebError(400, "Player and starting-player values must be 0 or 1.")
        if bot_name not in self.bot_options:
            raise WebError(400, "That bot is not available on this server.")

        game_id = uuid.uuid4().hex
        # The seed stays on the server so browser users cannot inspect future draws.
        seed = secrets.randbelow(2 ** 63 - 1)
        session = GameSession(
            game_id=game_id,
            seed=seed,
            initial_starting_player=starting_player,
            state=new_game(seed=seed, starting_player=starting_player),
            human_player=human_player,
            bot_name=bot_name,
            bot_agent=self._make_bot(bot_name, seed * 4 + 1),
            max_actions=self.max_actions,
        )
        with self.lock:
            self._advance_to_human(session)
            self._persist(session)
            self._remember(session)
            return public_game_state(session)

    def get_game(self, game_id: str) -> Dict[str, object]:
        if not re.fullmatch(r"[0-9a-f]{32}", game_id):
            raise WebError(404, "Game not found. Start a new game to continue.")
        with self.lock:
            session = self.sessions.get(game_id)
            if session is None:
                if self.store is not None:
                    try:
                        record = self.store.get_game(game_id)
                    except StorageError as error:
                        logging.warning("Game %s could not be loaded: %s", game_id, error)
                        raise WebError(503, "Game data could not be loaded. Please try again.") from None
                    if record is not None:
                        session = self._restore_session(record)
                        self._remember(session)
                if session is None:
                    raise WebError(404, "Game not found. Start a new game to continue.")
            return public_game_state(session)

    def play_human_action(
        self, game_id: str, data: Dict[str, object]
    ) -> Dict[str, object]:
        try:
            action = Action(
                source=int(data["source"]),
                color=int(data["color"]),
                destination=int(data["destination"]),
            )
        except (KeyError, TypeError, ValueError):
            raise WebError(400, "The action must include valid source, color and destination values.")

        with self.lock:
            session = self.sessions.get(game_id)
            if session is None:
                raise WebError(404, "Game not found. Start a new game to continue.")
            if session.state.game_over:
                raise WebError(409, "This game has already ended.")
            if session.state.total_actions >= session.max_actions:
                raise WebError(409, "This game reached the action limit.")
            if session.state.current_player != session.human_player:
                raise WebError(409, "It is the bot's turn.")
            if action not in legal_actions(session.state):
                raise WebError(400, "That move is not legal in the current state.")

            previous_state = session.state
            previous_action_count = len(session.actions)
            previous_history_count = len(session.history)
            bot_rng = getattr(session.bot_agent, "rng", None)
            previous_bot_rng_state = bot_rng.getstate() if bot_rng is not None else None
            previous_tracker = deepcopy(getattr(session.bot_agent, "tracker", None))
            result = step(session.state, action)
            observe_transition(session.bot_agent, session.state, result)
            session.state = result.state
            session.actions.append(
                {
                    "player": result.turn_event.player,
                    "actor": "human",
                    "action": _action_json(action),
                }
            )
            session.history.append(
                _event_for_step(result, session.human_player, session.bot_name)
            )
            self._advance_to_human(session)
            try:
                self._persist(session)
            except WebError:
                session.state = previous_state
                del session.actions[previous_action_count:]
                del session.history[previous_history_count:]
                if previous_bot_rng_state is not None and bot_rng is not None:
                    bot_rng.setstate(previous_bot_rng_state)
                if previous_tracker is not None:
                    session.bot_agent.tracker = previous_tracker
                raise
            return public_game_state(session)


def _handler_for(app: _WebApplication):
    class GameRequestHandler(BaseHTTPRequestHandler):
        server_version = "azul-ai/{}".format(__version__)

        def _send_cors_headers(self) -> None:
            origin = self.headers.get("Origin", "").rstrip("/")
            if origin and origin in app.allowed_origins:
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Vary", "Origin")

        def _send_json(self, payload: Dict[str, object], status: int = 200) -> None:
            body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self._send_cors_headers()
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self) -> None:  # noqa: N802 - required by BaseHTTPRequestHandler.
            if not urlparse(self.path).path.startswith("/api/"):
                self._send_json({"error": "Not found."}, status=404)
                return
            origin = self.headers.get("Origin", "").rstrip("/")
            if origin and origin not in app.allowed_origins:
                self._send_json({"error": "This website is not allowed to use the game API."}, status=403)
                return
            self.send_response(204)
            self._send_cors_headers()
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Access-Control-Max-Age", "600")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def _read_json(self) -> Dict[str, object]:
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                raise WebError(400, "Invalid request length.")
            if length < 0:
                raise WebError(400, "Invalid request length.")
            if length > 65536:
                raise WebError(413, "Request body is too large.")
            if length == 0:
                return {}
            try:
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                raise WebError(400, "Request body must be valid JSON.")
            if not isinstance(payload, dict):
                raise WebError(400, "Request body must be a JSON object.")
            return payload

        def _send_static(self, filename: str) -> None:
            asset_path = Path(__file__).parent / "web_assets" / filename
            if not asset_path.is_file():
                self._send_json({"error": "Web app assets are missing."}, status=500)
                return
            body = asset_path.read_bytes()
            content_type = mimetypes.guess_type(filename)[0] or "application/octet-stream"
            if content_type.startswith("text/") or content_type in (
                "application/javascript",
                "application/json",
            ):
                content_type += "; charset=utf-8"
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(body)

        def _handle_error(self, error: Exception) -> None:
            if isinstance(error, WebError):
                self._send_json({"error": str(error)}, status=error.status)
            elif isinstance(error, (ValueError, TypeError, KeyError)):
                self._send_json({"error": str(error)}, status=400)
            else:
                logging.exception("Unhandled Azul web request error", exc_info=error)
                self._send_json({"error": "The server could not complete that request."}, status=500)

        def do_GET(self) -> None:  # noqa: N802 - required by BaseHTTPRequestHandler.
            path = urlparse(self.path).path
            try:
                if path == "/api/meta":
                    self._send_json(
                        {
                            "bots": app.bot_options,
                            "default_bot": app.default_bot,
                            "recording_enabled": app.store is not None,
                            "colors": list(COLOR_NAMES),
                            "floor_penalties": [-1, -1, -2, -2, -2, -3, -3],
                        }
                    )
                elif path.startswith("/api/games/"):
                    game_id = path.split("/")[3] if len(path.split("/")) > 3 else ""
                    self._send_json(app.get_game(game_id))
                else:
                    filenames = {
                        "/": "index.html",
                        "/app.js": "app.js",
                        "/config.js": "config.js",
                        "/styles.css": "styles.css",
                    }
                    filename = filenames.get(path)
                    if filename is None:
                        self._send_json({"error": "Not found."}, status=404)
                    else:
                        self._send_static(filename)
            except Exception as error:
                self._handle_error(error)

        def do_POST(self) -> None:  # noqa: N802 - required by BaseHTTPRequestHandler.
            path = urlparse(self.path).path
            try:
                origin = self.headers.get("Origin", "").rstrip("/")
                if origin and origin not in app.allowed_origins:
                    raise WebError(403, "This website is not allowed to use the game API.")
                payload = self._read_json()
                if path == "/api/games":
                    self._send_json(app.create_game(payload), status=201)
                    return
                parts = path.strip("/").split("/")
                if len(parts) == 4 and parts[0] == "api" and parts[1] == "games" and parts[3] == "actions":
                    self._send_json(app.play_human_action(parts[2], payload))
                    return
                self._send_json({"error": "Not found."}, status=404)
            except Exception as error:
                self._handle_error(error)

        def log_message(self, format_string: str, *args) -> None:
            logging.info("%s - %s", self.address_string(), format_string % args)

    return GameRequestHandler


def serve(
    host: str = "127.0.0.1",
    port: int = 8000,
    bot: str = "heuristic",
    checkpoint: Optional[str] = None,
    device: str = "cpu",
    max_actions: int = 1000,
    heuristic_weights_path: Optional[str] = None,
) -> None:
    """Run the local game UI until interrupted by the user."""
    if max_actions < 1:
        raise ValueError("max_actions must be positive")
    app = _WebApplication(
        default_bot=bot,
        checkpoint_path=checkpoint,
        device=device,
        max_actions=max_actions,
        heuristic_weights_path=heuristic_weights_path,
    )
    server = ThreadingHTTPServer((host, port), _handler_for(app))
    actual_host, actual_port = server.server_address[:2]
    display_host = "localhost" if actual_host == "127.0.0.1" else actual_host
    print("Azul is ready at http://{}:{}/ (press Ctrl+C to stop)".format(display_host, actual_port))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping Azul web server.")
    finally:
        server.server_close()
