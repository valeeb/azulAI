import io
import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from azul_ai.web import WebError, _handler_for, _WebApplication


class WebApplicationTests(unittest.TestCase):
    def test_missing_rust_extension_disables_alphazero(self):
        with patch.dict(sys.modules, {"azul_fast": types.ModuleType("azul_fast")}):
            app = _WebApplication("heuristic", None, "cpu", max_actions=3)
        self.assertNotIn("alphazero", app.bot_options)

    def test_game_flow_hides_private_state_and_honors_watchdog(self):
        app = _WebApplication("random", None, "cpu", max_actions=3)
        state = app.create_game({"seed": 31, "human_player": 0})
        self.assertTrue(state["human_turn"])
        self.assertNotIn("bag", state)
        self.assertNotIn("discard", state)
        self.assertNotIn("rng_state", state)

        state = app.play_human_action(state["game_id"], state["legal_actions"][0])
        self.assertEqual(state["total_actions"], 2)
        self.assertTrue(state["human_turn"])
        self.assertEqual(len(state["history"]), 2)

        state = app.play_human_action(state["game_id"], state["legal_actions"][0])
        self.assertTrue(state["truncated"])
        self.assertFalse(state["game_over"])
        with self.assertRaises(WebError) as error:
            app.play_human_action(state["game_id"], {"source": 0, "color": 0, "destination": 0})
        self.assertEqual(error.exception.status, 409)

    def test_negative_content_length_is_rejected_without_reading(self):
        app = _WebApplication("random", None, "cpu", max_actions=3)
        handler = _handler_for(app)
        body = Mock(wraps=io.BytesIO(b"{}"))
        request = SimpleNamespace(headers={"Content-Length": "-1"}, rfile=body)
        with self.assertRaises(WebError) as error:
            handler._read_json(request)
        self.assertEqual(error.exception.status, 400)
        body.read.assert_not_called()


if __name__ == "__main__":
    unittest.main()
