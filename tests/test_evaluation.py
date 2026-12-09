import tempfile
import unittest
from pathlib import Path

from azul_ai.agents import HeuristicAgent, RandomAgent
from azul_ai.evaluation import (
    evaluate_matchup,
    play_game,
    replay_file,
    save_replay,
)
from azul_ai.game import Action, EMPTY, PlayerBoard, WALL_PATTERN, legal_actions, new_game, step
from test_support import state_with


class EvaluationTests(unittest.TestCase):
    def test_heuristic_recognizes_a_nearly_completed_wall_row(self):
        board = PlayerBoard(
            wall=(
                (EMPTY,) + WALL_PATTERN[0][1:],
                *PlayerBoard.empty().wall[1:],
            )
        )
        state = state_with(factory_tiles=[[0]], players=(board, PlayerBoard.empty()))
        value = HeuristicAgent()._action_value(state, Action(0, 0, 0))
        self.assertAlmostEqual(value, 6.55)

    def test_heuristic_opponent_help_cache_preserves_action_values(self):
        agent = HeuristicAgent(seed=7)
        state = new_game(seed=42)
        for _ in range(35):
            actions = legal_actions(state)
            cache = {}
            for action in actions:
                self.assertEqual(
                    agent._action_value(state, action),
                    agent._action_value(state, action, cache),
                )
            state = step(state, agent.select_action(state, actions)).state
            if state.game_over:
                break

    def test_saved_replay_reproduces_a_seeded_game(self):
        record = play_game(
            RandomAgent(seed=30),
            HeuristicAgent(seed=31),
            seed=32,
            starting_player=1,
        )
        self.assertFalse(record.truncated)

        with tempfile.TemporaryDirectory() as directory:
            replay_path = Path(directory) / "game.json"
            save_replay(
                str(replay_path),
                seed=record.seed,
                starting_player=record.starting_player,
                actions=record.actions,
            )
            replayed_state = replay_file(str(replay_path))

        self.assertEqual(replayed_state, record.final_state)

    def test_paired_evaluation_reports_results_and_throughput(self):
        summary = evaluate_matchup(
            lambda seed: HeuristicAgent(seed=seed),
            lambda seed: RandomAgent(seed=seed),
            paired_seeds=1,
            seed=40,
        )

        self.assertEqual(summary.paired_seeds, 1)
        self.assertEqual(summary.games_played, 2)
        self.assertEqual(
            summary.wins + summary.draws + summary.losses + summary.truncations,
            summary.games_played,
        )
        self.assertGreater(summary.elapsed_seconds, 0.0)
        self.assertGreater(summary.games_per_second, 0.0)


if __name__ == "__main__":
    unittest.main()
