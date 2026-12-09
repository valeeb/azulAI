import random
import unittest

from azul_ai.encoding import action_to_index, legal_action_mask
from azul_ai.game import legal_actions, new_game, replay_actions, step, tile_counts
from azul_ai.rewards import shaped_round_rewards


class SeededSimulationTests(unittest.TestCase):
    def test_seeded_full_games_preserve_invariants_and_replay(self):
        for seed in (7, 11, 13, 17, 19):
            state = new_game(seed=seed, starting_player=seed % 2)
            choice_rng = random.Random(seed + 1000)
            actions = []
            total_rewards = [0.0, 0.0]

            while not state.game_over and len(actions) < 1000:
                available = legal_actions(state)
                self.assertTrue(available)
                mask = legal_action_mask(state, available)
                self.assertEqual(len(mask), 180)
                self.assertEqual(sum(mask), len(available))
                self.assertTrue(all(mask[action_to_index(action)] for action in available))

                result = step(state, choice_rng.choice(available))
                actions.append(result.action)
                state = result.state
                self.assertEqual(tile_counts(state), (20, 20, 20, 20, 20))
                if result.round_result is not None:
                    rewards = shaped_round_rewards(
                        result.round_result, result.game_result
                    )
                    for player in (0, 1):
                        total_rewards[player] += rewards[player]

            self.assertTrue(state.game_over, "seeded game exceeded the watchdog")
            for player in (0, 1):
                self.assertAlmostEqual(
                    total_rewards[player], state.result.outcome(player)
                )
            self.assertEqual(
                replay_actions(seed, tuple(actions), starting_player=seed % 2),
                state,
            )


if __name__ == "__main__":
    unittest.main()
