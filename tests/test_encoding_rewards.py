import unittest

from azul_ai.encoding import (
    ACTION_SIZE,
    FEATURE_SIZE,
    action_to_index,
    encode_observation,
    index_to_action,
    legal_action_mask,
)
from azul_ai.game import (
    Action,
    GameResult,
    RoundResult,
    legal_actions,
    new_game,
)
from azul_ai.rewards import rewards_for_objective, shaped_round_rewards
from azul_ai.training import compute_gae


class EncodingAndRewardTests(unittest.TestCase):
    def test_all_action_slots_round_trip(self):
        self.assertEqual(ACTION_SIZE, 180)
        for index in range(ACTION_SIZE):
            self.assertEqual(action_to_index(index_to_action(index)), index)

    def test_observation_size_and_legal_mask(self):
        state = new_game(seed=4)
        observation = encode_observation(state, player=0)
        actions = legal_actions(state)
        mask = legal_action_mask(state, actions)
        self.assertEqual(len(observation), FEATURE_SIZE)
        self.assertEqual(len(mask), ACTION_SIZE)
        self.assertEqual(sum(mask), len(actions))
        for action in actions:
            self.assertTrue(mask[action_to_index(action)])

    def test_observation_does_not_expose_hidden_draw_order(self):
        state = new_game(seed=11)
        reordered = state.__class__(
            seed=state.seed,
            rng_state=state.rng_state,
            players=state.players,
            factories=state.factories,
            center=state.center,
            first_player_marker_in_center=state.first_player_marker_in_center,
            bag=tuple(reversed(state.bag)),
            discard=state.discard,
            starting_player=state.starting_player,
            next_starting_player=state.next_starting_player,
            current_player=state.current_player,
            round_number=state.round_number,
            total_actions=state.total_actions,
            result=state.result,
        )
        self.assertEqual(
            encode_observation(state, player=0),
            encode_observation(reordered, player=0),
        )

    def test_round_rewards_telescope_to_official_game_outcome(self):
        first_round = RoundResult(
            round_number=1,
            scores_before=(0, 0),
            placement_points=(2, 0),
            floor_penalties=(0, 0),
            score_deltas=(2, 0),
            scores_after_penalties=(2, 0),
            completed_pattern_lines=((), ()),
            placements=(),
            next_starting_player=0,
            game_ended=False,
        )
        final_round = RoundResult(
            round_number=2,
            scores_before=(2, 0),
            placement_points=(1, 1),
            floor_penalties=(0, 0),
            score_deltas=(1, 1),
            scores_after_penalties=(3, 1),
            completed_pattern_lines=((), ()),
            placements=(),
            next_starting_player=0,
            game_ended=True,
        )
        final_result = GameResult(
            scores_before_bonuses=(3, 1),
            endgame_bonuses=(1, 0),
            final_scores=(4, 1),
            completed_rows=(1, 0),
            winners=(0,),
        )
        reward_first = shaped_round_rewards(first_round)
        reward_final = shaped_round_rewards(final_round, final_result)
        self.assertAlmostEqual(reward_first[0] + reward_final[0], 1.0)
        self.assertAlmostEqual(reward_first[1] + reward_final[1], -1.0)
        self.assertEqual(
            rewards_for_objective(first_round, objective="round_score"), (0.02, 0.0)
        )
        self.assertEqual(
            rewards_for_objective(final_round, final_result, objective="round_score"),
            (0.02, 0.01),
        )
        self.assertEqual(
            rewards_for_objective(first_round, objective="total_score"), (0.0, 0.0)
        )
        self.assertEqual(
            rewards_for_objective(final_round, final_result, objective="total_score"),
            (0.04, 0.01),
        )

    def test_gae_propagates_round_feedback_and_stops_at_terminal(self):
        advantages, returns = compute_gae(
            rewards=(0.0, 1.0),
            values=(0.0, 0.0),
            dones=(False, True),
            bootstrap_value=0.0,
            gamma=1.0,
            gae_lambda=1.0,
        )
        self.assertEqual(advantages, (1.0, 1.0))
        self.assertEqual(returns, (1.0, 1.0))


if __name__ == "__main__":
    unittest.main()
