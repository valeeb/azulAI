import unittest
import tempfile
from dataclasses import replace
from pathlib import Path

from azul_ai import training
from azul_ai.training import PPOConfig, PolicyTransition, _assign_round_feedback


def make_transition(action_index):
    return PolicyTransition(
        observation=(0.0,),
        legal_mask=(True,),
        action_index=action_index,
        old_log_probability=0.0,
        value=0.0,
    )


class TrainingFeedbackTests(unittest.TestCase):
    def test_config_rejects_invalid_probability_and_ppo_ranges(self):
        with self.assertRaises(ValueError):
            PPOConfig(gamma=1.1)
        with self.assertRaises(ValueError):
            PPOConfig(self_play_fraction=0.8, checkpoint_opponent_fraction=0.3)

    def test_training_explains_optional_pytorch_dependency(self):
        if training.torch is None:
            with self.assertRaisesRegex(RuntimeError, "requires PyTorch"):
                training.train_self_play(
                    config=PPOConfig(total_games=1), checkpoint_path=None
                )

    def test_round_feedback_reaches_both_players_when_one_did_not_act(self):
        player_zero = [make_transition(0), make_transition(1)]
        player_one = [make_transition(2)]
        last_transition_index = [1, None]

        _assign_round_feedback(
            (player_zero, player_one),
            last_transition_index,
            rewards=(0.25, -0.25),
            terminal=True,
        )

        self.assertEqual(player_zero[0].reward, 0.0)
        self.assertEqual(player_zero[1].reward, 0.25)
        self.assertEqual(player_one[0].reward, -0.25)
        self.assertTrue(player_zero[1].done)
        self.assertTrue(player_one[0].done)
        self.assertEqual(last_transition_index, [None, None])

    @unittest.skipIf(training.torch is None, "PyTorch is not installed")
    def test_policy_collection_does_not_build_gradients(self):
        model = training.ActorCritic(hidden_size=8)
        grad_enabled = []
        handle = model.register_forward_hook(
            lambda module, inputs, output: grad_enabled.append(training.torch.is_grad_enabled())
        )
        try:
            training._collect_game(
                model, game_seed=5, train_players=(True, True), opponent_agents={},
                max_actions=4, device="cpu", reward_objective="outcome",
                score_reward_scale=100.0, reward_function=None,
            )
        finally:
            handle.remove()
        self.assertTrue(grad_enabled)
        self.assertFalse(any(grad_enabled))

    @unittest.skipIf(training.torch is None, "PyTorch is not installed")
    def test_resume_matches_uninterrupted_training_at_update_boundary(self):
        config = PPOConfig(
            total_games=4, games_per_update=2, max_actions_per_game=12,
            hidden_size=8, update_epochs=1, minibatch_size=32, seed=13,
        )
        with tempfile.TemporaryDirectory() as directory:
            uninterrupted_path = str(Path(directory) / "uninterrupted.pt")
            resumed_path = str(Path(directory) / "resumed.pt")
            training.train_self_play(config, checkpoint_path=uninterrupted_path)
            partial_config = replace(config, total_games=2)
            training.train_self_play(partial_config, checkpoint_path=resumed_path)
            training.train_self_play(
                partial_config, checkpoint_path=resumed_path, resume_from=resumed_path
            )
            uninterrupted = training._load_checkpoint_payload(uninterrupted_path, "cpu")
            resumed = training._load_checkpoint_payload(resumed_path, "cpu")
            self.assertEqual(uninterrupted["training_state"]["games_seen"], 4)
            self.assertEqual(resumed["training_state"]["games_seen"], 4)
            for name, value in uninterrupted["model_state"].items():
                self.assertTrue(training.torch.equal(value, resumed["model_state"][name]), name)

    @unittest.skipIf(training.torch is None, "PyTorch is not installed")
    def test_policy_only_checkpoint_can_be_resumed(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint_path = str(Path(directory) / "policy.pt")
            training.save_checkpoint(training.ActorCritic(hidden_size=8), checkpoint_path)
            summary = training.train_self_play(
                PPOConfig(total_games=1, max_actions_per_game=2, update_epochs=1),
                resume_from=checkpoint_path,
            )
        self.assertEqual(summary.games, 1)


if __name__ == "__main__":
    unittest.main()
