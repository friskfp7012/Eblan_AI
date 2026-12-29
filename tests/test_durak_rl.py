import tempfile
import unittest
from pathlib import Path

import torch

from durak import ActionCodec, DurakEnv, Suit
from durak.rl import (
    ACTION_ENCODER_VERSION,
    FEATURE_SIZE,
    OBSERVATION_ENCODER_VERSION,
    PolicyAgent,
    PolicyNetwork,
    TrainingConfig,
    encode_observation,
    load_checkpoint,
    masked_softmax,
    train_policy,
)
from durak.evaluate import evaluate_tournament


class DurakRLTests(unittest.TestCase):
    def test_encoder_shape_and_public_observation_content(self):
        env = DurakEnv()
        observations, _ = env.reset(seed=314)
        observation = observations[env.current_player]
        features, mask = encode_observation(observation)

        self.assertEqual(features.shape, (FEATURE_SIZE,))
        self.assertEqual(mask.shape, (ActionCodec.SIZE,))
        self.assertEqual(int(features[:36].sum().item()), len(observation["hand"]))
        self.assertEqual(int(mask.sum().item()), len(observation["legal_actions"]))
        self.assertEqual(features[144 + list(Suit).index(observation["trump_suit"])].item(), 1.0)
        self.assertAlmostEqual(
            float(features[148].item()), observation["opponent_hand_size"] / 36.0
        )
        self.assertNotIn("opponent_hand", observation)

    def test_masked_softmax_and_policy_never_select_illegal_actions(self):
        env = DurakEnv()
        observations, _ = env.reset(seed=8)
        observation = observations[env.current_player]
        _, mask = encode_observation(observation)
        probabilities = masked_softmax(torch.zeros(ActionCodec.SIZE), mask)
        self.assertTrue(torch.all(probabilities[~mask] == 0))
        self.assertAlmostEqual(float(probabilities.sum().item()), 1.0)

        agent = PolicyAgent(PolicyNetwork(hidden_size=16))
        legal = set(observation["legal_actions"])
        for _ in range(50):
            self.assertIn(agent.act(observation), legal)

    def test_checkpoint_round_trip_includes_optimizer_and_versions(self):
        model = PolicyNetwork(hidden_size=16)
        optimizer = torch.optim.Adam(model.parameters())
        features = torch.zeros(FEATURE_SIZE)
        optimizer.zero_grad(set_to_none=True)
        model(features)[0].square().sum().backward()
        optimizer.step()
        expected = model(features)[0].detach()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            from durak.rl import save_checkpoint

            save_checkpoint(path, model, optimizer, seed=17, training_step=23)
            restored_optimizer = torch.optim.Adam(PolicyNetwork(16).parameters())
            restored, metadata = load_checkpoint(path, optimizer=restored_optimizer)
        actual = restored(features)[0].detach()
        self.assertTrue(torch.equal(expected, actual))
        expected_optimizer_state = optimizer.state_dict()
        actual_optimizer_state = restored_optimizer.state_dict()
        self.assertEqual(
            expected_optimizer_state["param_groups"],
            actual_optimizer_state["param_groups"],
        )
        for parameter_id, expected_state in expected_optimizer_state["state"].items():
            for name, value in expected_state.items():
                actual_value = actual_optimizer_state["state"][parameter_id][name]
                if torch.is_tensor(value):
                    self.assertTrue(torch.equal(value, actual_value))
                else:
                    self.assertEqual(value, actual_value)
        self.assertEqual(metadata["seed"], 17)
        self.assertEqual(metadata["training_step"], 23)
        self.assertEqual(
            metadata["observation_encoder_version"], OBSERVATION_ENCODER_VERSION
        )
        self.assertEqual(metadata["action_encoder_version"], ACTION_ENCODER_VERSION)

    def test_smoke_training_is_seed_reproducible_and_saves_checkpoint(self):
        config = TrainingConfig(
            episodes=1,
            seed=22,
            opponent="conservative",
            max_steps=1_000,
            hidden_size=16,
            update_epochs=1,
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "smoke.pt"
            first, metadata, returns = train_policy(config, checkpoint=path)
            self.assertTrue(path.is_file())
            second, _, _ = train_policy(config)
            restored, saved = load_checkpoint(path)
        self.assertEqual(len(returns), 1)
        self.assertEqual(metadata["seed"], 22)
        self.assertGreater(metadata["training_step"], 0)
        for first_param, second_param in zip(first.parameters(), second.parameters()):
            self.assertTrue(torch.equal(first_param, second_param))
        for expected, actual in zip(first.parameters(), restored.parameters()):
            self.assertTrue(torch.equal(expected, actual))
        self.assertEqual(saved["training_step"], metadata["training_step"])

    def test_tournament_reports_each_baseline_and_neural_aggregate(self):
        report = evaluate_tournament(PolicyNetwork(hidden_size=16), games=2, seed=3)
        self.assertEqual(
            set(report), {"random", "conservative", "throw_in", "neural"}
        )
        self.assertEqual(report["neural"]["games"], 6)
        baseline_mean_return = sum(
            report[name]["mean_return"]
            for name in ("random", "conservative", "throw_in")
        ) / 3
        self.assertAlmostEqual(
            report["neural"]["mean_return"], baseline_mean_return
        )
        for metrics in report.values():
            self.assertEqual(
                metrics["games"],
                metrics["wins"]
                + metrics["losses"]
                + metrics["draws"]
                + metrics["truncated"],
            )
            self.assertGreaterEqual(metrics["win_rate"], 0.0)
            self.assertLessEqual(metrics["win_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
