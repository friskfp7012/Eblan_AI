import inspect
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import torch

from durak import ActionCodec, DurakEnv, Suit
from durak import evaluate as evaluate_cli
from durak import example as example_cli
from durak import play as play_cli
from durak import train as train_cli
from durak.rl import (
    ACTION_ENCODER_VERSION,
    DEFAULT_SHAPING_SCALE,
    DEFAULT_TRAINING_BATCH_SIZE,
    EpisodeProgress,
    FEATURE_SIZE,
    OBSERVATION_ENCODER_VERSION,
    PolicyAgent,
    PolicyNetwork,
    TrainingConfig,
    _compute_gae_targets,
    encode_observation,
    load_checkpoint,
    masked_softmax,
    train_policy,
)
from durak.evaluate import evaluate_tournament
from durak.play import GAME_FORMAT_VERSION, play_game, save_game_record


class DurakRLTests(unittest.TestCase):
    def test_api_and_cli_max_steps_defaults_and_overrides(self):
        self.assertEqual(TrainingConfig().max_steps, 800)
        self.assertEqual(TrainingConfig().batch_size, DEFAULT_TRAINING_BATCH_SIZE)
        evaluation_default = inspect.signature(
            evaluate_cli.evaluate_tournament
        ).parameters["max_steps"].default
        example_default = inspect.signature(example_cli.play).parameters[
            "max_steps"
        ].default
        self.assertEqual(evaluation_default, 800)
        self.assertEqual(example_default, 800)

        with patch.object(
            train_cli,
            "train_policy",
            return_value=(
                None,
                {
                    "seed": 1,
                    "training_step": 0,
                    "training_episodes": 1,
                    "ruleset_id": "rules",
                    "mean_total_training_return": 0.0,
                    "mean_cumulative_shaping_reward": 0.0,
                    "mean_abs_shaping_reward": 0.0,
                    "observation_encoder_version": "obs-v1",
                    "action_encoder_version": "act-v1",
                },
                [0.0],
            ),
        ) as train_policy:
            with redirect_stdout(io.StringIO()):
                train_cli.main(["--seed", "1", "--episodes", "1"])
                self.assertEqual(train_policy.call_args.args[0].max_steps, 800)
                self.assertEqual(
                    train_policy.call_args.args[0].batch_size,
                    DEFAULT_TRAINING_BATCH_SIZE,
                )
                train_cli.main(
                    [
                        "--seed",
                        "1",
                        "--episodes",
                        "1",
                        "--max-steps",
                        "1200",
                        "--batch-size",
                        "7",
                    ]
                )
                self.assertEqual(train_policy.call_args.args[0].max_steps, 1200)
                self.assertEqual(train_policy.call_args.args[0].batch_size, 7)

        with patch.object(example_cli, "play") as play:
            with patch("sys.argv", ["durak.example"]):
                example_cli.main()
            self.assertEqual(play.call_args.args, (7, 800))
            with patch("sys.argv", ["durak.example", "--max-steps", "1200"]):
                example_cli.main()
            self.assertEqual(play.call_args.args, (7, 1200))

        with patch.object(
            evaluate_cli,
            "load_checkpoint",
            return_value=(
                None,
                {
                    "seed": 1,
                    "training_step": 0,
                    "ruleset_id": "rules",
                    "observation_encoder_version": "obs-v1",
                    "action_encoder_version": "act-v1",
                },
            ),
        ):
            with patch.object(
                evaluate_cli, "evaluate_tournament", return_value={}
            ) as evaluate:
                with redirect_stdout(io.StringIO()):
                    with patch(
                        "sys.argv",
                        ["durak.evaluate", "--checkpoint", "model.pt"],
                    ):
                        evaluate_cli.main()
                    self.assertEqual(evaluate.call_args.kwargs["max_steps"], 800)
                    with patch(
                        "sys.argv",
                        [
                            "durak.evaluate",
                            "--checkpoint",
                            "model.pt",
                            "--max-steps",
                            "1200",
                        ],
                    ):
                        evaluate_cli.main()
                    self.assertEqual(evaluate.call_args.kwargs["max_steps"], 1200)

    def test_cli_random_seed_is_os_generated_and_logged(self):
        stub_metadata = {
            "seed": 0,
            "training_step": 0,
            "training_episodes": 1,
            "ruleset_id": "rules",
            "mean_total_training_return": 0.0,
            "mean_cumulative_shaping_reward": 0.0,
            "mean_abs_shaping_reward": 0.0,
            "observation_encoder_version": "obs-v1",
            "action_encoder_version": "act-v1",
        }
        output = io.StringIO()
        with patch.object(train_cli.secrets, "randbits", return_value=987654321) as randbits:
            with patch.object(
                train_cli,
                "train_policy",
                return_value=(None, stub_metadata, [0.0]),
            ) as train_policy:
                with redirect_stdout(output):
                    train_cli.main(["--episodes", "1"])

        randbits.assert_called_once_with(64)
        config = train_policy.call_args.args[0]
        self.assertEqual(config.seed, 987654321)
        self.assertTrue(train_policy.call_args.kwargs["resume"])
        self.assertEqual(
            train_policy.call_args.kwargs["checkpoint"], "checkpoints/durak-ppo.pt"
        )
        self.assertEqual(json.loads(output.getvalue())["seed"], 987654321)

    def test_cli_explicit_seed_and_fresh_flag_are_honored(self):
        stub_metadata = {
            "seed": 42,
            "training_step": 0,
            "training_episodes": 1,
            "ruleset_id": "rules",
            "mean_total_training_return": 0.0,
            "mean_cumulative_shaping_reward": 0.0,
            "mean_abs_shaping_reward": 0.0,
            "observation_encoder_version": "obs-v1",
            "action_encoder_version": "act-v1",
        }
        with patch.object(train_cli.secrets, "randbits") as randbits:
            with patch.object(
                train_cli,
                "train_policy",
                return_value=(None, stub_metadata, [0.0]),
            ) as train_policy:
                with redirect_stdout(io.StringIO()):
                    train_cli.main(["--seed", "42", "--fresh", "--episodes", "1"])
        randbits.assert_not_called()
        self.assertEqual(train_policy.call_args.args[0].seed, 42)
        self.assertFalse(train_policy.call_args.kwargs["resume"])
        self.assertEqual(
            train_policy.call_args.args[0].shaping_scale, DEFAULT_SHAPING_SCALE
        )

        with patch.object(
            train_cli,
            "train_policy",
            return_value=(None, stub_metadata, [0.0]),
        ) as train_policy:
            with redirect_stdout(io.StringIO()):
                train_cli.main(["--seed", "42", "--episodes", "1", "--no-shaping"])
            self.assertEqual(train_policy.call_args.args[0].shaping_scale, 0.0)

        with patch.object(
            train_cli,
            "train_policy",
            return_value=(None, stub_metadata, [0.0]),
        ) as train_policy:
            with redirect_stdout(io.StringIO()):
                train_cli.main(
                    ["--seed", "42", "--episodes", "1", "--shaping-scale", "0.1"]
                )
            self.assertEqual(train_policy.call_args.args[0].shaping_scale, 0.1)

    def test_cli_prints_per_episode_progress_and_can_disable_it(self):
        stub_metadata = {
            "seed": 42,
            "training_step": 30,
            "training_episodes": 2,
            "ruleset_id": "rules",
            "mean_total_training_return": 1.1,
            "mean_cumulative_shaping_reward": 0.1,
            "mean_abs_shaping_reward": 0.005,
            "observation_encoder_version": "obs-v1",
            "action_encoder_version": "act-v1",
        }

        def fake_train_policy(*args, progress_callback=None, **kwargs):
            if progress_callback is not None:
                progress_callback(
                    EpisodeProgress(
                        episode=2,
                        total_episodes=5,
                        steps=30,
                        opponent="throw_in",
                        result="win",
                        episode_return=1.0,
                        mean_return=0.25,
                        terminal_return=1.0,
                        cumulative_shaping_reward=0.1,
                        mean_abs_shaping_reward=0.005,
                        total_training_return=1.1,
                        learning_player=1,
                        opponent_player=0,
                        initial_attacker=0,
                    )
                )
            return None, stub_metadata, [0.0, 1.0]

        with patch.object(train_cli, "train_policy", side_effect=fake_train_policy):
            output = io.StringIO()
            with redirect_stdout(output):
                train_cli.main(["--seed", "42", "--episodes", "5"])
            lines = output.getvalue().splitlines()
            self.assertEqual(
                lines[0],
                "Episode 2/5 | steps=30 | opponent=throw_in | result=win"
                " | terminal_return=1.00 | cumulative_shaping_reward=0.100"
                " | mean_abs_shaping_reward=0.00500"
                " | training_return=1.100 | mean_return=0.25"
                " | roles=policy:1,opponent:0,initial_attacker:0",
            )
            self.assertEqual(json.loads(lines[-1])["seed"], 42)

            output = io.StringIO()
            with redirect_stdout(output):
                train_cli.main(["--seed", "42", "--episodes", "5", "--no-progress"])
            self.assertEqual(len(output.getvalue().splitlines()), 1)

    def test_encoder_shape_and_public_observation_content(self):
        env = DurakEnv()
        observations, _ = env.reset(seed=314)
        observation = observations[env.current_player]
        features, mask = encode_observation(observation)

        self.assertEqual(features.shape, (FEATURE_SIZE,))
        self.assertEqual(mask.shape, (ActionCodec.SIZE,))
        self.assertEqual(int(features[:36].sum().item()), len(observation["hand"]))
        self.assertEqual(int(mask.sum().item()), len(observation["legal_actions"]))
        self.assertEqual(
            features[432 + list(Suit).index(observation["trump_suit"])].item(), 1.0
        )
        self.assertAlmostEqual(
            float(features[436].item()), observation["opponent_hand_size"] / 36.0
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
        self.assertEqual(metadata["shaping_scale"], DEFAULT_SHAPING_SCALE)
        self.assertEqual(metadata["training_updates"], 0)

    def test_smoke_training_is_seed_reproducible_and_saves_checkpoint(self):
        config = TrainingConfig(
            episodes=3,
            batch_size=2,
            seed=22,
            opponent="conservative",
            max_steps=100,
            hidden_size=16,
            update_epochs=1,
        )
        progress = []
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "smoke.pt"
            first, metadata, returns = train_policy(
                config, checkpoint=path, progress_callback=progress.append
            )
            self.assertTrue(path.is_file())
            second, _, _ = train_policy(config)
            restored, saved = load_checkpoint(path)
        self.assertEqual(len(returns), 3)
        self.assertEqual(len(progress), 3)
        self.assertEqual(progress[0].episode, 1)
        self.assertEqual(progress[0].total_episodes, 3)
        self.assertEqual(progress[0].opponent, "conservative")
        self.assertEqual(sum(item.steps for item in progress), metadata["training_step"])
        self.assertEqual(progress[0].episode_return, returns[0])
        self.assertEqual(progress[0].mean_return, returns[0])
        self.assertGreaterEqual(progress[0].mean_abs_shaping_reward, 0.0)
        self.assertAlmostEqual(
            metadata["mean_abs_shaping_reward"],
            sum(item.mean_abs_shaping_reward for item in progress) / len(progress),
        )
        self.assertIn(progress[0].result, {"win", "loss", "draw", "truncated"})
        self.assertEqual(metadata["seed"], 22)
        self.assertGreater(metadata["training_step"], 0)
        self.assertEqual(metadata["updates_this_run"], 2)
        self.assertEqual(metadata["training_updates"], 2)
        for first_param, second_param in zip(first.parameters(), second.parameters()):
            self.assertTrue(torch.equal(first_param, second_param))
        for expected, actual in zip(first.parameters(), restored.parameters()):
            self.assertTrue(torch.equal(expected, actual))
        self.assertEqual(saved["training_step"], metadata["training_step"])

    def test_training_updates_exact_batches_and_final_partial_batch(self):
        config = TrainingConfig(
            episodes=33,
            batch_size=32,
            seed=51,
            hidden_size=8,
            update_epochs=1,
        )
        collected_seeds = []
        update_events = []

        def fake_collect(model, *, seed, **kwargs):
            collected_seeds.append(seed)
            return (
                {
                    "actions": [0],
                    "total_training_return": 0.0,
                    "cumulative_shaping_reward": 0.0,
                    "mean_abs_shaping_reward": 0.0,
                    "terminal_return": 0.0,
                },
                0.0,
                1,
                "random",
                "draw",
            )

        def record_update(model, optimizer, trajectories, update_config, device):
            update_events.append((len(collected_seeds), len(trajectories)))

        with patch("durak.rl._collect_episode", side_effect=fake_collect):
            with patch("durak.rl._ppo_update", side_effect=record_update):
                _, metadata, returns = train_policy(config)

        self.assertEqual(len(returns), 33)
        self.assertEqual(collected_seeds, list(range(51, 84)))
        self.assertEqual(update_events, [(32, 32), (33, 1)])
        self.assertEqual(metadata["updates_this_run"], 2)
        self.assertEqual(metadata["training_updates"], 2)

    def test_batch_size_must_be_positive(self):
        with self.assertRaisesRegex(ValueError, "batch_size"):
            TrainingConfig(batch_size=0)

    def test_gae_targets_do_not_cross_trajectory_boundaries(self):
        trajectories = [
            {"rewards": [1.0, 2.0], "values": [torch.tensor(0.0), torch.tensor(0.0)]},
            {"rewards": [10.0], "values": [torch.tensor(0.0)]},
        ]
        config = TrainingConfig(gamma=0.5, gae_lambda=0.5)

        advantages, returns = _compute_gae_targets(trajectories, config)

        self.assertTrue(torch.allclose(advantages, torch.tensor([1.5, 2.0, 10.0])))
        self.assertTrue(torch.allclose(returns, torch.tensor([1.5, 2.0, 10.0])))

    def test_training_resumes_state_and_archives_exact_previous_checkpoint(self):
        config = TrainingConfig(
            episodes=1,
            seed=41,
            opponent="conservative",
            max_steps=1_000,
            hidden_size=16,
            update_epochs=1,
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "durak-ppo.pt"
            _, first_metadata, _ = train_policy(config, checkpoint=path)
            original_checkpoint = path.read_bytes()

            _, resumed_metadata, _ = train_policy(config, checkpoint=path)
            resumed_checkpoint = path.read_bytes()

            archive_files = list((Path(directory) / "archive").glob("*.pt"))
            self.assertEqual(len(archive_files), 1)
            self.assertEqual(archive_files[0].read_bytes(), original_checkpoint)
            _, checkpoint = load_checkpoint(path)
            self.assertTrue(resumed_metadata["resumed"])
            self.assertEqual(resumed_metadata["training_episodes"], 2)
            self.assertEqual(checkpoint["training_episodes"], 2)
            self.assertEqual(resumed_metadata["training_updates"], 2)
            self.assertEqual(checkpoint["training_updates"], 2)
            self.assertGreater(
                resumed_metadata["training_step"], first_metadata["training_step"]
            )
            self.assertTrue(checkpoint["optimizer_state_dict"]["state"])

            _, fresh_metadata, _ = train_policy(config, checkpoint=path, resume=False)
            archive_files = list((Path(directory) / "archive").glob("*.pt"))
            self.assertEqual(len(archive_files), 2)
            self.assertEqual(
                {archived.read_bytes() for archived in archive_files},
                {original_checkpoint, resumed_checkpoint},
            )
            self.assertFalse(fresh_metadata["resumed"])
            self.assertEqual(fresh_metadata["training_episodes"], 1)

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

    def test_play_cli_runs_one_baseline_game_and_prints_public_steps(self):
        model = PolicyNetwork(hidden_size=16)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "model.pt"
            from durak.rl import save_checkpoint

            save_checkpoint(
                checkpoint,
                model,
                torch.optim.Adam(model.parameters()),
                seed=1,
                training_step=0,
            )
            output = io.StringIO()
            with redirect_stdout(output):
                games_dir = Path(directory) / "game-records"
                play_cli.main(
                    [
                        "--checkpoint",
                        str(checkpoint),
                        "--seed",
                        "44221",
                        "--opponent",
                        "throw_in",
                        "--model-player",
                        "0",
                        "--max-steps",
                        "3",
                        "--games-dir",
                        str(games_dir),
                    ]
                )

            text = output.getvalue()
            lines = text.splitlines()
            self.assertIn("Game seed=44221 | model_player=0 | opponent=throw_in", lines[0])
            self.assertEqual(len([line for line in lines if line.startswith("Step ")]), 3)
            self.assertIn("action=", lines[1])
            self.assertIn("phase=", lines[1])
            self.assertIn("table=[", lines[1])
            self.assertIn("winner=None", lines[1])
            self.assertIn("truncated=False", lines[1])
            self.assertIn("Result: truncated after 3 steps (limit=3)", text)
            self.assertNotIn("opponent_hand", text)
            self.assertNotIn("opponent cards=", text)
            saved_path = Path(lines[-1].removeprefix("Saved game: "))
            self.assertTrue(saved_path.is_file())
            self.assertEqual(saved_path.parent, games_dir)
            record = json.loads(saved_path.read_text(encoding="utf-8"))
            self.assertIn("Saved game:", lines[-1])

        self.assertEqual(record["format_version"], GAME_FORMAT_VERSION)
        self.assertEqual(record["seed"], 44221)
        self.assertEqual(record["opponent"], "throw_in")
        self.assertEqual(record["model_player"], 0)
        self.assertEqual(record["checkpoint"]["seed"], 1)
        self.assertEqual(record["checkpoint"]["training_step"], 0)
        self.assertIn("ruleset_id", record)
        self.assertEqual(
            datetime.fromisoformat(record["timestamp"]).utcoffset().total_seconds(),
            0,
        )
        self.assertEqual(record["max_steps"], 3)
        self.assertEqual(record["final"]["result"], "truncated")
        self.assertTrue(record["final"]["truncated"])
        self.assertEqual(record["final"]["step_count"], 3)
        self.assertEqual(len(record["steps"]), 3)
        self.assertIn("hand_sizes", record["initial_state"])
        self.assertIn("table", record["initial_state"])
        step = record["steps"][0]
        self.assertEqual(step["step"], 1)
        self.assertIn("player", step)
        self.assertIn("phase", step)
        self.assertIn("table", step)
        self.assertIn("hand_sizes", step)
        self.assertIn("observation", step)
        self.assertIn("hand", step["observation"])
        self.assertNotIn("opponent_hand", step["observation"])
        self.assertEqual(
            step["hand_sizes"][str(step["player"])],
            len(step["observation"]["hand"]),
        )
        self.assertEqual(
            step["hand_sizes"][str(1 - step["player"])],
            step["observation"]["opponent_hand_size"],
        )
        self.assertIn("kind", step["action"])
        self.assertIn("card", step["action"])
        self.assertIn("target_index", step["action"])

    def test_play_game_supports_each_opponent_and_model_seat(self):
        for opponent in ("random", "conservative", "throw_in"):
            output = io.StringIO()
            record = play_game(
                PolicyNetwork(hidden_size=16),
                seed=5,
                opponent=opponent,
                model_player=1,
                max_steps=2,
                output=output,
                checkpoint_path="model.pt",
                checkpoint_metadata={"seed": 7, "training_step": 1},
            )
            self.assertIsNone(record["final"]["winner"])
            self.assertTrue(record["final"]["truncated"])
            self.assertEqual(record["final"]["step_count"], 2)
            self.assertIn("model_player=1", output.getvalue())

    def test_play_cli_no_save_does_not_create_game_directory(self):
        model = PolicyNetwork(hidden_size=16)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "model.pt"
            games_dir = Path(directory) / "not-created"
            from durak.rl import save_checkpoint

            save_checkpoint(
                checkpoint,
                model,
                torch.optim.Adam(model.parameters()),
                seed=1,
                training_step=0,
            )
            output = io.StringIO()
            with redirect_stdout(output):
                play_cli.main(
                    [
                        "--checkpoint",
                        str(checkpoint),
                        "--seed",
                        "4",
                        "--max-steps",
                        "1",
                        "--games-dir",
                        str(games_dir),
                        "--no-save",
                    ]
                )
            self.assertFalse(games_dir.exists())
            self.assertNotIn("Saved game:", output.getvalue())

    def test_game_record_save_uses_unique_names_and_keeps_prior_record(self):
        fixed_time = datetime(2026, 1, 2, tzinfo=timezone.utc)
        record = {"seed": 9, "steps": [], "final": {"winner": 0}}
        with tempfile.TemporaryDirectory() as directory:
            with patch("durak.play.datetime") as datetime_mock:
                datetime_mock.now.return_value = fixed_time
                first_path = save_game_record(record, directory)
                second_path = save_game_record(record, directory)

            self.assertNotEqual(first_path, second_path)
            self.assertTrue(first_path.is_file())
            self.assertTrue(second_path.is_file())
            self.assertEqual(json.loads(first_path.read_text())["seed"], 9)
            self.assertEqual(json.loads(second_path.read_text())["final"]["winner"], 0)
            self.assertEqual(
                {path.suffix for path in Path(directory).iterdir()},
                {".json"},
            )


if __name__ == "__main__":
    unittest.main()
