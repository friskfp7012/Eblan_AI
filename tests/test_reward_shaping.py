import copy
import unittest

import torch

from durak import Action, ActionKind, Card, DurakEnv, Phase, Rank, Suit, full_deck
from durak.rl import (
    DEFAULT_SHAPING_SCALE,
    PolicyNetwork,
    TrainingConfig,
    _collect_episode,
    position_potential,
    potential_shaping_reward,
)


class PotentialRewardShapingTests(unittest.TestCase):
    def setUp(self) -> None:
        env = DurakEnv()
        observations, _ = env.reset(seed=19)
        self.observation = observations[env.current_player]

    def test_stronger_known_position_has_higher_potential(self) -> None:
        weak = copy.deepcopy(self.observation)
        strong = copy.deepcopy(self.observation)
        deck = full_deck()
        weak["card_accounting"]["own_hand_mask"] = 1 << deck.index(
            next(card for card in deck if card.rank.value == 6)
        )
        strong["card_accounting"]["own_hand_mask"] = 1 << deck.index(
            next(card for card in deck if card.rank.value == 14)
        )
        weak["card_accounting"]["opponent_known_hand_mask"] = 0
        strong["card_accounting"]["opponent_known_hand_mask"] = 0

        self.assertGreater(position_potential(strong), position_potential(weak))

    def test_positive_and_negative_potential_changes_shape_with_expected_sign(self) -> None:
        observation = copy.deepcopy(self.observation)
        queen_of_clubs = next(
            card
            for card in full_deck()
            if card.rank == Rank.QUEEN and card.suit == Suit.CLUBS
        )
        observation["card_accounting"]["own_hand_mask"] = 0
        observation["card_accounting"]["opponent_known_hand_mask"] = 0
        baseline = position_potential(observation)
        observation["card_accounting"]["own_hand_mask"] = 1 << full_deck().index(
            queen_of_clubs
        )
        improved = position_potential(observation)
        positive = potential_shaping_reward(
            baseline, improved, gamma=0.99, scale=DEFAULT_SHAPING_SCALE
        )
        negative = potential_shaping_reward(
            improved, baseline, gamma=0.99, scale=DEFAULT_SHAPING_SCALE
        )

        self.assertAlmostEqual(improved, 0.75 / 36)
        self.assertGreater(positive, 0.0)
        self.assertGreaterEqual(positive, 0.005)
        self.assertLessEqual(positive, 0.01)
        self.assertLess(negative, 0.0)
        self.assertGreaterEqual(abs(negative), 0.005)
        self.assertLessEqual(abs(negative), 0.01)

    def test_discounted_closed_loop_cannot_farm_potential_reward(self) -> None:
        gamma = 0.99
        scale = DEFAULT_SHAPING_SCALE
        start, intermediate = 0.12, -0.08
        direct = potential_shaping_reward(
            start, 0.0, gamma=gamma, scale=scale, terminated=True
        )
        loop_rewards = (
            potential_shaping_reward(
                start, intermediate, gamma=gamma, scale=scale
            ),
            potential_shaping_reward(
                intermediate, start, gamma=gamma, scale=scale
            ),
            potential_shaping_reward(
                start, 0.0, gamma=gamma, scale=scale, terminated=True
            ),
        )
        discounted_loop = sum(
            (gamma**index) * reward for index, reward in enumerate(loop_rewards)
        )

        self.assertAlmostEqual(discounted_loop, direct, places=7)

    def test_terminated_and_truncated_boundaries_zero_next_potential(self) -> None:
        expected = DEFAULT_SHAPING_SCALE * (0.99 * 0.0 - 0.2)
        terminated = potential_shaping_reward(
            0.2, 0.35, gamma=0.99, scale=DEFAULT_SHAPING_SCALE, terminated=True
        )
        truncated = potential_shaping_reward(
            0.2, 0.35, gamma=0.99, scale=DEFAULT_SHAPING_SCALE, truncated=True
        )
        self.assertAlmostEqual(terminated, expected)
        self.assertAlmostEqual(truncated, expected)

    def test_terminated_and_truncated_observations_have_zero_potential(self) -> None:
        for flag in ("terminated", "truncated"):
            terminal_observation = dict(self.observation)
            terminal_observation[flag] = True
            self.assertEqual(position_potential(terminal_observation), 0.0)

    def test_potential_ignores_hidden_opponent_hand_and_face_down_deck(self) -> None:
        env = DurakEnv()
        observations, _ = env.reset(seed=122)
        observation = observations[env.current_player]
        before = position_potential(observation)
        public_trump = env.trump_card
        opponent_card = env.hands[1 - env.current_player][0]
        hidden_deck_card = next(
            card for card in env.draw_pile if card != public_trump
        )
        env.hands[1 - env.current_player][0] = hidden_deck_card
        env.draw_pile[env.draw_pile.index(hidden_deck_card)] = opponent_card

        updated = env.observe(env.current_player)
        self.assertEqual(updated, observation)
        self.assertEqual(position_potential(updated), before)

    def test_potential_and_unclipped_reward_have_explicit_worst_case_bounds(self) -> None:
        maximum = position_potential(self.observation)
        self.assertLessEqual(abs(maximum), 0.35)
        worst_case = potential_shaping_reward(
            -0.35, 0.35, gamma=0.99, scale=DEFAULT_SHAPING_SCALE
        )
        self.assertAlmostEqual(worst_case, 0.174125)
        self.assertLess(abs(worst_case), 1.0)

    def test_zero_scale_preserves_terminal_only_rollout_rewards(self) -> None:
        model = PolicyNetwork(hidden_size=16)
        torch.manual_seed(222)
        trajectory, terminal_return, *_ = _collect_episode(
            model,
            seed=28,
            opponent_name="conservative",
            max_steps=45,
            device=torch.device("cpu"),
            gamma=0.99,
            shaping_scale=0.0,
        )

        self.assertTrue(all(value == 0.0 for value in trajectory["shaping_rewards"]))
        self.assertEqual(trajectory["rewards"], trajectory["terminal_rewards"])
        self.assertAlmostEqual(sum(trajectory["terminal_rewards"]), terminal_return)
        self.assertAlmostEqual(trajectory["total_training_return"], terminal_return)

    def test_base_terminal_rewards_remain_win_draw_loss_and_truncation_values(self) -> None:
        attack = Card(Rank.SIX, Suit.CLUBS)
        defender_card = Card(Rank.ACE, Suit.SPADES)
        env = DurakEnv()
        env.reset(seed=1)
        self._rig_terminal_game(env, [attack], [defender_card])
        env.step(Action(ActionKind.ATTACK, attack), player=0)
        env.step(Action(ActionKind.CLOSE_ATTACK), player=0)
        env.step(Action(ActionKind.TAKE), player=1)
        _, win_rewards, terminated, _, _ = env.step(
            Action(ActionKind.FINISH_TAKE), player=0
        )
        self.assertTrue(terminated)
        self.assertEqual(win_rewards, {0: 1.0, 1: -1.0})

        defense = Card(Rank.SEVEN, Suit.CLUBS)
        env.reset(seed=2)
        self._rig_terminal_game(env, [attack], [defense])
        env.step(Action(ActionKind.ATTACK, attack), player=0)
        env.step(Action(ActionKind.CLOSE_ATTACK), player=0)
        env.step(Action(ActionKind.DEFEND, defense, 0), player=1)
        env.step(Action(ActionKind.CLOSE_ATTACK), player=0)
        _, draw_rewards, terminated, _, _ = env.step(
            Action(ActionKind.PASS), player=1
        )
        self.assertTrue(terminated)
        self.assertEqual(draw_rewards, {0: 0.0, 1: 0.0})

        env = DurakEnv(max_steps=1)
        env.reset(seed=3)
        _, truncation_rewards, terminated, truncated, _ = env.step(
            env.legal_actions()[0], player=env.current_player
        )
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertEqual(truncation_rewards, {0: 0.0, 1: 0.0})

    @staticmethod
    def _rig_terminal_game(env: DurakEnv, hand0: list[Card], hand1: list[Card]) -> None:
        used = set(hand0 + hand1)
        env.hands = [list(hand0), list(hand1)]
        env.draw_pile = []
        env.discard_pile = [card for card in full_deck() if card not in used]
        env.trump_card = None
        env.trump_suit = Suit.HEARTS
        env.attacks = []
        env.defenses = {}
        env.known_opponent_hands = [set(), set()]
        env.played_cards_history = set()
        env.attacker = env.current_player = 0
        env.phase = Phase.ATTACK
        env.terminated = False
        env.truncated = False
        env.winner = None
        env.step_count = 0

    def test_shaped_rollout_and_roles_are_reproducible(self) -> None:
        model = PolicyNetwork(hidden_size=16)
        trajectories = []
        for _ in range(2):
            torch.manual_seed(812)
            trajectories.append(
                _collect_episode(
                    model,
                    seed=32,
                    opponent_name="random",
                    max_steps=70,
                    device=torch.device("cpu"),
                    gamma=0.99,
                    shaping_scale=DEFAULT_SHAPING_SCALE,
                )[0]
            )
        first, second = trajectories
        self.assertEqual(first["actions"], second["actions"])
        self.assertEqual(first["rewards"], second["rewards"])
        self.assertEqual(first["shaping_rewards"], second["shaping_rewards"])
        self.assertEqual(first["terminal_rewards"], second["terminal_rewards"])
        expected_shaping = [
            DEFAULT_SHAPING_SCALE
            * (0.99 * first["potentials"][index + 1] - first["potentials"][index])
            for index in range(len(first["potentials"]) - 1)
        ]
        expected_shaping.append(-DEFAULT_SHAPING_SCALE * first["potentials"][-1])
        for actual, expected in zip(first["shaping_rewards"], expected_shaping):
            self.assertAlmostEqual(actual, expected)
        self.assertAlmostEqual(
            first["mean_abs_shaping_reward"],
            sum(abs(value) for value in expected_shaping) / len(expected_shaping),
        )
        self.assertEqual(first["learning_player"], 32 % 2)
        self.assertEqual(first["opponent_player"], 1 - first["learning_player"])

    def test_truncation_records_zero_base_reward_and_terminal_potential(self) -> None:
        model = PolicyNetwork(hidden_size=16)
        torch.manual_seed(17)
        trajectory, terminal_return, _, _, result = _collect_episode(
            model,
            seed=15,
            opponent_name="random",
            max_steps=20,
            device=torch.device("cpu"),
            shaping_scale=DEFAULT_SHAPING_SCALE,
        )

        self.assertEqual(result, "truncated")
        self.assertEqual(terminal_return, 0.0)
        self.assertTrue(trajectory["actions"])
        self.assertEqual(sum(trajectory["terminal_rewards"]), 0.0)
        self.assertAlmostEqual(
            trajectory["shaping_rewards"][-1],
            -DEFAULT_SHAPING_SCALE * trajectory["potentials"][-1],
        )
        self.assertAlmostEqual(trajectory["total_training_return"], sum(trajectory["rewards"]))

    def test_training_config_default_scale_and_invalid_scale(self) -> None:
        self.assertEqual(TrainingConfig().shaping_scale, DEFAULT_SHAPING_SCALE)
        with self.assertRaisesRegex(ValueError, "shaping_scale"):
            TrainingConfig(shaping_scale=-0.1)


if __name__ == "__main__":
    unittest.main()
