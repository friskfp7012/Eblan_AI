import random
import tempfile
import unittest
from pathlib import Path

import torch
from durak import Action, ActionCodec, ActionKind, Card, DurakEnv, Phase, Rank, Suit, full_deck
from durak.env import ALL_CARDS_MASK, cards_to_bitmask
from durak.rl import (
    OBSERVATION_ENCODER_VERSION,
    OBSERVATION_SIZE,
    ObservationEncoderCompatibilityError,
    checkpoint_metadata,
    encode_observation,
    load_checkpoint,
    validate_checkpoint_metadata,
)


def c(rank: Rank, suit: Suit) -> Card:
    return Card(rank, suit)


class CardMemoryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.env = DurakEnv()
        self.env.reset(seed=19)

    def rig(self, hand0: list[Card], hand1: list[Card], *, attacker: int = 0) -> None:
        self.env.hands = [list(hand0), list(hand1)]
        self.env.draw_pile = []
        self.env.discard_pile = []
        self.env.trump_card = None
        self.env.trump_suit = Suit.HEARTS
        self.env.attacks = []
        self.env.defenses = {}
        self.env.known_opponent_hands = [set(), set()]
        self.env.played_cards_history = set()
        self.env.attacker = attacker
        self.env.current_player = attacker
        self.env.phase = Phase.ATTACK
        self.env.terminated = False
        self.env.truncated = False
        self.env.winner = None
        self.env.step_count = 0

    def test_reset_clears_card_memory(self) -> None:
        self.env.played_cards_history.add(c(Rank.SIX, Suit.CLUBS))
        self.env.known_opponent_hands[0].add(c(Rank.SEVEN, Suit.CLUBS))

        observations, _ = self.env.reset(seed=19)

        for observation in observations.values():
            accounting = observation["card_accounting"]
            self.assertEqual(accounting["played_history_mask"], 0)
            self.assertEqual(accounting["opponent_known_hand_mask"], 0)
            self.assertEqual(accounting["discarded_mask"], 0)

    def test_played_cards_are_visible_on_table_then_in_discard(self) -> None:
        attack = c(Rank.SIX, Suit.CLUBS)
        defense = c(Rank.SEVEN, Suit.CLUBS)
        self.rig([attack], [defense])

        self.env.step(Action(ActionKind.ATTACK, attack), player=0)
        table_observation = self.env.observe(0)["card_accounting"]
        self.assertEqual(table_observation["table_mask"], cards_to_bitmask([attack]))
        self.assertEqual(table_observation["played_history_mask"], cards_to_bitmask([attack]))

        self.env.step(Action(ActionKind.CLOSE_ATTACK), player=0)
        self.env.step(Action(ActionKind.DEFEND, defense, 0), player=1)
        self.env.step(Action(ActionKind.CLOSE_ATTACK), player=0)
        observations, *_ = self.env.step(Action(ActionKind.PASS), player=1)
        accounting = observations[0]["card_accounting"]
        self.assertEqual(accounting["table_mask"], 0)
        self.assertEqual(accounting["discarded_mask"], cards_to_bitmask([attack, defense]))
        self.assertEqual(accounting["played_history_mask"], cards_to_bitmask([attack, defense]))

    def test_taken_table_cards_become_known_opponent_hand(self) -> None:
        attack = c(Rank.SIX, Suit.CLUBS)
        throw_in = c(Rank.SIX, Suit.DIAMONDS)
        defense = c(Rank.SEVEN, Suit.CLUBS)
        self.rig([attack, throw_in], [defense, c(Rank.ACE, Suit.SPADES)])

        self.env.step(Action(ActionKind.ATTACK, attack), player=0)
        self.env.step(Action(ActionKind.ADD, throw_in), player=0)
        self.env.step(Action(ActionKind.CLOSE_ATTACK), player=0)
        self.env.step(Action(ActionKind.DEFEND, defense, 0), player=1)
        self.env.step(Action(ActionKind.CLOSE_ATTACK), player=0)
        self.env.step(Action(ActionKind.TAKE), player=1)
        observations, *_ = self.env.step(Action(ActionKind.FINISH_TAKE), player=0)

        accounting = observations[0]["card_accounting"]
        self.assertEqual(
            accounting["opponent_known_hand_mask"],
            cards_to_bitmask([attack, throw_in, defense]),
        )
        self.assertEqual(accounting["opponent_hand_size"], 4)

    def test_transfer_card_is_known_after_take_but_not_while_on_table(self) -> None:
        attack = c(Rank.NINE, Suit.CLUBS)
        transferred = c(Rank.NINE, Suit.DIAMONDS)
        self.rig(
            [attack, c(Rank.ACE, Suit.SPADES), c(Rank.KING, Suit.SPADES)],
            [transferred, c(Rank.QUEEN, Suit.SPADES)],
        )

        self.env.step(Action(ActionKind.ATTACK, attack), player=0)
        self.env.step(Action(ActionKind.CLOSE_ATTACK), player=0)
        self.env.step(Action(ActionKind.TRANSFER, transferred), player=1)
        on_table = self.env.observe(1)["card_accounting"]
        self.assertEqual(on_table["opponent_known_hand_mask"], 0)
        self.assertEqual(on_table["table_mask"], cards_to_bitmask([attack, transferred]))
        self.env.step(Action(ActionKind.CLOSE_ATTACK), player=1)
        self.env.step(Action(ActionKind.TAKE), player=0)
        observations, *_ = self.env.step(Action(ActionKind.FINISH_TAKE), player=1)

        self.assertEqual(
            observations[1]["card_accounting"]["opponent_known_hand_mask"],
            cards_to_bitmask([attack, transferred]),
        )

    def test_known_card_is_removed_from_known_hand_when_opponent_plays_it(self) -> None:
        base_attack = c(Rank.SIX, Suit.CLUBS)
        known_card = c(Rank.SIX, Suit.DIAMONDS)
        self.rig(
            [
                c(Rank.ACE, Suit.SPADES),
                c(Rank.QUEEN, Suit.SPADES),
            ],
            [known_card, c(Rank.KING, Suit.SPADES)],
        )
        self.env.known_opponent_hands[0].add(known_card)
        self.env.attacks = [base_attack]
        self.env.phase = Phase.ATTACK
        self.env.current_player = 1
        self.env.attacker = 1
        self.env.step(Action(ActionKind.ADD, known_card), player=1)

        accounting = self.env.observe(0)["card_accounting"]
        self.assertEqual(accounting["opponent_known_hand_mask"], 0)
        self.assertEqual(
            accounting["table_mask"], cards_to_bitmask([base_attack, known_card])
        )
        self.assertTrue(accounting["played_history_mask"] & cards_to_bitmask([known_card]))

    def test_public_trump_drawn_by_opponent_becomes_known(self) -> None:
        attack = c(Rank.SIX, Suit.CLUBS)
        defense = c(Rank.SEVEN, Suit.CLUBS)
        attacker_hand = [
            attack,
            c(Rank.EIGHT, Suit.CLUBS),
            c(Rank.NINE, Suit.CLUBS),
            c(Rank.TEN, Suit.CLUBS),
            c(Rank.JACK, Suit.CLUBS),
        ]
        defender_hand = [
            defense,
            c(Rank.ACE, Suit.SPADES),
            c(Rank.KING, Suit.SPADES),
            c(Rank.QUEEN, Suit.SPADES),
            c(Rank.JACK, Suit.SPADES),
            c(Rank.TEN, Suit.SPADES),
        ]
        self.rig(defender_hand, attacker_hand, attacker=1)
        trump = c(Rank.SIX, Suit.HEARTS)
        hidden = c(Rank.SEVEN, Suit.DIAMONDS)
        self.env.draw_pile = [trump, hidden]
        self.env.trump_card = trump
        self.env.trump_suit = trump.suit

        self.env.step(Action(ActionKind.ATTACK, attack), player=1)
        self.env.step(Action(ActionKind.CLOSE_ATTACK), player=1)
        self.env.step(Action(ActionKind.DEFEND, defense, 0), player=0)
        self.env.step(Action(ActionKind.CLOSE_ATTACK), player=1)
        observations, *_ = self.env.step(Action(ActionKind.PASS), player=0)

        self.assertEqual(
            observations[0]["card_accounting"]["opponent_known_hand_mask"],
            cards_to_bitmask([trump]),
        )

    def test_exact_hand_is_inferred_only_when_deck_and_accounting_are_complete(self) -> None:
        deck = list(full_deck())
        self.env.hands = [[deck[0]], [deck[1]]]
        self.env.draw_pile = []
        self.env.discard_pile = deck[2:]
        self.env.attacks = []
        self.env.defenses = {}
        self.env.trump_card = None
        accounting = self.env.observe(0)["card_accounting"]
        self.assertEqual(accounting["opponent_known_hand_mask"], cards_to_bitmask([deck[1]]))
        self.assertEqual(accounting["opponent_unknown_count"], 0)

    def test_unknown_draw_card_prevents_exact_hand_inference(self) -> None:
        deck = list(full_deck())
        self.env.hands = [[deck[0]], [deck[1]]]
        self.env.draw_pile = [deck[2]]
        self.env.discard_pile = deck[3:]
        self.env.attacks = []
        self.env.defenses = {}
        self.env.trump_card = None

        accounting = self.env.observe(0)["card_accounting"]
        self.assertEqual(accounting["opponent_known_hand_mask"], 0)
        self.assertEqual(accounting["opponent_unknown_count"], 1)
        self.assertEqual(accounting["draw_pile_unknown_count"], 1)
        self.assertEqual(
            accounting["unknown_mask"], cards_to_bitmask([deck[1], deck[2]])
        )

    def test_untracked_or_incomplete_deck_does_not_trigger_elimination(self) -> None:
        self.rig([c(Rank.SIX, Suit.CLUBS)], [c(Rank.ACE, Suit.SPADES)])
        accounting = self.env.observe(0)["card_accounting"]
        self.assertEqual(accounting["opponent_known_hand_mask"], 0)
        self.assertEqual(accounting["opponent_unknown_count"], 1)

    def test_hidden_opponent_and_deck_permutations_have_identical_observations(self) -> None:
        own = c(Rank.SIX, Suit.CLUBS)
        opponent_a = c(Rank.ACE, Suit.SPADES)
        opponent_b = c(Rank.KING, Suit.SPADES)
        visible_trump = c(Rank.SIX, Suit.HEARTS)
        hidden_a = c(Rank.QUEEN, Suit.SPADES)

        first = DurakEnv()
        first.reset(seed=2)
        second = DurakEnv()
        second.reset(seed=2)
        for env, opponent, hidden in (
            (first, opponent_a, opponent_b),
            (second, opponent_b, opponent_a),
        ):
            env.hands = [[own], [opponent]]
            env.draw_pile = [hidden_a, hidden, visible_trump]
            env.trump_card = visible_trump
            env.trump_suit = Suit.HEARTS
            env.discard_pile = []
            env.attacks = []
            env.defenses = {}
            env.known_opponent_hands = [set(), set()]
            env.played_cards_history = set()
            env.attacker = env.current_player = 0

        self.assertEqual(first.observe(0), second.observe(0))
        rendered = first.render()
        self.assertNotIn(str(opponent_a), rendered)
        self.assertNotIn(str(opponent_b), rendered)

    def test_accounting_masks_distinguish_visible_unavailable_and_unknown(self) -> None:
        own = c(Rank.SIX, Suit.CLUBS)
        self.rig([own], [c(Rank.ACE, Suit.SPADES)])
        accounting = self.env.observe(0)["card_accounting"]
        bit = cards_to_bitmask([own])
        self.assertEqual(accounting["own_hand_mask"] & bit, bit)
        self.assertEqual(accounting["visible_mask"] & bit, bit)
        self.assertEqual(accounting["unavailable_mask"] & bit, bit)
        self.assertEqual(accounting["unknown_mask"] & bit, 0)
        self.assertEqual(accounting["visible_mask"] | accounting["unknown_mask"], ALL_CARDS_MASK)

    def test_unknown_candidate_masks_do_not_identify_hidden_locations(self) -> None:
        observations, _ = self.env.reset(seed=73)
        accounting = observations[0]["card_accounting"]
        self.assertEqual(
            accounting["draw_pile_known_mask"],
            cards_to_bitmask([observations[0]["trump_card"]]),
        )
        self.assertEqual(
            accounting["draw_pile_unknown_mask"],
            accounting["opponent_unknown_possible_mask"],
        )
        self.assertEqual(accounting["draw_pile_unknown_count"], 23)
        self.assertEqual(accounting["opponent_unknown_count"], 6)

    def test_seed_replay_and_reset_reproduce_memory(self) -> None:
        first = DurakEnv()
        second = DurakEnv()
        observations_a, _ = first.reset(seed=912)
        observations_b, _ = second.reset(seed=912)
        self.assertEqual(observations_a, observations_b)
        for _ in range(8):
            action_a = random.Random(first.step_count).choice(first.legal_actions())
            action_b = random.Random(second.step_count).choice(second.legal_actions())
            observations_a, *_ = first.step(action_a, player=first.current_player)
            observations_b, *_ = second.step(action_b, player=second.current_player)
            self.assertEqual(observations_a, observations_b)
        first.reset(seed=912)
        second.reset(seed=912)
        self.assertEqual(first.observe(0), second.observe(0))

    def test_action_codec_remains_fixed_at_328(self) -> None:
        self.assertEqual(ActionCodec.SIZE, 328)
        observation = self.env.observe(self.env.current_player)
        self.assertEqual(len(observation["action_mask"]), 328)

    def test_encoder_uses_versioned_fixed_shape(self) -> None:
        observation = self.env.observe(self.env.current_player)
        features, action_mask = encode_observation(observation)
        self.assertEqual(features.shape, (OBSERVATION_SIZE,))
        self.assertEqual(action_mask.shape, (ActionCodec.SIZE,))
        self.assertEqual(OBSERVATION_ENCODER_VERSION, "durak-observation-v2")


class EncoderCheckpointTests(unittest.TestCase):
    def test_checkpoint_metadata_round_trips(self) -> None:
        metadata = checkpoint_metadata()
        self.assertEqual(
            metadata["observation_encoder_version"], "durak-observation-v2"
        )
        self.assertEqual(metadata["action_size"], 328)
        validate_checkpoint_metadata(metadata)

    def test_old_checkpoint_version_fails_explicitly(self) -> None:
        metadata = checkpoint_metadata()
        metadata["observation_encoder_version"] = "durak-observation-v1"
        with self.assertRaisesRegex(ObservationEncoderCompatibilityError, "Retrain"):
            validate_checkpoint_metadata(metadata)

    def test_load_checkpoint_rejects_v1_before_loading_model_weights(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "old.pt"
            torch.save({"observation_encoder_version": "durak-observation-v1"}, path)
            with self.assertRaisesRegex(
                ObservationEncoderCompatibilityError, "durak-observation-v2"
            ):
                load_checkpoint(path)

    def test_checkpoint_without_version_fails_explicitly(self) -> None:
        with self.assertRaises(ObservationEncoderCompatibilityError):
            validate_checkpoint_metadata({})

    def test_encoder_rejects_missing_accounting_instead_of_falling_back(self) -> None:
        env = DurakEnv()
        observation, _ = env.reset(seed=12)
        del observation[0]["card_accounting"]
        with self.assertRaisesRegex(ValueError, "card_accounting"):
            encode_observation(observation[0])


if __name__ == "__main__":
    unittest.main()
