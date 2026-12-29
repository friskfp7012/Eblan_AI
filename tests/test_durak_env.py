import random
import unittest

from durak import (
    Action,
    ActionCodec,
    ActionKind,
    Card,
    ConservativeAgent,
    DurakEnv,
    IllegalActionError,
    Phase,
    Rank,
    Rules,
    Suit,
    ThrowInAgent,
    full_deck,
)


def c(rank: Rank, suit: Suit) -> Card:
    return Card(rank, suit)


class DurakEnvironmentTests(unittest.TestCase):
    def setUp(self) -> None:
        self.env = DurakEnv()
        self.env.reset(seed=1)

    def rig(
        self,
        hand0: list[Card],
        hand1: list[Card],
        *,
        trump: Suit = Suit.HEARTS,
        attacker: int = 0,
        draw_count: int = 0,
    ) -> None:
        used = set(hand0 + hand1)
        remaining = [card for card in full_deck() if card not in used]
        trump_card = next(card for card in remaining if card.suit == trump)
        draw_pile = (
            [trump_card]
            + [card for card in remaining if card != trump_card][: draw_count - 1]
            if draw_count
            else []
        )
        self.env.hands = [list(hand0), list(hand1)]
        self.env.draw_pile = draw_pile
        self.env.discard_pile = []
        self.env.trump_card = trump_card
        self.env.trump_suit = trump
        self.env.attacks = []
        self.env.defenses = {}
        self.env.attacker = attacker
        self.env.current_player = attacker
        self.env.phase = Phase.ATTACK
        self.env.terminated = False
        self.env.truncated = False
        self.env.winner = None
        self.env.step_count = 0

    def play(self, player: int, action: Action):
        return self.env.step(action, player=player)

    def test_deck_has_exactly_36_unique_cards_and_seed_is_reproducible(self) -> None:
        self.assertEqual(len(full_deck()), 36)
        self.assertEqual(len(set(full_deck())), 36)
        first = DurakEnv()
        second = DurakEnv()
        first.reset(seed=912)
        second.reset(seed=912)
        self.assertEqual(first.hands, second.hands)
        self.assertEqual(first.draw_pile, second.draw_pile)
        self.assertEqual(first.trump_suit, second.trump_suit)
        self.assertEqual(first.attacker, second.attacker)
        self.assertEqual([len(hand) for hand in first.hands], [6, 6])
        self.assertEqual(len(first.draw_pile), 24)

    def test_face_up_trump_card_is_public_until_it_is_drawn(self) -> None:
        env = DurakEnv()
        observations, info = env.reset(seed=70)
        trump_card = env.trump_card

        self.assertIsNotNone(trump_card)
        self.assertEqual(env.draw_pile[0], trump_card)
        self.assertEqual(info["trump_card"], trump_card)
        self.assertTrue(info["trump_card_visible"])
        for observation in observations.values():
            self.assertEqual(observation["trump_card"], trump_card)
            self.assertTrue(observation["trump_card_visible"])
            self.assertEqual(observation["trump_suit"], trump_card.suit)

        rng = random.Random(70)
        while trump_card in env.draw_pile and not env.terminated and not env.truncated:
            observations, _, _, _, _ = env.step(
                rng.choice(env.legal_actions()), player=env.current_player
            )
            if trump_card in env.draw_pile:
                for observation in observations.values():
                    self.assertEqual(observation["trump_card"], trump_card)
                    self.assertTrue(observation["trump_card_visible"])

        self.assertNotIn(trump_card, env.draw_pile)
        self.assertFalse(env.trump_card_visible)
        self.assertIsNone(env.visible_trump_card)
        for observation in observations.values():
            self.assertIsNone(observation["trump_card"])
            self.assertFalse(observation["trump_card_visible"])
            self.assertEqual(observation["trump_suit"], trump_card.suit)

    def test_card_beating_obeys_suit_and_trump(self) -> None:
        self.rig(
            [c(Rank.SIX, Suit.CLUBS)],
            [c(Rank.JACK, Suit.CLUBS), c(Rank.SEVEN, Suit.HEARTS)],
            trump=Suit.HEARTS,
        )
        self.env.attacks = [c(Rank.QUEEN, Suit.CLUBS)]
        self.env.phase = Phase.DEFEND
        self.env.current_player = 1
        actions = self.env.legal_actions()
        self.assertIn(Action(ActionKind.DEFEND, c(Rank.SEVEN, Suit.HEARTS), 0), actions)
        self.assertNotIn(Action(ActionKind.DEFEND, c(Rank.JACK, Suit.CLUBS), 0), actions)

    def test_throw_in_must_match_a_rank_on_the_table(self) -> None:
        matching = c(Rank.SIX, Suit.DIAMONDS)
        self.rig(
            [c(Rank.SIX, Suit.CLUBS), matching, c(Rank.NINE, Suit.SPADES)],
            [c(Rank.ACE, Suit.CLUBS), c(Rank.KING, Suit.SPADES)],
        )
        self.play(0, Action(ActionKind.ATTACK, c(Rank.SIX, Suit.CLUBS)))
        self.play(0, Action(ActionKind.CLOSE_ATTACK))
        self.play(1, Action(ActionKind.DEFEND, c(Rank.ACE, Suit.CLUBS), 0))
        actions = self.env.legal_actions()
        self.assertIn(Action(ActionKind.ADD, matching), actions)
        self.assertNotIn(
            Action(ActionKind.ADD, c(Rank.NINE, Suit.SPADES)), actions
        )
        self.play(0, Action(ActionKind.ADD, matching))
        self.play(0, Action(ActionKind.CLOSE_ATTACK))
        self.assertEqual(self.env.current_player, 1)
        self.assertEqual(self.env.attacks, [c(Rank.SIX, Suit.CLUBS), matching])
        self.assertEqual(self.env.phase, Phase.DEFEND)

    def test_transfer_requires_matching_nontrump_rank_by_default(self) -> None:
        first = c(Rank.NINE, Suit.CLUBS)
        match = c(Rank.NINE, Suit.DIAMONDS)
        trump_match = c(Rank.NINE, Suit.HEARTS)
        self.rig(
            [first, c(Rank.SEVEN, Suit.CLUBS), c(Rank.EIGHT, Suit.SPADES)],
            [match, trump_match, c(Rank.ACE, Suit.CLUBS), c(Rank.KING, Suit.SPADES)],
        )
        self.play(0, Action(ActionKind.ATTACK, first))
        self.play(0, Action(ActionKind.CLOSE_ATTACK))
        actions = self.env.legal_actions()
        self.assertIn(Action(ActionKind.TRANSFER, match), actions)
        self.assertNotIn(Action(ActionKind.TRANSFER, trump_match), actions)

    def test_trump_transfer_requires_explicit_rule(self) -> None:
        trump = c(Rank.NINE, Suit.HEARTS)
        self.env.rules = Rules(allow_trump_transfer=True)
        self.rig(
            [c(Rank.NINE, Suit.CLUBS), c(Rank.ACE, Suit.SPADES), c(Rank.EIGHT, Suit.DIAMONDS)],
            [trump, c(Rank.KING, Suit.SPADES), c(Rank.QUEEN, Suit.SPADES)],
        )
        self.play(0, Action(ActionKind.ATTACK, c(Rank.NINE, Suit.CLUBS)))
        self.play(0, Action(ActionKind.CLOSE_ATTACK))
        self.assertIn(Action(ActionKind.TRANSFER, trump), self.env.legal_actions())

    def test_transfer_swaps_attacker_and_requires_receiver_capacity(self) -> None:
        matching = c(Rank.EIGHT, Suit.DIAMONDS)
        self.rig(
            [
                c(Rank.EIGHT, Suit.CLUBS),
                c(Rank.SIX, Suit.CLUBS),
                c(Rank.SEVEN, Suit.SPADES),
            ],
            [matching, c(Rank.ACE, Suit.CLUBS)],
        )
        self.play(0, Action(ActionKind.ATTACK, c(Rank.EIGHT, Suit.CLUBS)))
        self.play(0, Action(ActionKind.CLOSE_ATTACK))
        self.play(1, Action(ActionKind.TRANSFER, matching))
        self.assertEqual(self.env.attacker, 1)
        self.assertEqual(self.env.current_player, 1)
        self.assertEqual(self.env.phase, Phase.ATTACK)
        self.play(1, Action(ActionKind.CLOSE_ATTACK))
        self.assertEqual(self.env.current_player, 0)
        self.assertEqual(self.env.phase, Phase.DEFEND)

        short_receiver = c(Rank.EIGHT, Suit.SPADES)
        self.rig(
            [c(Rank.EIGHT, Suit.CLUBS)],
            [short_receiver, c(Rank.ACE, Suit.CLUBS)],
        )
        self.play(0, Action(ActionKind.ATTACK, c(Rank.EIGHT, Suit.CLUBS)))
        self.play(0, Action(ActionKind.CLOSE_ATTACK))
        self.assertNotIn(
            Action(ActionKind.TRANSFER, short_receiver), self.env.legal_actions()
        )

    def test_transfer_can_be_reversed_before_any_defense(self) -> None:
        opening = c(Rank.SIX, Suit.CLUBS)
        p0_match = c(Rank.SIX, Suit.HEARTS)
        p1_match = c(Rank.SIX, Suit.DIAMONDS)
        p1_trump = c(Rank.SIX, Suit.SPADES)
        self.rig(
            [opening, p0_match, c(Rank.SEVEN, Suit.CLUBS), c(Rank.EIGHT, Suit.CLUBS)],
            [
                p1_match,
                p1_trump,
                c(Rank.NINE, Suit.CLUBS),
                c(Rank.TEN, Suit.CLUBS),
                c(Rank.JACK, Suit.CLUBS),
            ],
            trump=Suit.SPADES,
        )
        self.play(0, Action(ActionKind.ATTACK, opening))
        self.play(0, Action(ActionKind.CLOSE_ATTACK))
        self.play(1, Action(ActionKind.TRANSFER, p1_match))
        self.play(1, Action(ActionKind.CLOSE_ATTACK))
        self.assertIn(Action(ActionKind.TRANSFER, p0_match), self.env.legal_actions())
        self.play(0, Action(ActionKind.TRANSFER, p0_match))
        self.assertEqual(self.env.attacker, 0)
        self.assertEqual(len(self.env.attacks), 3)
        self.play(0, Action(ActionKind.CLOSE_ATTACK))
        self.assertNotIn(
            Action(ActionKind.TRANSFER, p1_trump), self.env.legal_actions()
        )

    def test_transfer_is_not_available_after_defense_begins(self) -> None:
        attack = c(Rank.SIX, Suit.CLUBS)
        defense = c(Rank.SEVEN, Suit.CLUBS)
        transfer = c(Rank.SIX, Suit.DIAMONDS)
        self.rig(
            [attack, transfer],
            [defense, c(Rank.ACE, Suit.CLUBS)],
        )
        self.play(0, Action(ActionKind.ATTACK, attack))
        self.play(0, Action(ActionKind.CLOSE_ATTACK))
        self.play(1, Action(ActionKind.DEFEND, defense, 0))
        self.play(0, Action(ActionKind.CLOSE_ATTACK))
        self.assertNotIn(Action(ActionKind.TRANSFER, transfer), self.env.legal_actions())

    def test_invalid_actions_are_rejected_without_state_change(self) -> None:
        self.rig(
            [c(Rank.SIX, Suit.CLUBS)],
            [c(Rank.ACE, Suit.CLUBS)],
        )
        before = (list(self.env.hands[0]), list(self.env.attacks), self.env.current_player)
        with self.assertRaises(IllegalActionError):
            self.play(0, Action(ActionKind.ADD, c(Rank.SIX, Suit.CLUBS)))
        with self.assertRaises(IllegalActionError):
            self.play(1, Action(ActionKind.ATTACK, c(Rank.ACE, Suit.CLUBS)))
        self.assertEqual(
            before, (self.env.hands[0], self.env.attacks, self.env.current_player)
        )

    def test_fixed_action_mask_matches_legal_actions_and_rejects_masked_index(self) -> None:
        self.rig(
            [c(Rank.SIX, Suit.CLUBS), c(Rank.SEVEN, Suit.DIAMONDS)],
            [c(Rank.ACE, Suit.CLUBS)],
        )
        actions = self.env.legal_actions()
        mask = self.env.action_mask()
        self.assertEqual(len(mask), ActionCodec.SIZE)
        for action in actions:
            index = ActionCodec.encode(action)
            self.assertTrue(mask[index])
            self.assertEqual(ActionCodec.decode(index), action)
        illegal_index = ActionCodec.encode(Action(ActionKind.ADD, c(Rank.SEVEN, Suit.DIAMONDS)))
        self.assertFalse(mask[illegal_index])
        with self.assertRaises(IllegalActionError):
            self.env.step(illegal_index)

    def test_observations_hide_opponent_hand_and_mask_off_turn_actions(self) -> None:
        hand0 = [c(Rank.SIX, Suit.CLUBS)]
        hand1 = [c(Rank.ACE, Suit.SPADES)]
        self.rig(hand0, hand1)
        observations = self.env._observations()
        self.assertEqual(observations[0]["hand"], tuple(hand0))
        self.assertNotIn("opponent_hand", observations[0])
        self.assertFalse(any(observations[1]["action_mask"]))
        self.assertEqual(observations[1]["legal_actions"], ())

    def test_taking_picks_up_table_and_refills_in_attacker_order(self) -> None:
        attack = c(Rank.SIX, Suit.CLUBS)
        defense = c(Rank.SEVEN, Suit.CLUBS)
        post_take_add = c(Rank.SEVEN, Suit.DIAMONDS)
        p0 = [attack, c(Rank.ACE, Suit.SPADES)]
        second_attack = c(Rank.SIX, Suit.DIAMONDS)
        p0.extend([second_attack, post_take_add])
        p1 = [c(Rank.SIX, Suit.HEARTS), defense, c(Rank.NINE, Suit.CLUBS)]
        self.rig(p0, p1, draw_count=3)
        self.play(0, Action(ActionKind.ATTACK, attack))
        self.play(0, Action(ActionKind.ADD, second_attack))
        self.play(0, Action(ActionKind.CLOSE_ATTACK))
        self.play(1, Action(ActionKind.DEFEND, defense, 0))
        self.play(0, Action(ActionKind.CLOSE_ATTACK))
        self.play(1, Action(ActionKind.TAKE))
        self.assertEqual(self.env.phase, Phase.TAKING)
        self.assertEqual(self.env.current_player, 0)
        self.assertEqual(self.env.attacks, [attack, second_attack])
        self.assertEqual(self.env.defenses, {0: defense})
        self.assertIn(Action(ActionKind.ADD, post_take_add), self.env.legal_actions())
        self.play(0, Action(ActionKind.ADD, post_take_add))
        self.env.step(ActionCodec.FINISH_TAKE_INDEX, player=0)
        self.assertIn(attack, self.env.hands[1])
        self.assertIn(defense, self.env.hands[1])
        self.assertIn(second_attack, self.env.hands[1])
        self.assertIn(post_take_add, self.env.hands[1])
        self.assertEqual(len(self.env.hands[0]), 4)
        self.assertEqual(len(self.env.hands[1]), 6)
        self.assertEqual(self.env.attacker, 1)

    def test_simultaneous_last_cards_end_in_a_draw(self) -> None:
        attack = c(Rank.SIX, Suit.CLUBS)
        defense = c(Rank.SEVEN, Suit.CLUBS)
        self.rig(
            [attack],
            [defense],
            draw_count=0,
        )
        self.play(0, Action(ActionKind.ATTACK, attack))
        self.play(0, Action(ActionKind.CLOSE_ATTACK))
        self.play(1, Action(ActionKind.DEFEND, defense, 0))
        self.play(0, Action(ActionKind.CLOSE_ATTACK))
        _, rewards, terminated, truncated, _ = self.play(
            1, Action(ActionKind.PASS)
        )
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertIsNone(self.env.winner)
        self.assertEqual(rewards, {0: 0.0, 1: 0.0})
        self.assertFalse(self.env.attacks)
        self.assertEqual(self.env.attacker, 1)

    def test_take_refills_from_deck_before_checking_for_winner(self) -> None:
        attack = c(Rank.SIX, Suit.CLUBS)
        self.rig(
            [attack, c(Rank.ACE, Suit.SPADES)],
            [c(Rank.KING, Suit.SPADES), c(Rank.QUEEN, Suit.SPADES)],
            draw_count=3,
        )
        self.play(0, Action(ActionKind.ATTACK, attack))
        self.play(0, Action(ActionKind.CLOSE_ATTACK))
        self.play(1, Action(ActionKind.TAKE))
        _, _, terminated, _, _ = self.play(0, Action(ActionKind.FINISH_TAKE))
        self.assertFalse(terminated)
        self.assertEqual(len(self.env.hands[0]), 4)
        self.assertEqual(len(self.env.hands[1]), 3)
        self.assertEqual(len(self.env.draw_pile), 0)
        self.assertEqual(self.env.attacker, 1)

    def test_last_card_take_loses_when_deck_is_empty(self) -> None:
        attack = c(Rank.SIX, Suit.CLUBS)
        self.rig([attack], [c(Rank.ACE, Suit.SPADES)], draw_count=0)
        self.play(0, Action(ActionKind.ATTACK, attack))
        self.play(0, Action(ActionKind.CLOSE_ATTACK))
        self.play(1, Action(ActionKind.TAKE))
        _, rewards, terminated, _, _ = self.play(
            0, Action(ActionKind.FINISH_TAKE)
        )
        self.assertTrue(terminated)
        self.assertEqual(self.env.winner, 0)
        self.assertEqual(rewards, {0: 1.0, 1: -1.0})

    def test_take_enters_taking_and_adds_before_finishing(self) -> None:
        attack = c(Rank.SIX, Suit.CLUBS)
        throw_in = c(Rank.SIX, Suit.DIAMONDS)
        self.rig(
            [attack, throw_in, c(Rank.ACE, Suit.SPADES)],
            [c(Rank.KING, Suit.CLUBS), c(Rank.QUEEN, Suit.SPADES)],
            draw_count=4,
        )
        self.play(0, Action(ActionKind.ATTACK, attack))
        self.play(0, Action(ActionKind.CLOSE_ATTACK))
        self.assertIn(Action(ActionKind.TAKE), self.env.legal_actions())

        self.play(1, Action(ActionKind.TAKE))
        self.assertFalse(self.env.terminated)
        self.assertFalse(self.env.truncated)
        self.assertEqual(self.env.attacks, [attack])
        self.assertEqual(self.env.defenses, {})
        self.assertEqual(self.env.phase, Phase.TAKING)
        self.assertEqual(self.env.current_player, 0)
        legal = self.env.legal_actions()
        self.assertIn(Action(ActionKind.ADD, throw_in), legal)
        self.assertIn(Action(ActionKind.FINISH_TAKE), legal)
        self.assertNotIn(Action(ActionKind.TAKE), legal)
        self.assertFalse(
            any(action.kind in (ActionKind.DEFEND, ActionKind.TRANSFER) for action in legal)
        )
        mask = self.env.action_mask()
        self.assertTrue(mask[ActionCodec.encode(Action(ActionKind.ADD, throw_in))])
        self.assertTrue(mask[ActionCodec.FINISH_TAKE_INDEX])
        self.assertFalse(mask[ActionCodec.TAKE_INDEX])
        self.assertFalse(
            mask[ActionCodec.encode(Action(ActionKind.TRANSFER, throw_in))]
        )
        before = (list(self.env.hands[0]), list(self.env.attacks), self.env.current_player)
        with self.assertRaises(IllegalActionError):
            self.play(0, Action(ActionKind.TAKE))
        self.assertEqual(
            before, (self.env.hands[0], self.env.attacks, self.env.current_player)
        )

        discard_before = list(self.env.discard_pile)
        self.play(0, Action(ActionKind.ADD, throw_in))
        self.assertEqual(self.env.attacks, [attack, throw_in])
        self.assertEqual(self.env.phase, Phase.TAKING)
        self.assertEqual(self.env.discard_pile, discard_before)
        self.env.step(ActionCodec.FINISH_TAKE_INDEX, player=0)
        self.assertEqual(self.env.hands[1][-2:], [attack, throw_in])
        self.assertEqual(self.env.attacks, [])
        self.assertEqual(self.env.defenses, {})
        self.assertEqual(self.env.discard_pile, discard_before)
        self.assertEqual(self.env.attacker, 1)
        self.assertEqual(self.env.current_player, 1)

    def test_taking_adds_obey_table_and_defender_hand_limits(self) -> None:
        attack = c(Rank.SIX, Suit.CLUBS)
        first_add = c(Rank.SIX, Suit.DIAMONDS)
        second_add = c(Rank.SIX, Suit.HEARTS)
        for max_table_cards, defender_cards in ((2, 4), (6, 2)):
            self.env.rules = Rules(max_table_cards=max_table_cards)
            defender_hand = [
                c(Rank.ACE, Suit.CLUBS),
                c(Rank.KING, Suit.CLUBS),
                c(Rank.QUEEN, Suit.CLUBS),
                c(Rank.JACK, Suit.CLUBS),
            ][:defender_cards]
            self.rig(
                [attack, first_add, second_add],
                defender_hand,
            )
            self.play(0, Action(ActionKind.ATTACK, attack))
            self.play(0, Action(ActionKind.CLOSE_ATTACK))
            self.play(1, Action(ActionKind.TAKE))
            self.assertIn(Action(ActionKind.ADD, first_add), self.env.legal_actions())
            self.play(0, Action(ActionKind.ADD, first_add))
            actions = self.env.legal_actions()
            self.assertIn(Action(ActionKind.FINISH_TAKE), actions)
            self.assertNotIn(Action(ActionKind.ADD, second_add), actions)
            self.assertFalse(
                self.env.action_mask()[
                    ActionCodec.encode(Action(ActionKind.ADD, second_add))
                ]
            )
            self.play(0, Action(ActionKind.FINISH_TAKE))

    def test_baseline_agents_support_taking_phase_actions(self) -> None:
        attack = c(Rank.SIX, Suit.CLUBS)
        addition = c(Rank.SIX, Suit.DIAMONDS)
        self.rig(
            [attack, addition],
            [c(Rank.ACE, Suit.CLUBS), c(Rank.KING, Suit.CLUBS)],
        )
        self.play(0, Action(ActionKind.ATTACK, attack))
        self.play(0, Action(ActionKind.CLOSE_ATTACK))
        self.play(1, Action(ActionKind.TAKE))
        observation = self.env.observe(0)
        self.assertEqual(
            ConservativeAgent().act(observation),
            Action(ActionKind.FINISH_TAKE),
        )
        self.assertEqual(
            ThrowInAgent().act(observation),
            Action(ActionKind.ADD, addition),
        )

    def test_step_limit_truncates(self) -> None:
        self.assertEqual(DurakEnv().max_steps, 800)
        self.assertEqual(DurakEnv(max_steps=900).max_steps, 900)
        self.env = DurakEnv(max_steps=2)
        self.env.reset(seed=5)
        _, _, terminated, truncated, _ = self.env.step(self.env.legal_actions()[0])
        self.assertFalse(terminated)
        self.assertFalse(truncated)
        _, _, terminated, truncated, _ = self.env.step(self.env.legal_actions()[0])
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertEqual(self.env.step_count, 2)
        self.assertEqual(self.env.legal_actions(), ())

    def test_seeded_random_games_preserve_all_cards_and_have_legal_turns(self) -> None:
        for seed in range(5):
            env = DurakEnv(max_steps=2_000)
            observations, _ = env.reset(seed=seed)
            rng = random.Random(seed)
            while not env.terminated and not env.truncated:
                actions = env.legal_actions()
                self.assertTrue(actions)
                action = rng.choice(actions)
                observations, _, _, _, _ = env.step(action, player=env.current_player)
                all_cards = (
                    env.hands[0]
                    + env.hands[1]
                    + env.draw_pile
                    + env.attacks
                    + list(env.defenses.values())
                    + env.discard_pile
                )
                self.assertEqual(len(all_cards), 36)
                self.assertEqual(set(all_cards), set(full_deck()))
                self.assertEqual(len(set(all_cards)), 36)
                self.assertEqual(
                    observations[env.current_player]["hand"],
                    tuple(env.hands[env.current_player]),
                )
            self.assertTrue(env.terminated or env.truncated)


if __name__ == "__main__":
    unittest.main()
