"""Rules engine and multi-agent environment for two-player transfer Durak.

The environment uses a turn-based, simultaneous-observation API:

* ``reset(seed)`` returns observations for both player IDs (0 and 1).
* ``step(action, player=...)`` applies one legal action and returns
  ``(observations, rewards, terminated, truncated, info)``.
* Only the acting player's observation contains legal actions and a non-empty
  action mask. Each observation contains that player's hand, never the
  opponent's cards.
* Both players can see the face-up bottom card as ``trump_card`` while it is
  still in the draw pile; that observation field becomes ``None`` after it is
  drawn. ``trump_suit`` remains available for the rest of the game.

Attacks can be extended with matching ranks until the attacker closes the
attack. The defender can beat or take; after each successful defense the
attacker gets another chance to throw in or close. When the defender takes,
the round enters ``TAKING``: the attacker may continue adding matching cards
until finishing the take. Transfer is only available before the first defense,
requires a matching rank and enough cards in the new defender's hand to accept
the enlarged attack, and excludes trump cards unless
``Rules.allow_trump_transfer`` is enabled.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from enum import Enum, IntEnum
from typing import Any, Mapping


class Suit(str, Enum):
    CLUBS = "clubs"
    DIAMONDS = "diamonds"
    HEARTS = "hearts"
    SPADES = "spades"


class Rank(IntEnum):
    SIX = 6
    SEVEN = 7
    EIGHT = 8
    NINE = 9
    TEN = 10
    JACK = 11
    QUEEN = 12
    KING = 13
    ACE = 14


@dataclass(frozen=True)
class Card:
    rank: Rank
    suit: Suit

    def __post_init__(self) -> None:
        if not isinstance(self.rank, Rank) or not isinstance(self.suit, Suit):
            raise TypeError("Card requires a Rank and a Suit")

    def __str__(self) -> str:
        return f"{self.rank.name.lower()}_of_{self.suit.value}"


class ActionKind(str, Enum):
    ATTACK = "attack"
    ADD = "add"
    TRANSFER = "transfer"
    DEFEND = "defend"
    TAKE = "take"
    FINISH_TAKE = "finish_take"
    CLOSE_ATTACK = "close_attack"
    PASS = "pass"


@dataclass(frozen=True)
class Action:
    kind: ActionKind
    card: Card | None = None
    target_index: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.kind, ActionKind):
            raise TypeError("Action.kind must be an ActionKind")
        if self.card is not None and not isinstance(self.card, Card):
            raise TypeError("Action.card must be a Card")
        card_kinds = {ActionKind.ATTACK, ActionKind.ADD, ActionKind.TRANSFER, ActionKind.DEFEND}
        if self.kind in card_kinds and self.card is None:
            raise ValueError(f"{self.kind.value} requires a card")
        if self.kind == ActionKind.DEFEND and self.target_index is None:
            raise ValueError("defend requires a target_index")
        if self.kind == ActionKind.DEFEND and (
            isinstance(self.target_index, bool)
            or not isinstance(self.target_index, int)
            or not 0 <= self.target_index < 6
        ):
            raise ValueError("defend target_index must be in [0, 6)")
        if self.kind != ActionKind.DEFEND and self.target_index is not None:
            raise ValueError("target_index is only valid for defend")
        if self.kind not in card_kinds and self.card is not None:
            raise ValueError(f"{self.kind.value} does not accept a card")


class Phase(str, Enum):
    ATTACK = "attack"
    DEFEND = "defend"
    TAKING = "taking"


@dataclass(frozen=True)
class Rules:
    """Rules switches for this two-player implementation.

    Transfers are supported by default, but a trump may not transfer unless
    explicitly enabled. Table capacity and refill size are the standard six.
    """

    allow_transfer: bool = True
    allow_trump_transfer: bool = False
    hand_size: int = 6
    max_table_cards: int = 6
    ruleset_id: str = "two-player-transfer-durak-v1"

    def __post_init__(self) -> None:
        if self.hand_size != 6:
            raise ValueError("the 36-card classic rules deal exactly six cards")
        if not 0 < self.max_table_cards <= 6:
            raise ValueError("max_table_cards must be in [1, 6]")
        if self.max_table_cards > self.hand_size:
            raise ValueError("max_table_cards cannot exceed hand_size")
        if self.allow_trump_transfer and not self.allow_transfer:
            raise ValueError("allow_trump_transfer requires allow_transfer")
        if not self.ruleset_id:
            raise ValueError("ruleset_id cannot be empty")


def full_deck() -> tuple[Card, ...]:
    """Return all 36 unique cards in stable suit/rank order."""
    return tuple(Card(rank, suit) for suit in Suit for rank in Rank)


_DECK = full_deck()
_CARD_INDEX = {card: index for index, card in enumerate(_DECK)}


def beats(card: Card, target: Card, trump_suit: Suit) -> bool:
    """Return whether ``card`` legally beats ``target``."""
    if card.suit == target.suit:
        return card.rank > target.rank
    return card.suit == trump_suit and target.suit != trump_suit


class IllegalActionError(ValueError):
    """Raised when an action is invalid for the current player or state."""


class ActionCodec:
    """Stable fixed action space; its boolean mask is suitable for RL policies.

    Index ranges are ATTACK [0, 36), ADD [36, 72), TRANSFER [72, 108),
    DEFEND [108, 324), TAKE 324, CLOSE_ATTACK 325, PASS 326, and
    FINISH_TAKE 327.
    DEFEND encodes ``card_index * 6 + target_index``. The target index refers
    to the current ordered list of attack cards, so the mask must be read from
    the current observation.
    """

    ATTACK_START = 0
    ADD_START = 36
    TRANSFER_START = 72
    DEFEND_START = 108
    TAKE_INDEX = 324
    CLOSE_ATTACK_INDEX = 325
    PASS_INDEX = 326
    FINISH_TAKE_INDEX = 327
    SIZE = 328

    @classmethod
    def encode(cls, action: Action) -> int:
        if action.kind == ActionKind.ATTACK:
            return cls.ATTACK_START + _CARD_INDEX[action.card]
        if action.kind == ActionKind.ADD:
            return cls.ADD_START + _CARD_INDEX[action.card]
        if action.kind == ActionKind.TRANSFER:
            return cls.TRANSFER_START + _CARD_INDEX[action.card]
        if action.kind == ActionKind.DEFEND:
            return cls.DEFEND_START + _CARD_INDEX[action.card] * 6 + action.target_index
        if action.kind == ActionKind.TAKE:
            return cls.TAKE_INDEX
        if action.kind == ActionKind.CLOSE_ATTACK:
            return cls.CLOSE_ATTACK_INDEX
        if action.kind == ActionKind.PASS:
            return cls.PASS_INDEX
        if action.kind == ActionKind.FINISH_TAKE:
            return cls.FINISH_TAKE_INDEX
        raise ValueError(f"unsupported action kind: {action.kind}")

    @classmethod
    def decode(cls, index: int) -> Action:
        if not isinstance(index, int) or isinstance(index, bool) or not 0 <= index < cls.SIZE:
            raise ValueError(f"action index must be in [0, {cls.SIZE})")
        if index < cls.ADD_START:
            return Action(ActionKind.ATTACK, _DECK[index])
        if index < cls.TRANSFER_START:
            return Action(ActionKind.ADD, _DECK[index - cls.ADD_START])
        if index < cls.DEFEND_START:
            return Action(ActionKind.TRANSFER, _DECK[index - cls.TRANSFER_START])
        if index < cls.TAKE_INDEX:
            offset = index - cls.DEFEND_START
            return Action(ActionKind.DEFEND, _DECK[offset // 6], offset % 6)
        if index == cls.TAKE_INDEX:
            return Action(ActionKind.TAKE)
        if index == cls.CLOSE_ATTACK_INDEX:
            return Action(ActionKind.CLOSE_ATTACK)
        if index == cls.PASS_INDEX:
            return Action(ActionKind.PASS)
        return Action(ActionKind.FINISH_TAKE)


@dataclass
class DurakEnv:
    """Two-player environment with hidden hands and explicit legal actions.

    Rewards are zero until termination, then +1 for the winner, -1 for the
    loser, and 0 each for a draw. Reaching ``max_steps`` truncates an episode
    with zero rewards. Pass ``player`` to ``step`` to have the environment
    reject stale/off-turn actions; omitting it acts for the current player.
    """

    rules: Rules = field(default_factory=Rules)
    max_steps: int = 10_000
    rng: random.Random = field(default_factory=random.Random, init=False, repr=False)

    hands: list[list[Card]] = field(default_factory=lambda: [[], []], init=False)
    draw_pile: list[Card] = field(default_factory=list, init=False)
    discard_pile: list[Card] = field(default_factory=list, init=False)
    trump_card: Card | None = field(default=None, init=False)
    trump_suit: Suit = field(default=Suit.CLUBS, init=False)
    attacks: list[Card] = field(default_factory=list, init=False)
    defenses: dict[int, Card] = field(default_factory=dict, init=False)
    attacker: int = field(default=0, init=False)
    current_player: int = field(default=0, init=False)
    phase: Phase = field(default=Phase.ATTACK, init=False)
    terminated: bool = field(default=False, init=False)
    truncated: bool = field(default=False, init=False)
    winner: int | None = field(default=None, init=False)
    step_count: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        if self.max_steps <= 0:
            raise ValueError("max_steps must be positive")

    @property
    def defender(self) -> int:
        return 1 - self.attacker

    @property
    def trump_card_visible(self) -> bool:
        """Whether the face-up bottom trump card is still in the draw pile."""
        return self.trump_card is not None and self.trump_card in self.draw_pile

    @property
    def visible_trump_card(self) -> Card | None:
        """Return the public face-up card until it is drawn from the deck."""
        return self.trump_card if self.trump_card_visible else None

    def reset(
        self, seed: int | None = None, options: Mapping[str, Any] | None = None
    ) -> tuple[dict[int, dict[str, Any]], dict[str, Any]]:
        """Shuffle/deal a new game and return per-player observations.

        A supplied seed fully determines the shuffle, deal, trump, and opening
        player. Options are reserved; unknown options are rejected.
        """
        if options:
            unknown = set(options) - {"starting_player"}
            if unknown:
                raise ValueError(f"unsupported reset options: {sorted(unknown)}")
            if "starting_player" in options:
                requested = options["starting_player"]
                if (
                    isinstance(requested, bool)
                    or not isinstance(requested, int)
                    or requested not in (0, 1)
                ):
                    raise ValueError("starting_player must be 0 or 1")
        self.rng = random.Random(seed)
        deck = list(_DECK)
        self.rng.shuffle(deck)
        initial_dealer = self.rng.randrange(2)
        dealt: list[list[Card]] = [[], []]
        for _ in range(self.rules.hand_size):
            dealt[initial_dealer].append(deck.pop())
            dealt[1 - initial_dealer].append(deck.pop())

        self.hands = dealt
        self.draw_pile = deck
        self.discard_pile = []
        self.trump_card = deck[0]
        self.trump_suit = self.trump_card.suit
        self.attacks = []
        self.defenses = {}
        self.phase = Phase.ATTACK
        self.terminated = False
        self.truncated = False
        self.winner = None
        self.step_count = 0
        self.attacker = self._opening_player()
        if options and "starting_player" in options:
            self.attacker = options["starting_player"]
        self.current_player = self.attacker
        return self._observations(), {
            "current_player": self.current_player,
            "trump_suit": self.trump_suit,
            "trump_card": self.visible_trump_card,
            "trump_card_visible": self.trump_card_visible,
            "ruleset_id": self.rules.ruleset_id,
        }

    def _opening_player(self) -> int:
        low_trumps = [
            (min(card.rank for card in hand if card.suit == self.trump_suit), player)
            for player, hand in enumerate(self.hands)
            if any(card.suit == self.trump_suit for card in hand)
        ]
        if low_trumps:
            return min(low_trumps)[1]
        return self.rng.randrange(2)

    def legal_actions(self) -> tuple[Action, ...]:
        """Return every legal action for the player whose turn it is."""
        if self.terminated or self.truncated:
            return ()
        hand = self.hands[self.current_player]
        actions: list[Action] = []
        if self.phase == Phase.TAKING:
            actions.append(Action(ActionKind.FINISH_TAKE))
            capacity = min(
                self.rules.max_table_cards,
                len(self.hands[self.defender]) + len(self.defenses),
            )
            if len(self.attacks) < capacity:
                ranks_on_table = {card.rank for card in self.attacks}
                ranks_on_table.update(card.rank for card in self.defenses.values())
                actions.extend(
                    Action(ActionKind.ADD, card)
                    for card in hand
                    if card.rank in ranks_on_table
                )
            return tuple(actions)

        if self.phase == Phase.ATTACK:
            if not self.attacks:
                return tuple(Action(ActionKind.ATTACK, card) for card in hand)

            actions.append(Action(ActionKind.CLOSE_ATTACK))
            defender_hand_size = len(self.hands[self.defender])
            capacity = min(
                self.rules.max_table_cards,
                defender_hand_size + len(self.defenses),
            )
            if len(self.attacks) >= capacity:
                return tuple(actions)

            ranks_on_table = {card.rank for card in self.attacks}
            ranks_on_table.update(card.rank for card in self.defenses.values())
            actions.extend(
                Action(ActionKind.ADD, card)
                for card in hand
                if card.rank in ranks_on_table
            )
            return tuple(actions)

        uncovered = self._uncovered_indices()
        if not uncovered:
            return (Action(ActionKind.PASS),)
        actions.append(Action(ActionKind.TAKE))
        for target_index in uncovered:
            target = self.attacks[target_index]
            actions.extend(
                Action(ActionKind.DEFEND, card, target_index)
                for card in hand
                if beats(card, target, self.trump_suit)
            )
        if self.rules.allow_transfer and not self.defenses:
            target_hand_size = len(self.hands[self.attacker])
            capacity = min(self.rules.max_table_cards, target_hand_size)
            if len(self.attacks) < capacity:
                ranks_on_table = {card.rank for card in self.attacks}
                actions.extend(
                    Action(ActionKind.TRANSFER, card)
                    for card in hand
                    if card.rank in ranks_on_table
                    and (self.rules.allow_trump_transfer or card.suit != self.trump_suit)
                )
        return tuple(actions)

    def action_mask(self) -> tuple[bool, ...]:
        """Return a fixed-size mask aligned with ``ActionCodec`` indices."""
        mask = [False] * ActionCodec.SIZE
        for action in self.legal_actions():
            mask[ActionCodec.encode(action)] = True
        return tuple(mask)

    def step(
        self, action: Action | int, *, player: int | None = None
    ) -> tuple[dict[int, dict[str, Any]], dict[int, float], bool, bool, dict[str, Any]]:
        """Apply one legal action and return observations, rewards and flags.

        ``action`` may be an ``Action`` returned by ``legal_actions`` or a
        fixed-space integer index whose current action-mask entry is true.
        Invalid actions raise ``IllegalActionError`` without mutating state.
        ``TAKE`` enters the ``TAKING`` phase. The attacker may add legal
        matching cards until choosing ``FINISH_TAKE`` to resolve the round.
        """
        if self.terminated or self.truncated:
            raise RuntimeError("episode has ended; call reset before stepping")
        if player is not None and (
            isinstance(player, bool)
            or not isinstance(player, int)
            or player not in (0, 1)
            or player != self.current_player
        ):
            raise IllegalActionError(
                f"player {player} acted out of turn; current player is {self.current_player}"
            )
        if isinstance(action, int) and not isinstance(action, bool):
            try:
                decoded = ActionCodec.decode(action)
            except ValueError as exc:
                raise IllegalActionError(str(exc)) from exc
            if not self.action_mask()[action]:
                raise IllegalActionError(f"masked action index is illegal: {action}")
            action = decoded
        if not isinstance(action, Action):
            raise IllegalActionError("action must be an Action or an integer action index")
        legal = self.legal_actions()
        if action not in legal:
            raise IllegalActionError(f"illegal action for current state: {action}")

        self._apply(action)
        self.step_count += 1
        if not self.terminated and self.step_count >= self.max_steps:
            self.truncated = True

        rewards = {0: 0.0, 1: 0.0}
        if self.terminated and self.winner is not None:
            rewards[self.winner] = 1.0
            rewards[1 - self.winner] = -1.0
        info: dict[str, Any] = {
            "current_player": self.current_player,
            "winner": self.winner,
            "ruleset_id": self.rules.ruleset_id,
        }
        if self.truncated:
            info["truncation_reason"] = "max_steps"
        return self._observations(), rewards, self.terminated, self.truncated, info

    def _apply(self, action: Action) -> None:
        hand = self.hands[self.current_player]
        if action.kind == ActionKind.ATTACK:
            self._play_from_hand(hand, action.card)
            self.attacks.append(action.card)
        elif action.kind == ActionKind.ADD:
            self._play_from_hand(hand, action.card)
            self.attacks.append(action.card)
        elif action.kind == ActionKind.TRANSFER:
            self._play_from_hand(hand, action.card)
            self.attacks.append(action.card)
            self.attacker = self.current_player
            self.phase = Phase.ATTACK
            self.current_player = self.attacker
        elif action.kind == ActionKind.CLOSE_ATTACK:
            self.phase = Phase.DEFEND
            self.current_player = self.defender
        elif action.kind == ActionKind.DEFEND:
            self._play_from_hand(hand, action.card)
            self.defenses[action.target_index] = action.card
            self.phase = Phase.ATTACK
            self.current_player = self.attacker
        elif action.kind == ActionKind.TAKE:
            self.phase = Phase.TAKING
            self.current_player = self.attacker
        elif action.kind == ActionKind.FINISH_TAKE:
            self._resolve_round(take=True)
        elif action.kind == ActionKind.PASS:
            self._resolve_round(take=False)

    @staticmethod
    def _play_from_hand(hand: list[Card], card: Card | None) -> None:
        if card is None:
            raise RuntimeError("validated card action is missing its card")
        hand.remove(card)

    def _uncovered_indices(self) -> list[int]:
        return [index for index in range(len(self.attacks)) if index not in self.defenses]

    def _resolve_round(self, *, take: bool) -> None:
        round_attacker = self.attacker
        round_defender = self.defender
        if take:
            self.hands[round_defender].extend(self.attacks)
            self.hands[round_defender].extend(self.defenses.values())
        else:
            self.discard_pile.extend(self.attacks)
            self.discard_pile.extend(self.defenses.values())

        self.attacks.clear()
        self.defenses.clear()
        self._draw_to_six(round_attacker)
        self._draw_to_six(round_defender)
        self.attacker = round_defender
        self.current_player = round_defender
        self.phase = Phase.ATTACK
        self._check_terminal()

    def _draw_to_six(self, player: int) -> None:
        while len(self.hands[player]) < self.rules.hand_size and self.draw_pile:
            self.hands[player].append(self.draw_pile.pop())

    def _check_terminal(self) -> None:
        if self.draw_pile:
            return
        empty_players = [player for player, hand in enumerate(self.hands) if not hand]
        if not empty_players:
            return
        self.terminated = True
        self.winner = None if len(empty_players) == 2 else empty_players[0]

    def observe(self, player: int) -> dict[str, Any]:
        """Return a privacy-preserving observation for ``player``."""
        if isinstance(player, bool) or not isinstance(player, int) or player not in (0, 1):
            raise ValueError("player must be 0 or 1")
        is_current = player == self.current_player and not self.terminated and not self.truncated
        legal = self.legal_actions() if is_current else ()
        mask = [False] * ActionCodec.SIZE
        for action in legal:
            mask[ActionCodec.encode(action)] = True
        return {
            "player": player,
            "hand": tuple(self.hands[player]),
            "opponent_hand_size": len(self.hands[1 - player]),
            "draw_pile_size": len(self.draw_pile),
            "trump_suit": self.trump_suit,
            "trump_card": self.visible_trump_card,
            "trump_card_visible": self.trump_card_visible,
            "attacker": self.attacker,
            "defender": self.defender,
            "current_player": self.current_player,
            "phase": self.phase,
            "attacks": tuple(self.attacks),
            "defenses": tuple(sorted(self.defenses.items())),
            "legal_actions": legal,
            "action_mask": tuple(mask),
            "terminated": self.terminated,
            "truncated": self.truncated,
            "winner": self.winner,
        }

    def _observations(self) -> dict[int, dict[str, Any]]:
        return {player: self.observe(player) for player in (0, 1)}

    def render(self) -> str:
        """Return a concise state display without revealing hidden cards."""
        table = []
        for index, attack in enumerate(self.attacks):
            defense = self.defenses.get(index)
            table.append(f"{attack} <- {defense if defense is not None else 'unbeaten'}")
        return (
            f"phase={self.phase.value} to_act={self.current_player} "
            f"attacker={self.attacker} trump={self.trump_suit.value} "
            f"hands=({len(self.hands[0])}, {len(self.hands[1])}) "
            f"deck={len(self.draw_pile)} table=[{'; '.join(table)}]"
        )

    def close(self) -> None:
        """Provided for compatibility with common environment interfaces."""
