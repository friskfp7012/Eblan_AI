"""Small policies that consume only the active player's observation."""

from __future__ import annotations

import random
from typing import Protocol

from .env import Action, ActionKind, Card, Phase


class Agent(Protocol):
    def act(self, observation: dict) -> Action: ...


def _card_cost(card: Card, trump_suit) -> int:
    return card.rank.value + (20 if card.suit == trump_suit else 0)


class RandomAgent:
    """Uniformly sample from the supplied legal-action list."""

    def __init__(self, seed: int | None = None) -> None:
        self.rng = random.Random(seed)

    def act(self, observation: dict) -> Action:
        actions = observation["legal_actions"]
        if not actions:
            raise ValueError("observation has no legal actions for this player")
        return self.rng.choice(actions)


class ConservativeAgent:
    """Spend the cheapest legal card, avoid optional transfers and throw-ins."""

    def act(self, observation: dict) -> Action:
        actions = observation["legal_actions"]
        if not actions:
            raise ValueError("observation has no legal actions for this player")
        phase = observation["phase"]
        trump = observation["trump_suit"]
        if phase == Phase.TAKING:
            return next(
                action for action in actions if action.kind == ActionKind.FINISH_TAKE
            )
        if phase == Phase.ATTACK:
            attacks = [action for action in actions if action.kind == ActionKind.ATTACK]
            if attacks:
                return min(attacks, key=lambda action: _card_cost(action.card, trump))
            return next(
                action for action in actions if action.kind == ActionKind.CLOSE_ATTACK
            )
        defenses = [action for action in actions if action.kind == ActionKind.DEFEND]
        if defenses:
            return min(defenses, key=lambda action: _card_cost(action.card, trump))
        return next(action for action in actions if action.kind in (ActionKind.TAKE, ActionKind.PASS))


class ThrowInAgent(ConservativeAgent):
    """Use a cheap legal throw-in or transfer before closing an attack."""

    def act(self, observation: dict) -> Action:
        actions = observation["legal_actions"]
        if not actions:
            raise ValueError("observation has no legal actions for this player")
        if observation["phase"] == Phase.TAKING:
            additions = [
                action for action in actions if action.kind == ActionKind.ADD
            ]
            if additions:
                return min(
                    additions,
                    key=lambda action: _card_cost(action.card, observation["trump_suit"]),
                )
            return next(
                action for action in actions if action.kind == ActionKind.FINISH_TAKE
            )
        if observation["phase"] == Phase.DEFEND:
            transfers = [
                action for action in actions if action.kind == ActionKind.TRANSFER
            ]
            if transfers:
                return min(
                    transfers,
                    key=lambda action: _card_cost(action.card, observation["trump_suit"]),
                )
            return super().act(observation)
        attacks = [action for action in actions if action.kind == ActionKind.ATTACK]
        if attacks:
            return min(
                attacks,
                key=lambda action: _card_cost(action.card, observation["trump_suit"]),
            )
        follow_ups = [
            action
            for action in actions
            if action.kind in (ActionKind.ADD, ActionKind.TRANSFER)
        ]
        if follow_ups:
            return min(
                follow_ups,
                key=lambda action: _card_cost(action.card, observation["trump_suit"]),
            )
        return next(action for action in actions if action.kind == ActionKind.CLOSE_ATTACK)
