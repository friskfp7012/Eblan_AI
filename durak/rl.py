"""Versioned, privacy-preserving observation encoding for RL policies."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .env import ActionCodec, CARD_COUNT, Suit

OBSERVATION_ENCODER_VERSION = 2
CARD_MASK_FIELDS = (
    "own_hand_mask",
    "opponent_known_hand_mask",
    "discarded_mask",
    "table_mask",
    "draw_pile_unknown_mask",
    "draw_pile_known_mask",
    "opponent_unknown_possible_mask",
    "unknown_mask",
    "impossible_by_observation_mask",
    "visible_mask",
    "unavailable_mask",
    "played_history_mask",
)
_CARD_MASK_SIZE = 1 << CARD_COUNT
_METADATA_SIZE = 20
OBSERVATION_SIZE = (
    len(CARD_MASK_FIELDS) * CARD_COUNT + ActionCodec.SIZE + _METADATA_SIZE
)


class ObservationEncoderCompatibilityError(ValueError):
    """Raised when a checkpoint was created for a different input encoding."""


def encode_observation(observation: Mapping[str, Any]) -> tuple[float, ...]:
    """Encode an environment observation using the current versioned layout.

    Card masks are expanded in ``full_deck()`` order. Hidden hands are never
    accepted as encoder inputs; the opponent's features come only from the
    public card-accounting masks.
    """
    accounting = observation.get("card_accounting")
    if not isinstance(accounting, Mapping):
        raise ValueError("observation is missing card_accounting memory")

    features: list[float] = []
    for field in CARD_MASK_FIELDS:
        mask = accounting.get(field)
        if isinstance(mask, bool) or not isinstance(mask, int) or not 0 <= mask < _CARD_MASK_SIZE:
            raise ValueError(f"card_accounting.{field} must be a 36-bit integer mask")
        features.extend(float(bool(mask & (1 << index))) for index in range(CARD_COUNT))

    action_mask = observation.get("action_mask")
    if not isinstance(action_mask, (tuple, list)) or len(action_mask) != ActionCodec.SIZE:
        raise ValueError(f"action_mask must contain exactly {ActionCodec.SIZE} entries")
    features.extend(float(bool(allowed)) for allowed in action_mask)

    features.extend(_one_hot(observation.get("player"), 2, "player"))
    features.extend(_one_hot(observation.get("current_player"), 2, "current_player"))
    features.extend(_one_hot(observation.get("attacker"), 2, "attacker"))

    phase = observation.get("phase")
    phase_value = getattr(phase, "value", phase)
    if phase_value not in ("attack", "defend", "taking"):
        raise ValueError("phase must be attack, defend, or taking")
    features.extend(float(phase_value == item) for item in ("attack", "defend", "taking"))

    trump_suit = observation.get("trump_suit")
    trump_suit_value = getattr(trump_suit, "value", trump_suit)
    suit_values = tuple(suit.value for suit in Suit)
    if trump_suit_value not in suit_values:
        raise ValueError("trump_suit is invalid")
    features.extend(float(trump_suit_value == item) for item in suit_values)

    for key in ("opponent_hand_size", "draw_pile_size"):
        value = observation.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= CARD_COUNT:
            raise ValueError(f"{key} must be an integer in [0, {CARD_COUNT}]")
        features.append(value / CARD_COUNT)

    for key in ("opponent_unknown_count", "draw_pile_unknown_count"):
        value = accounting.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= CARD_COUNT:
            raise ValueError(f"card_accounting.{key} must be an integer in [0, {CARD_COUNT}]")
        features.append(value / CARD_COUNT)

    features.extend(
        float(bool(observation.get(key)))
        for key in ("trump_card_visible", "terminated", "truncated")
    )
    if len(features) != OBSERVATION_SIZE:
        raise RuntimeError(f"encoder produced {len(features)} values; expected {OBSERVATION_SIZE}")
    return tuple(features)


def checkpoint_metadata() -> dict[str, int]:
    """Return required shape/version metadata to store with an RL checkpoint."""
    return {
        "observation_encoder_version": OBSERVATION_ENCODER_VERSION,
        "observation_size": OBSERVATION_SIZE,
        "action_size": ActionCodec.SIZE,
    }


def validate_checkpoint_metadata(metadata: Mapping[str, Any]) -> None:
    """Reject missing or incompatible metadata instead of mixing old weights."""
    if not isinstance(metadata, Mapping):
        raise ObservationEncoderCompatibilityError(
            "checkpoint has no metadata; it cannot be loaded with the current observation encoder"
        )
    expected = checkpoint_metadata()
    for key, expected_value in expected.items():
        actual = metadata.get(key)
        if actual != expected_value:
            raise ObservationEncoderCompatibilityError(
                f"checkpoint {key} is {actual!r}; current value is {expected_value}. "
                "Retrain or explicitly migrate the checkpoint."
            )


def _one_hot(value: Any, size: int, name: str) -> list[float]:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < size:
        raise ValueError(f"{name} must be an integer in [0, {size})")
    return [float(index == value) for index in range(size)]
