"""A small, reproducible PPO baseline for the two-player Durak environment."""

from __future__ import annotations

import random
import os
import shutil
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import torch
from torch import nn
from torch.distributions import Categorical

from .agents import ConservativeAgent, RandomAgent, ThrowInAgent
from .env import (
    ALL_CARDS_MASK,
    CARD_COUNT,
    Action,
    ActionCodec,
    DurakEnv,
    Phase,
    Rules,
    Suit,
)


OBSERVATION_ENCODER_VERSION = "durak-observation-v2"
ACTION_ENCODER_VERSION = "action-codec-328-v1"
CARD_FEATURES = CARD_COUNT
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
FEATURE_SIZE = (
    len(CARD_MASK_FIELDS) * CARD_FEATURES
    + len(Suit)
    + 2
    + len(Phase)
    + 3
    + 2
    + 3
)
OBSERVATION_SIZE = FEATURE_SIZE
DEFAULT_RULESET_ID = Rules().ruleset_id

_SUITS = tuple(Suit)
_PHASES = tuple(Phase)


def encode_observation(observation: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode explicit public card accounting and the acting player's mask."""
    accounting = observation.get("card_accounting")
    if not isinstance(accounting, Mapping):
        raise ValueError("observation is missing card_accounting memory")

    features = torch.zeros(FEATURE_SIZE, dtype=torch.float32)
    offset = 0
    for field in CARD_MASK_FIELDS:
        card_mask = accounting.get(field)
        if (
            isinstance(card_mask, bool)
            or not isinstance(card_mask, int)
            or not 0 <= card_mask <= ALL_CARDS_MASK
        ):
            raise ValueError(f"card_accounting.{field} must be a 36-bit integer mask")
        for index in range(CARD_FEATURES):
            features[offset + index] = float(bool(card_mask & (1 << index)))
        offset += CARD_FEATURES

    features[offset + _SUITS.index(observation["trump_suit"])] = 1.0
    offset += len(_SUITS)
    features[offset] = float(observation["opponent_hand_size"]) / 36.0
    features[offset + 1] = float(observation["draw_pile_size"]) / 36.0
    offset += 2
    features[offset + _PHASES.index(observation["phase"])] = 1.0
    offset += len(_PHASES)
    features[offset] = float(observation["player"] == observation["attacker"])
    features[offset + 1] = float(observation["player"] == observation["defender"])
    features[offset + 2] = float(observation["player"] == observation["current_player"])
    offset += 3
    features[offset] = float(accounting["opponent_unknown_count"]) / CARD_COUNT
    features[offset + 1] = float(accounting["draw_pile_unknown_count"]) / CARD_COUNT
    offset += 2
    features[offset] = float(bool(observation["trump_card_visible"]))
    features[offset + 1] = float(bool(observation["terminated"]))
    features[offset + 2] = float(bool(observation["truncated"]))
    offset += 3
    if offset != FEATURE_SIZE:
        raise RuntimeError(f"encoder produced {offset} values; expected {FEATURE_SIZE}")

    mask = torch.tensor(observation["action_mask"], dtype=torch.bool)
    if mask.shape != (ActionCodec.SIZE,):
        raise ValueError(f"action mask must have shape ({ActionCodec.SIZE},)")
    return features, mask


class ObservationEncoderCompatibilityError(ValueError):
    """Raised when a checkpoint was created for an incompatible encoder."""


def checkpoint_metadata() -> dict[str, str | int]:
    """Return observation/action shape and version fields stored in checkpoints."""
    return {
        "observation_encoder_version": OBSERVATION_ENCODER_VERSION,
        "observation_size": OBSERVATION_SIZE,
        "action_encoder_version": ACTION_ENCODER_VERSION,
        "action_size": ActionCodec.SIZE,
    }


def validate_checkpoint_metadata(metadata: Mapping[str, Any]) -> None:
    """Reject missing or incompatible encoder metadata before loading weights."""
    if not isinstance(metadata, Mapping):
        raise ObservationEncoderCompatibilityError(
            "checkpoint has no metadata; it cannot be loaded with the current encoder"
        )
    for key, expected in checkpoint_metadata().items():
        actual = metadata.get(key)
        if actual != expected:
            raise ObservationEncoderCompatibilityError(
                f"checkpoint {key} is {actual!r}; expected {expected}. "
                "Retrain or explicitly migrate the checkpoint."
            )


def masked_logits(logits: torch.Tensor, action_mask: torch.Tensor) -> torch.Tensor:
    """Replace illegal-action logits before either softmax or argmax."""
    if logits.shape != action_mask.shape:
        raise ValueError("logits and action mask must have matching shapes")
    if logits.ndim < 1:
        raise ValueError("logits must have an action dimension")
    if not action_mask.any(dim=-1).all().item():
        raise ValueError("every policy row must have at least one legal action")
    return logits.masked_fill(~action_mask, torch.finfo(logits.dtype).min)


def masked_softmax(logits: torch.Tensor, action_mask: torch.Tensor) -> torch.Tensor:
    """Return a normalized policy with exactly zero probability on illegal actions."""
    return torch.softmax(masked_logits(logits, action_mask), dim=-1)


class PolicyNetwork(nn.Module):
    """Shared actor-critic MLP with a fixed ``ActionCodec.SIZE`` actor head."""

    def __init__(self, hidden_size: int = 128) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.trunk = nn.Sequential(
            nn.Linear(FEATURE_SIZE, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
        )
        self.actor = nn.Linear(hidden_size, ActionCodec.SIZE)
        self.critic = nn.Linear(hidden_size, 1)

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        shared = self.trunk(features)
        return self.actor(shared), self.critic(shared).squeeze(-1)


class PolicyAgent:
    """Adapt a trained policy to the environment's existing agent interface."""

    def __init__(
        self,
        model: PolicyNetwork,
        *,
        device: str | torch.device = "cpu",
        deterministic: bool = False,
    ) -> None:
        self.model = model.to(device)
        self.device = torch.device(device)
        self.deterministic = deterministic
        self.model.eval()

    @torch.no_grad()
    def act(self, observation: dict[str, Any]) -> Action:
        features, mask = encode_observation(observation)
        logits, _ = self.model(features.to(self.device))
        mask = mask.to(self.device)
        probabilities = masked_softmax(logits, mask)
        if self.deterministic:
            action_index = int(probabilities.argmax(dim=-1).item())
        else:
            action_index = int(Categorical(probs=probabilities).sample().item())
        if not bool(mask[action_index].item()):
            raise RuntimeError("masked policy selected an illegal action")
        return ActionCodec.decode(action_index)


@dataclass(frozen=True)
class EpisodeProgress:
    episode: int
    total_episodes: int
    steps: int
    opponent: str
    result: str
    episode_return: float
    mean_return: float


@dataclass(frozen=True)
class TrainingConfig:
    episodes: int = 100
    seed: int = 1
    opponent: str = "mixed"
    max_steps: int = 800
    hidden_size: int = 128
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_epsilon: float = 0.2
    update_epochs: int = 4
    entropy_coefficient: float = 0.01
    value_coefficient: float = 0.5


def _new_opponent(name: str, seed: int):
    if name == "random":
        return RandomAgent(seed=seed)
    if name == "conservative":
        return ConservativeAgent()
    if name == "throw_in":
        return ThrowInAgent()
    raise ValueError(f"unknown opponent: {name}")


def _collect_episode(
    model: PolicyNetwork,
    *,
    seed: int,
    opponent_name: str,
    max_steps: int,
    device: torch.device,
) -> tuple[dict[str, list[Any]], float, int, str, str]:
    env = DurakEnv(max_steps=max_steps)
    observations, _ = env.reset(seed=seed)
    learning_player = seed % 2
    opponents = {
        "random": "random",
        "conservative": "conservative",
        "throw_in": "throw_in",
    }
    if opponent_name == "mixed":
        chooser = random.Random(seed ^ 0xD0A4)
        chosen_opponent = chooser.choice(tuple(opponents))
    else:
        chosen_opponent = opponent_name
    opponent = _new_opponent(chosen_opponent, seed ^ 0xA61)
    trajectory: dict[str, list[Any]] = {
        "features": [],
        "masks": [],
        "actions": [],
        "log_probs": [],
        "values": [],
        "rewards": [],
    }
    model.eval()
    while not env.terminated and not env.truncated:
        player = env.current_player
        observation = observations[player]
        if player == learning_player:
            features, mask = encode_observation(observation)
            with torch.no_grad():
                logits, value = model(features.to(device))
                probabilities = masked_softmax(logits, mask.to(device))
                distribution = Categorical(probs=probabilities)
                action_index = distribution.sample()
            trajectory["features"].append(features)
            trajectory["masks"].append(mask)
            trajectory["actions"].append(action_index.cpu())
            trajectory["log_probs"].append(distribution.log_prob(action_index).cpu())
            trajectory["values"].append(value.cpu())
            trajectory["rewards"].append(0.0)
            action: Action | int = int(action_index.item())
        else:
            action = opponent.act(observation)
        observations, rewards, _, _, _ = env.step(action, player=player)

    episode_return = float(rewards[learning_player])
    if trajectory["rewards"]:
        trajectory["rewards"][-1] = episode_return
    if env.truncated:
        result = "truncated"
    elif env.winner is None:
        result = "draw"
    elif env.winner == learning_player:
        result = "win"
    else:
        result = "loss"
    return trajectory, episode_return, env.step_count, chosen_opponent, result


def _ppo_update(
    model: PolicyNetwork,
    optimizer: torch.optim.Optimizer,
    trajectories: list[dict[str, list[Any]]],
    config: TrainingConfig,
    device: torch.device,
) -> None:
    valid = [item for item in trajectories if item["actions"]]
    if not valid:
        return
    features = torch.stack([state for item in valid for state in item["features"]]).to(device)
    masks = torch.stack([mask for item in valid for mask in item["masks"]]).to(device)
    actions = torch.stack([action for item in valid for action in item["actions"]]).to(device)
    old_log_probs = torch.stack([value for item in valid for value in item["log_probs"]]).to(device)
    old_values = torch.stack([value for item in valid for value in item["values"]]).to(device)

    advantages: list[torch.Tensor] = []
    returns: list[torch.Tensor] = []
    for item in valid:
        gae = torch.tensor(0.0)
        item_advantages: list[torch.Tensor] = []
        item_returns: list[torch.Tensor] = []
        for index in reversed(range(len(item["rewards"]))):
            next_value = (
                item["values"][index + 1]
                if index + 1 < len(item["values"])
                else torch.tensor(0.0)
            )
            delta = (
                item["rewards"][index]
                + config.gamma * next_value
                - item["values"][index]
            )
            gae = delta + config.gamma * config.gae_lambda * gae
            item_advantages.append(gae)
            item_returns.append(gae + item["values"][index])
        advantages.extend(reversed(item_advantages))
        returns.extend(reversed(item_returns))

    advantage_tensor = torch.stack(advantages).to(device)
    return_tensor = torch.stack(returns).to(device)
    if advantage_tensor.numel() > 1:
        advantage_tensor = (advantage_tensor - advantage_tensor.mean()) / (
            advantage_tensor.std(unbiased=False) + 1e-8
        )

    model.train()
    for _ in range(config.update_epochs):
        logits, values = model(features)
        probabilities = masked_softmax(logits, masks)
        distribution = Categorical(probs=probabilities)
        log_probs = distribution.log_prob(actions)
        ratio = torch.exp(log_probs - old_log_probs)
        unclipped = ratio * advantage_tensor
        clipped = ratio.clamp(
            1.0 - config.clip_epsilon, 1.0 + config.clip_epsilon
        ) * advantage_tensor
        policy_loss = -torch.minimum(unclipped, clipped).mean()
        value_loss = torch.nn.functional.mse_loss(values, return_tensor)
        entropy_loss = distribution.entropy().mean()
        loss = (
            policy_loss
            + config.value_coefficient * value_loss
            - config.entropy_coefficient * entropy_loss
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
        optimizer.step()


def save_checkpoint(
    path: str | Path,
    model: PolicyNetwork,
    optimizer: torch.optim.Optimizer,
    *,
    seed: int,
    training_step: int,
    training_episodes: int = 0,
    ruleset_id: str = DEFAULT_RULESET_ID,
) -> None:
    """Archive any existing checkpoint, then persist the current training state."""
    checkpoint_path = Path(path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    if checkpoint_path.exists():
        archive_dir = checkpoint_path.parent / "archive"
        archive_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        archive_path = archive_dir / f"{checkpoint_path.stem}-{timestamp}{checkpoint_path.suffix}"
        suffix = 1
        while archive_path.exists():
            archive_path = archive_dir / (
                f"{checkpoint_path.stem}-{timestamp}-{suffix}{checkpoint_path.suffix}"
            )
            suffix += 1
        shutil.copy2(checkpoint_path, archive_path)
    payload = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "hidden_size": model.hidden_size,
        **checkpoint_metadata(),
        "ruleset_id": ruleset_id,
        "seed": seed,
        "training_step": training_step,
        "training_episodes": training_episodes,
    }
    temporary_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=checkpoint_path.parent, suffix=".tmp", delete=False
        ) as temporary_file:
            temporary_path = temporary_file.name
        torch.save(payload, temporary_path)
        os.replace(temporary_path, checkpoint_path)
    finally:
        if temporary_path is not None and os.path.exists(temporary_path):
            os.unlink(temporary_path)


def load_checkpoint(
    path: str | Path,
    *,
    optimizer: torch.optim.Optimizer | None = None,
    ruleset_id: str = DEFAULT_RULESET_ID,
    device: str | torch.device = "cpu",
) -> tuple[PolicyNetwork, dict[str, Any]]:
    """Load a checkpoint, rejecting incompatible encoders or game rules."""
    payload = torch.load(path, map_location=device, weights_only=False)
    validate_checkpoint_metadata(payload)
    if payload.get("ruleset_id") != ruleset_id:
        raise ValueError(
            f"checkpoint ruleset {payload.get('ruleset_id')!r} does not match {ruleset_id!r}"
        )
    model = PolicyNetwork(hidden_size=int(payload["hidden_size"])).to(device)
    model.load_state_dict(payload["model_state_dict"])
    if optimizer is not None:
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    model.eval()
    return model, payload


def train_policy(
    config: TrainingConfig,
    *,
    checkpoint: str | Path | None = None,
    device: str | torch.device = "cpu",
    resume: bool = True,
    progress_callback: Callable[[EpisodeProgress], None] | None = None,
) -> tuple[PolicyNetwork, dict[str, Any], list[float]]:
    """Train a shared policy against seeded fixed baselines using PPO."""
    if config.episodes <= 0:
        raise ValueError("episodes must be positive")
    if config.opponent not in ("mixed", "random", "conservative", "throw_in"):
        raise ValueError(f"unknown opponent: {config.opponent}")
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)
    target_device = torch.device(device)
    checkpoint_path = Path(checkpoint) if checkpoint is not None else None
    resume_payload = None
    if resume and checkpoint_path is not None and checkpoint_path.is_file():
        model, resume_payload = load_checkpoint(checkpoint_path, device=target_device)
    else:
        model = PolicyNetwork(config.hidden_size).to(target_device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    if resume_payload is not None:
        optimizer.load_state_dict(resume_payload["optimizer_state_dict"])
    returns: list[float] = []
    training_steps = int(resume_payload.get("training_step", 0)) if resume_payload else 0
    training_episodes = (
        int(resume_payload.get("training_episodes", 0)) if resume_payload else 0
    )
    for episode in range(config.episodes):
        trajectory, episode_return, steps, opponent, result = _collect_episode(
            model,
            seed=config.seed + episode,
            opponent_name=config.opponent,
            max_steps=config.max_steps,
            device=target_device,
        )
        training_steps += steps
        returns.append(episode_return)
        if progress_callback is not None:
            progress_callback(
                EpisodeProgress(
                    episode=episode + 1,
                    total_episodes=config.episodes,
                    steps=steps,
                    opponent=opponent,
                    result=result,
                    episode_return=episode_return,
                    mean_return=sum(returns) / len(returns),
                )
            )
        _ppo_update(model, optimizer, [trajectory], config, target_device)
    training_episodes += config.episodes
    if checkpoint_path is not None:
        save_checkpoint(
            checkpoint_path,
            model,
            optimizer,
            seed=config.seed,
            training_step=training_steps,
            training_episodes=training_episodes,
            ruleset_id=DEFAULT_RULESET_ID,
        )
    metadata = {
        "seed": config.seed,
        "training_step": training_steps,
        "training_episodes": training_episodes,
        "resumed": resume_payload is not None,
        "ruleset_id": DEFAULT_RULESET_ID,
        **checkpoint_metadata(),
    }
    return model, metadata, returns
