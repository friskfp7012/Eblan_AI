"""Play and print one game using a trained policy and a baseline opponent."""

from __future__ import annotations

import argparse
import json
import os
import secrets
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence, TextIO

from .agents import ConservativeAgent, RandomAgent, ThrowInAgent
from .env import Action, Card, DurakEnv
from .rl import PolicyAgent, PolicyNetwork, load_checkpoint


GAME_FORMAT_VERSION = "durak-game-v1"


def _baseline(name: str, seed: int):
    if name == "random":
        return RandomAgent(seed=seed)
    if name == "conservative":
        return ConservativeAgent()
    if name == "throw_in":
        return ThrowInAgent()
    raise ValueError(f"unknown opponent: {name}")


def _describe_action(action: Action, target_card: Card | None = None) -> str:
    parts = [action.kind.value]
    if action.card is not None:
        parts.append(f"card={action.card}")
    if action.target_index is not None:
        parts.append(f"target={action.target_index}")
        if target_card is not None:
            parts.append(f"target_card={target_card}")
    return " ".join(parts)


def _serialize_card(card: Card | None) -> dict[str, str] | None:
    if card is None:
        return None
    return {
        "rank": card.rank.name,
        "suit": card.suit.value,
        "label": str(card),
    }


def _serialize_action(action: Action, target_card: Card | None = None) -> dict[str, Any]:
    return {
        "kind": action.kind.value,
        "card": _serialize_card(action.card),
        "target_index": action.target_index,
        "target_card": _serialize_card(target_card),
    }


def _serialize_observation(observation: dict[str, Any]) -> dict[str, Any]:
    return {
        "player": observation["player"],
        "hand": [_serialize_card(card) for card in observation["hand"]],
        "opponent_hand_size": observation["opponent_hand_size"],
        "draw_pile_size": observation["draw_pile_size"],
        "trump_suit": observation["trump_suit"].value,
        "trump_card": _serialize_card(observation["trump_card"]),
        "trump_card_visible": observation["trump_card_visible"],
        "attacker": observation["attacker"],
        "defender": observation["defender"],
        "current_player": observation["current_player"],
        "phase": observation["phase"].value,
        "attacks": [_serialize_card(card) for card in observation["attacks"]],
        "defenses": [
            {"target_index": index, "card": _serialize_card(card)}
            for index, card in observation["defenses"]
        ],
        "legal_actions": [
            _serialize_action(
                action,
                observation["attacks"][action.target_index]
                if action.target_index is not None
                else None,
            )
            for action in observation["legal_actions"]
        ],
        "action_mask": list(observation["action_mask"]),
        "terminated": observation["terminated"],
        "truncated": observation["truncated"],
        "winner": observation["winner"],
    }


def _serialize_table(env: DurakEnv) -> list[dict[str, Any]]:
    return [
        {
            "attack": _serialize_card(card),
            "defense": _serialize_card(env.defenses.get(index)),
        }
        for index, card in enumerate(env.attacks)
    ]


def _checkpoint_summary(path: str | Path, metadata: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "seed",
        "training_step",
        "training_episodes",
        "hidden_size",
        "ruleset_id",
        "observation_encoder_version",
        "action_encoder_version",
    )
    return {
        "path": str(path),
        **{key: metadata[key] for key in keys if key in metadata},
    }


def save_game_record(record: dict[str, Any], games_dir: str | Path = "games") -> Path:
    """Atomically save a versioned game trace and return its unique path."""
    directory = Path(games_dir)
    directory.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc)
    timestamp_text = timestamp.strftime("%Y%m%dT%H%M%S.%fZ")
    record["timestamp"] = timestamp.isoformat()
    base_name = f"game-{timestamp_text}-seed-{record['seed']}"
    path = directory / f"{base_name}.json"
    suffix = 1
    while path.exists():
        path = directory / f"{base_name}-{suffix}.json"
        suffix += 1

    temporary_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=directory,
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = temporary_file.name
            json.dump(record, temporary_file, ensure_ascii=False, indent=2)
            temporary_file.write("\n")
            temporary_file.flush()
            os.fsync(temporary_file.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and os.path.exists(temporary_path):
            os.unlink(temporary_path)
    return path


def play_game(
    model: PolicyNetwork,
    *,
    seed: int,
    opponent: str = "throw_in",
    model_player: int = 0,
    max_steps: int = 800,
    device: str = "cpu",
    output: TextIO,
    checkpoint_path: str | Path = "<in-memory>",
    checkpoint_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if model_player not in (0, 1):
        raise ValueError("model_player must be 0 or 1")
    env = DurakEnv(max_steps=max_steps)
    observations, info = env.reset(seed=seed)
    agents = {
        model_player: PolicyAgent(model, device=device, deterministic=True),
        1 - model_player: _baseline(opponent, seed ^ 0xA61),
    }
    initial_player = env.current_player
    record: dict[str, Any] = {
        "format_version": GAME_FORMAT_VERSION,
        "seed": seed,
        "opponent": opponent,
        "model_player": model_player,
        "checkpoint": _checkpoint_summary(checkpoint_path, checkpoint_metadata or {}),
        "ruleset_id": env.rules.ruleset_id,
        "max_steps": max_steps,
        "initial_state": {
            "player_to_act": initial_player,
            "phase": env.phase.value,
            "attacker": env.attacker,
            "defender": env.defender,
            "trump_suit": env.trump_suit.value,
            "trump_card": _serialize_card(env.visible_trump_card),
            "draw_pile_size": len(env.draw_pile),
            "hand_sizes": {str(player): len(env.hands[player]) for player in (0, 1)},
            "table": _serialize_table(env),
            "observation": _serialize_observation(observations[initial_player]),
        },
        "steps": [],
    }
    print(
        f"Game seed={seed} | model_player={model_player}"
        f" | opponent={opponent} | trump={info['trump_suit'].value}",
        file=output,
        flush=True,
    )
    while not env.terminated and not env.truncated:
        player = env.current_player
        action = agents[player].act(observations[player])
        phase = env.phase.value
        target_card = (
            env.attacks[action.target_index]
            if action.target_index is not None
            else None
        )
        acting_observation = observations[player]
        table_before = _serialize_table(env)
        hand_sizes_before = {
            str(player_id): len(env.hands[player_id]) for player_id in (0, 1)
        }
        observations, _, _, _, _ = env.step(action, player=player)
        record["steps"].append(
            {
                "step": env.step_count,
                "player": player,
                "action": _serialize_action(action, target_card),
                "phase": phase,
                "table": table_before,
                "hand_sizes": hand_sizes_before,
                "observation": _serialize_observation(acting_observation),
            }
        )
        print(
            f"Step {env.step_count} | player={player}"
            f" | action={_describe_action(action, target_card)}"
            f" | phase_before={phase} | {env.render()}"
            f" | winner={env.winner}"
            f" | truncated={env.truncated}",
            file=output,
            flush=True,
        )

    if env.truncated:
        print(
            f"Result: truncated after {env.step_count} steps (limit={max_steps})",
            file=output,
            flush=True,
        )
    elif env.winner is None:
        print(f"Result: draw after {env.step_count} steps", file=output, flush=True)
    else:
        print(
            f"Result: player {env.winner} wins after {env.step_count} steps",
            file=output,
            flush=True,
        )
    if env.truncated:
        result = "truncated"
    elif env.winner is None:
        result = "draw"
    elif env.winner == model_player:
        result = "model_win"
    else:
        result = "opponent_win"
    record["final"] = {
        "result": result,
        "winner": env.winner,
        "truncated": env.truncated,
        "step_count": env.step_count,
    }
    return record


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Watch a trained Durak policy play one game")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--seed", type=int, help="game seed (default: random)")
    parser.add_argument(
        "--opponent",
        choices=("random", "conservative", "throw_in"),
        default="throw_in",
    )
    parser.add_argument("--model-player", type=int, choices=(0, 1), default=0)
    parser.add_argument("--max-steps", type=int, default=800)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--games-dir", default="games")
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args(argv)
    seed = args.seed if args.seed is not None else secrets.randbits(64)
    model, metadata = load_checkpoint(args.checkpoint, device=args.device)
    record = play_game(
        model,
        seed=seed,
        opponent=args.opponent,
        model_player=args.model_player,
        max_steps=args.max_steps,
        device=args.device,
        output=sys.stdout,
        checkpoint_path=args.checkpoint,
        checkpoint_metadata=metadata,
    )
    if not args.no_save:
        saved_path = save_game_record(record, args.games_dir)
        print(f"Saved game: {saved_path}", flush=True)


if __name__ == "__main__":
    main()
