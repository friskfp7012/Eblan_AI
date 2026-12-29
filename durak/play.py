"""Play and print one game using a trained policy and a baseline opponent."""

from __future__ import annotations

import argparse
import secrets
import sys
from typing import Sequence, TextIO

from .agents import ConservativeAgent, RandomAgent, ThrowInAgent
from .env import Action, Card, DurakEnv
from .rl import PolicyAgent, PolicyNetwork, load_checkpoint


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


def play_game(
    model: PolicyNetwork,
    *,
    seed: int,
    opponent: str = "throw_in",
    model_player: int = 0,
    max_steps: int = 800,
    device: str = "cpu",
    output: TextIO,
) -> tuple[int | None, bool, int]:
    if model_player not in (0, 1):
        raise ValueError("model_player must be 0 or 1")
    env = DurakEnv(max_steps=max_steps)
    observations, info = env.reset(seed=seed)
    agents = {
        model_player: PolicyAgent(model, device=device, deterministic=True),
        1 - model_player: _baseline(opponent, seed ^ 0xA61),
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
        observations, _, _, _, _ = env.step(action, player=player)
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
    return env.winner, env.truncated, env.step_count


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
    args = parser.parse_args(argv)
    seed = args.seed if args.seed is not None else secrets.randbits(64)
    model, _ = load_checkpoint(args.checkpoint, device=args.device)
    play_game(
        model,
        seed=seed,
        opponent=args.opponent,
        model_player=args.model_player,
        max_steps=args.max_steps,
        device=args.device,
        output=sys.stdout,
    )


if __name__ == "__main__":
    main()
