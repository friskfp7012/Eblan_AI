"""Run a reproducible sample game: ``python -m durak.example --seed 7``."""

from __future__ import annotations

import argparse

from .agents import ConservativeAgent, ThrowInAgent
from .env import DurakEnv


def play(seed: int, max_steps: int = 10_000) -> tuple[int | None, int]:
    env = DurakEnv(max_steps=max_steps)
    observations, info = env.reset(seed=seed)
    agents = {0: ThrowInAgent(), 1: ConservativeAgent()}
    print(f"seed={seed} trump={info['trump_suit'].value}")
    while not env.terminated and not env.truncated:
        player = env.current_player
        action = agents[player].act(observations[player])
        print(f"player {player}: {action}")
        observations, _, terminated, truncated, _ = env.step(action, player=player)
        print(f"  {env.render()}")
        if terminated or truncated:
            break
    if env.terminated:
        print(f"result: {'draw' if env.winner is None else f'player {env.winner} wins'}")
    else:
        print("result: truncated")
    return env.winner, env.step_count


def main() -> None:
    parser = argparse.ArgumentParser(description="Play a deterministic sample Durak game")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--max-steps", type=int, default=10_000)
    args = parser.parse_args()
    play(args.seed, args.max_steps)


if __name__ == "__main__":
    main()
