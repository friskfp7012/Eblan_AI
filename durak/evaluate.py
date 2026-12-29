"""Evaluate a checkpoint in a reproducible baseline tournament."""

from __future__ import annotations

import argparse
import json

import torch

from .agents import ConservativeAgent, RandomAgent, ThrowInAgent
from .env import DurakEnv
from .rl import PolicyAgent, load_checkpoint


def _baseline(name: str, seed: int):
    if name == "random":
        return RandomAgent(seed=seed)
    if name == "conservative":
        return ConservativeAgent()
    if name == "throw_in":
        return ThrowInAgent()
    raise ValueError(f"unknown baseline: {name}")


def evaluate_tournament(
    model,
    *,
    games: int = 20,
    seed: int = 1,
    max_steps: int = 10_000,
    device: str = "cpu",
) -> dict[str, dict[str, float | int]]:
    if games <= 0:
        raise ValueError("games must be positive")
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    results: dict[str, dict[str, float | int]] = {}
    totals = {"wins": 0, "losses": 0, "draws": 0, "truncated": 0, "steps": 0}
    aggregate_return = 0.0
    for name in ("random", "conservative", "throw_in"):
        wins = losses = draws = truncated = total_steps = 0
        baseline_return = 0.0
        for game in range(games):
            episode_seed = seed + game
            env = DurakEnv(max_steps=max_steps)
            observations, _ = env.reset(seed=episode_seed)
            policy_player = game % 2
            agents = {
                policy_player: PolicyAgent(model, device=device),
                1 - policy_player: _baseline(name, episode_seed ^ 0xA61),
            }
            while not env.terminated and not env.truncated:
                player = env.current_player
                action = agents[player].act(observations[player])
                observations, rewards, _, _, _ = env.step(action, player=player)
            total_steps += env.step_count
            baseline_return += rewards[policy_player]
            aggregate_return += rewards[policy_player]
            totals["steps"] += env.step_count
            if env.truncated:
                truncated += 1
                totals["truncated"] += 1
            elif env.winner is None:
                draws += 1
                totals["draws"] += 1
            elif env.winner == policy_player:
                wins += 1
                totals["wins"] += 1
            else:
                losses += 1
                totals["losses"] += 1
        results[name] = {
            "games": games,
            "wins": wins,
            "losses": losses,
            "draws": draws,
            "truncated": truncated,
            "win_rate": wins / games,
            "mean_return": baseline_return / games,
            "mean_steps": total_steps / games,
        }
    total_games = games * len(results)
    results["neural"] = {
        "games": total_games,
        "wins": totals["wins"],
        "losses": totals["losses"],
        "draws": totals["draws"],
        "truncated": totals["truncated"],
        "win_rate": totals["wins"] / total_games,
        "mean_return": aggregate_return / total_games,
        "mean_steps": totals["steps"] / total_games,
    }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a PPO Durak checkpoint")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--games", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=10_000)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    model, metadata = load_checkpoint(args.checkpoint, device=args.device)
    report = evaluate_tournament(
        model,
        games=args.games,
        seed=args.seed,
        max_steps=args.max_steps,
        device=args.device,
    )
    checkpoint_summary = {
        key: metadata[key]
        for key in (
            "seed",
            "training_step",
            "ruleset_id",
            "observation_encoder_version",
            "action_encoder_version",
        )
    }
    print(
        json.dumps(
            {"checkpoint": checkpoint_summary, "tournament": report}, sort_keys=True
        )
    )


if __name__ == "__main__":
    main()
