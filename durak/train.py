"""Train the PPO baseline: ``python -m durak.train --episodes 10``."""

from __future__ import annotations

import argparse
import json
import secrets
from typing import Sequence

from .rl import (
    DEFAULT_SHAPING_SCALE,
    DEFAULT_TRAINING_BATCH_SIZE,
    EpisodeProgress,
    TrainingConfig,
    train_policy,
)


def resolve_seed(seed: int | None) -> int:
    """Use a caller-supplied seed or draw an unpredictable seed from the OS."""
    return seed if seed is not None else secrets.randbits(64)


def _print_progress(progress: EpisodeProgress) -> None:
    print(
        f"Episode {progress.episode}/{progress.total_episodes}"
        f" | steps={progress.steps}"
        f" | opponent={progress.opponent}"
        f" | result={progress.result}"
        f" | terminal_return={progress.terminal_return:.2f}"
        f" | cumulative_shaping_reward={progress.cumulative_shaping_reward:.3f}"
        f" | mean_abs_shaping_reward={progress.mean_abs_shaping_reward:.5f}"
        f" | training_return={progress.total_training_return:.3f}"
        f" | mean_return={progress.mean_return:.2f}"
        f" | roles=policy:{progress.learning_player},opponent:{progress.opponent_player},"
        f"initial_attacker:{progress.initial_attacker}",
        flush=True,
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train a PPO Durak policy")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_TRAINING_BATCH_SIZE,
        help=(
            "completed episodes collected under one policy before a PPO update "
            f"(default: {DEFAULT_TRAINING_BATCH_SIZE})"
        ),
    )
    parser.add_argument("--seed", type=int, help="reproducible run seed (default: random)")
    parser.add_argument(
        "--opponent",
        choices=("mixed", "random", "conservative", "throw_in"),
        default="mixed",
    )
    parser.add_argument("--max-steps", type=int, default=800)
    parser.add_argument(
        "--shaping-scale",
        type=float,
        default=DEFAULT_SHAPING_SCALE,
        help=f"scale for potential-based shaping rewards (default: {DEFAULT_SHAPING_SCALE})",
    )
    parser.add_argument(
        "--no-shaping",
        action="store_true",
        help="disable potential-based reward shaping",
    )
    parser.add_argument("--checkpoint", default="checkpoints/durak-ppo.pt")
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="ignore an existing checkpoint and start a new policy",
    )
    progress_group = parser.add_mutually_exclusive_group()
    progress_group.add_argument(
        "--progress", dest="progress", action="store_true", help="show per-episode progress"
    )
    progress_group.add_argument(
        "--no-progress", dest="progress", action="store_false", help="print only the final JSON"
    )
    parser.set_defaults(progress=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    seed = resolve_seed(args.seed)
    config = TrainingConfig(
        episodes=args.episodes,
        batch_size=args.batch_size,
        seed=seed,
        opponent=args.opponent,
        max_steps=args.max_steps,
        shaping_scale=0.0 if args.no_shaping else args.shaping_scale,
    )
    _, metadata, returns = train_policy(
        config,
        checkpoint=args.checkpoint,
        device=args.device,
        resume=not args.fresh,
        progress_callback=_print_progress if args.progress else None,
    )
    print(
        json.dumps(
            {
                **metadata,
                "seed": seed,
                "episodes": len(returns),
                "mean_return": sum(returns) / len(returns),
                "mean_terminal_return": sum(returns) / len(returns),
                "mean_total_training_return": metadata["mean_total_training_return"],
                "mean_cumulative_shaping_reward": metadata[
                    "mean_cumulative_shaping_reward"
                ],
                "mean_abs_shaping_reward": metadata["mean_abs_shaping_reward"],
                "checkpoint": args.checkpoint,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
