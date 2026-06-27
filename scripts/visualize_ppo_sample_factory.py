from __future__ import annotations

import argparse
import sys
from pathlib import Path

from sample_factory.cfg.arguments import load_from_checkpoint

from lagat.rl.sample_factory_evaluation import (
    apply_agv_overrides,
    collect_explicit_agv_overrides,
)
from lagat.rl.sample_factory_visualization import (
    normalize_experiment_train_dir,
    save_policy_animations,
)
from train_ppo_sample_factory import parse_args as parse_sample_factory_args
from train_ppo_sample_factory import register_sample_factory_components


def parse_visualization_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Render SVG animations from a trained SampleFactory AGV policy.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="SVG path for one episode, or directory when --num_episodes > 1.",
    )
    parser.add_argument("--num_episodes", type=int, default=1)
    parser.add_argument("--max_steps", type=int, default=None)
    parser.add_argument(
        "--deterministic",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use argmax actions. Pass --no-deterministic to sample actions.",
    )
    return parser.parse_known_args(argv)


def main(argv=None):
    viz_args, sf_argv = parse_visualization_args(argv)
    register_sample_factory_components()
    agv_overrides = collect_explicit_agv_overrides(
        sf_argv,
        default_on_target=None,
    )
    cfg = parse_sample_factory_args(sf_argv, evaluation=True)
    normalized_train_dir = normalize_experiment_train_dir(
        Path(cfg.train_dir),
        cfg.experiment,
    )
    if normalized_train_dir != Path(cfg.train_dir):
        cfg.train_dir = str(normalized_train_dir)
        cfg.cli_args["train_dir"] = cfg.train_dir
    cfg = load_from_checkpoint(cfg)
    cfg = apply_agv_overrides(cfg, agv_overrides)

    output = viz_args.output
    if output is None:
        output = Path(cfg.train_dir) / cfg.experiment / "animation.svg"

    saved_paths = save_policy_animations(
        cfg,
        output=output,
        num_episodes=viz_args.num_episodes,
        deterministic=viz_args.deterministic,
        max_steps=viz_args.max_steps,
    )
    for path in saved_paths:
        print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
