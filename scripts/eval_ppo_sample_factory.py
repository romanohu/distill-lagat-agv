from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import yaml
from sample_factory.cfg.arguments import load_from_checkpoint

from lagat.rl.sample_factory_evaluation import (
    apply_agv_overrides,
    collect_explicit_agv_overrides,
    evaluate_sample_factory_policy,
)
from lagat.rl.sample_factory_visualization import normalize_experiment_train_dir
from train_ppo_sample_factory import parse_args as parse_sample_factory_args
from train_ppo_sample_factory import register_sample_factory_components


def parse_evaluation_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Evaluate a trained SampleFactory policy on finite MAPF episodes.",
    )
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--num_episodes", type=int, default=500)
    parser.add_argument("--max_steps", type=int, default=None)
    parser.add_argument(
        "--deterministic",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use argmax actions. Pass --no-deterministic to sample actions.",
    )
    return parser.parse_known_args(argv)


def main(argv=None):
    eval_args, sf_argv = parse_evaluation_args(argv)
    register_sample_factory_components()
    agv_overrides = collect_explicit_agv_overrides(sf_argv)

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

    results, stats = evaluate_sample_factory_policy(
        cfg,
        num_episodes=eval_args.num_episodes,
        deterministic=eval_args.deterministic,
        max_steps=eval_args.max_steps,
    )

    output = eval_args.output
    if output is None:
        output = Path(cfg.train_dir) / cfg.experiment / "finite_eval"
    output.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(results).to_csv(output / "results.csv", index=False)
    with open(output / "stats.yaml", "w") as f:
        yaml.safe_dump(stats, f)

    for key, value in stats.items():
        print(f"{key}: {value}")
    print(output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
