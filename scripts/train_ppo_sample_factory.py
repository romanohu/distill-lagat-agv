from __future__ import annotations

import sys

from lagat.rl.sample_factory_agv import ENV_NAME, make_sample_factory_agv_env


def add_agv_args(parser):
    parser.add_argument(
        "--agv_map_type",
        default="warehouse",
        choices=("warehouse", "open", "random"),
    )
    parser.add_argument("--agv_num_agents", default=8, type=int)
    parser.add_argument("--agv_size", default=16, type=int)
    parser.add_argument("--agv_obs_radius", default=5, type=int)
    parser.add_argument("--agv_density", default=0.0, type=float)
    parser.add_argument("--agv_max_episode_steps", default=128, type=int)
    parser.add_argument("--agv_collision_system", default="soft", type=str)
    parser.add_argument("--agv_on_target", default="restart", type=str)
    parser.add_argument(
        "--agv_action_scheme",
        default="oriented_v1",
        choices=("oriented_v1", "default"),
    )
    parser.add_argument("--agv_seed", default=None, type=int)
    parser.add_argument("--agv_blocked_forward_penalty", default=-0.03, type=float)
    parser.add_argument("--agv_stuck_penalty", default=-0.05, type=float)
    parser.add_argument("--agv_stuck_steps_threshold", default=4, type=int)


def override_default_params(parser):
    parser.set_defaults(
        algo="APPO",
        env=ENV_NAME,
        experiment="pogema_agv_shared_policy",
        train_dir="outputs/sample_factory",
        num_policies=1,
        async_rl=True,
        batched_sampling=False,
        use_rnn=True,
        recurrence=32,
        rollout=32,
        gamma=0.99,
        encoder_conv_architecture="resnet_impala",
    )


def register_sample_factory_components():
    from sample_factory.envs.env_utils import register_env

    register_env(ENV_NAME, make_sample_factory_agv_env)


def _with_default_env(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    has_env = any(arg == "--env" or arg.startswith("--env=") for arg in argv)
    if has_env:
        return argv
    return [f"--env={ENV_NAME}", *argv]


def parse_args(argv=None, evaluation: bool = False):
    from sample_factory.cfg.arguments import parse_full_cfg, parse_sf_args

    argv = _with_default_env(argv)
    parser, _cfg = parse_sf_args(argv=argv, evaluation=evaluation)
    add_agv_args(parser)
    override_default_params(parser)
    return parse_full_cfg(parser, argv)


def main(argv=None):
    from sample_factory.train import run_rl

    register_sample_factory_components()
    cfg = parse_args(argv=argv)
    return run_rl(cfg)


if __name__ == "__main__":
    sys.exit(main())
