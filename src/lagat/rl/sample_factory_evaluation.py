from __future__ import annotations

from typing import Any

import numpy as np
import torch
from sample_factory.algo.utils.rl_utils import make_dones
from sample_factory.model.model_utils import get_rnn_size

from lagat.rl.sample_factory_agv import ENV_NAME, make_sample_factory_agv_env
from lagat.rl.sample_factory_visualization import _load_actor_critic, _select_actions


AGV_OVERRIDE_TYPES = {
    "agv_action_scheme": str,
    "agv_collision_system": str,
    "agv_density": float,
    "agv_map_type": str,
    "agv_max_episode_steps": int,
    "agv_num_agents": int,
    "agv_obs_radius": int,
    "agv_on_target": str,
    "agv_seed": int,
    "agv_size": int,
    "agv_blocked_forward_penalty": float,
    "agv_stuck_penalty": float,
    "agv_stuck_steps_threshold": int,
}


def collect_explicit_agv_overrides(
    argv: list[str],
    default_on_target: str | None = "nothing",
) -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    if default_on_target is not None:
        overrides["agv_on_target"] = default_on_target
    idx = 0
    while idx < len(argv):
        arg = argv[idx]
        idx += 1
        if not arg.startswith("--agv_"):
            continue

        if "=" in arg:
            name, raw_value = arg[2:].split("=", maxsplit=1)
        else:
            name = arg[2:]
            if idx >= len(argv):
                continue
            raw_value = argv[idx]
            idx += 1

        value_type = AGV_OVERRIDE_TYPES.get(name)
        if value_type is not None:
            overrides[name] = value_type(raw_value)

    return overrides


def apply_agv_overrides(cfg, overrides: dict[str, Any]):
    for name, value in overrides.items():
        setattr(cfg, name, value)
        if hasattr(cfg, "cli_args") and isinstance(cfg.cli_args, dict):
            cfg.cli_args[name] = value
    return cfg


def summarize_episode_results(results: list[dict[str, Any]]) -> dict[str, float | int]:
    num_episodes = len(results)
    solved_results = [result for result in results if result["solved"]]
    num_solved = len(solved_results)
    mean_reward = (
        float(np.mean([result["episode_reward"] for result in results]))
        if results
        else 0.0
    )
    mean_makespan = (
        float(np.mean([result["makespan"] for result in solved_results]))
        if solved_results
        else 0.0
    )
    mean_sum_of_costs = (
        float(np.mean([result["sum_of_costs"] for result in solved_results]))
        if solved_results
        else 0.0
    )

    return {
        "num_episodes": num_episodes,
        "num_solved": num_solved,
        "success_rate": num_solved / num_episodes if num_episodes else 0.0,
        "mean_makespan_solved": mean_makespan,
        "mean_sum_of_costs_solved": mean_sum_of_costs,
        "mean_episode_reward": mean_reward,
    }


def _episode_env_config(cfg, episode_idx: int) -> dict[str, Any]:
    seed = getattr(cfg, "agv_seed", None)
    if seed is None:
        return {}
    return {"seed": int(seed) + int(episode_idx)}


def _make_eval_env(cfg, episode_idx: int):
    env = make_sample_factory_agv_env(
        ENV_NAME,
        cfg=cfg,
        env_config=_episode_env_config(cfg, episode_idx),
    )
    return env


@torch.no_grad()
def run_policy_episode(
    actor_critic,
    device: torch.device,
    cfg,
    episode_idx: int,
    deterministic: bool,
    max_steps: int | None,
) -> dict[str, Any]:
    env = _make_eval_env(cfg, episode_idx)
    observations, _infos = env.reset()
    rnn_states = torch.zeros(
        [env.num_agents, get_rnn_size(cfg)],
        dtype=torch.float32,
        device=device,
    )
    step_limit = max_steps if max_steps is not None else int(cfg.agv_max_episode_steps)
    solve_steps: list[int | None] = [None] * env.num_agents
    episode_reward = 0.0
    steps = 0
    truncated_episode = False

    for step_idx in range(step_limit):
        actions, rnn_states = _select_actions(
            actor_critic,
            observations,
            rnn_states,
            deterministic=deterministic,
        )
        observations, rewards, terminated, truncated, _infos = env.step(actions)
        steps = step_idx + 1
        episode_reward += float(sum(rewards))

        for agent_idx, done in enumerate(terminated):
            if done and solve_steps[agent_idx] is None:
                solve_steps[agent_idx] = steps

        dones = make_dones(terminated, truncated)
        truncated_episode = all(truncated)
        for agent_idx, done in enumerate(dones):
            if done:
                rnn_states[agent_idx].zero_()
        if all(dones):
            break

    env.close()
    solved = all(step is not None for step in solve_steps)
    solved_steps = [int(step) for step in solve_steps if step is not None]
    return {
        "episode": episode_idx,
        "num_agents": len(solve_steps),
        "solved": solved,
        "truncated": truncated_episode and not solved,
        "steps": steps,
        "makespan": max(solved_steps) if solved else 0,
        "sum_of_costs": sum(solved_steps) if solved else 0,
        "episode_reward": episode_reward,
    }


@torch.no_grad()
def evaluate_sample_factory_policy(
    cfg,
    num_episodes: int,
    deterministic: bool,
    max_steps: int | None,
) -> tuple[list[dict[str, Any]], dict[str, float | int]]:
    if num_episodes <= 0:
        raise ValueError("num_episodes must be positive")

    probe_env = _make_eval_env(cfg, episode_idx=0)
    actor_critic, device = _load_actor_critic(cfg, probe_env)
    probe_env.close()

    results = [
        run_policy_episode(
            actor_critic,
            device,
            cfg,
            episode_idx=episode_idx,
            deterministic=deterministic,
            max_steps=max_steps,
        )
        for episode_idx in range(num_episodes)
    ]
    return results, summarize_episode_results(results)
