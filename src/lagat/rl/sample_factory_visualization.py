from __future__ import annotations

from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from pogema import AnimationConfig, AnimationMonitor, pogema_v0
from sample_factory.algo.learning.learner import Learner
from sample_factory.algo.utils.action_distributions import argmax_actions
from sample_factory.algo.utils.rl_utils import make_dones, prepare_and_normalize_obs
from sample_factory.model.actor_critic import create_actor_critic
from sample_factory.model.model_utils import get_rnn_size

from lagat.rl.sample_factory_agv import AGVCNNObsWrapper, make_grid_config


def make_animation_paths(output: Path, num_episodes: int) -> list[Path]:
    if num_episodes <= 0:
        raise ValueError("num_episodes must be positive")
    if num_episodes == 1 and output.suffix:
        return [output]
    return [output / f"episode_{episode_idx:06d}.svg" for episode_idx in range(num_episodes)]


def normalize_experiment_train_dir(train_dir: Path, experiment: str) -> Path:
    train_dir = Path(train_dir)
    if (train_dir / experiment / "config.json").is_file():
        return train_dir
    if train_dir.name == experiment and (train_dir / "config.json").is_file():
        return train_dir.parent
    return train_dir


def observations_to_policy_input(observations: list) -> dict[str, np.ndarray]:
    first_observation = observations[0]
    if isinstance(first_observation, dict):
        return {
            key: np.stack([observation[key] for observation in observations]).astype(
                np.float32
            )
            for key in first_observation
        }
    return {"obs": np.stack(observations).astype(np.float32)}


def _policy_device(cfg) -> torch.device:
    if cfg.device == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_sample_factory_checkpoint(cfg, device: torch.device):
    policy_id = cfg.policy_index
    name_prefix = dict(latest="checkpoint", best="best")[cfg.load_checkpoint_kind]
    checkpoints = Learner.get_checkpoints(
        Learner.checkpoint_dir(cfg, policy_id),
        f"{name_prefix}_*",
    )
    if not checkpoints:
        raise FileNotFoundError(
            f"No {cfg.load_checkpoint_kind} checkpoint found for experiment "
            f"{cfg.experiment!r} in {cfg.train_dir}"
        )
    return torch.load(checkpoints[-1], map_location=device, weights_only=False)


def _load_actor_critic(cfg, env: AGVCNNObsWrapper):
    device = _policy_device(cfg)
    obs_space = env.observation_space
    if not isinstance(obs_space, gym.spaces.Dict):
        obs_space = gym.spaces.Dict({"obs": obs_space})
    actor_critic = create_actor_critic(cfg, obs_space, env.action_space)
    actor_critic.eval()
    actor_critic.model_to_device(device)

    checkpoint_dict = load_sample_factory_checkpoint(cfg, device)
    actor_critic.load_state_dict(checkpoint_dict["model"])
    return actor_critic, device


def _select_actions(actor_critic, observations, rnn_states, deterministic: bool):
    normalized_obs = prepare_and_normalize_obs(
        actor_critic,
        observations_to_policy_input(observations),
    )
    policy_outputs = actor_critic(normalized_obs, rnn_states)
    actions = policy_outputs["actions"]
    if deterministic:
        actions = argmax_actions(actor_critic.action_distribution())
    return (
        [int(action) for action in actions.detach().cpu().numpy().reshape(-1)],
        policy_outputs["new_rnn_states"],
    )


def _make_animation_env(cfg):
    grid_config = make_grid_config(cfg=cfg)
    animation_env = AnimationMonitor(
        pogema_v0(grid_config),
        AnimationConfig(save_every_idx_episode=None),
    )
    env = AGVCNNObsWrapper(
        animation_env,
        obs_radius=grid_config.obs_radius,
        action_scheme=grid_config.action_scheme,
        num_actions=grid_config.get_num_actions(),
    )
    return env, animation_env, grid_config


@torch.no_grad()
def save_policy_animations(
    cfg,
    output: Path,
    num_episodes: int = 1,
    deterministic: bool = True,
    max_steps: int | None = None,
) -> list[Path]:
    output_paths = make_animation_paths(output, num_episodes)
    saved_paths: list[Path] = []
    actor_critic = None
    device = None

    for output_path in output_paths:
        env, animation_env, grid_config = _make_animation_env(cfg)
        if actor_critic is None or device is None:
            actor_critic, device = _load_actor_critic(cfg, env)

        observations, _infos = env.reset()
        rnn_states = torch.zeros(
            [env.num_agents, get_rnn_size(cfg)],
            dtype=torch.float32,
            device=device,
        )
        step_limit = max_steps if max_steps is not None else grid_config.max_episode_steps

        for _ in range(step_limit):
            actions, rnn_states = _select_actions(
                actor_critic,
                observations,
                rnn_states,
                deterministic=deterministic,
            )
            observations, _rewards, terminated, truncated, _infos = env.step(actions)
            dones = make_dones(terminated, truncated)
            for agent_idx, done in enumerate(dones):
                if done:
                    rnn_states[agent_idx].zero_()
            if all(dones):
                break

        output_path.parent.mkdir(parents=True, exist_ok=True)
        animation_env.save_animation(output_path)
        saved_paths.append(output_path)
        env.close()

    return saved_paths
