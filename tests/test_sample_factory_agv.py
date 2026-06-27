import numpy as np
from gymnasium import spaces

from lagat.rl.sample_factory_agv import (
    AGVCNNObsWrapper,
    make_grid_config,
    make_sample_factory_agv_env,
)


def test_make_grid_config_defaults_to_warehouse_map():
    grid_config = make_grid_config(
        cfg=None,
        env_config={
            "num_agents": 4,
            "obs_radius": 2,
            "max_episode_steps": 16,
            "seed": 0,
        },
    )

    assert grid_config.map is not None
    assert any(any(cell for cell in row) for row in grid_config.map)
    assert grid_config.action_scheme == "oriented_v1"
    assert grid_config.observation_type == "POMAPF"
    assert grid_config.on_target == "restart"
    assert len(grid_config.possible_agents_xy) >= grid_config.num_agents
    assert len(grid_config.possible_targets_xy) >= grid_config.num_agents


def test_make_grid_config_can_use_open_map():
    grid_config = make_grid_config(
        cfg=None,
        env_config={
            "map_type": "open",
            "num_agents": 4,
            "size": 8,
            "obs_radius": 2,
            "max_episode_steps": 16,
            "seed": 0,
        },
    )

    assert grid_config.map == [[0] * 8 for _ in range(8)]


def test_make_grid_config_can_use_default_five_action_scheme():
    grid_config = make_grid_config(
        cfg=None,
        env_config={
            "map_type": "open",
            "action_scheme": "default",
            "num_agents": 2,
            "size": 8,
            "obs_radius": 2,
            "max_episode_steps": 16,
            "seed": 0,
        },
    )

    assert grid_config.action_scheme == "default"
    assert grid_config.get_num_actions() == 5
    assert grid_config.get_wait_action() == 0


def test_agv_cnn_obs_wrapper_exposes_shared_policy_spaces():
    env = make_sample_factory_agv_env(
        "pogema_agv",
        cfg=None,
        env_config={
            "num_agents": 3,
            "obs_radius": 2,
            "max_episode_steps": 16,
            "seed": 0,
        },
    )

    assert isinstance(env, AGVCNNObsWrapper)
    assert env.num_agents == 3
    assert env.is_multiagent is True
    assert env.action_space == spaces.Discrete(4)
    assert isinstance(env.observation_space, spaces.Dict)
    assert env.observation_space["obs"].shape == (2, 5, 5)
    assert env.observation_space["measurements"].shape == (2 + 4,)


def test_agv_cnn_obs_wrapper_returns_one_dict_per_agent():
    env = make_sample_factory_agv_env(
        "pogema_agv",
        cfg=None,
        env_config={
            "num_agents": 2,
            "obs_radius": 2,
            "max_episode_steps": 16,
            "seed": 0,
        },
    )

    observations, infos = env.reset()
    actions = [env.action_space.sample() for _ in range(env.num_agents)]
    next_observations, rewards, terminated, truncated, next_infos = env.step(actions)

    assert len(observations) == env.num_agents
    assert len(next_observations) == env.num_agents
    assert len(rewards) == env.num_agents
    assert len(terminated) == env.num_agents
    assert len(truncated) == env.num_agents
    assert len(infos) == env.num_agents
    assert len(next_infos) == env.num_agents
    assert observations[0]["obs"].dtype == np.float32
    assert observations[0]["obs"].shape == env.observation_space["obs"].shape
    assert observations[0]["measurements"].dtype == np.float32
    assert observations[0]["measurements"].shape == env.observation_space["measurements"].shape
    assert next_observations[0]["obs"].dtype == np.float32
    assert next_observations[0]["obs"].shape == env.observation_space["obs"].shape
    assert next_observations[0]["measurements"].dtype == np.float32
    assert (
        next_observations[0]["measurements"].shape
        == env.observation_space["measurements"].shape
    )


def test_default_action_scheme_uses_five_actions_and_unrotated_observation():
    env = make_sample_factory_agv_env(
        "pogema_agv",
        cfg=None,
        env_config={
            "action_scheme": "default",
            "map": ".#.\n...\n...",
            "agents_xy": [[1, 1]],
            "targets_xy": [[2, 1]],
            "num_agents": 1,
            "obs_radius": 1,
            "max_episode_steps": 8,
            "on_target": "nothing",
        },
    )

    observations, _infos = env.reset()

    assert env.action_space == spaces.Discrete(5)
    assert env.observation_space["obs"].shape == (2, 3, 3)
    assert env.observation_space["measurements"].shape == (2,)
    assert observations[0]["obs"][0, 0, 1] == 1.0
    np.testing.assert_array_equal(
        observations[0]["measurements"],
        np.array([1.0, 0.0], dtype=np.float32),
    )


def test_agv_cnn_obs_wrapper_rotates_observation_into_agent_frame():
    wrapper = object.__new__(AGVCNNObsWrapper)
    wrapper.obs_radius = 2
    wrapper.action_scheme = "oriented_v1"
    wrapper.rotate_observations = True

    obstacles = np.zeros((5, 5), dtype=np.float32)
    obstacles[2, 3] = 1.0
    agents = np.zeros((5, 5), dtype=np.float32)
    agents[3, 2] = 1.0

    observation = {
        "obstacles": obstacles,
        "agents": agents,
        "xy": np.array([1, 1]),
        "target_xy": np.array([1, 3]),
        "heading": 1,
    }

    converted = wrapper._convert_one_observation(observation)
    converted_obstacles = converted["obs"][0]
    converted_agents = converted["obs"][1]
    converted_target = converted["measurements"][:2]
    converted_heading = converted["measurements"][2:]

    assert converted_obstacles[1, 2] == 1.0
    assert converted_agents[2, 3] == 1.0
    np.testing.assert_array_equal(converted_target, np.array([-1.0, 0.0]))
    np.testing.assert_array_equal(converted_heading, np.array([0.0, 1.0, 0.0, 0.0]))


def test_agv_reward_shaping_penalizes_blocked_forward():
    env = make_sample_factory_agv_env(
        "pogema_agv",
        cfg=None,
        env_config={
            "map": ".#.\n...\n...",
            "agents_xy": [[1, 1]],
            "targets_xy": [[2, 1]],
            "initial_headings": [0],
            "num_agents": 1,
            "obs_radius": 1,
            "max_episode_steps": 8,
            "on_target": "nothing",
            "blocked_forward_penalty": -0.03,
            "stuck_penalty": 0.0,
        },
    )

    env.reset()
    _observations, rewards, _terminated, _truncated, _infos = env.step([0])

    assert rewards == [-0.03]


def test_agv_reward_shaping_penalizes_repeated_same_cell_after_threshold():
    env = make_sample_factory_agv_env(
        "pogema_agv",
        cfg=None,
        env_config={
            "map": "...\n...\n...",
            "agents_xy": [[1, 1]],
            "targets_xy": [[2, 1]],
            "initial_headings": [0],
            "num_agents": 1,
            "obs_radius": 1,
            "max_episode_steps": 8,
            "on_target": "nothing",
            "blocked_forward_penalty": 0.0,
            "stuck_penalty": -0.05,
            "stuck_steps_threshold": 2,
        },
    )

    env.reset()
    _observations, first_rewards, _terminated, _truncated, _infos = env.step([3])
    _observations, second_rewards, _terminated, _truncated, _infos = env.step([3])

    assert first_rewards == [0.0]
    assert second_rewards == [-0.05]


def test_default_action_scheme_penalizes_blocked_cardinal_moves_but_not_wait():
    env = make_sample_factory_agv_env(
        "pogema_agv",
        cfg=None,
        env_config={
            "action_scheme": "default",
            "map": ".#.\n...\n...",
            "agents_xy": [[1, 1]],
            "targets_xy": [[2, 1]],
            "num_agents": 1,
            "obs_radius": 1,
            "max_episode_steps": 8,
            "on_target": "nothing",
            "blocked_forward_penalty": -0.03,
            "stuck_penalty": 0.0,
        },
    )

    env.reset()
    _observations, blocked_rewards, _terminated, _truncated, _infos = env.step([1])
    _observations, wait_rewards, _terminated, _truncated, _infos = env.step([0])

    assert blocked_rewards == [-0.03]
    assert wait_rewards == [0.0]
