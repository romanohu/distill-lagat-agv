from __future__ import annotations

import warnings
from typing import Any

import numpy as np
from gymnasium import Wrapper, spaces
from pogema import GridConfig, pogema_v0
from pogema_toolbox.generators.warehouse_generator import WarehouseRangeSettings

from lagat.grid_config_generator import grid_config_generator_factory


ENV_NAME = "pogema_agv"
DEFAULT_MAP_TYPE = "warehouse"
DEFAULT_ACTION_SCHEME = "oriented_v1"
ACTION_FORWARD = 0
DEFAULT_WAIT_ACTION = 0
DEFAULT_BLOCKED_FORWARD_PENALTY = -0.03
DEFAULT_STUCK_PENALTY = -0.05
DEFAULT_STUCK_STEPS_THRESHOLD = 4
WAREHOUSE_SETTINGS = dict(
    size_min=17,
    size_max=21,
    wall_width_min=2,
    wall_width_max=8,
    wall_height_min=2,
    wall_height_max=6,
    num_wall_cols_min=1,
    num_wall_cols_max=4,
    num_wall_rows_min=1,
    num_wall_rows_max=4,
    side_pad_min=1,
    side_pad_max=3,
    horizontal_gap_min=2,
    horizontal_gap_max=2,
    vertical_gap=2,
    vertical_gap_min=2,
    vertical_gap_max=2,
    wfi_instance=False,
    block_extra_space=False,
)


def _cfg_value(cfg: Any, env_config: dict[str, Any], name: str, default):
    if name in env_config:
        return env_config[name]
    attr_name = f"agv_{name}"
    if cfg is not None and hasattr(cfg, attr_name):
        return getattr(cfg, attr_name)
    return default


def _has_explicit_layout(config_kwargs: dict[str, Any]) -> bool:
    return any(
        key in config_kwargs
        for key in (
            "map",
            "agents_xy",
            "targets_xy",
            "possible_agents_xy",
            "possible_targets_xy",
        )
    )


def _add_open_map(config_kwargs: dict[str, Any], default_size: int):
    height = config_kwargs.get("height", config_kwargs.get("size", default_size))
    width = config_kwargs.get("width", config_kwargs.get("size", default_size))
    config_kwargs["map"] = "\n".join(["." * width for _ in range(height)])
    free_positions = [[row, col] for row in range(height) for col in range(width)]
    config_kwargs["possible_agents_xy"] = [pos[:] for pos in free_positions]
    config_kwargs["possible_targets_xy"] = [pos[:] for pos in free_positions]


def _add_warehouse_map(config_kwargs: dict[str, Any]):
    generator = grid_config_generator_factory(
        cands_num_agents=[int(config_kwargs["num_agents"])],
        obs_radius=int(config_kwargs["obs_radius"]),
        collision_system=config_kwargs["collision_system"],
        max_episode_steps=int(config_kwargs["max_episode_steps"]),
        action_scheme=config_kwargs["action_scheme"],
        map_type_probs=[1.0],
        map_types=[WarehouseRangeSettings(**WAREHOUSE_SETTINGS)],
    )
    warehouse_config = generator(config_kwargs["seed"])

    for key in ("size", "width", "height", "density"):
        config_kwargs.pop(key, None)
    config_kwargs["map"] = warehouse_config.map
    config_kwargs["possible_agents_xy"] = [
        pos[:] for pos in warehouse_config.possible_agents_xy
    ]
    config_kwargs["possible_targets_xy"] = [
        pos[:] for pos in warehouse_config.possible_targets_xy
    ]


def _rotate_feature_to_heading(feature: np.ndarray, heading: int) -> np.ndarray:
    return np.rot90(feature, k=int(heading) % 4, axes=(-2, -1)).copy()


def _rotate_delta_to_heading(delta: np.ndarray, heading: int) -> np.ndarray:
    row_delta, col_delta = delta
    heading = int(heading) % 4
    if heading == 0:
        return np.array([row_delta, col_delta], dtype=np.float32)
    if heading == 1:
        return np.array([-col_delta, row_delta], dtype=np.float32)
    if heading == 2:
        return np.array([-row_delta, -col_delta], dtype=np.float32)
    return np.array([col_delta, -row_delta], dtype=np.float32)


def make_reward_shaping_config(
    cfg=None,
    env_config: dict[str, Any] | None = None,
) -> dict[str, float | int]:
    env_config = dict(env_config or {})
    return {
        "blocked_forward_penalty": float(
            _cfg_value(
                cfg,
                env_config,
                "blocked_forward_penalty",
                DEFAULT_BLOCKED_FORWARD_PENALTY,
            )
        ),
        "stuck_penalty": float(
            _cfg_value(cfg, env_config, "stuck_penalty", DEFAULT_STUCK_PENALTY)
        ),
        "stuck_steps_threshold": int(
            _cfg_value(
                cfg,
                env_config,
                "stuck_steps_threshold",
                DEFAULT_STUCK_STEPS_THRESHOLD,
            )
        ),
    }


def _is_blocked_move_action(action: int, action_scheme: str) -> bool:
    if action_scheme == "default":
        return int(action) != DEFAULT_WAIT_ACTION
    return int(action) == ACTION_FORWARD


def make_grid_config(cfg=None, env_config: dict[str, Any] | None = None) -> GridConfig:
    env_config = dict(env_config or {})
    map_type = _cfg_value(cfg, env_config, "map_type", DEFAULT_MAP_TYPE)
    size = _cfg_value(cfg, env_config, "size", 16)
    width = _cfg_value(cfg, env_config, "width", None)
    height = _cfg_value(cfg, env_config, "height", None)

    config_kwargs = dict(
        num_agents=_cfg_value(cfg, env_config, "num_agents", 8),
        obs_radius=_cfg_value(cfg, env_config, "obs_radius", 5),
        density=_cfg_value(cfg, env_config, "density", 0.0),
        seed=_cfg_value(cfg, env_config, "seed", None),
        max_episode_steps=_cfg_value(cfg, env_config, "max_episode_steps", 128),
        collision_system=_cfg_value(cfg, env_config, "collision_system", "soft"),
        on_target=_cfg_value(cfg, env_config, "on_target", "restart"),
        observation_type="POMAPF",
        action_scheme=_cfg_value(
            cfg,
            env_config,
            "action_scheme",
            DEFAULT_ACTION_SCHEME,
        ),
        integration="SampleFactory",
        auto_reset=True,
    )
    if width is None and height is None:
        config_kwargs["size"] = size
    else:
        config_kwargs["width"] = width if width is not None else size
        config_kwargs["height"] = height if height is not None else size

    for key in (
        "map",
        "agents_xy",
        "targets_xy",
        "possible_agents_xy",
        "possible_targets_xy",
        "initial_headings",
    ):
        if key in env_config:
            config_kwargs[key] = env_config[key]

    if not _has_explicit_layout(config_kwargs):
        if map_type == "warehouse":
            _add_warehouse_map(config_kwargs)
        elif map_type == "open":
            _add_open_map(config_kwargs, default_size=size)
        elif map_type == "random":
            pass
        else:
            raise ValueError(f"Unsupported agv map_type: {map_type}")

    return GridConfig(**config_kwargs)


class AGVRewardShapingWrapper(Wrapper):
    """Apply local anti-stuck penalties without changing Pogema dynamics."""

    is_multiagent = True

    def __init__(
        self,
        env,
        blocked_forward_penalty: float,
        stuck_penalty: float,
        stuck_steps_threshold: int,
        action_scheme: str,
    ):
        super().__init__(env)
        self.num_agents = env.num_agents
        self.blocked_forward_penalty = float(blocked_forward_penalty)
        self.stuck_penalty = float(stuck_penalty)
        self.stuck_steps_threshold = int(stuck_steps_threshold)
        self.action_scheme = str(action_scheme)
        self._last_xy: list[tuple[int, int]] | None = None
        self._same_cell_steps = [0] * self.num_agents

    @staticmethod
    def _xy_from_observations(observations) -> list[tuple[int, int]]:
        return [
            tuple(np.asarray(observation["xy"], dtype=np.int64).tolist())
            for observation in observations
        ]

    @staticmethod
    def _action_values(actions) -> np.ndarray:
        if hasattr(actions, "detach"):
            actions = actions.detach().cpu().numpy()
        return np.asarray(actions, dtype=np.int64).reshape(-1)

    def reset(self, **kwargs):
        observations, infos = self.env.reset(**kwargs)
        self._last_xy = self._xy_from_observations(observations)
        self._same_cell_steps = [0] * self.num_agents
        return observations, infos

    def step(self, actions):
        previous_xy = self._last_xy
        action_values = self._action_values(actions)
        observations, rewards, terminated, truncated, infos = self.env.step(actions)
        next_xy = self._xy_from_observations(observations)
        shaped_rewards = [float(reward) for reward in rewards]

        if previous_xy is not None:
            for agent_idx, (before, after) in enumerate(zip(previous_xy, next_xy)):
                if not infos[agent_idx].get("is_active", True):
                    continue

                if after != before:
                    self._same_cell_steps[agent_idx] = 0
                    continue

                self._same_cell_steps[agent_idx] += 1
                if (
                    agent_idx < len(action_values)
                    and _is_blocked_move_action(
                        int(action_values[agent_idx]),
                        self.action_scheme,
                    )
                ):
                    shaped_rewards[agent_idx] += self.blocked_forward_penalty

                if (
                    self.stuck_steps_threshold > 0
                    and self._same_cell_steps[agent_idx] >= self.stuck_steps_threshold
                ):
                    shaped_rewards[agent_idx] += self.stuck_penalty

        self._last_xy = next_xy
        return observations, shaped_rewards, terminated, truncated, infos

    def get_num_agents(self):
        return self.num_agents


class AGVCNNObsWrapper(Wrapper):
    """Return AGV local observations as image/vector inputs for one shared policy."""

    is_multiagent = True

    def __init__(self, env, obs_radius: int, action_scheme: str, num_actions: int):
        super().__init__(env)
        self.obs_radius = int(obs_radius)
        self.action_scheme = str(action_scheme)
        self.rotate_observations = self.action_scheme == "oriented_v1"
        self.num_agents = env.num_agents
        self.action_space = spaces.Discrete(int(num_actions))

        fov_size = self.obs_radius * 2 + 1
        measurements_size = 2 + 4 if self.rotate_observations else 2
        self.observation_space = spaces.Dict(
            {
                "obs": spaces.Box(
                    low=0.0,
                    high=1.0,
                    shape=(2, fov_size, fov_size),
                    dtype=np.float32,
                ),
                "measurements": spaces.Box(
                    low=-1.0,
                    high=1.0,
                    shape=(measurements_size,),
                    dtype=np.float32,
                ),
            }
        )

    def _convert_one_observation(self, observation: dict[str, Any]) -> dict[str, np.ndarray]:
        heading = int(observation.get("heading", 0)) % 4
        obstacles = np.asarray(observation["obstacles"], dtype=np.float32)
        agents = np.asarray(observation["agents"], dtype=np.float32)
        xy = np.asarray(observation["xy"], dtype=np.float32)
        target_xy = np.asarray(observation["target_xy"], dtype=np.float32)
        target_delta = target_xy - xy
        if self.rotate_observations:
            obstacles = _rotate_feature_to_heading(obstacles, heading)
            agents = _rotate_feature_to_heading(agents, heading)
            target_delta = _rotate_delta_to_heading(target_delta, heading)
        target_delta = np.clip(target_delta / max(1, self.obs_radius), -1.0, 1.0)

        measurements = [target_delta.astype(np.float32)]
        if self.rotate_observations:
            heading_one_hot = np.zeros(4, dtype=np.float32)
            heading_one_hot[heading] = 1.0
            measurements.append(heading_one_hot)

        return {
            "obs": np.stack([obstacles, agents]).astype(np.float32),
            "measurements": np.concatenate(measurements).astype(np.float32),
        }

    def _convert_observations(self, observations):
        return [self._convert_one_observation(obs) for obs in observations]

    @staticmethod
    def _ignore_agv_component_warning():
        return warnings.catch_warnings()

    def reset(self, **kwargs):
        with self._ignore_agv_component_warning():
            warnings.filterwarnings(
                "ignore",
                message=r"The start point .* and the goal .* are in different components.*",
                category=Warning,
            )
            observations, infos = self.env.reset(**kwargs)
        return self._convert_observations(observations), infos

    def step(self, actions):
        with self._ignore_agv_component_warning():
            warnings.filterwarnings(
                "ignore",
                message=r"The start point .* and the goal .* are in different components.*",
                category=Warning,
            )
            observations, rewards, terminated, truncated, infos = self.env.step(actions)
        return (
            self._convert_observations(observations),
            rewards,
            terminated,
            truncated,
            infos,
        )

    def get_num_agents(self):
        return self.num_agents


AGVFlatObsWrapper = AGVCNNObsWrapper


def make_sample_factory_agv_env(
    full_env_name: str,
    cfg=None,
    env_config: dict[str, Any] | None = None,
    render_mode=None,
):
    grid_config = make_grid_config(cfg=cfg, env_config=env_config)
    reward_shaping_config = make_reward_shaping_config(cfg=cfg, env_config=env_config)
    env = pogema_v0(grid_config)
    env = AGVRewardShapingWrapper(
        env,
        action_scheme=grid_config.action_scheme,
        **reward_shaping_config,
    )
    return AGVCNNObsWrapper(
        env,
        obs_radius=grid_config.obs_radius,
        action_scheme=grid_config.action_scheme,
        num_actions=grid_config.get_num_actions(),
    )
