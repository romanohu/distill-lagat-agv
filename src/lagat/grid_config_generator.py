from typing import Union
from pathlib import Path

from dataclasses import dataclass


import numpy as np
from pogema import GridConfig
from pogema.generator import generate_positions_and_targets_fast
from pogema_toolbox.generators.random_generator import MapRangeSettings, generate_map
from pogema_toolbox.generators.maze_generator import MazeGenerator, MazeRangeSettings
from pogema_toolbox.generators.warehouse_generator import (
    WarehouseRangeSettings,
    generate_warehouse,
)
from pogema_toolbox.generators.room_generator import RoomRangeSettings, generate_room


@dataclass
class PredefinedMapRangeSettings:
    map_fpaths: list[str]

    def sample(self, seed: int) -> Path:
        rng = np.random.default_rng(seed)
        return dict(map_fpath=Path(rng.choice(self.map_fpaths)))


RangeSettings = Union[
    MapRangeSettings,
    MazeRangeSettings,
    WarehouseRangeSettings,
    RoomRangeSettings,
    PredefinedMapRangeSettings,
]


def _grid_to_obstacles(grid_map) -> list[list[int]]:
    if isinstance(grid_map, np.ndarray):
        return grid_map.astype(int).tolist()

    if isinstance(grid_map, str):
        return [
            [1 if cell in {"#", "@", "T", "O", "W"} else 0 for cell in line]
            for line in grid_map.splitlines()
            if line
        ]

    if isinstance(grid_map, list) and grid_map and isinstance(grid_map[0], str):
        return [
            [1 if cell in {"#", "@", "T", "O", "W"} else 0 for cell in line]
            for line in grid_map
            if line
        ]

    return grid_map


def get_free_positions_from_map(grid_map) -> list[list[int]]:
    obstacles = _grid_to_obstacles(grid_map)
    if isinstance(grid_map, str):
        rows = obstacles
    else:
        rows = obstacles

    return [
        [row_idx, col_idx]
        for row_idx, row in enumerate(rows)
        for col_idx, cell in enumerate(row)
        if int(cell) == 0
    ]


def generate_grid_config_from_env(env, max_episode_steps=None):
    config = env.grid.config
    if max_episode_steps is None:
        max_episode_steps = config.max_episode_steps

    grid_config = GridConfig(
        num_agents=config.num_agents,  # number of agents
        size=config.size,  # size of the grid
        density=config.density,  # obstacle density
        seed=config.seed,
        max_episode_steps=max_episode_steps,  # horizon
        obs_radius=config.obs_radius,  # defines field of view
        observation_type=config.observation_type,
        collision_system=config.collision_system,
        on_target=config.on_target,
        map=env.grid.get_obstacles(ignore_borders=True).tolist(),
        agents_xy=env.grid.get_agents_xy(ignore_borders=True),
        targets_xy=env.grid.get_targets_xy(ignore_borders=True),
    )
    grid_config.action_scheme = getattr(config, "action_scheme", "oriented_v1")
    headings = getattr(env.grid, "headings", None)
    if headings is not None:
        grid_config.initial_headings = list(headings)
    return grid_config


def get_obstacles_from_mapfile(map_fpath: Path | str) -> list[list[int]]:
    with open(map_fpath) as f:
        lines = f.readlines()

    map_start = None
    for i, line in enumerate(lines):
        if line.strip() == "map":
            map_start = i + 1
            break

    if map_start is None:
        raise ValueError(f"No 'map' section found in {map_fpath}")

    lines = lines[map_start:]
    obstacles = []
    for line in lines:
        obs_line = []
        for cell in line.strip():
            if cell == "@" or cell == "T" or cell == "O":
                obs_line.append(1)
            else:
                obs_line.append(0)
        obstacles.append(obs_line)

    return obstacles


def _can_place_agents(grid_config: GridConfig) -> bool:
    if grid_config.targets_xy and grid_config.agents_xy:
        return (
            len(grid_config.targets_xy) >= grid_config.num_agents
            and len(grid_config.agents_xy) >= grid_config.num_agents
        )
    if grid_config.possible_agents_xy and grid_config.possible_targets_xy:
        return (
            len(grid_config.possible_agents_xy) >= grid_config.num_agents
            and len(grid_config.possible_targets_xy) >= grid_config.num_agents
        )
    if grid_config.map is None:
        return True

    obstacles = np.array(_grid_to_obstacles(grid_config.map), dtype=np.int32)
    starts_xy, finishes_xy = generate_positions_and_targets_fast(obstacles, grid_config)
    if len(starts_xy) != grid_config.num_agents:
        return False
    if not finishes_xy:
        return False
    return all(x >= 0 and y >= 0 for x, y in finishes_xy)


def grid_config_generator_factory(
    cands_num_agents: list[int],
    map_type_probs: list[float],
    map_types: list[RangeSettings],
    max_attempts: int = 50,
    **kwargs,
):
    if len(map_type_probs) != len(map_types):
        raise ValueError(
            "len(map_type_probs) must match len(map_types), "
            f"got {len(map_type_probs)} and {len(map_types)}"
        )
    probs = np.asarray(map_type_probs, dtype=np.float64)
    if not np.isfinite(probs).all() or probs.sum() <= 0:
        raise ValueError("map_type_probs must contain a positive finite total weight")
    probs = probs / probs.sum()
    base_kwargs = dict(kwargs)

    def fn(seed, num_agents: int | None = None):
        if num_agents is not None and int(num_agents) not in cands_num_agents:
            raise ValueError(
                f"num_agents={num_agents} is not in cands_num_agents={cands_num_agents}"
            )
        rng = np.random.default_rng(seed)
        for _ in range(max_attempts):
            call_kwargs = dict(base_kwargs)
            selected_num_agents = (
                int(num_agents)
                if num_agents is not None
                else int(rng.choice(cands_num_agents))
            )
            range_setting = rng.choice(map_types, p=probs)
            map_seed = int(rng.integers(0, np.iinfo(np.int32).max))
            setting = range_setting.sample(map_seed)

            if isinstance(range_setting, MazeRangeSettings):
                grid_map = MazeGenerator.generate_maze(**setting)
            elif isinstance(range_setting, MapRangeSettings):
                grid_map = generate_map(setting)
            elif isinstance(range_setting, WarehouseRangeSettings):
                grid_map = generate_warehouse(**setting)
            elif isinstance(range_setting, RoomRangeSettings):
                grid_map = generate_room(**setting)
            elif isinstance(range_setting, PredefinedMapRangeSettings):
                grid_map = get_obstacles_from_mapfile(**setting)
            else:
                raise ValueError(f"Unsupported map range setting: {type(range_setting)}")

            obstacles = _grid_to_obstacles(grid_map)
            free_positions = get_free_positions_from_map(obstacles)
            call_kwargs.setdefault(
                "possible_agents_xy", [pos[:] for pos in free_positions]
            )
            call_kwargs.setdefault(
                "possible_targets_xy", [pos[:] for pos in free_positions]
            )

            grid_config = GridConfig(
                seed=seed,
                num_agents=selected_num_agents,
                observation_type="MAPF",
                on_target="nothing",
                map=obstacles,
                **call_kwargs,
            )
            if _can_place_agents(grid_config):
                return grid_config
        raise RuntimeError(
            f"Failed to generate a valid grid config after {max_attempts} attempts"
        )

    return fn
