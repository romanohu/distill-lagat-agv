from __future__ import annotations

import ctypes
import platform
from pathlib import Path
from typing import Literal

import numpy as np
from pogema_toolbox.algorithm_config import AlgoBase

from lagat.interfaces.cpp_build_config import ensure_lib_exists, resolve_cpp_lib_path

if platform.system() == "Darwin":
    LACAM_ORIENTED_LIB_FILENAME = "liblacam_oriented.dylib"
elif platform.system() == "Linux":
    LACAM_ORIENTED_LIB_FILENAME = "liblacam_oriented.so"
else:
    raise RuntimeError("Unsupported OS")


ACTION_FORWARD = 0
ACTION_TURN_LEFT = 1
ACTION_TURN_RIGHT = 2
ACTION_WAIT = 3

HEADING_TO_DELTA = {
    0: (-1, 0),
    1: (0, 1),
    2: (1, 0),
    3: (0, -1),
}
DELTA_TO_HEADING = {delta: heading for heading, delta in HEADING_TO_DELTA.items()}


calling_script_dir = Path(__file__).parent
lib_lacam_oriented_path = resolve_cpp_lib_path(
    calling_script_dir,
    "lacam3-oriented",
    "interface-lacam3-oriented",
    LACAM_ORIENTED_LIB_FILENAME,
)


def _normalize_heading(heading: int) -> int:
    return int(heading) % 4


def _turn_actions(current_heading: int, target_heading: int) -> list[int]:
    diff = (_normalize_heading(target_heading) - _normalize_heading(current_heading)) % 4
    if diff == 0:
        return []
    if diff == 1:
        return [ACTION_TURN_RIGHT]
    if diff == 3:
        return [ACTION_TURN_LEFT]
    return [ACTION_TURN_RIGHT, ACTION_TURN_RIGHT]


class Lacam3OrientedLib:
    def __init__(self):
        self.load_library()

    def load_library(self):
        ensure_lib_exists(lib_lacam_oriented_path, "lacam3-oriented")
        self._lacam_lib = ctypes.CDLL(lib_lacam_oriented_path)
        self._lacam_lib.run_lacam.argtypes = [
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.c_int,
        ]
        self._lacam_lib.run_lacam.restype = ctypes.c_char_p

    def run_lacam(self, map_file_content, scene_file_content, num_agents, cfg):
        map_file_bytes = map_file_content.encode("utf-8")
        scenario_file_bytes = scene_file_content.encode("utf-8")

        for time_limit_sec in cfg.timeouts:
            result = self._lacam_lib.run_lacam(
                map_file_bytes,
                scenario_file_bytes,
                ctypes.c_int(num_agents),
                ctypes.c_float(time_limit_sec),
                ctypes.c_int(cfg.seed),
                ctypes.c_int(cfg.verbose),
                ctypes.c_int(int(cfg.flg_no_star)),
                ctypes.c_int(cfg.pibt_num),
                ctypes.c_int(cfg.refiner_num),
                ctypes.c_int(int(cfg.flg_no_scatter)),
                ctypes.c_int(cfg.scatter_margin),
                ctypes.c_float(cfg.random_insert_prob1),
                ctypes.c_float(cfg.random_insert_prob2),
                ctypes.c_int(int(cfg.flg_random_insert_init_node)),
                ctypes.c_float(cfg.recursive_rate),
                ctypes.c_int(cfg.recursive_time_limit),
            )
            result_str = result.decode("utf-8")
            if "ERROR" in result_str:
                continue
            return True, result_str

        return False, None


class Lacam3OrientedInferenceConfig(AlgoBase, extra="forbid"):
    name: Literal["LaCAM3Oriented"] = "LaCAM3Oriented"
    timeouts: list[float] = [1.0, 5.0, 10.0, 60.0]
    seed: int = 0
    verbose: int = 0
    flg_no_star: bool = False
    pibt_num: int = 10
    refiner_num: int = 4
    flg_no_scatter: bool = False
    scatter_margin: int = 10
    random_insert_prob1: float = 0.001
    random_insert_prob2: float = 0.01
    flg_random_insert_init_node: bool = False
    recursive_rate: float = 0.0
    recursive_time_limit: int = 1


class Lacam3OrientedInference:
    def __init__(self, cfg: Lacam3OrientedInferenceConfig):
        self.cfg = cfg
        self.lacam_lib = Lacam3OrientedLib()
        self.output_data = None
        self.step = 1
        self.timed_out = False
        self._action_sequences: list[list[int]] = []

    @staticmethod
    def _parse_data(data):
        if data is None:
            return None
        lines = data.strip().split("\n")
        columns = None

        for line in lines:
            states = [
                tuple(map(int, item.split(",")))
                for item in line.strip().split("|")
                if item
            ]
            if not states:
                return None
            if columns is None:
                columns = [[] for _ in range(len(states))]
            if len(states) != len(columns):
                return None
            for agent_id, state in enumerate(states):
                if len(state) != 2:
                    return None
                columns[agent_id].append(state[::-1])

        return columns

    @staticmethod
    def _path_to_oriented_actions(path, initial_heading: int) -> list[int]:
        if path is None or len(path) <= 1:
            return []

        heading = _normalize_heading(initial_heading)
        actions: list[int] = []
        for previous, next_ in zip(path, path[1:]):
            delta = (next_[0] - previous[0], next_[1] - previous[1])
            target_heading = DELTA_TO_HEADING.get(delta)
            if target_heading is None:
                actions.append(ACTION_WAIT)
                continue
            actions.extend(_turn_actions(heading, target_heading))
            actions.append(ACTION_FORWARD)
            heading = target_heading
        return actions

    @classmethod
    def _paths_to_oriented_actions(cls, paths, initial_headings: list[int]):
        if not paths:
            return []

        action_sequences = [[] for _ in paths]
        headings = [_normalize_heading(heading) for heading in initial_headings]
        horizon = max((len(path) for path in paths), default=0)

        for step in range(max(0, horizon - 1)):
            turn_queues: list[list[int]] = []
            forward_actions: list[int] = []
            target_headings: list[int | None] = []

            for agent_id, path in enumerate(paths):
                if step + 1 >= len(path):
                    turn_queues.append([])
                    forward_actions.append(ACTION_WAIT)
                    target_headings.append(None)
                    continue

                previous = path[step]
                next_ = path[step + 1]
                delta = (next_[0] - previous[0], next_[1] - previous[1])
                target_heading = DELTA_TO_HEADING.get(delta)
                if target_heading is None:
                    turn_queues.append([])
                    forward_actions.append(ACTION_WAIT)
                    target_headings.append(None)
                    continue

                turn_queues.append(_turn_actions(headings[agent_id], target_heading))
                forward_actions.append(ACTION_FORWARD)
                target_headings.append(target_heading)

            max_turns = max((len(queue) for queue in turn_queues), default=0)
            for turn_idx in range(max_turns):
                for agent_id, queue in enumerate(turn_queues):
                    if turn_idx < len(queue):
                        action = queue[turn_idx]
                        action_sequences[agent_id].append(action)
                        if action == ACTION_TURN_LEFT:
                            headings[agent_id] = (headings[agent_id] - 1) % 4
                        elif action == ACTION_TURN_RIGHT:
                            headings[agent_id] = (headings[agent_id] + 1) % 4
                    else:
                        action_sequences[agent_id].append(ACTION_WAIT)

            for agent_id, action in enumerate(forward_actions):
                action_sequences[agent_id].append(action)
                if action == ACTION_FORWARD and target_headings[agent_id] is not None:
                    headings[agent_id] = target_headings[agent_id]

        return action_sequences

    @staticmethod
    def _format_map(observations):
        map_array = np.array(observations[0]["global_obstacles"])

        def map_row(row):
            return "".join("@" if x else "." for x in row)

        map_file_content = "type octile"
        map_file_content += f"\nheight {map_array.shape[0]}"
        map_file_content += f"\nwidth {map_array.shape[1]}"
        map_file_content += "\nmap\n"
        map_file_content += "\n".join(map_row(row) for row in map_array)
        return map_file_content

    @staticmethod
    def _format_scene(observations):
        map_array = np.array(observations[0]["global_obstacles"])
        task_file_content = "version 1\n"
        for agent_id, observation in enumerate(observations):
            start_row, start_col = observation["global_xy"]
            target_row, target_col = observation["global_target_xy"]
            task_file_content += (
                f"{agent_id}\ttmp.map\t{map_array.shape[0]}\t{map_array.shape[1]}\t"
                f"{start_col}\t{start_row}\t{target_col}\t{target_row}\t1\n"
            )
        return task_file_content

    def _plan_actions(self, observations):
        initial_headings = [int(obs["global_heading"]) for obs in observations]
        self._action_sequences = self._paths_to_oriented_actions(
            self.output_data,
            initial_headings,
        )

    def _get_next_actions(self, step: int, num_agents: int):
        actions = []
        for agent_id in range(num_agents):
            agent_actions = self._action_sequences[agent_id]
            if step - 1 < len(agent_actions):
                actions.append(agent_actions[step - 1])
            else:
                actions.append(ACTION_WAIT)
        return actions

    def act(self, observations, rewards=None, dones=None, info=None, skip_agents=None):
        num_agents = len(observations)
        if any("global_heading" not in obs for obs in observations):
            raise RuntimeError("LaCAM3Oriented requires observations with global_heading")

        if self.output_data is None:
            if self.timed_out:
                return [ACTION_WAIT] * num_agents

            solved, lacam_results = self.lacam_lib.run_lacam(
                self._format_map(observations),
                self._format_scene(observations),
                num_agents,
                self.cfg,
            )
            if solved:
                self.output_data = self._parse_data(lacam_results)
            if self.output_data is None:
                self.timed_out = True
                return [ACTION_WAIT] * num_agents
            self._plan_actions(observations)

        actions = self._get_next_actions(self.step, num_agents)
        self.step += 1
        return actions

    def reset_states(self):
        self.output_data = None
        self.step = 1
        self.timed_out = False
        self._action_sequences = []
