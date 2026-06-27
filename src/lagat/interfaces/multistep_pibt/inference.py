from __future__ import annotations

import ctypes
import platform
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
from pogema_toolbox.algorithm_config import AlgoBase

from lagat.interfaces.cpp_build_config import (
    ensure_lib_exists,
    resolve_multistep_pibt_lib_path,
)

if platform.system() not in {"Darwin", "Linux"}:
    raise RuntimeError("Unsupported OS")


ACTION_FORWARD = 0
ACTION_TURN_LEFT = 1
ACTION_TURN_RIGHT = 2
ACTION_WAIT = 3

calling_script_dir = Path(__file__).parent
lib_multistep_pibt_path = resolve_multistep_pibt_lib_path(calling_script_dir)


@dataclass(slots=True)
class PlanResult:
    solved: bool
    paths: list[list[tuple[int, int, int]]] | None
    metadata: dict[str, object] = field(default_factory=dict)


class MultistepPibtLib:
    def __init__(self):
        self.load_library()

    def load_library(self):
        ensure_lib_exists(lib_multistep_pibt_path, "multistep-pibt")
        self._lib = ctypes.CDLL(lib_multistep_pibt_path)
        argtypes = [
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_double,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        self._lib.run_multistep_pibt.argtypes = argtypes
        self._lib.run_multistep_pibt.restype = ctypes.c_char_p
        self._lib.run_lacam_multistep_pibt.argtypes = argtypes
        self._lib.run_lacam_multistep_pibt.restype = ctypes.c_char_p

    def run(
        self,
        map_file_content: str,
        scene_file_content: str,
        num_agents: int,
        cfg,
        *,
        use_lacam: bool = False,
    ):
        runner = (
            self._lib.run_lacam_multistep_pibt
            if use_lacam
            else self._lib.run_multistep_pibt
        )
        result = runner(
            map_file_content.encode("utf-8"),
            scene_file_content.encode("utf-8"),
            ctypes.c_int(num_agents),
            ctypes.c_int(cfg.planning_horizon),
            ctypes.c_double(cfg.time_limit_sec),
            ctypes.c_int(cfg.macro_depth),
            ctypes.c_int(cfg.macro_candidate_limit),
            ctypes.c_int(cfg.macro_commit_steps),
            ctypes.c_int(cfg.macro_beam_width),
            ctypes.c_int(cfg.intention_bonus),
            ctypes.c_int(cfg.oscillation_penalty),
            ctypes.c_int(cfg.flow_pressure_bonus),
            ctypes.c_int(cfg.history_window),
        )
        result_str = result.decode("utf-8")
        return result_str.split("\n", 1)[0].strip() == "SOLVED", result_str


class MultistepPibtConfig(AlgoBase, extra="forbid"):
    name: Literal["MultiStepPIBT"] = "MultiStepPIBT"
    planning_horizon: int = 192
    goal_hold_time: int = 0
    time_limit_sec: float = 60.0
    macro_depth: int = 4
    macro_candidate_limit: int = 96
    macro_commit_steps: int = 2
    macro_beam_width: int = 0
    intention_bonus: int = 0
    oscillation_penalty: int = 1000
    flow_pressure_bonus: int = 0
    history_window: int = 4
    seed: int = 0


class LacamMultistepPibtConfig(MultistepPibtConfig):
    name: Literal["LaCAMMultiStepPIBT"] = "LaCAMMultiStepPIBT"
    macro_commit_steps: int = 1


class MultistepPibtInference:
    use_lacam = False

    def __init__(self, cfg: MultistepPibtConfig):
        self.cfg = cfg
        self.multistep_pibt_lib = MultistepPibtLib()
        self.output_data = None
        self.step = 1
        self.timed_out = False
        self._action_sequences: list[list[int]] = []
        self._plan_horizon = 0

    @staticmethod
    def _parse_status(path_lines: str | None) -> str | None:
        if path_lines is None:
            return None
        lines = [line.strip() for line in path_lines.splitlines() if line.strip()]
        if not lines:
            return None
        return lines[0].split(maxsplit=1)[0]

    @staticmethod
    def _parse_position_lines(path_lines: str | None):
        if path_lines is None:
            return None
        lines = [line.strip() for line in path_lines.splitlines() if line.strip()]
        if not lines:
            return None
        status = lines[0].split(maxsplit=1)[0]
        if status not in {"SOLVED", "PARTIAL"}:
            return None

        columns = None
        for line in lines[1:]:
            parts = [item.strip() for item in line.strip().split("|") if item]
            tuples = []
            for item in parts:
                numbers = [int(value) for value in item.split(",")]
                if len(numbers) != 3:
                    return None
                row, col, heading = numbers
                tuples.append((row, col, heading))
            if not tuples:
                return None
            if columns is None:
                columns = [[] for _ in range(len(tuples))]
            if len(tuples) != len(columns):
                return None
            for agent_id, state in enumerate(tuples):
                columns[agent_id].append(state)
        return columns

    @staticmethod
    def _format_map(observations):
        grid = np.array(observations[0]["global_obstacles"])

        def map_row(row):
            return "".join("@" if x else "." for x in row)

        map_content = "type octile"
        map_content += f"\nheight {grid.shape[0]}"
        map_content += f"\nwidth {grid.shape[1]}"
        map_content += "\nmap\n"
        map_content += "\n".join(map_row(row) for row in grid)
        return map_content

    @staticmethod
    def _format_scene(observations):
        grid = np.array(observations[0]["global_obstacles"])
        scene = "version 1\n"
        for agent_id, obs in enumerate(observations):
            row, col = obs["global_xy"]
            goal_row, goal_col = obs["global_target_xy"]
            heading = int(obs.get("global_heading", 0))
            scene += (
                f"{agent_id}\ttmp.map\t{grid.shape[1]}\t{grid.shape[0]}\t"
                f"{col}\t{row}\t{goal_col}\t{goal_row}\t1\t{heading}\n"
            )
        return scene

    def solve(self, observations) -> PlanResult:
        solved, output = self.multistep_pibt_lib.run(
            self._format_map(observations),
            self._format_scene(observations),
            len(observations),
            self.cfg,
            use_lacam=self.use_lacam,
        )
        status = self._parse_status(output)
        parsed_paths = self._parse_position_lines(output)
        if status == "SOLVED":
            return PlanResult(solved=solved, paths=parsed_paths, metadata={"raw": output})
        if status == "PARTIAL" and parsed_paths is not None:
            return PlanResult(solved=False, paths=parsed_paths, metadata={"raw": output})
        return PlanResult(solved=False, paths=None, metadata={"error": output})

    @staticmethod
    def _state_transition_to_action(prev_state, next_state):
        prev_row, prev_col, prev_heading = prev_state
        next_row, next_col, next_heading = next_state
        if prev_row != next_row or prev_col != next_col:
            return ACTION_FORWARD
        if prev_heading == next_heading:
            return ACTION_WAIT
        if next_heading == (prev_heading - 1) % 4:
            return ACTION_TURN_LEFT
        if next_heading == (prev_heading + 1) % 4:
            return ACTION_TURN_RIGHT
        return ACTION_TURN_RIGHT

    @classmethod
    def _paths_to_actions(cls, paths):
        action_sequences = []
        for path in paths:
            actions = [
                cls._state_transition_to_action(prev_state, next_state)
                for prev_state, next_state in zip(path, path[1:])
            ]
            action_sequences.append(actions)
        return action_sequences

    def _plan_actions(self):
        self._action_sequences = self._paths_to_actions(self.output_data)
        self._plan_horizon = max(
            (len(agent_actions) for agent_actions in self._action_sequences),
            default=0,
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
            raise RuntimeError("MultiStepPIBT requires observations with global_heading")

        if self.output_data is None:
            if self.timed_out:
                return [ACTION_WAIT] * num_agents

            result = self.solve(observations)
            self.output_data = result.paths
            self.timed_out = not result.solved
            if self.output_data is None:
                return [ACTION_WAIT] * num_agents
            self._plan_actions()

        actions = self._get_next_actions(self.step, num_agents)
        self.step += 1
        return actions

    def reset_states(self):
        self.output_data = None
        self.step = 1
        self.timed_out = False
        self._action_sequences = []
        self._plan_horizon = 0


class LacamMultistepPibtInference(MultistepPibtInference):
    use_lacam = True
