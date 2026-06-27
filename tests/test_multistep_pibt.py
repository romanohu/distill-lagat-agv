import ctypes
import importlib.util
from pathlib import Path
from types import SimpleNamespace


REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_cpp_build_config():
    module_path = REPO_ROOT / "src" / "lagat" / "interfaces" / "cpp_build_config.py"
    spec = importlib.util.spec_from_file_location("cpp_build_config", module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _interface_dir():
    return REPO_ROOT / "src" / "lagat" / "interfaces" / "multistep_pibt"


def _planner_dir():
    return REPO_ROOT / "cpp_planners" / "multistep_pibt"


def _common_dir():
    return REPO_ROOT / "cpp_planners" / "agv_common"


def _lib_path(build_config):
    return build_config.resolve_multistep_pibt_lib_path(_interface_dir())


def _sources():
    interface_dir = _interface_dir()
    planner_dir = _planner_dir()
    common_dir = _common_dir()
    return [
        interface_dir / "main.cpp",
        planner_dir / "src" / "solver.cpp",
        common_dir / "src" / "parsing.cpp",
        common_dir / "src" / "transition.cpp",
        common_dir / "src" / "validation.cpp",
        common_dir / "src" / "serialization.cpp",
    ]


def _ensure_lib_exists():
    build_config = _load_cpp_build_config()
    lib_path = _lib_path(build_config)
    sources = _sources()
    newest_source = max(path.stat().st_mtime for path in sources)
    if lib_path.exists() and lib_path.stat().st_mtime >= newest_source:
        return lib_path
    direct_compile = getattr(build_config, "_run_direct_compile_multistep_pibt")
    direct_compile(REPO_ROOT, lib_path)
    return lib_path


class MultistepPibtLib:
    def __init__(self):
        self._lib = ctypes.CDLL(str(_ensure_lib_exists()))
        self._lib.run_multistep_pibt.argtypes = [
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
        self._lib.run_multistep_pibt.restype = ctypes.c_char_p
        self._lib.run_lacam_multistep_pibt.argtypes = self._lib.run_multistep_pibt.argtypes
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


def _parse_solution(raw: str):
    lines = [line for line in raw.splitlines() if line.strip()]
    assert lines[0] == "SOLVED"
    configs = []
    for line in lines[1:]:
        configs.append(
            [
                tuple(int(value) for value in state.split(","))
                for state in line.split("|")
                if state
            ]
        )
    return configs


def _cell(state):
    return state[0], state[1]


def _moved(prev_state, next_state):
    return _cell(prev_state) != _cell(next_state)


def _has_follower_collision(prev_config, next_config):
    for agent, (agent_from, agent_to) in enumerate(zip(prev_config, next_config)):
        for other, (other_from, other_to) in enumerate(zip(prev_config, next_config)):
            if agent == other:
                continue
            if (
                _moved(agent_from, agent_to)
                and _moved(other_from, other_to)
                and _cell(agent_to) == _cell(other_from)
            ):
                return True
    return False


def test_multistep_pibt_avoids_immediate_follower_collision():
    map_content = "\n".join(
        [
            "type octile",
            "height 3",
            "width 6",
            "map",
            "......",
            "......",
            "......",
            "",
        ]
    )
    scene_content = "\n".join(
        [
            "version 1",
            "0\ttmp.map\t6\t3\t1\t1\t4\t1\t1\t1",
            "1\ttmp.map\t6\t3\t2\t1\t5\t1\t1\t1",
            "",
        ]
    )
    cfg = SimpleNamespace(
        planning_horizon=16,
        time_limit_sec=5.0,
        macro_depth=1,
        macro_candidate_limit=8,
        macro_commit_steps=1,
        macro_beam_width=0,
        intention_bonus=0,
        oscillation_penalty=1000,
        flow_pressure_bonus=0,
        history_window=4,
    )

    solved, raw = MultistepPibtLib().run(map_content, scene_content, 2, cfg)

    assert solved
    configs = _parse_solution(raw)
    assert all(
        not _has_follower_collision(prev_config, next_config)
        for prev_config, next_config in zip(configs, configs[1:])
    )


def test_lacam_multistep_pibt_runs_multistep_generator():
    map_content = "\n".join(
        [
            "type octile",
            "height 3",
            "width 5",
            "map",
            ".....",
            ".....",
            ".....",
            "",
        ]
    )
    scene_content = "\n".join(
        [
            "version 1",
            "0\ttmp.map\t5\t3\t1\t1\t3\t1\t1\t1",
            "1\ttmp.map\t5\t3\t3\t2\t1\t2\t1\t3",
            "",
        ]
    )
    cfg = SimpleNamespace(
        planning_horizon=24,
        time_limit_sec=5.0,
        macro_depth=4,
        macro_candidate_limit=32,
        macro_commit_steps=1,
        macro_beam_width=0,
        intention_bonus=0,
        oscillation_penalty=1000,
        flow_pressure_bonus=0,
        history_window=4,
    )

    solved, raw = MultistepPibtLib().run(
        map_content, scene_content, 2, cfg, use_lacam=True
    )

    assert solved, raw
    configs = _parse_solution(raw)
    assert _cell(configs[-1][0]) == (1, 3)
    assert _cell(configs[-1][1]) == (2, 1)
    assert all(
        not _has_follower_collision(prev_config, next_config)
        for prev_config, next_config in zip(configs, configs[1:])
    )
