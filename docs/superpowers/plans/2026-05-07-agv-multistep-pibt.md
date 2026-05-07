# AGV MultiStep PIBT Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add AGV four-action training support with heading-frame features, `AGVGNNPlanner`, and a `multistep_pibt` expert on the `agv` branch.

**Architecture:** Keep the existing `lagat` package and scripts, adding AGV-specific configs and a focused `multistep_pibt` interface. Existing non-heading observations keep the old five-action behavior; heading-bearing AGV observations use body-frame features and four output logits.

**Tech Stack:** Python 3.10, PyTorch/PyG, Hydra, uv, C++17 shared library loaded through `ctypes`.

---

## File Map

- Modify `pyproject.toml`: switch dependency names to `pogema-agv` and `pogema-toolbox-agv`, source them from `romanohu/*` `agv` branches, and add C++ build config for `multistep_pibt`.
- Modify `uv.lock`: refresh dependency lock after `pyproject.toml`.
- Modify `src/lagat/features.py`: add heading-frame node and edge feature rotation while preserving legacy behavior.
- Modify `src/lagat/model.py`: add minimal `AGVGNNPlanner`.
- Modify `src/lagat/grid_config_generator.py`: preserve `action_scheme` and `initial_headings` when regenerating configs from an environment.
- Modify `src/lagat/interfaces/cpp_build_config.py`: add `multistep_pibt` library resolution and allow hyphenated interface keys.
- Create `src/lagat/interfaces/multistep_pibt/inference.py`: Python planner and ctypes wrapper.
- Create `src/lagat/interfaces/multistep_pibt/main.cpp`: exported shared-library entry point.
- Create `src/lagat/interfaces/multistep_pibt/CMakeLists.txt`: interface library build.
- Create `cpp_planners/agv_common/*`: copied and mechanically renamed common AGV parsing/transition/serialization helpers.
- Create `cpp_planners/multistep_pibt/*`: copied and mechanically renamed backup PIBT solver.
- Modify `scripts/build_cpp.sh`: add `--multistep-pibt`.
- Create `scripts/conf/model/agv_gnn_planner.yaml`: Hydra model config.
- Create `scripts/conf/expert/multistep_pibt.yaml`: Hydra expert config.
- Create `scripts/conf/grid_config/random_maze_mixed_agv.yaml`: AGV grid config.
- Create tests under `tests/` for dependency config, features, model, config, and `multistep_pibt`.

---

### Task 1: Dependency Configuration

**Files:**
- Create: `tests/test_agv_dependencies.py`
- Modify: `pyproject.toml`
- Modify: `uv.lock`

- [ ] **Step 1: Write the failing dependency test**

```python
# tests/test_agv_dependencies.py
import tomllib
from pathlib import Path


def test_pogema_dependencies_use_romanohu_agv_branches():
    data = tomllib.loads(Path("pyproject.toml").read_text())
    dependencies = set(data["project"]["dependencies"])
    sources = data["tool"]["uv"]["sources"]

    assert "pogema-agv" in dependencies
    assert "pogema-toolbox-agv" in dependencies
    assert sources["pogema-agv"] == {
        "git": "https://github.com/romanohu/pogema",
        "branch": "agv",
    }
    assert sources["pogema-toolbox-agv"] == {
        "git": "https://github.com/romanohu/pogema-toolbox",
        "branch": "agv",
    }
    assert "pogema" not in dependencies
    assert "pogema-toolbox" not in dependencies
```

- [ ] **Step 2: Verify the dependency test fails**

Run: `uv run pytest -q tests/test_agv_dependencies.py`

Expected: FAIL because the repo has not switched to the AGV dependency names yet.

- [ ] **Step 3: Update `pyproject.toml`**

Use this dependency/source shape:

```toml
dependencies = [
    "hydra-core>=1.3.2",
    "joblib>=1.5.1",
    "jupyterlab>=4.4.3",
    "loguru>=0.7.2",
    "matplotlib>=3.7.2",
    "numpy<2",
    "pandas>=1.4.0",
    "pogema-agv",
    "pogema-toolbox-agv",
    "psutil>=5.7.0",
    "pytest>=8.4.1",
    "scipy>=1.1.0",
    "setuptools>=58.2.0",
    "torch>=2.8.0",
    "torch-geometric>=2.6.1",
    "tqdm>=4.67.1",
    "tomli>=2.0.1",
    "typing_extensions>=4.12.2",
    "wandb>=0.21.1",
]

[tool.uv.sources]
pogema-agv = { git = "https://github.com/romanohu/pogema", branch = "agv" }
pogema-toolbox-agv = { git = "https://github.com/romanohu/pogema-toolbox", branch = "agv" }
torch = { index = "pytorch-cu130" }

[tool.lagat.cpp]
build_root = "build"
interface_lacam3_dir = "interface-lacam3"
interface_lagat_dir = "interface-lagat"
interface_multistep_pibt_dir = "interface-multistep-pibt"
```

- [ ] **Step 4: Refresh the lockfile**

Run: `uv lock`

Expected: exit 0 and `uv.lock` references the two `romanohu/*` `agv` branches.

- [ ] **Step 5: Verify the dependency test passes**

Run: `uv run pytest -q tests/test_agv_dependencies.py`

Expected: PASS.

---

### Task 2: Heading-Frame Feature Rotation

**Files:**
- Create: `tests/test_agv_features.py`
- Modify: `src/lagat/features.py`

- [ ] **Step 1: Write failing feature tests**

```python
# tests/test_agv_features.py
import numpy as np

from lagat.features import get_pyg_data_from_observations


def _obs(row, col, goal, heading=None, agents=None):
    obs = {
        "global_obstacles": np.zeros((7, 7), dtype=np.int64),
        "global_xy": (row, col),
        "global_target_xy": goal,
        "agents": np.zeros((5, 5), dtype=np.float32) if agents is None else agents,
    }
    if heading is not None:
        obs["global_heading"] = heading
    return obs


def test_agv_node_features_rotate_to_agent_heading_frame():
    agents = np.zeros((5, 5), dtype=np.float32)
    agents[2, 3] = 1.0
    observations = [
        _obs(3, 3, (3, 6), heading=1, agents=agents),
        _obs(3, 4, (0, 4), heading=0),
    ]

    data = get_pyg_data_from_observations(observations, obs_radius=2)

    center = 2
    assert data.x[0, 0, center - 1, center] < data.x[0, 0, center, center]
    assert data.x[0, 1, center - 1, center] == 1.0


def test_agv_edge_attr_rotates_to_source_heading_frame():
    observations = [
        _obs(3, 3, (3, 6), heading=1),
        _obs(3, 4, (0, 4), heading=0),
    ]

    data = get_pyg_data_from_observations(observations, obs_radius=2)
    edges = {
        tuple(edge.tolist()): attr.tolist()
        for edge, attr in zip(data.edge_index.T, data.edge_attr)
    }

    assert edges[(0, 1)] == [-1.0, 0.0, 1.0]
    assert edges[(1, 0)] == [0.0, -1.0, 1.0]


def test_legacy_edge_attr_is_unchanged_without_heading():
    observations = [
        _obs(3, 3, (3, 6)),
        _obs(3, 4, (0, 4)),
    ]

    data = get_pyg_data_from_observations(observations, obs_radius=2)
    edges = {
        tuple(edge.tolist()): attr.tolist()
        for edge, attr in zip(data.edge_index.T, data.edge_attr)
    }

    assert edges[(0, 1)] == [0.0, -1.0, 1.0]
```

- [ ] **Step 2: Verify the feature tests fail**

Run: `uv run pytest -q tests/test_agv_features.py`

Expected: first two tests FAIL because heading is ignored.

- [ ] **Step 3: Implement minimal feature rotation**

Add helpers and update feature construction:

```python
def has_heading_observations(observations) -> bool:
    return any("global_heading" in obs for obs in observations)


def rotate_feature_to_heading(feature: np.ndarray, heading: int) -> np.ndarray:
    return np.rot90(feature, k=int(heading) % 4, axes=(-2, -1)).copy()


def rotate_delta_to_heading(delta: np.ndarray, heading: int) -> np.ndarray:
    row_delta, col_delta = delta
    match int(heading) % 4:
        case 0:
            return np.array([row_delta, col_delta])
        case 1:
            return np.array([-col_delta, row_delta])
        case 2:
            return np.array([-row_delta, -col_delta])
        case _:
            return np.array([col_delta, -row_delta])
```

In `get_node_feature_from_observations`, stack the existing channels into `base`
and append `rotate_feature_to_heading(base, observation.get("global_heading", 0))`
only when the observation has heading. Otherwise append `base`.

In `get_pyg_data_from_observations`, keep legacy edge features when no headings
exist. When headings exist, use:

```python
headings = [obs.get("global_heading", 0) for obs in observations]

def ef(i, j):
    if has_headings:
        pos_diff = global_xys[j] - global_xys[i]
        pos_diff = rotate_delta_to_heading(pos_diff, headings[i])
    else:
        pos_diff = global_xys[i] - global_xys[j]
    return (*pos_diff, np.abs(pos_diff).sum())
```

- [ ] **Step 4: Verify the feature tests pass**

Run: `uv run pytest -q tests/test_agv_features.py`

Expected: PASS.

---

### Task 3: AGV Model

**Files:**
- Create: `tests/test_agv_model.py`
- Modify: `src/lagat/model.py`
- Create: `scripts/conf/model/agv_gnn_planner.yaml`

- [ ] **Step 1: Write failing model tests**

```python
# tests/test_agv_model.py
import numpy as np

from lagat.features import get_pyg_data_from_observations
from lagat.model import AGVGNNPlanner, GNNPlanner


def _obs(row, col, goal, heading):
    return {
        "global_obstacles": np.zeros((7, 7), dtype=np.int64),
        "global_xy": (row, col),
        "global_target_xy": goal,
        "global_heading": heading,
        "agents": np.zeros((5, 5), dtype=np.float32),
    }


def test_agv_gnn_planner_outputs_four_logits():
    observations = [
        _obs(3, 3, (3, 6), 1),
        _obs(3, 4, (0, 4), 0),
    ]
    data = get_pyg_data_from_observations(observations, obs_radius=2)
    model = AGVGNNPlanner(obs_radius=2, dim_hidden=32, heads=4)

    logits = model(data)

    assert logits.shape == (2, 4)


def test_gnn_planner_keeps_five_logits():
    assert GNNPlanner().num_classes == 5
    assert AGVGNNPlanner().num_classes == 4
```

- [ ] **Step 2: Verify the model tests fail**

Run: `uv run pytest -q tests/test_agv_model.py`

Expected: import of `AGVGNNPlanner` FAILS.

- [ ] **Step 3: Implement `AGVGNNPlanner`**

Add to `src/lagat/model.py`:

```python
@dataclass(eq=False, repr=False)
class AGVGNNPlanner(GNNPlanner):
    num_classes: int = 4
```

- [ ] **Step 4: Add Hydra model config**

```yaml
# scripts/conf/model/agv_gnn_planner.yaml
_target_: lagat.model.AGVGNNPlanner
dim_hidden: 256
num_encoder_layers: 2
num_gnn_layers: 3
num_decoder_layers: 2
heads: 4
```

- [ ] **Step 5: Verify the model tests pass**

Run: `uv run pytest -q tests/test_agv_model.py`

Expected: PASS.

---

### Task 4: AGV Config Preservation

**Files:**
- Create: `tests/test_agv_grid_config.py`
- Modify: `src/lagat/grid_config_generator.py`
- Create: `scripts/conf/grid_config/random_maze_mixed_agv.yaml`

- [ ] **Step 1: Write the failing grid config test**

```python
# tests/test_agv_grid_config.py
from types import SimpleNamespace

from lagat.grid_config_generator import generate_grid_config_from_env


class _Grid:
    config = SimpleNamespace(
        num_agents=2,
        size=8,
        density=0.0,
        seed=7,
        max_episode_steps=32,
        obs_radius=2,
        observation_type="MAPF",
        collision_system="soft",
        on_target="nothing",
        action_scheme="oriented_v1",
    )
    headings = [1, 3]

    def get_obstacles(self, ignore_borders=True):
        return _ArrayLike([[0, 0], [0, 0]])

    def get_agents_xy(self, ignore_borders=True):
        return [[0, 0], [1, 1]]

    def get_targets_xy(self, ignore_borders=True):
        return [[0, 1], [1, 0]]


class _ArrayLike:
    def __init__(self, value):
        self.value = value

    def tolist(self):
        return self.value


def test_generate_grid_config_from_env_preserves_agv_fields():
    grid_config = generate_grid_config_from_env(SimpleNamespace(grid=_Grid()))

    assert grid_config.action_scheme == "oriented_v1"
    assert grid_config.initial_headings == [1, 3]
```

- [ ] **Step 2: Verify the grid config test fails**

Run: `uv run pytest -q tests/test_agv_grid_config.py`

Expected: FAIL because `initial_headings` is not preserved.

- [ ] **Step 3: Preserve action scheme and headings**

After creating the `GridConfig`, add:

```python
    grid_config.action_scheme = getattr(config, "action_scheme", "oriented_v1")
    headings = getattr(env.grid, "headings", None)
    if headings is not None:
        grid_config.initial_headings = list(headings)
    return grid_config
```

- [ ] **Step 4: Add AGV grid config**

```yaml
# scripts/conf/grid_config/random_maze_mixed_agv.yaml
_target_: lagat.grid_config_generator.grid_config_generator_factory
_convert_: all
cands_num_agents: [16, 24, 32]
obs_radius: 5
collision_system: "soft"
max_episode_steps: 128
action_scheme: "oriented_v1"
map_type_probs: [0.2, 0.8]
map_types:
  - _target_: pogema_toolbox.generators.random_generator.MapRangeSettings
    width_min: 17
    width_max: 21
    height_min: 17
    height_max: 21
    obstacle_density_min: 0.2
    obstacle_density_max: 0.4
  - _target_: pogema_toolbox.generators.maze_generator.MazeRangeSettings
    width_min: 17
    width_max: 21
    height_min: 17
    height_max: 21
    obstacle_density_min: 0.2
    obstacle_density_max: 1.0
    wall_components_min: 1
    wall_components_max: 8
    go_straight_min: 0.75
    go_straight_max: 0.85
```

- [ ] **Step 5: Verify the grid config test passes**

Run: `uv run pytest -q tests/test_agv_grid_config.py`

Expected: PASS.

---

### Task 5: MultiStep PIBT Port

**Files:**
- Create: `tests/test_multistep_pibt.py`
- Modify: `src/lagat/interfaces/cpp_build_config.py`
- Modify: `scripts/build_cpp.sh`
- Create: `src/lagat/interfaces/multistep_pibt/inference.py`
- Create: `src/lagat/interfaces/multistep_pibt/main.cpp`
- Create: `src/lagat/interfaces/multistep_pibt/CMakeLists.txt`
- Create: `cpp_planners/agv_common/**`
- Create: `cpp_planners/multistep_pibt/**`
- Create: `scripts/conf/expert/multistep_pibt.yaml`

- [ ] **Step 1: Write failing Python/config tests**

```python
# tests/test_multistep_pibt.py
from types import SimpleNamespace


def test_multistep_pibt_config_accepts_parameters():
    from lagat.interfaces.multistep_pibt.inference import MultistepPibtConfig

    cfg = MultistepPibtConfig(
        planning_horizon=32,
        time_limit_sec=2.0,
        macro_depth=4,
        macro_candidate_limit=24,
        macro_commit_steps=3,
        macro_beam_width=16,
        intention_bonus=111,
        oscillation_penalty=222,
        flow_pressure_bonus=333,
        history_window=7,
    )

    assert cfg.macro_depth == 4
    assert cfg.macro_candidate_limit == 24
    assert cfg.macro_commit_steps == 3
    assert cfg.macro_beam_width == 16
    assert cfg.history_window == 7


def test_multistep_pibt_python_interface_solves_small_case():
    from lagat.interfaces.multistep_pibt.inference import MultistepPibtLib

    lib = MultistepPibtLib()
    solved, output = lib.run(
        "type octile\nheight 3\nwidth 3\nmap\n...\n...\n...\n",
        (
            "version 1\n"
            "0\topen.map\t3\t3\t0\t1\t2\t1\t0\t1\n"
            "1\topen.map\t3\t3\t1\t1\t1\t1\t0\t0\n"
        ),
        2,
        SimpleNamespace(
            planning_horizon=16,
            time_limit_sec=2.0,
            macro_depth=4,
            macro_candidate_limit=24,
            macro_commit_steps=2,
            macro_beam_width=32,
            intention_bonus=15000,
            oscillation_penalty=30000,
            flow_pressure_bonus=12000,
            history_window=8,
        ),
    )

    assert solved, output
```

- [ ] **Step 2: Verify the tests fail**

Run: `uv run pytest -q tests/test_multistep_pibt.py::test_multistep_pibt_config_accepts_parameters`

Expected: FAIL because `lagat.interfaces.multistep_pibt` does not exist.

- [ ] **Step 3: Copy and mechanically rename C++ sources**

Run these commands as mechanical file operations:

```bash
cp -R ../backup/cpp_planners/oriented_common cpp_planners/agv_common
cp -R ../backup/cpp_planners/macro_pibt_oriented cpp_planners/multistep_pibt
```

Then mechanically replace identifiers:

```bash
rg -l "oriented_common" cpp_planners/agv_common cpp_planners/multistep_pibt | xargs perl -pi -e 's/oriented_common/agv_common/g'
rg -l "macro_pibt_oriented" cpp_planners/multistep_pibt | xargs perl -pi -e 's/macro_pibt_oriented/multistep_pibt/g'
rg -l "MACRO_PIBT" cpp_planners/multistep_pibt | xargs perl -pi -e 's/MACRO_PIBT/MULTISTEP_PIBT/g'
```

Move include paths from `include/oriented_common` to `include/agv_common` and
update `#include <agv_common/...>` paths.

- [ ] **Step 4: Add the Python/C++ interface**

Create `src/lagat/interfaces/multistep_pibt/main.cpp` exporting:

```cpp
extern "C" const char* run_multistep_pibt(
    const char* map_content,
    const char* scene_content,
    int num_agents,
    int planning_horizon,
    double time_limit_sec,
    int macro_depth,
    int macro_candidate_limit,
    int macro_commit_steps,
    int macro_beam_width,
    int intention_bonus,
    int oscillation_penalty,
    int flow_pressure_bonus,
    int history_window);
```

Create `src/lagat/interfaces/multistep_pibt/inference.py` with:

```python
class MultistepPibtConfig(AlgoBase, extra=Extra.forbid):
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
```

The planner class should be named `MultistepPibtInference` and expose `act()`
and `reset_states()` for `run_full_horizon_planner`.

- [ ] **Step 5: Extend C++ build config**

Add `resolve_multistep_pibt_lib_path(start: Path) -> Path` and normalize
hyphenated interface keys with `interface_key.replace("-", "_")`.

Add `--multistep-pibt` target to `scripts/build_cpp.sh`:

```bash
--multistep-pibt) TARGET="interface-multistep-pibt" ;;
```

Build source dir:

```bash
interface-multistep-pibt) echo "${REPO_ROOT}/src/lagat/interfaces/multistep_pibt" ;;
```

Build dir:

```bash
interface-multistep-pibt) echo "${REPO_ROOT}/build/interface-multistep-pibt" ;;
```

- [ ] **Step 6: Add Hydra expert config**

```yaml
# scripts/conf/expert/multistep_pibt.yaml
_target_: lagat.interfaces.multistep_pibt.inference.MultistepPibtInference
_convert_: all
cfg:
  _target_: lagat.interfaces.multistep_pibt.inference.MultistepPibtConfig
  planning_horizon: 192
  goal_hold_time: 0
  time_limit_sec: 60.0
  macro_depth: 4
  macro_candidate_limit: 96
  macro_commit_steps: 2
  macro_beam_width: 0
  intention_bonus: 0
  oscillation_penalty: 1000
  flow_pressure_bonus: 0
  history_window: 4
```

- [ ] **Step 7: Verify `multistep_pibt` tests pass**

Run: `uv run pytest -q tests/test_multistep_pibt.py`

Expected: PASS, with the shared library built under `build/interface-multistep-pibt/`.

---

### Task 6: Integration Verification

**Files:**
- Existing tests and new tests.

- [ ] **Step 1: Run focused Python tests**

Run:

```bash
uv run pytest -q \
  tests/test_agv_dependencies.py \
  tests/test_agv_features.py \
  tests/test_agv_model.py \
  tests/test_agv_grid_config.py \
  tests/test_multistep_pibt.py
```

Expected: PASS.

- [ ] **Step 2: Run existing core tests**

Run:

```bash
uv run pytest -q tests/test_features.py tests/test_model.py
```

Expected: PASS.

- [ ] **Step 3: Run a small AGV collection smoke if dependencies are installed**

Run:

```bash
uv run scripts/collect_expert_trajectories.py \
  expert=multistep_pibt \
  grid_config=random_maze_mixed_agv \
  num_samples=1 \
  dataset_size=1 \
  save_animation=False
```

Expected: exit 0 and one dataset pickle under `outputs/raw_expert_trajectories/...`.
