# AGV MultiStep PIBT Design

## Goal

Move the useful AGV work from `../backup` into this repository on the `agv`
branch while keeping the upstream `distill-lagat` layout recognizable.

The AGV branch should train and evaluate agents with four body-frame actions:

- `Forward`
- `TurnLeft`
- `TurnRight`
- `Wait`

The two pieces to port are:

- Multi-step PIBT expert search
- Rotation of learning inputs into each agent's heading frame

## Branch Policy

All implementation work happens on the local `agv` branch.

The `agv` branch may intentionally switch AGV-related dependencies and configs
where that keeps the code simpler. In particular, `pogema` and
`pogema-toolbox` should point only at the AGV branches. The dependency names are
`pogema-agv` and `pogema-toolbox-agv` because the remote branch package metadata
uses those names. The runtime import modules remain `pogema` and
`pogema_toolbox`.

## Dependencies

Update `pyproject.toml`:

- `pogema-agv`: `https://github.com/romanohu/pogema`, branch `agv`
- `pogema-toolbox-agv`: `https://github.com/romanohu/pogema-toolbox`, branch `agv`

Do not vendor `external/pogema` or `external/pogema_toolbox` into this repo.
Keeping them as git dependencies preserves the original repository shape better.

## Feature Encoding

Keep the existing `lagat.features` API intact.

Add minimal heading-aware behavior:

- If observations include `global_heading`, rotate node feature channels into
  the agent body frame.
- Rotate communication edge deltas into the source agent's body frame, using
  `edge_index[0]` as the source index. This matches the backup implementation
  and keeps edge features aligned with the source node's encoded observation.
- If observations do not include `global_heading`, preserve the existing
  5-action behavior.
- Keep action labels unchanged. For AGV, labels are already body-frame actions,
  so no label rotation is needed.

The feature tensor remains `(num_agents, 2, fov, fov)`:

- channel 0: normalized cost-to-go
- channel 1: observed agents

## Model

Add `AGVGNNPlanner` in `lagat.model` with minimal changes from `GNNPlanner`.

Requirements:

- Default `num_classes=4`
- Same forward contract as `GNNPlanner`
- Reuse as much of the existing implementation as practical
- Avoid broad architecture changes unless needed by tests

Hydra should instantiate `AGVGNNPlanner` for AGV training/evaluation through a
new model config.

## MultiStep PIBT

Port the backup expert as `multistep_pibt`, not `macro_pibt_oriented`.

Naming should be consistent in:

- Python package path
- C++ planner directory
- CMake target/library names
- Hydra expert config
- exported C function
- tests

Use the minimum interface needed by the current scripts:

- Python ctypes wrapper for the C++ shared library
- Planner config class for Hydra
- `act()` planner object compatible with `run_full_horizon_planner`

Avoid adding extra generic search-policy layers unless they materially reduce
duplication. Small local helpers are fine when they keep `multistep_pibt`
readable.

## Config And Scripts

Prefer adding AGV-specific configs over duplicating whole scripts.

Expected additions:

- `scripts/conf/model/agv_gnn_planner.yaml`
- `scripts/conf/expert/multistep_pibt.yaml`
- AGV-oriented grid configs where needed

Existing scripts may be reused with config overrides when possible. If a script
needs a small adjustment to work with AGV observations or configs, make that
adjustment in place rather than creating a parallel script.

## Build Behavior

Extend the existing C++ build support only enough for `multistep_pibt`.

Acceptable changes:

- Add `--multistep-pibt` to `scripts/build_cpp.sh`
- Add pyproject C++ build directory config for the new interface
- Auto-build the shared library when the Python interface is imported

Avoid changing existing LaCAM/LaGAT build targets except where shared helper
logic requires it.

## Tests

Add focused tests where they protect the port:

- Heading-frame feature rotation
- AGV edge attribute rotation
- `AGVGNNPlanner` returns four logits
- `multistep_pibt` config accepts multi-step parameters
- C++ `multistep_pibt` library builds and solves at least one small AGV case
- Dependency config points to the two `romanohu/*` AGV branches

Existing tests should continue passing unless they depend on the old dependency
source metadata.

## Non-goals

- Do not convert the repository to oriented-only.
- Do not vendor backup's `external/` directory.
- Do not add broad planner abstraction layers.
- Do not rewrite training/evaluation scripts unless reuse becomes impractical.
- Do not port unrelated backup features such as animation changes unless needed
  for testability or basic AGV operation.
