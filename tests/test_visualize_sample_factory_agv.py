from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from lagat.rl.sample_factory_visualization import (
    load_sample_factory_checkpoint,
    make_animation_paths,
    normalize_experiment_train_dir,
    observations_to_policy_input,
)


def test_make_animation_paths_uses_file_for_single_episode():
    assert make_animation_paths(Path("render.svg"), 1) == [Path("render.svg")]


def test_make_animation_paths_expands_directory_for_multiple_episodes():
    assert make_animation_paths(Path("renders"), 2) == [
        Path("renders/episode_000000.svg"),
        Path("renders/episode_000001.svg"),
    ]


def test_normalize_experiment_train_dir_accepts_sample_factory_root(tmp_path):
    train_dir = tmp_path / "outputs" / "sample_factory"
    experiment_dir = train_dir / "agv_ppo_warehouse"
    experiment_dir.mkdir(parents=True)
    (experiment_dir / "config.json").write_text("{}")

    assert normalize_experiment_train_dir(train_dir, "agv_ppo_warehouse") == train_dir


def test_normalize_experiment_train_dir_accepts_experiment_dir(tmp_path):
    train_dir = tmp_path / "outputs" / "sample_factory"
    experiment_dir = train_dir / "agv_ppo_warehouse"
    experiment_dir.mkdir(parents=True)
    (experiment_dir / "config.json").write_text("{}")

    assert (
        normalize_experiment_train_dir(experiment_dir, "agv_ppo_warehouse")
        == train_dir
    )


def test_load_sample_factory_checkpoint_accepts_numpy_scalars(tmp_path):
    checkpoint_dir = tmp_path / "exp" / "checkpoint_p0"
    checkpoint_dir.mkdir(parents=True)
    checkpoint_path = checkpoint_dir / "checkpoint_000000001_1.pth"
    torch.save({"model": {}, "scalar": np.float64(1.0)}, checkpoint_path)
    cfg = SimpleNamespace(
        train_dir=str(tmp_path),
        experiment="exp",
        policy_index=0,
        load_checkpoint_kind="latest",
    )

    checkpoint = load_sample_factory_checkpoint(cfg, torch.device("cpu"))

    assert checkpoint["model"] == {}
    assert checkpoint["scalar"] == np.float64(1.0)


def test_observations_to_policy_input_stacks_agent_observations():
    observations = [
        np.array([1.0, 2.0], dtype=np.float32),
        np.array([3.0, 4.0], dtype=np.float32),
    ]

    policy_input = observations_to_policy_input(observations)

    assert list(policy_input) == ["obs"]
    np.testing.assert_array_equal(
        policy_input["obs"],
        np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
    )


def test_observations_to_policy_input_stacks_dict_observations():
    observations = [
        {
            "obs": np.ones((2, 3, 3), dtype=np.float32),
            "measurements": np.array([1.0, 0.0], dtype=np.float32),
        },
        {
            "obs": np.zeros((2, 3, 3), dtype=np.float32),
            "measurements": np.array([0.0, 1.0], dtype=np.float32),
        },
    ]

    policy_input = observations_to_policy_input(observations)

    assert policy_input["obs"].shape == (2, 2, 3, 3)
    assert policy_input["obs"].dtype == np.float32
    np.testing.assert_array_equal(
        policy_input["measurements"],
        np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
    )
