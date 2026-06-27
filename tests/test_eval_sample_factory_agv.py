from lagat.rl.sample_factory_evaluation import (
    collect_explicit_agv_overrides,
    summarize_episode_results,
)


def test_summarize_episode_results_counts_solved_episodes_only_for_path_costs():
    results = [
        {
            "solved": True,
            "makespan": 4,
            "sum_of_costs": 7,
            "episode_reward": 3.0,
        },
        {
            "solved": False,
            "makespan": 0,
            "sum_of_costs": 0,
            "episode_reward": 1.0,
        },
    ]

    summary = summarize_episode_results(results)

    assert summary["num_episodes"] == 2
    assert summary["num_solved"] == 1
    assert summary["success_rate"] == 0.5
    assert summary["mean_makespan_solved"] == 4.0
    assert summary["mean_sum_of_costs_solved"] == 7.0
    assert summary["mean_episode_reward"] == 2.0


def test_collect_explicit_agv_overrides_defaults_to_finish_evaluation():
    overrides = collect_explicit_agv_overrides(
        [
            "--experiment=default_5action",
            "--agv_num_agents",
            "16",
            "--agv_action_scheme=default",
        ]
    )

    assert overrides == {
        "agv_on_target": "nothing",
        "agv_num_agents": 16,
        "agv_action_scheme": "default",
    }


def test_collect_explicit_agv_overrides_can_skip_default_on_target():
    overrides = collect_explicit_agv_overrides(
        ["--agv_num_agents=16"],
        default_on_target=None,
    )

    assert overrides == {"agv_num_agents": 16}


def test_collect_explicit_agv_overrides_keeps_explicit_on_target():
    overrides = collect_explicit_agv_overrides(
        ["--agv_on_target=finish"],
        default_on_target="nothing",
    )

    assert overrides == {"agv_on_target": "finish"}
