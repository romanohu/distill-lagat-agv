from lagat.interfaces.lacam3_oriented.inference import (
    ACTION_FORWARD,
    ACTION_TURN_LEFT,
    ACTION_WAIT,
    Lacam3OrientedInference,
)


def test_lacam3_oriented_converts_lacam_path_to_oriented_actions():
    path = [(1, 1), (1, 2), (1, 3), (0, 3)]

    actions = Lacam3OrientedInference._path_to_oriented_actions(
        path,
        initial_heading=1,
    )

    assert actions == [
        ACTION_FORWARD,
        ACTION_FORWARD,
        ACTION_TURN_LEFT,
        ACTION_FORWARD,
    ]


def test_lacam3_oriented_act_replays_converted_lacam_plan():
    planner = Lacam3OrientedInference.__new__(Lacam3OrientedInference)
    planner.output_data = None
    planner.step = 1
    planner.timed_out = False
    planner._action_sequences = []
    planner.cfg = object()

    class FakeLib:
        def run_lacam(self, *_args):
            return True, "1,1|\n2,1|\n"

    planner.lacam_lib = FakeLib()
    observations = [
        {
            "global_obstacles": [[0, 0, 0], [0, 0, 0], [0, 0, 0]],
            "global_xy": (1, 1),
            "global_target_xy": (1, 2),
            "global_heading": 1,
        }
    ]

    assert planner.act(observations) == [ACTION_FORWARD]
    assert planner.act(observations) == [ACTION_WAIT]


def test_lacam3_oriented_synchronizes_turns_before_forward_phase():
    paths = [
        [(1, 1), (1, 2)],
        [(1, 3), (0, 3)],
    ]

    actions = Lacam3OrientedInference._paths_to_oriented_actions(
        paths,
        initial_headings=[1, 1],
    )

    assert actions == [
        [ACTION_WAIT, ACTION_FORWARD],
        [ACTION_TURN_LEFT, ACTION_FORWARD],
    ]
