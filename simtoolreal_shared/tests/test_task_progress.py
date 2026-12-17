"""Controlled Task Progress trials in metres, with xyzw quaternions."""

import math
from typing import Any

import pytest

from simtoolreal_shared import task_progress as tp


@pytest.mark.parametrize(
    ("rule", "threshold_m", "at_threshold"),
    [(tp.SIMULATION, 0.015, True), (tp.REAL, 0.03, False)],
)
def test_arrival_at_and_either_side_of_the_scaled_threshold(
    rule, threshold_m, at_threshold
):
    assert rule.threshold_m == threshold_m
    assert rule.accepts(math.nextafter(threshold_m, 0.0))
    assert rule.accepts(threshold_m) is at_threshold
    assert not rule.accepts(math.nextafter(threshold_m, math.inf))


ORIGIN = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]


@pytest.mark.parametrize("xy_sign", [-1, 1])
@pytest.mark.parametrize("z_sign", [-1, 1])
def test_largest_distance_can_come_from_each_of_the_four_corresponding_corners(
    xy_sign, z_sign
):
    # Half-turn about (1, -1, 0) maps (x, y, z) to (-y, -x, -z).
    # A different corner maximizes the distance for each translation.
    h = math.sqrt(0.5)
    current = [0.001 * xy_sign, 0.002 * xy_sign, 0.003 * z_sign, h, -h, 0, 0]
    # Offsets in mm are (±105.75, ±22.6875, ±20.325). X and Y share a sign.
    expected = math.hypot(129.4375, 130.4375, 43.65) / 1000
    assert tp.keypoint_distance(current, ORIGIN) == pytest.approx(expected, abs=1e-12)


def pose(x_m):
    return [x_m, *ORIGIN[1:]]


@pytest.mark.parametrize(
    ("rule", "distance_m", "hit"),
    [
        (tp.SIMULATION, 0.014999, True),
        (tp.SIMULATION, 0.015, True),
        (tp.SIMULATION, 0.015001, False),
        (tp.REAL, 0.029999, True),
        (tp.REAL, 0.03, False),
        (tp.REAL, 0.030001, False),
    ],
)
def test_goal_advance_uses_the_configured_rule(rule, distance_m, hit):
    progress = tp.TaskProgress([ORIGIN], rule)
    assert progress.observe(pose(distance_m)) is hit
    assert progress.goals_reached == int(hit)


def test_only_current_goal_counts_once_per_observation():
    goals = [ORIGIN, ORIGIN, *[pose(i / 10) for i in range(1, 9)]]
    progress = tp.TaskProgress(goals, tp.SIMULATION)
    assert not progress.observe(goals[-1])
    assert progress.progress_pct == 0
    for i, goal in enumerate(goals[:8], start=1):
        assert progress.observe(goal)
        assert progress.goals_reached == i
    assert not progress.observe(goals[-1])
    assert progress.total_goals == 10
    assert progress.progress_pct == 80.0
    assert progress.observe(goals[8])
    assert progress.observe(goals[9])
    assert not progress.observe(goals[9])
    assert progress.progress_pct == 100.0


def test_empty_trajectory_has_no_score():
    progress = tp.TaskProgress([], tp.REAL)
    assert not progress.observe(ORIGIN)
    assert progress.progress_pct is None


def test_abort_retains_the_trial_identity_threshold_and_partial_progress():
    progress = tp.TaskProgress([pose(i / 10) for i in range(10)], tp.REAL)
    for i in range(8):
        progress.observe(pose(i / 10))
    trial = {
        "scope": "real",
        "platform": "m6s-wuji",
        "checkpoint": "checkpoint-3000",
        "trajectory": "swing_down-v1",
        "object_category": "hammer",
        "object_name": "claw_hammer",
        "task_name": "swing_down",
        "trial": 2,
        "goals_reached": progress.goals_reached,
        "total_goals": progress.total_goals,
        "elapsed_sec": 2.7,
        "status": "aborted",
        "termination_reason": "tracking_lost",
    }
    record = tp.trial_record(**trial)
    assert record == {
        **trial,
        "tolerance_m": 0.02,
        "threshold_m": 0.03,
        "comparison": "<",
        "keypoint_scale": 1.5,
        "progress_pct": 80.0,
    }


def simulation_trial(**changes):
    data: dict[str, Any] = {
        "scope": "formal_sim",
        "platform": "m6s-wuji",
        "checkpoint": "checkpoint-3000",
        "trajectory": "swing_down-v1",
        "object_category": "hammer",
        "object_name": "claw_hammer",
        "task_name": "swing_down",
        "trial": 1,
        "goals_reached": 0,
        "total_goals": 10,
        "elapsed_sec": 1.3,
        "status": "failed",
        "termination_reason": "timeout",
    }
    return tp.trial_record(**{**data, **changes})


@pytest.mark.parametrize("scope", ["regression", "checkpoint", "formal_sim"])
def test_simulation_distinguishes_complete_failed_and_untested(scope):
    complete = simulation_trial(
        scope=scope,
        status="completed",
        goals_reached=10,
        termination_reason="max_successes",
    )
    failed = simulation_trial(scope=scope)
    missing = simulation_trial(
        scope=scope, status="missing", elapsed_sec=None, termination_reason="not_run"
    )
    assert [t["progress_pct"] for t in (complete, failed, missing)] == [
        100.0,
        0.0,
        None,
    ]
    for record in (complete, failed, missing):
        assert record["scope"] == scope
        assert record["tolerance_m"] == 0.01
        assert record["threshold_m"] == 0.015
        assert record["comparison"] == "<="


@pytest.mark.parametrize(
    "changes",
    [
        {"trial": 0},
        {"trial": True},
        {"goals_reached": -1},
        {"goals_reached": 11},
        {"goals_reached": 0.5},
        {"total_goals": -2},
        {"total_goals": 0, "status": "completed"},
        {"goals_reached": 10, "status": "failed"},
        {"goals_reached": 8, "status": "completed"},
        {"goals_reached": 8, "status": "missing", "elapsed_sec": None},
        {"status": "missing", "elapsed_sec": 0.5},
        {"status": "unknown"},
        {"scope": "training"},
        {"checkpoint": ""},
        {"trajectory": " "},
        {"termination_reason": ""},
        {"elapsed_sec": -0.1},
        {"elapsed_sec": True},
        {"elapsed_sec": None},
        {"elapsed_sec": math.inf},
        {"elapsed_sec": math.nan},
    ],
)
def test_inconsistent_trials_cannot_enter_the_results(changes):
    with pytest.raises(ValueError):
        simulation_trial(**changes)


@pytest.mark.parametrize(
    "goals",
    [ORIGIN, [[0] * 6], [[0] * 7], [ORIGIN, pose(math.nan)], [ORIGIN + [0]]],
)
def test_invalid_goal_poses_cannot_be_scored(goals):
    with pytest.raises(ValueError, match="goal"):
        tp.TaskProgress(goals, tp.SIMULATION)


@pytest.mark.parametrize("pose_sample", [[0] * 7, pose(math.nan), pose(math.inf)])
def test_an_invalid_tool_pose_does_not_consume_the_goal(pose_sample):
    progress = tp.TaskProgress([ORIGIN], tp.REAL)
    assert not progress.observe(pose_sample)
    assert progress.goals_reached == 0
    assert progress.observe(ORIGIN)
