"""Print test-only trial records. No checkpoint, hardware or formal trials."""

import json

from simtoolreal_shared.task_progress import SIMULATION, TaskProgress, trial_record

goals = [[i / 10, 0, 0, 0, 0, 0, 1] for i in range(10)]
trials = []
for number, (status, reason, samples, expected) in enumerate(
    [
        ("completed", "max_successes", goals, 100.0),
        ("failed", "timeout", [goals[-1]] * 60, 0.0),
        ("aborted", "operator_stop", goals[:8], 80.0),
        ("missing", "not_run", [], None),
    ],
    start=1,
):
    progress = TaskProgress(goals, SIMULATION)
    for pose in samples:
        progress.observe(pose)
    record = trial_record(
        scope="regression",
        platform="synthetic",
        checkpoint="test-only:no-policy",
        trajectory="test-only:ten-goals-v1",
        object_category="fixture",
        object_name="probe",
        task_name="translate_x",
        trial=number,
        goals_reached=progress.goals_reached,
        total_goals=progress.total_goals,
        elapsed_sec=len(samples) / 60 if samples else None,
        status=status,
        termination_reason=reason,
    )
    assert record["progress_pct"] == expected
    trials.append(record)

empty = TaskProgress([], SIMULATION)
assert empty.progress_pct is None
print(
    json.dumps(
        {"test_only": True, "empty_progress_pct": empty.progress_pct, "trials": trials},
        indent=2,
        allow_nan=False,
    )
)
