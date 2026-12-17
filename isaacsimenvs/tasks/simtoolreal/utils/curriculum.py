"""Serializable tolerance state for the SimToolReal training task."""

import torch


def _curriculum_config(task):
    term = task.cfg.termination
    return {
        "version": 1,
        "robot_profile": task.robot_profile.name,
        "num_envs": task.num_envs,
        "criteria": {name: getattr(term, name) for name in (
            "success_tolerance", "target_success_tolerance", "success_steps",
            "force_consecutive_near_goal_steps", "max_consecutive_successes",
            "tolerance_curriculum_interval", "tolerance_curriculum_increment",
            "tolerance_curriculum_success_threshold",
        )},
    }


def capture_curriculum(task):
    """Copy the completed-episode history independently of the live scene."""
    return {
        **_curriculum_config(task),
        "policy_steps": task._frame_counter,
        "last_update": task._last_curriculum_update,
        "success_tolerance": task._current_success_tolerance,
        "previous_successes": task._prev_episode_successes.detach().cpu().clone(),
    }


def restore_curriculum(task, state):
    """Validate before mutation and return a one-time repair for the first Lab reset."""
    term = task.cfg.termination
    if not isinstance(state, dict) or any(
        type(state.get(k)) is not type(v) or state[k] != v for k, v in _curriculum_config(task).items()
    ):
        raise ValueError("Missing or incompatible curriculum configuration")
    steps, last = state.get("policy_steps"), state.get("last_update")
    tol = state.get("success_tolerance")
    successes = state.get("previous_successes")
    if (
        type(steps) is not int or type(last) is not int or not 0 <= last <= steps
        or not isinstance(tol, float) or not term.target_success_tolerance <= tol <= term.success_tolerance
        or not isinstance(successes, torch.Tensor) or successes.dtype != torch.long
        or successes.shape != (task.num_envs,) or (successes < 0).any()
        or (term.max_consecutive_successes > 0 and (successes > term.max_consecutive_successes).any())
    ):
        raise ValueError("Invalid curriculum counters, tolerance or completed-episode successes")
    task._frame_counter, task._last_curriculum_update = steps, last
    task._current_success_tolerance = tol
    task._prev_episode_successes.copy_(successes)
    completed = task._prev_episode_successes.clone()

    def after_reset():
        # The first Lab reset records an empty episode in the newly created scene.
        task._prev_episode_successes.copy_(completed)

    return after_reset
