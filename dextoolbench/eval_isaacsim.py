"""DexToolBench policy evaluation — Isaac Sim (Isaac Lab) backend.

Clone of ``dextoolbench/eval_isaacgym.py`` (Isaac Gym) running on
``Isaacsimenvs-SimToolReal-Direct-v0``. Loads a specific DexToolBench object
URDF + task trajectory, rolls the policy for N episodes, and augments the
original ``eval.json`` fields with the selected inputs, reset and trial records.
See docs/evaluation_inputs.md for the independent asset and trajectory formats.

Run from the repository root after the Isaac Lab 3 setup in docs/isaac3_baseline.md.

    python dextoolbench/eval_isaacsim.py \\
        --object_category hammer \\
        --object_name claw_hammer \\
        --task_name swing_down \\
        --config_path pretrained_policy/config.yaml \\
        --checkpoint_path pretrained_policy/model.pth \\
        --num_episodes 10 \\
        --output_dir evals_isaacsim/hammer/claw_hammer/swing_down
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from pathlib import Path

from dextoolbench.data_paths import OFFICIAL_POLICY
from dextoolbench.eval_inputs import (
    EvaluationInputs,
    check_evaluation_output,
    resolve_inputs,
)
from dextoolbench.mesh_geometry import OBJECT_BASE_SIZE_M
from dextoolbench.prepare_sources import run_metadata
from simtoolreal_shared.task_progress import (
    FIXED_SIZE_M,
    KEYPOINT_SCALE,
    SIMULATION,
    trial_record,
)

CONTROL_HZ = 60.0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--object_category", required=True)
    parser.add_argument("--object_name", required=True)
    parser.add_argument("--task_name", required=True)
    parser.add_argument("--platform", default="kuka-sharpa")
    parser.add_argument("--scope", choices=["regression", "checkpoint", "formal_sim"],
                        default="regression")
    parser.add_argument("--run_id", help="Campaign identifier shared by all tasks in a trial report.")
    parser.add_argument("--config_path", type=Path, default=OFFICIAL_POLICY / "config.yaml")
    parser.add_argument("--checkpoint_path", type=Path, default=OFFICIAL_POLICY / "model.pth")
    parser.add_argument("--object_urdf", type=Path, help="Single-link decomposed tool URDF.")
    parser.add_argument("--grasp_box", type=Path, help="Grasp box JSON for the selected mesh.")
    parser.add_argument("--trajectory_path", type=Path, help="World-frame target pose sequence JSON.")
    parser.add_argument("--check_inputs", action="store_true",
                        help="Check files and actor dimensions without starting Isaac Sim.")
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--trace_goals", action="store_true",
                        help="Record live goal poses and arrival distances in eval.json.")
    parser.add_argument("--capture_video", action="store_true",
                        help="Record the first 600 policy steps under OUTPUT_DIR/videos.")
    parser.add_argument("--num_episodes", type=int, default=1)
    parser.add_argument("--downsample_factor", type=int, default=1,
                        help="Downsample factor for trajectory goals.")
    parser.add_argument("--z_offset", type=float, default=0.03,
                        help="Z offset added to start pose to avoid the table.")
    parser.add_argument("--force_table_urdf", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="Always use the default table URDF regardless of category.")
    parser.add_argument("--rl_device", default="cuda")
    return parser


def _select(parser: argparse.ArgumentParser, args: argparse.Namespace) -> tuple[EvaluationInputs, dict]:
    if args.scope != "regression" and not (args.run_id or "").strip():
        parser.error("--run_id is required for checkpoint and formal_sim campaigns")
    if args.num_episodes < 1:
        parser.error("--num_episodes must be positive")
    if args.trace_goals and not args.output_dir:
        parser.error("--trace_goals requires --output_dir")
    try:
        check_evaluation_output(args.output_dir, capture_video=getattr(args, "capture_video", False))
        inputs = resolve_inputs(
            f"{args.object_category}/{args.object_name}/{args.task_name}",
            platform=args.platform,
            force_table_urdf=args.force_table_urdf,
            config_path=args.config_path,
            checkpoint_path=args.checkpoint_path,
            object_urdf=args.object_urdf,
            grasp_box=args.grasp_box,
            trajectory_path=args.trajectory_path,
            z_offset=args.z_offset,
            downsample_factor=args.downsample_factor,
        )
        return inputs, inputs.load_weights()
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


def main() -> None:
    parser = _build_parser()
    if "--check_inputs" in sys.argv[1:]:
        inputs, _ = _select(parser, parser.parse_args())
        print(json.dumps(inputs.manifest(), indent=2, allow_nan=False))
        return

    from isaaclab.app import add_launcher_args, launch_simulation

    from isaacsimenvs.tasks.simtoolreal import SimToolRealEnvCfg

    add_launcher_args(parser)
    parser.set_defaults(headless=True)
    args = parser.parse_args()
    inputs, weights = _select(parser, args)
    log = EvaluationLog(
        inputs, scope=args.scope, num_episodes=args.num_episodes, output_dir=args.output_dir,
        trace_goals=args.trace_goals, run_id=args.run_id,
    )
    log.run.update(
        capture_video=getattr(args, "capture_video", False),
        rl_device=args.rl_device, force_table_urdf=args.force_table_urdf,
    )
    print("[eval] inputs", json.dumps(inputs.manifest(), allow_nan=False))
    cfg = SimToolRealEnvCfg()
    cfg.scene.num_envs = 1
    if args.capture_video:
        from isaaclab.envs.utils.video_recorder_cfg import VideoRecorderCfg
        from isaaclab_visualizers.kit import KitVisualizerCfg

        if args.visualizer is not None and "kit" not in args.visualizer:
            parser.error("--capture_video requires the Kit visualizer")
        args.visualizer = ["kit"]
        args.video = args.enable_cameras = True
        view = cfg.sim.default_visualizer_cfg
        if not isinstance(view, KitVisualizerCfg):
            parser.error("--capture_video requires a Kit visualizer configuration")
        view.eye, view.lookat = (0.39, -0.52, 0.98), (0.01, 0.10, 0.72)
        view.window_width, view.window_height = 1280, 800
        view.focal_length = 20.0
        cfg.video_recorders = [VideoRecorderCfg(
            source="visualizer:kit", output_dir=str(Path(args.output_dir) / "videos"),
            video_length=600, fps=int(CONTROL_HZ), step_offset=1,
        )]
    with launch_simulation(cfg, args), tempfile.TemporaryDirectory(prefix="dextoolbench_eval_") as tmp:
        _evaluate(cfg, args, Path(tmp), log, weights)


def _write_isaac_trajectory(goals_xyzw: list[list[float]], out_dir: Path) -> str:
    """Convert gym-format goals ([x,y,z,qx,qy,qz,qw] list) into the
    fixed_trajectory_file format (pos (1,K,3), quat wxyz (1,K,4))."""
    pos = [[g[:3] for g in goals_xyzw]]
    quat_wxyz = [[[g[6], g[3], g[4], g[5]] for g in goals_xyzw]]
    path = out_dir / "trajectory_isaac_format.json"
    with open(path, "w") as f:
        json.dump({"pos": pos, "quat_wxyz": quat_wxyz}, f)
    return str(path)


def _evaluate(cfg, args, tmp_dir: Path, log: EvaluationLog, weights: dict) -> None:
    import gymnasium as gym

    inputs = log.inputs
    n_goals = len(inputs.goals)
    traj_file = _write_isaac_trajectory(inputs.goals, tmp_dir)
    if args.trace_goals and getattr(args, "capture_video", False):
        for recorder in cfg.video_recorders:
            # Capture the warm-up and continue in bounded clips through termination.
            recorder.step_offset = 0
            recorder.video_interval = recorder.video_length

    # --- Env config (mirrors dextoolbench/eval_isaacgym.py overrides) ---
    cfg.assets.object_urdf = inputs.object_urdf.path
    cfg.assets.object_scale = inputs.policy_scale
    cfg.assets.table_urdf = inputs.table_urdf.path

    rs = cfg.reset
    rs.reset_position_noise_x = 0.0
    rs.reset_position_noise_y = 0.0
    rs.reset_position_noise_z = 0.0
    rs.reset_dof_pos_random_interval_arm = 0.0
    rs.reset_dof_pos_random_interval_fingers = 0.0
    rs.reset_dof_vel_random_interval = 0.0
    rs.table_reset_z = 0.38
    rs.table_reset_z_range = 0.0
    rs.start_arm_higher = True
    # Preserve the fixed-pose configuration's legacy wxyz convention.
    sp = inputs.start_pose
    rs.fixed_start_pose = (sp[0], sp[1], sp[2], sp[6], sp[3], sp[4], sp[5])
    rs.fixed_trajectory_file = traj_file

    dr = cfg.domain_randomization
    dr.use_obs_delay = False
    dr.use_action_delay = False
    dr.use_object_state_delay_noise = False
    dr.object_scale_noise_multiplier_range = (1.0, 1.0)
    dr.joint_velocity_obs_noise_std = 0.0
    dr.force_scale = 0.0
    dr.torque_scale = 0.0
    dr.force_prob_range = (0.0001, 0.0001)
    dr.torque_prob_range = (0.0001, 0.0001)

    cfg.reward.keypoint_scale = KEYPOINT_SCALE
    cfg.reward.object_base_size = OBJECT_BASE_SIZE_M
    cfg.reward.fixed_size = FIXED_SIZE_M
    cfg.reward.fixed_size_keypoint_reward = True
    term = cfg.termination
    term.eval_success_tolerance = SIMULATION.tolerance_m
    term.success_steps = 1
    term.max_consecutive_successes = n_goals

    with gym.make("Isaacsimenvs-SimToolReal-Direct-v0", cfg=cfg) as env:
        _run_trials(env, args, log, weights)


def _verify_pose(actual, expected: list[float], label: str):
    import numpy as np

    # A quaternion and its negative represent the same orientation.
    actual = np.asarray(actual).copy()
    if np.dot(actual[3:], expected[3:]) < 0:
        actual[3:] *= -1
    if not np.allclose(actual, expected, rtol=0, atol=1e-6):
        raise ValueError(f"{label}: unexpected pose {actual}, expected {expected}")
    return actual


def _verify_reset(inner, obs, inputs: EvaluationInputs, *, trace_goals: bool = False) -> dict:
    """Check the live asset, poses and scale seen by the actor at reset."""
    import numpy as np

    from isaacsimenvs.tasks.simtoolreal.pose_viewer import (
        capture_pose_viewer_frame,
        object_urdf_for_env,
    )

    _, tool = object_urdf_for_env(inner, 0)
    view = getattr(inner.object, "root_view", None)
    if view is None:
        view = inner.object.root_physx_view
    count = view.max_shapes
    if str(tool.resolve()) != inputs.object_urdf.path or count != len(inputs.collision_meshes):
        raise ValueError(f"Unexpected tool loaded at reset: {tool} ({count} collisions)")
    state = capture_pose_viewer_frame(inner, 0)
    for key, expected in (("object_pose", inputs.start_pose), ("goal_pose", inputs.goals[0])):
        state[key] = _verify_pose(state[key], expected, f"{inputs.trajectory.path}: {key} at reset")
    scale = obs["policy"][0, -3:].cpu().numpy()
    if not np.allclose(scale, inputs.policy_scale, rtol=0, atol=1e-6):
        raise ValueError(f"{inputs.grasp_box.path}: unexpected observed policy scale: {scale}")
    result = {
        "object_urdf": str(tool),
        "collision_shapes": count,
        "policy_scale": scale.tolist(),
        "start_pose": state["object_pose"].tolist(),
        "first_goal": state["goal_pose"].tolist(),
    }
    if trace_goals:
        from dextoolbench.eval_geometry import verify_tool_geometry

        result["tool_geometry"] = verify_tool_geometry(inner.scene.stage, view.prim_paths[0], inputs)
    return result


class EvaluationLog:
    """Retain the completed prefix, an interrupted trial and any unstarted slots."""

    def __init__(
        self, inputs: EvaluationInputs, *, scope: str, num_episodes: int,
        output_dir: str | Path | None = None,
        trace_goals: bool = False,
        run_id: str | None = None,
    ):
        self.inputs = inputs
        self.scope = scope
        self.num_episodes = num_episodes
        self.trials: list[dict] = []
        self.goal_trace: list[dict] | None = [] if trace_goals else None
        code_files = [
            "dextoolbench/eval_isaacsim.py",
            "dextoolbench/eval_inputs.py",
            "dextoolbench/prepare_sources.py",
            "simtoolreal_shared/task_progress.py",
            "deployment/rl_player.py",
            "isaacsimenvs/cfg/task/SimToolReal.yaml",
            "isaacsimenvs/tasks/simtoolreal/simtoolreal_env_cfg.py",
            "isaacsimenvs/tasks/simtoolreal/utils/obs_utils.py",
            "isaacsimenvs/tasks/simtoolreal/utils/reset_utils.py",
            "isaacsimenvs/tasks/simtoolreal/utils/scene_utils.py",
        ]
        if trace_goals:
            code_files.extend([
                "isaacsimenvs/tasks/simtoolreal/pose_viewer.py",
                "isaacsimenvs/tasks/simtoolreal/simtoolreal_env.py",
                "isaacsimenvs/tasks/simtoolreal/utils/logging_utils.py",
                "isaacsimenvs/tasks/simtoolreal/utils/termination_utils.py",
                "dextoolbench/eval_geometry.py",
            ])
        self.run = run_metadata(output_dir, code_files)
        self.run.update(scope=scope, num_episodes=num_episodes, control_hz=CONTROL_HZ)
        if run_id is not None:
            self.run["run_id"] = run_id
        if trace_goals:
            self.run["trace_goals"] = True

    def activate_goal(self, index: int, pose: list[float], after_step: int | None) -> None:
        if self.goal_trace is None:
            return
        _verify_pose(pose, self.inputs.goals[index], f"{self.inputs.trajectory.path}: goal {index + 1}")
        self.goal_trace.append({
            "trial": len(self.trials) + 1,
            "goal_index": index + 1,
            "pose": pose,
            "activated_after_policy_step": after_step,
            "minimum_distance_m": None,
            "arrival_policy_step": None,
            "arrival_distance_m": None,
        })

    def _record(self, reached: int, steps: int | None, status: str, reason: str) -> None:
        if len(self.trials) >= self.num_episodes:
            raise ValueError("All planned trials already have a record")
        category, name, task = self.inputs.task.split("/")
        record = trial_record(
            scope=self.scope,
            platform=self.inputs.platform,
            checkpoint=f"sha256:{self.inputs.checkpoint.sha256}",
            trajectory=f"sha256:{self.inputs.trajectory.sha256}",
            object_category=category,
            object_name=name,
            task_name=task,
            trial=len(self.trials) + 1,
            goals_reached=reached,
            total_goals=len(self.inputs.goals),
            elapsed_sec=None if steps is None else steps / CONTROL_HZ,
            status=status,
            termination_reason=reason,
        )
        self.trials.append({**record, "policy_steps": steps})

    def finish(self, reached: int, steps: int, reason: str) -> None:
        status = "completed" if reached == len(self.inputs.goals) else "failed"
        self._record(reached, steps, status, reason)

    def interrupt(self, reached: int, steps: int | None) -> None:
        if steps is not None:
            self._record(reached, steps, "aborted", "operator_stop")
        if self.goal_trace is not None:
            self.goal_trace = [row for row in self.goal_trace if row["trial"] <= len(self.trials)]
        while len(self.trials) < self.num_episodes:
            self._record(0, None, "missing", "not_run")

    def summary(self) -> dict:
        from statistics import fmean

        measured = [row for row in self.trials if row["status"] != "missing"]
        scores = [row["progress_pct"] for row in measured]
        lengths = [row["policy_steps"] for row in measured]
        return {
            "run": self.run,
            "trials": self.trials,
            "avg_goal_pct": fmean(scores) if scores else None,
            "avg_time_sec": fmean(lengths) / CONTROL_HZ if lengths else None,
            "episode_goal_pcts": scores,
            "episode_lengths": lengths,
            **({"goal_trace": self.goal_trace} if self.goal_trace is not None else {}),
        }


def _run_trials(env, args, log: EvaluationLog, weights: dict) -> None:
    import torch

    from deployment.rl_player import RlPlayer

    inputs = log.inputs
    n_goals = len(inputs.goals)
    inner = env.unwrapped
    if args.capture_video:
        # Hide the overlapping target copy only in the recording. The goal
        # rigid body remains available to the policy and success checks.
        inner.goal_viz.set_visibility(False)

    n_act = inner.cfg.action_space
    try:
        player = RlPlayer(
            num_observations=inner.cfg.observation_space,
            num_actions=n_act,
            config_path=inputs.config.path,
            checkpoint_path=None,
            device=args.rl_device,
            num_envs=1,
        )
        player.player.set_weights(weights)
    except (RuntimeError, ValueError, KeyError) as exc:
        raise ValueError(
            f"Checkpoint {inputs.checkpoint.path} does not match config {inputs.config.path}: {exc}"
        ) from exc
    print(f"=> loaded checkpoint '{inputs.checkpoint.path}'")

    reset = {}
    step = None
    final = None
    try:
        for ep in range(args.num_episodes):
            player.player.init_rnn()
            obs, _ = env.reset()
            reset = _verify_reset(inner, obs, inputs, trace_goals=log.goal_trace is not None)
            log.activate_goal(0, reset["first_goal"], None)
            if ep == 0:
                print("[eval] reset", json.dumps(reset))
            if args.capture_video and ep == 0:
                # Allocate the render product before the zero-action warm-up.
                # The first RTX read can otherwise produce a black video frame.
                for visualizer in inner.sim.visualizers:
                    if visualizer.cfg.visualizer_type == "kit":
                        visualizer.render_rgb_array()
            # Match gym driver's reset timing: one policy step before the first
            # policy action (gym's first step doubles as the reset trigger).
            step, final = 0, None
            action = torch.zeros((1, n_act), device=inner.device)
            next_step = 0
            reached = 0
            # The environment's timeout is per goal, not per trajectory.
            while True:
                obs, _, terminated, truncated, info = env.step(action)
                step, final = next_step, info["episode_final"]
                done = terminated[0].item() or truncated[0].item()
                if log.goal_trace is not None:
                    reached = _trace_goal_step(inner, log, final, step, reached, done)
                if done:
                    break
                policy_obs = obs["policy"].to(args.rl_device)
                action = player.get_normalized_action(
                    policy_obs, deterministic_actions=True
                ).to(inner.device)
                next_step += 1

            reached = int(final["successes"][0].item())
            reason = "+".join(
                key[5:] for key, value in final.items()
                if key.startswith("done_") and value[0].item()
            )
            log.finish(reached, step, reason)
            step = None
            print(f"[eval] episode {ep + 1}/{args.num_episodes}: "
                  f"{reached}/{n_goals} goals ({log.trials[-1]['progress_pct']:.0f}%), "
                  f"{log.trials[-1]['elapsed_sec']:.1f}s ({reason})")
    except KeyboardInterrupt:
        if step is not None and len(log.trials) > ep:
            step = None  # The current trial has already been recorded.
        reached = int(final["successes"][0].item()) if final is not None else 0
        if step is not None and log.goal_trace is not None:
            reached = sum(
                row["trial"] == ep + 1 and row["arrival_policy_step"] is not None
                for row in log.goal_trace
            )
        if step is not None and reached == n_goals:
            log.finish(reached, step, "max_successes")
            step = None
        log.interrupt(reached, step)
        _save_report(args, log, reset)
        raise

    _save_report(args, log, reset)


def _trace_goal_step(inner, log: EvaluationLog, final: dict, step: int,
                     previous_reached: int, done: bool) -> int:
    from isaacsimenvs.tasks.simtoolreal.pose_viewer import capture_pose_viewer_frame

    assert log.goal_trace is not None
    entry = log.goal_trace[-1]
    # Both values describe the step before automatic reset.
    distance = float(inner._keypoints_max_dist[0].item())
    reached = int(final["successes"][0].item())
    if not math.isfinite(distance) or reached - previous_reached != int(SIMULATION.accepts(distance)):
        raise ValueError(f"Invalid goal state at policy step {step}: {reached}, distance {distance}")
    minimum = entry["minimum_distance_m"]
    entry["minimum_distance_m"] = distance if minimum is None else min(minimum, distance)
    if reached != previous_reached:
        entry.update(arrival_policy_step=step, arrival_distance_m=distance)
        if not done:
            pose = capture_pose_viewer_frame(inner, 0)["goal_pose"].tolist()
            log.activate_goal(reached, pose, step)
    return reached


def _save_report(args, log: EvaluationLog, reset: dict) -> None:
    results = log.summary()
    status = "INTERRUPTED" if any(
        trial["status"] in ("aborted", "missing") for trial in log.trials
    ) else "DONE"
    if results["avg_goal_pct"] is not None:
        print(f"[eval] {status}: avg_goal_pct={results['avg_goal_pct']:.1f}, "
              f"avg_time_sec={results['avg_time_sec']:.1f}")
    if args.output_dir is not None:
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        with (output_dir / "eval.json").open("x") as stream:
            json.dump(
                {"inputs": log.inputs.manifest(), "reset": reset, **results},
                stream, indent=4, allow_nan=False,
            )
        print(f"[eval] wrote {output_dir / 'eval.json'}")


if __name__ == "__main__":
    main()
