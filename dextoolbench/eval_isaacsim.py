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
from contextlib import nullcontext, redirect_stdout
from dataclasses import asdict
import gzip
import json
import math
import sys
import tempfile
from pathlib import Path

from dextoolbench.data_paths import OFFICIAL_POLICY
from dextoolbench.eval_inputs import (
    EvaluationInputs,
    InputFile,
    check_evaluation_output,
    resolve_inputs,
)
from dextoolbench.mesh_geometry import OBJECT_BASE_SIZE_M
from dextoolbench.prepare_sources import run_metadata, sha256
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
    parser.add_argument("--eval_seed", type=int, default=42, help="First M6S reset seed. Add one per trial.")
    parser.add_argument("--m6s_usd", type=Path, help="M6S USD with adjacent model.json.")
    parser.add_argument("--dataset", type=Path, help="Frozen b20-v1.json for M6S execution.")
    parser.add_argument("--frozen_policy", type=Path, help="Reviewed policy.json for formal simulation only.")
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


def _select(parser: argparse.ArgumentParser, args: argparse.Namespace):
    if (args.scope != "regression" or args.platform == "m6s-wuji") and not (args.run_id or "").strip():
        parser.error("--run_id is required for M6S, checkpoint and formal_sim campaigns")
    if args.frozen_policy and args.scope != "formal_sim":
        parser.error("--frozen_policy requires formal_sim")
    if args.platform == "m6s-wuji":
        if not args.check_inputs and not args.output_dir:
            parser.error("M6S requires --output_dir")
        if not 0 <= args.eval_seed <= 2**32 - args.num_episodes:
            parser.error("M6S trial seeds must fit unsigned 32-bit integers")
        if args.output_dir:
            args.trace_goals = True
    elif args.scope != "regression":
        parser.error("KUKA evaluation is limited to --scope regression")
    if args.num_episodes < 1:
        parser.error("--num_episodes must be positive")
    if args.trace_goals and not args.output_dir:
        parser.error("--trace_goals requires --output_dir")
    try:
        check_evaluation_output(args.output_dir, capture_video=getattr(args, "capture_video", False))
        inputs = resolve_inputs(
            f"{args.object_category}/{args.object_name}/{args.task_name}",
            platform=args.platform,
            m6s_usd=args.m6s_usd,
            dataset=args.dataset,
            force_table_urdf=args.force_table_urdf,
            config_path=args.config_path,
            checkpoint_path=args.checkpoint_path,
            object_urdf=args.object_urdf,
            grasp_box=args.grasp_box,
            trajectory_path=args.trajectory_path,
            z_offset=args.z_offset,
            downsample_factor=args.downsample_factor,
        )
        if inputs.m6s_usd:
            player, policy = load_m6s_policy(
                inputs, scope=args.scope, device="cpu" if args.check_inputs else args.rl_device,
                run_id=args.run_id, num_episodes=args.num_episodes, frozen_policy=args.frozen_policy,
            )
            return inputs, player, policy
        return inputs, inputs.load_weights(), None
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


def load_m6s_policy(
    inputs: EvaluationInputs, *, scope: str, run_id: str, num_episodes: int,
    frozen_policy: Path | None, device: str = "cpu",
):
    """Check and identify the policy once before simulation or batch planning."""
    if frozen_policy and scope != "formal_sim":
        raise ValueError("A frozen policy is reserved for formal_sim")
    with redirect_stdout(sys.stderr):
        player = inputs.load_wuji(device)
    if scope != "regression":
        if player.epoch <= 0 or player.frame <= 0:
            raise ValueError("An untrained policy is only valid for --scope regression")
        if not player.lineage:
            raise ValueError("A SAPG training checkpoint with experiment and attempt IDs is required")
        if not player.has_optimizer_updates:
            raise ValueError("Expected a training archive with both optimizer updates and no diagnostic flags")
    policy = dict(
        group_id=player.group_id, epoch=player.epoch, frame=player.frame,
        actions=player.num_actions, actor=player.num_observations, critic=player.num_states,
        diagnostic_only=scope == "regression",
    )
    if scope != "regression":
        from dextoolbench.figure7 import formal_binding, training_binding

        policy["lineage"] = player.lineage
        if scope == "formal_sim":
            policy = formal_binding(
                inputs.manifest(), policy, run_id=run_id, episodes=num_episodes,
                frozen=asdict(InputFile.read(frozen_policy)) if frozen_policy else None,
            )
        else:
            policy["training"] = training_binding(inputs.manifest(), policy)
    return player, policy


def main() -> None:
    parser = _build_parser()
    if "--check_inputs" in sys.argv[1:]:
        args = parser.parse_args()
        inputs, _, policy = _select(parser, args)
        manifest = inputs.manifest()
        if inputs.m6s_usd:
            manifest["policy"] = policy
            manifest["eval_seed"] = args.eval_seed
        print(json.dumps(manifest, indent=2, allow_nan=False))
        return

    from isaaclab.app import add_launcher_args, launch_simulation

    from isaacsimenvs.tasks.simtoolreal import SimToolRealEnvCfg, m6s_training_cfg

    add_launcher_args(parser)
    parser.set_defaults(headless=True)
    args = parser.parse_args()
    inputs, weights, policy = _select(parser, args)
    log = EvaluationLog(
        inputs, scope=args.scope, num_episodes=args.num_episodes, output_dir=args.output_dir,
        trace_goals=args.trace_goals, run_id=args.run_id,
    )
    log.run.update(
        capture_video=getattr(args, "capture_video", False),
        rl_device=args.rl_device, force_table_urdf=args.force_table_urdf,
    )
    print("[eval] inputs", json.dumps(inputs.manifest(), allow_nan=False))
    if inputs.m6s_usd:
        cfg = m6s_training_cfg()
        cfg.assets.m6s_usd = inputs.m6s_usd.path
        cfg.seed = args.eval_seed
        log.run.update(
            group_id=weights.group_id, policy=policy,
            diagnostic_only=args.scope == "regression", eval_seed=args.eval_seed,
        )
    else:
        cfg = SimToolRealEnvCfg()
        log.run["group_id"] = 50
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


def configure_evaluation_scene(cfg, inputs: EvaluationInputs, *, trajectory_file: str | None) -> None:
    """Fix the same scene in Isaac and Sim2Sim. ROS owns goal advancement without a file."""
    def fixed_pose(pose):
        # Reset alone uses wxyz. Recorded tool and target poses use xyzw.
        return (*pose[:3], pose[6], *pose[3:6])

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
    rs.start_arm_higher = inputs.platform == "kuka-sharpa"
    rs.fixed_start_pose = fixed_pose(inputs.start_pose)
    rs.fixed_trajectory_file = trajectory_file or ""
    rs.fixed_goal_pose = None if trajectory_file else fixed_pose(inputs.goals[0])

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
    term.max_consecutive_successes = len(inputs.goals)


def _evaluate(cfg, args, tmp_dir: Path, log: EvaluationLog, weights) -> None:
    import gymnasium as gym

    inputs = log.inputs
    traj_file = _write_isaac_trajectory(inputs.goals, tmp_dir)
    if args.trace_goals and getattr(args, "capture_video", False):
        for recorder in cfg.video_recorders:
            # Capture the warm-up and continue in bounded clips through termination.
            recorder.step_offset = 0
            recorder.video_interval = recorder.video_length

    configure_evaluation_scene(cfg, inputs, trajectory_file=traj_file)
    task = "Isaacsimenvs-SimToolReal-M6S-Direct-v0" if inputs.m6s_usd else "Isaacsimenvs-SimToolReal-Direct-v0"
    log.run["gym_task"] = task
    with gym.make(task, cfg=cfg) as env:
        motion = nullcontext()
        if inputs.m6s_usd:
            output = Path(args.output_dir)
            output.mkdir(parents=True, exist_ok=True)
            motion = gzip.open(output / "motion.jsonl.gz", "xt", encoding="utf-8")
        with motion as stream:
            _run_trials(env, args, log, weights, stream)


def _verify_pose(actual, expected: list[float], label: str):
    import numpy as np

    # A quaternion and its negative represent the same orientation.
    actual = np.asarray(actual).copy()
    if np.dot(actual[3:], expected[3:]) < 0:
        actual[3:] *= -1
    if not np.allclose(actual, expected, rtol=0, atol=1e-6):
        raise ValueError(f"{label}: unexpected pose {actual}, expected {expected}")
    return actual


def read_m6s_solver(task) -> dict:
    """Record the live scene that produced these observations, independent of archive age."""
    simulation = task.cfg.sim
    cfg = simulation.physics
    expected = {
        "solverType": "TGS" if cfg.solver_type == 1 else "PGS",
        "minPositionIterationCount": cfg.min_position_iteration_count,
        "maxPositionIterationCount": cfg.max_position_iteration_count,
        "minVelocityIterationCount": cfg.min_velocity_iteration_count,
        "maxVelocityIterationCount": cfg.max_velocity_iteration_count,
        "solveArticulationContactLast": cfg.solve_articulation_contact_last,
    }
    prim = task.sim.stage.GetPrimAtPath(simulation.physics_prim_path)
    scene = {name: prim.GetAttribute("physxScene:" + name).Get() for name in expected}
    if scene != expected:
        raise ValueError(f"M6S PhysX scene settings {scene} differ from configuration {expected}")
    return scene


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
    if inputs.m6s_usd:
        import torch
        from simtoolreal_shared.robot_profile import load_robot_profile

        profile = load_robot_profile(inputs.platform, m6s_usd=inputs.m6s_usd.path)
        if (
            inner.robot_profile != profile
            or state["robot_joint_names"] != list(profile.joint_names)
            or Path(inner.cfg.assets.m6s_usd).resolve() != Path(inputs.m6s_usd.path)
            or inner.cfg.action_space != 27
            or obs["policy"].shape != (1, 134) or obs["critic"].shape != (1, 156)
            or not all(torch.isfinite(value).all() for value in obs.values())
            or not np.allclose(obs["policy"][0, 54:81].cpu().numpy(), state["robot_joint_pos"], atol=1e-6)
            or inner.success_tolerance != SIMULATION.tolerance_m
            or not math.isclose(inner.step_dt, 1 / CONTROL_HZ)
        ):
            raise ValueError("Live M6S robot, joint targets, observations, tolerance or rate disagree")
        result.update(
            physx_scene=read_m6s_solver(inner),
            robot_joint_names=state["robot_joint_names"], robot_joint_pos=state["robot_joint_pos"].tolist(),
            robot_base_pose=state["robot_base_pose"].tolist(), table_pose=state["table_pose"].tolist(),
        )
    if trace_goals:
        from dextoolbench.eval_geometry import verify_tool_geometry

        result["tool_geometry"] = verify_tool_geometry(inner.scene.stage, view.prim_paths[0], inputs)
    return result


def evaluation_files(*, m6s: bool, trace_goals: bool) -> list[str]:
    """One source inventory for the evaluator, preflight and replay audit."""
    task = "isaacsimenvs/tasks/simtoolreal"
    files = [
        "dextoolbench/eval_isaacsim.py", "dextoolbench/eval_inputs.py", "dextoolbench/prepare_sources.py",
        "simtoolreal_shared/task_progress.py", "deployment/rl_player.py",
        "isaacsimenvs/cfg/task/SimToolReal.yaml", f"{task}/simtoolreal_env_cfg.py",
        f"{task}/utils/obs_utils.py", f"{task}/utils/reset_utils.py", f"{task}/utils/scene_utils.py",
    ]
    if trace_goals:
        files.extend([
            f"{task}/pose_viewer.py", f"{task}/simtoolreal_env.py", f"{task}/utils/logging_utils.py",
            f"{task}/utils/termination_utils.py", "dextoolbench/eval_geometry.py",
        ])
    if m6s:
        files.extend(["isaacsimenvs/cfg/task/SimToolRealM6S.yaml", "scripts/isaac3.sh"])
        modules = {
            "dextoolbench": "data_paths eval_m6s figure7 mesh_geometry metadata objects trial_report",
            "deployment": "wuji_sapg rl_player_utils",
            "simtoolreal_shared": "action_config joint_control observation_layout policy_inputs robot_profile",
            task: "__init__",
            f"{task}/m6s": "__init__ asset drives geometry inertia observation reset transforms training_tools",
            f"{task}/utils": "__init__ action_utils goal_sampling reward_utils generate_objects object_size_distributions",
            "rl_games/rl_games/algos_torch": (
                "__init__ d2rl layers model_builder models moving_mean_std network_builder running_mean_std "
                "sac_helper torch_ext"
            ),
            "rl_games/rl_games/common": (
                "common_losses divergence extensions/distributions layers/recurrent layers/value object_factory"
            ),
        }
        for folder, names in modules.items():
            files.extend(f"{folder}/{name}.py" for name in names.split())
    return files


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
        self.resets: list[dict] = []
        self.goal_trace: list[dict] | None = [] if trace_goals else None
        code_files = evaluation_files(m6s=bool(inputs.m6s_usd), trace_goals=trace_goals)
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
            **({"resets": self.resets} if self.inputs.m6s_usd else {}),
            "avg_goal_pct": fmean(scores) if scores else None,
            "avg_time_sec": fmean(lengths) / CONTROL_HZ if lengths else None,
            "episode_goal_pcts": scores,
            "episode_lengths": lengths,
            **({"goal_trace": self.goal_trace} if self.goal_trace is not None else {}),
        }


def _run_trials(env, args, log: EvaluationLog, weights, motion) -> None:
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
    if inputs.m6s_usd:
        player = weights
    else:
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
            player.reset()
            seed = args.eval_seed + ep if inputs.m6s_usd else None
            obs, _ = env.reset(seed=seed)
            reset = _verify_reset(inner, obs, inputs, trace_goals=log.goal_trace is not None)
            if inputs.m6s_usd:
                log.resets.append({**reset, "seed": seed, "trial": ep + 1})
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
                scored_goal = reached + 1
                if log.goal_trace is not None:
                    reached = _trace_goal_step(inner, log, final, step, reached, done)
                if done:
                    break
                policy_obs = obs["policy"].to(args.rl_device)
                action = player.get_normalized_action(policy_obs).to(inner.device)
                if motion is not None:
                    from isaacsimenvs.tasks.simtoolreal.pose_viewer import capture_pose_viewer_frame

                    state = capture_pose_viewer_frame(inner, 0)
                    # After a hit the distance describes the old goal, while
                    # the next inference already targets the new one.
                    motion.write(json.dumps({
                        "trial": ep + 1, "step": step,
                        "goal_index": scored_goal, "action_goal_index": reached + 1,
                        "distance_m": float(final["distance_m"][0].item()),
                        "object_pose": state["object_pose"].tolist(),
                        "q_rad": state["robot_joint_pos"].tolist(),
                        "actor": policy_obs[0].tolist(), "action": action[0].tolist(),
                    }, allow_nan=False) + "\n")
                next_step += 1

            reached = int(final["successes"][0].item())
            reason = "+".join(
                key[5:] for key, value in final.items()
                if key.startswith("done_") and value[0].item()
            )
            log.finish(reached, step, reason)
            if motion is not None:
                # The visible scene has already reset. No action follows this sample.
                log.trials[-1]["seed"] = seed
                poses = final["scored_poses"][0].tolist()
                log.trials[-1]["terminal_frame"] = dict(
                    trial=ep + 1, step=step, goal_index=scored_goal,
                    object_pose=poses[:7], goal_pose=poses[7:], q_rad=final["q_rad"][0].tolist(),
                    distance_m=float(final["distance_m"][0].item()),
                )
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
        _save_report(args, log, reset, motion)
        raise

    _save_report(args, log, reset, motion)


def _trace_goal_step(inner, log: EvaluationLog, final: dict, step: int,
                     previous_reached: int, done: bool) -> int:
    from isaacsimenvs.tasks.simtoolreal.pose_viewer import capture_pose_viewer_frame

    assert log.goal_trace is not None
    entry = log.goal_trace[-1]
    # Both values describe the step before automatic reset.
    distance = float(final["distance_m"][0].item())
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


def _save_report(args, log: EvaluationLog, reset: dict, motion) -> None:
    if motion is not None:
        motion.close()
        path = (Path(args.output_dir) / "motion.jsonl.gz").resolve()
        log.run["motion"] = dict(path=str(path), sha256=sha256(path))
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
