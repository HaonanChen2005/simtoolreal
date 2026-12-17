"""DexToolBench policy evaluation — Isaac Sim (Isaac Lab) backend.

Clone of ``dextoolbench/eval_isaacgym.py`` (Isaac Gym) running on
``Isaacsimenvs-SimToolReal-Direct-v0``. Loads a specific DexToolBench object
URDF + task trajectory, rolls the policy for N episodes, and augments the
original ``eval.json`` fields with the selected inputs, reset and trial records.
See docs/evaluation_inputs.md for the independent asset and trajectory formats.

Run inside the Isaac Sim venv:

    OMNI_KIT_ACCEPT_EULA=YES .venv_isaacsim/bin/python dextoolbench/eval_isaacsim.py \\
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
from simtoolreal_shared.task_progress import (
    FIXED_SIZE_M,
    KEYPOINT_SCALE,
    SIMULATION,
    trial_record,
)

CONTROL_HZ = 60.0

TABLE_URDF = "assets/urdf/table_narrow.urdf"
TABLE_WHITEBOARD_URDF = "assets/urdf/table_narrow_whiteboard.urdf"
TABLE_NAIL_URDF = "assets/urdf/table_narrow_nail.urdf"
TABLE_BOWL_PLATE_URDF = "assets/urdf/table_narrow_bowl_plate.urdf"

OBJECT_CATEGORY_TO_TABLE_URDF = {
    "hammer": TABLE_NAIL_URDF,
    "spatula": TABLE_BOWL_PLATE_URDF,
    "eraser": TABLE_WHITEBOARD_URDF,
    "screwdriver": TABLE_URDF,
    "marker": TABLE_WHITEBOARD_URDF,
    "brush": TABLE_URDF,
}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--object_category", required=True)
    parser.add_argument("--object_name", required=True)
    parser.add_argument("--task_name", required=True)
    parser.add_argument("--platform", default="kuka-sharpa")
    parser.add_argument("--scope", choices=["regression", "checkpoint", "formal_sim"],
                        default="regression")
    parser.add_argument("--config_path", type=Path, default=OFFICIAL_POLICY / "config.yaml")
    parser.add_argument("--checkpoint_path", type=Path, default=OFFICIAL_POLICY / "model.pth")
    parser.add_argument("--object_urdf", type=Path, help="Single-link decomposed tool URDF.")
    parser.add_argument("--grasp_box", type=Path, help="Grasp box JSON for the selected mesh.")
    parser.add_argument("--trajectory_path", type=Path, help="World-frame target pose sequence JSON.")
    parser.add_argument("--check_inputs", action="store_true",
                        help="Check files and actor dimensions without starting Isaac Sim.")
    parser.add_argument("--output_dir", default=None)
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
    if args.num_episodes < 1:
        parser.error("--num_episodes must be positive")
    try:
        check_evaluation_output(args.output_dir, capture_video=getattr(args, "capture_video", False))
        inputs = resolve_inputs(
            f"{args.object_category}/{args.object_name}/{args.task_name}",
            platform=args.platform,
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

    from isaaclab.app import AppLauncher

    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    inputs, weights = _select(parser, args)
    print("[eval] inputs", json.dumps(inputs.manifest(), allow_nan=False))
    args.headless = True
    _app = AppLauncher(args).app
    from isaacsimenvs.tasks.simtoolreal import SimToolRealEnvCfg

    cfg = SimToolRealEnvCfg()
    cfg.scene.num_envs = 1
    with tempfile.TemporaryDirectory(prefix="dextoolbench_eval_") as tmp:
        _evaluate(cfg, args, Path(tmp), inputs, weights)

    import os
    # Skip Kit teardown (it hangs); os._exit makes cleanup moot.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


def _write_isaac_trajectory(goals_xyzw: list[list[float]], out_dir: Path) -> str:
    """Convert gym-format goals ([x,y,z,qx,qy,qz,qw] list) into the
    fixed_trajectory_file format (pos (1,K,3), quat wxyz (1,K,4))."""
    pos = [[g[:3] for g in goals_xyzw]]
    quat_wxyz = [[[g[6], g[3], g[4], g[5]] for g in goals_xyzw]]
    path = out_dir / "trajectory_isaac_format.json"
    with open(path, "w") as f:
        json.dump({"pos": pos, "quat_wxyz": quat_wxyz}, f)
    return str(path)


def _evaluate(cfg, args, tmp_dir: Path, inputs: EvaluationInputs, weights: dict) -> None:
    import gymnasium as gym

    n_goals = len(inputs.goals)
    traj_file = _write_isaac_trajectory(inputs.goals, tmp_dir)

    table_urdf = TABLE_URDF if args.force_table_urdf else (
        OBJECT_CATEGORY_TO_TABLE_URDF[args.object_category]
    )

    # --- Env config (mirrors dextoolbench/eval_isaacgym.py overrides) ---
    cfg.assets.object_urdf = inputs.object_urdf.path
    cfg.assets.object_scale = inputs.policy_scale
    cfg.assets.table_urdf = table_urdf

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
    # gym start_pose is (x,y,z, qx,qy,qz,qw); cfg wants (x,y,z, qw,qx,qy,qz).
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
        _run_trials(env, args, inputs, weights)


def _verify_reset(inner, obs, inputs: EvaluationInputs) -> dict:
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
        actual = state[key]
        # A quaternion and its negative represent the same orientation.
        if np.dot(actual[3:], expected[3:]) < 0:
            actual[3:] *= -1
        if not np.allclose(actual, expected, rtol=0, atol=1e-6):
            raise ValueError(f"{inputs.trajectory.path}: unexpected {key} at reset: {actual}")
    scale = obs["policy"][0, -3:].cpu().numpy()
    if not np.allclose(scale, inputs.policy_scale, rtol=0, atol=1e-6):
        raise ValueError(f"{inputs.grasp_box.path}: unexpected observed policy scale: {scale}")
    return {
        "object_urdf": str(tool),
        "collision_shapes": count,
        "policy_scale": scale.tolist(),
        "start_pose": state["object_pose"].tolist(),
        "first_goal": state["goal_pose"].tolist(),
    }


def _run_trials(env, args, inputs: EvaluationInputs, weights: dict) -> None:
    import numpy as np
    import torch

    from deployment.rl_player import RlPlayer

    n_goals = len(inputs.goals)
    inner = env.unwrapped
    inner._replay_target_lab_order = None

    n_act = inner.cfg.action_space
    player = RlPlayer(
        num_observations=inner.cfg.observation_space,
        num_actions=n_act,
        config_path=inputs.config.path,
        checkpoint_path=None,
        device=args.rl_device,
        num_envs=1,
    )
    try:
        player.player.set_weights(weights)
    except (RuntimeError, ValueError, KeyError) as exc:
        raise ValueError(
            f"Checkpoint {inputs.checkpoint.path} does not match config {inputs.config.path}: {exc}"
        ) from exc
    print(f"=> loaded checkpoint '{inputs.checkpoint.path}'")

    episode_goal_pcts: list[float] = []
    episode_lengths: list[int] = []
    trials = []
    reset = {}

    for ep in range(args.num_episodes):
        player.player.init_rnn()
        obs, _ = env.reset()
        reset = _verify_reset(inner, obs, inputs)
        if ep == 0:
            print("[eval] reset", json.dumps(reset))
        # Match gym driver's reset timing: one physics tick before the first
        # policy action (gym's first step doubles as the reset trigger).
        obs, _, terminated, truncated, info = env.step(torch.zeros((1, n_act), device=inner.device))

        step = 0
        # Loop on the env's own done signal only (matches eval_isaacgym.py and the
        # interactive worker). episode_length_s is a PER-GOAL timeout that the env
        # resets on each goal reached, so a multi-goal trajectory legitimately runs
        # far longer than episode_length_s; a fixed max-step cap here would guillotine
        # slow multi-goal tasks (e.g. flip_over) after the first goal's budget.
        while not (terminated[0].item() or truncated[0].item()):
            policy_obs = obs["policy"].to(args.rl_device)
            action = player.get_normalized_action(policy_obs, deterministic_actions=True)
            obs, _, terminated, truncated, info = env.step(action.to(inner.device))
            step += 1

        # The environment publishes this snapshot before its automatic reset.
        final = info["episode_final"]
        goals_reached = int(final["successes"][0].item())
        reason = "+".join(
            key[5:] for key, value in final.items()
            if key.startswith("done_") and value[0].item()
        )
        record = trial_record(
            scope=args.scope,
            platform=inputs.platform,
            checkpoint=f"sha256:{inputs.checkpoint.sha256}",
            trajectory=f"sha256:{inputs.trajectory.sha256}",
            object_category=args.object_category,
            object_name=args.object_name,
            task_name=args.task_name,
            trial=ep + 1,
            goals_reached=goals_reached,
            total_goals=n_goals,
            elapsed_sec=step / CONTROL_HZ,
            status="completed" if goals_reached == n_goals else "failed",
            termination_reason=reason,
        )
        trials.append(record)
        goal_pct = record["progress_pct"]
        assert isinstance(goal_pct, float)
        episode_goal_pcts.append(goal_pct)
        episode_lengths.append(step)
        print(f"[eval] episode {ep + 1}/{args.num_episodes}: "
              f"{goals_reached}/{n_goals} goals ({goal_pct:.0f}%), "
              f"{step / CONTROL_HZ:.1f}s ({reason})")

    avg_goal_pct = float(np.mean(episode_goal_pcts))
    avg_time_sec = float(np.mean(episode_lengths) / CONTROL_HZ)
    print(f"[eval] DONE: avg_goal_pct={avg_goal_pct:.1f}, avg_time_sec={avg_time_sec:.1f}")

    if args.output_dir is not None:
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        with open(output_dir / "eval.json", "x") as f:
            json.dump(
                {
                    "inputs": inputs.manifest(),
                    "reset": reset,
                    "trials": trials,
                    "avg_goal_pct": avg_goal_pct,
                    "avg_time_sec": avg_time_sec,
                    "episode_goal_pcts": episode_goal_pcts,
                    "episode_lengths": episode_lengths,
                },
                f,
                indent=4,
            )
        print(f"[eval] wrote {output_dir / 'eval.json'}")


if __name__ == "__main__":
    main()
