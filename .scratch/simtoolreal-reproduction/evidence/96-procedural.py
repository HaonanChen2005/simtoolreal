"""Measure free-running, randomized, procedural M6S scenes using a fixed archive."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import gymnasium as gym
import numpy as np
import torch
import warp as wp
from isaaclab.app import add_launcher_args, launch_simulation

from deployment.wuji_sapg import WujiSapgPlayer
from isaacsimenvs.tasks.simtoolreal import m6s_training_cfg
from simtoolreal_shared.robot_profile import load_robot_profile


def checked(entry):
    path = Path(entry["path"])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"]
    return path


def measure(env, player, args):
    import omni.physx

    task = env.unwrapped
    robot = task.robot
    names = task.robot_profile.joint_names
    order = [robot.joint_names.index(name) for name in names]
    assert task.physics_dt == 1 / 120 and task.step_dt == 1 / 60
    assert task.num_envs == 48 and robot.num_joints == 27
    player.reset()
    obs, _ = env.reset(seed=42)
    frames = []
    steps = []
    timings = []

    def record(dt):
        view = robot.root_view
        frames.append(
            torch.stack(
                [
                    wp.to_torch(x)
                    for x in (
                        view.get_dof_positions(),
                        view.get_dof_velocities(),
                        view.get_dof_position_targets(),
                    )
                ],
                -1,
            )
        )

    callback = omni.physx.get_physx_interface().subscribe_physics_on_step_events(
        record, pre_step=False, order=0
    )
    torch.cuda.synchronize()
    start = perf_counter()
    try:
        for step in range(600):
            action = player.get_normalized_action(obs["policy"])
            obs, _reward, done, timeout, _ = env.step(action)
            player.reset(done | timeout)
            steps.append((action.clone(), done.clone(), timeout.clone(), robot.data.joint_pos.torch.clone()))
            if (step + 1) % 100 == 0:
                torch.cuda.synchronize()
                timings.append(perf_counter() - start)
                start = perf_counter()
    finally:
        callback.unsubscribe()
    assert len(frames) == 1200, len(frames)
    samples = torch.stack(frames).cpu().numpy()[:, :, order]
    action, done, timeout, q = [torch.stack(b).cpu().numpy() for b in zip(*steps, strict=True)]
    mask = ~(done | timeout)
    np.testing.assert_array_equal(samples[1::2, ..., 0][mask], q[:, :, order][mask])
    assert np.isfinite(samples).all()
    np.savez_compressed(
        args.output / "raw.npz",
        samples=samples,
        actions=action,
        done=done,
        timeout=timeout,
        names=names,
        timings=timings,
    )
    q, v, target = np.moveaxis(samples, -1, 0)
    profile = task.robot_profile
    outside = np.maximum(np.array(profile.lower) - q, q - np.array(profile.upper))
    excess = abs(v) - np.array(profile.velocity)
    target_error = np.maximum(np.array(profile.lower) - target, target - np.array(profile.upper))
    index = np.unravel_index(outside.argmax(), outside.shape)
    result = {
        "epoch": player.epoch,
        "seed": 42,
        "samples": int(q.shape[0] * q.shape[1]),
        "position": task.cfg.sim.physics.min_position_iteration_count,
        "velocity": task.cfg.sim.physics.min_velocity_iteration_count,
        "duration_per_100_steps_s": timings,
        "elapsed_ms_per_step_after_100": 2 * sum(timings[1:]),
        "done": int(done.sum()),
        "timeout": int(timeout.sum()),
        "max_rad": float(outside.max()),
        "worst": [int(index[0]), int(index[1]), names[index[2]]],
        "target_max_rad": float(target_error.max()),
        "speed_max_excess": float(excess.max()),
        "speed_count": int((excess > 1e-6).sum()),
        "counts": {str(limit): int((outside > limit).sum()) for limit in (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.1)},
    }
    print("Summary", json.dumps(result))
    (args.output / "report.json").write_text(json.dumps(result, indent=2) + "\n")
    assert result["target_max_rad"] <= 1e-6


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--trial", type=Path, required=True, help="Frozen eval.json with config, model and checkpoint"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--position", type=int)
    parser.add_argument("--velocity", type=int)
    add_launcher_args(parser)
    parser.set_defaults(headless=True, visualizer=[])
    args = parser.parse_args()
    inputs = json.loads(args.trial.read_text())["inputs"]
    cfg = m6s_training_cfg()
    cfg.assets.m6s_usd = str(checked(inputs["m6s_usd"]))
    checked(inputs["model"])
    cfg.assets.num_assets_per_type = 1
    cfg.scene.num_envs = 48
    cfg.seed = 42
    physics = cfg.sim.physics
    if args.position:
        physics.min_position_iteration_count = physics.max_position_iteration_count = args.position
    if args.velocity is not None:
        physics.min_velocity_iteration_count = physics.max_velocity_iteration_count = args.velocity
    profile = load_robot_profile("m6s-wuji", m6s_usd=cfg.assets.m6s_usd)
    player = WujiSapgPlayer(
        checked(inputs["config"]),
        checked(inputs["checkpoint"]),
        profile=profile,
        group_id=0,
        num_envs=48,
        device="cuda",
    )
    assert player.has_optimizer_updates and player.epoch == 200 and player.frame == 78643200
    args.output.mkdir(parents=True, exist_ok=False)
    with launch_simulation(cfg, args), gym.make("Isaacsimenvs-SimToolReal-M6S-Direct-v0", cfg=cfg) as env:
        measure(env, player, args)


if __name__ == "__main__":
    main()
