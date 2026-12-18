"""Check Isaac Lab/PhysX telemetry on a pair of procedural scenes, without a trainer."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import gymnasium as gym
import torch
from isaaclab.app import add_launcher_args, launch_simulation

from isaacsimenvs.tasks.simtoolreal import m6s_training_cfg


def benchmark(task, output):
    """Time 16 telemetry reads on replicated sensor inputs, no extra simulation steps."""
    from isaacsimenvs.utils.m6s_motion import HullTableDepth, MotionWindow

    def repeat(field):
        value = field.torch
        return SimpleNamespace(torch=value.repeat(12288, *([1] * (value.ndim - 1))))

    two = task.training_motion.depth
    depth = HullTableDepth(two.ids, two.points, two.half.repeat(12288, 1))
    robot = task.robot.data
    sample = SimpleNamespace(
        num_envs=24576, step_dt=task.step_dt, _cur_targets=task._cur_targets.repeat(12288, 1),
        reset_buf=task.reset_buf.repeat(12288),
        _termination_reasons={"timeout": task._termination_reasons["timeout"].repeat(12288)},
        robot=SimpleNamespace(data=SimpleNamespace(
            joint_pos=repeat(robot.joint_pos), joint_vel=repeat(robot.joint_vel),
            body_link_pose_w=repeat(robot.body_link_pose_w))),
        table=SimpleNamespace(data=SimpleNamespace(root_link_pose_w=repeat(task.table.data.root_link_pose_w))),
        object=SimpleNamespace(data=SimpleNamespace(
            root_link_pose_w=repeat(task.object.data.root_link_pose_w),
            root_com_vel_w=repeat(task.object.data.root_com_vel_w))),
    )
    motion = MotionWindow(output, task.robot, depth, 4096, 16)
    action = torch.zeros_like(sample._cur_targets)
    reward = torch.zeros(sample.num_envs, device=task.device)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    start = perf_counter()
    for step in range(16):
        sample._frame_counter = step + 1
        motion.begin_step(sample, action)
        motion.observe(sample, reward)
    torch.cuda.synchronize()
    elapsed = perf_counter() - start
    record = json.loads(output.read_text())
    assert record["complete"] and record["steps"] == 16 and len(record["groups"]) == 6
    assert all(row["max_abs_delta_q_per_s"] == 0 for row in record["groups"])
    print("[probe] repeated measurements", json.dumps({
        "worlds": sample.num_envs, "readings": 16, "vertices": len(two.ids), "seconds": elapsed,
        "peak_extra_mib": (torch.cuda.max_memory_allocated() - base) / 2**20,
    }))


def probe():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset", required=True, type=Path)
    parser.add_argument("--motion", type=Path)
    add_launcher_args(parser)
    parser.set_defaults(headless=True, visualizer=[])
    args = parser.parse_args()
    cfg = m6s_training_cfg()
    cfg.assets.m6s_usd = str(args.asset)
    cfg.scene.num_envs = 2
    cfg.assets.num_assets_per_type = 1
    cfg.seed = 42
    with launch_simulation(cfg, args):
        from rl_games.common import vecenv

        from isaacsimenvs.utils.rlgames_utils import register_rlgames_env

        with gym.make("Isaacsimenvs-SimToolReal-M6S-Direct-v0", cfg=cfg) as env:
            register_rlgames_env(env, name="physx_probe")
            wrapped = vecenv.create_vec_env("physx_probe", cfg.scene.num_envs)
            wrapped.reset()
            if args.motion:
                from isaacsimenvs.utils.m6s_motion import MotionWindow

                task = env.unwrapped
                MotionWindow.attach(task, args.motion, block=1, horizon=2)
                task.episode_length_buf[0] = task.max_episode_length - 1
            actions = torch.zeros((2, 27), device=env.unwrapped.device)
            for _ in range(2):
                obs, reward, _, _ = wrapped.step(actions)
                assert obs["obs"].isfinite().all() and reward.isfinite().all()
            if args.motion:
                record = json.loads(args.motion.read_text())
                assert record["complete"] and record["steps"] == 2
                assert [row["timeouts"] for row in record["groups"]] == [1, 0]
                print("[probe] A real timeout was counted before auto-reset", record)
            before = env.unwrapped.robot.data.joint_pos.torch.clone()
            stats = wrapped.physics_usage()
            print("[probe]", json.dumps(stats, sort_keys=True))
            assert stats is not None and stats["nb_articulations"] == 2 and stats["gpu_mem_heap"] > 0
            torch.testing.assert_close(env.unwrapped.robot.data.joint_pos.torch, before, atol=0, rtol=0)
            print("[probe] solver telemetry read without changing joint positions")
            if args.motion:
                benchmark(env.unwrapped, args.motion.with_suffix(".synthetic.jsonl"))
                torch.testing.assert_close(env.unwrapped.robot.data.joint_pos.torch, before, atol=0, rtol=0)


if __name__ == "__main__":
    probe()
