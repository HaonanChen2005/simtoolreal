"""Isolated CPU regression from original e200 observations. No simulator or driver."""

import json
import os
import runpy
import sys
import time
import unittest
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch

from rclpy.executors import SingleThreadedExecutor

from dextoolbench.eval_inputs import InputFile
from deployment.ros2.isolation import offline_session, verify_graph
from deployment.ros2.nodes import GoalNode, PolicyNode, SimulationNode, WujiPolicy, new_report
from deployment.ros2.sim2sim import ENDPOINTS, run_episode
from deployment.ros2.replay import run_replay, spin_until


def recorded(tool, sha):
    record = InputFile.read(source / tool / "task.json")
    assert record.sha256 == sha
    task = record.json_object()
    selection = InputFile.read(source / tool / "selection.json")
    assert selection.sha256 == task["selection"]["sha256"]
    run = selection.json_object()
    assert run["diagnostic_only"] and run["policy"]["epoch"] == 200
    items = run["inputs"]
    assert items["checkpoint"]["sha256"] == "afcdfe00264f00bf71a3df2f223c76ddbffb43c2697dbaf2423f521dc92e5751"
    inputs = {k: InputFile.verify(items[k]) for k in ("config", "checkpoint")}
    inputs.update(urdf=InputFile.verify(run["urdf"]), group_id=0)
    box = json.loads(InputFile.verify(items["grasp_box"]).read_text())["size_m"]
    return task, inputs, box


def save(name, report):
    with (output / (name + ".json")).open("x") as stream:
        json.dump(dict(report, cpu_replay_only=True, diagnostic_only=True), stream, allow_nan=False)


class HeldFrame:
    """Offline input holds the recorded pose. Commands are only copied in memory."""

    max_periods = 20

    def __init__(self, task):
        self.origin = task["origin"]
        self.joint_names = task["sim_names"]
        self.frame = task["steps"][0]
        self.sent = []

    def sample(self):
        return dict(physics_step=2 * len(self.sent), **{k: self.frame[k] for k in ("q", "qd", "world_tool", "palm")})

    def apply(self, target):
        self.sent.append(target)
        return time.monotonic_ns(), target


class RecordedDeployment(unittest.TestCase):
    def test_eraser(self):
        task, inputs, box = recorded("eraser", "75a85ffe3223739a9355a83d321d46089238c813a707f8e07f4b3dda77dd0c3e")
        first, = task["steps"]
        self.assertEqual(task["faults"][0]["reason"], "target_step")
        # Repeat the only available frame once to examine the next Actor input.
        feedback = dict(name=task["sim_names"], position=first["q"], velocity=first["qd"])
        samples = [dict(at_ms=t, tool={"poses": [first["tool"]]}, feedback=feedback) for t in (0, 35)]
        result = run_replay(dict(goals=task["sequence"], samples=samples, box_size_m=box, tail_ms=25), **inputs)
        save("eraser", result)
        self.assertEqual(result["faults"], [])
        cmd, _ = result["accepted"]
        act, next_act = result["actions"]
        np.testing.assert_array_equal(act["action"], task["actions"][0]["action"])
        self.assertEqual(cmd["name"][19], "l_ring_finger_mcp_flex")
        self.assertAlmostEqual(act["requested"][19], 0.5480261445045471)
        self.assertEqual(act["bounded"], cmd["position"])
        self.assertEqual(act["limits"], {"l_ring_finger_mcp_flex": ["target_step"]})
        self.assertGreaterEqual(cmd["position"][19], 0.5528755755742391)
        self.assertAlmostEqual(cmd["position"][19], 0.5528756)
        np.testing.assert_array_equal(next_act["observation"][54:81], cmd["position"])


    def test_audit_distinguishes_the_requested_and_published_eraser_command(self):
        task, inputs, box = recorded("eraser", "75a85ffe3223739a9355a83d321d46089238c813a707f8e07f4b3dda77dd0c3e")
        policy = WujiPolicy(**inputs, box_size_m=box)
        plant = HeldFrame(task)
        plant.max_periods = 2
        result = run_episode(plant, policy, task["sequence"])
        save("audit-input", result)
        self.assertEqual(result["faults"], [])
        self.assertEqual(len(result["accepted"]), 2)
        check = runpy.run_path(str(Path(__file__).with_name("23-audit.py")))["verify_policy"]
        manifest = json.loads((source / "eraser" / "selection.json").read_text())["inputs"]
        self.assertLess(check(result, policy.profile, manifest)["absolute_target_rad"], 1e-6)
        result["accepted"][0]["position"][19] = 0.5480261445045471
        with self.assertRaises(AssertionError):
            check(result, policy.profile, manifest)

    def test_audit_requires_the_raw_hammer_feedback_and_the_exact_adjustment(self):
        task, inputs, box = recorded("hammer", "506f85b5867119d5bdbe8800e7aa46a8342779cb3df03daf2b5767a21f1d07d3")
        policy = WujiPolicy(**inputs, box_size_m=box)
        plant = HeldFrame(task)
        plant.frame = task["steps"][-1]
        plant.max_periods = 2
        result = run_episode(plant, policy, task["sequence"])
        save("audit-thumb", result)
        self.assertEqual(result["faults"], [])
        self.assertEqual(len(result["accepted"]), 1)
        check = runpy.run_path(str(Path(__file__).with_name("23-audit.py")))["verify_policy"]
        manifest = json.loads((source / "hammer" / "selection.json").read_text())["inputs"]
        self.assertLess(check(result, policy.profile, manifest)["absolute_target_rad"], 1e-6)
        result["feedback_roundoff"].clear()
        with self.assertRaises(AssertionError):
            check(result, policy.profile, manifest)

    def test_eraser_fault_probes(self):
        task, inputs, box = recorded("eraser", "75a85ffe3223739a9355a83d321d46089238c813a707f8e07f4b3dda77dd0c3e")
        policy = WujiPolicy(**inputs, box_size_m=box)
        for fault, stream, reason in (
            ("lost", "tool", "tracking_lost"),
            ("stale", "tool", "stale"),
            ("limit", "target", "joint_limit"),
            ("feedback_drop", "feedback", "timeout"),
            ("target_drop", "target", "timeout"),
        ):
            with self.subTest(fault=fault):
                plant = HeldFrame(task)
                result = run_episode(plant, policy, task["sequence"], fault=fault)
                save(fault, result)
                self.assertEqual(result["termination"], "fault_probe")
                self.assertEqual(result["probe"]["commands_during_fault"], 0)
                faults = {(e["node"], e["stream"], e["reason"]) for e in result["faults"]}
                self.assertIn(("simulation", stream, reason), faults)
                if fault in ("lost", "stale"):
                    self.assertEqual(len(plant.sent), 2)
                    self.assertFalse(result["probe"]["inhibited"])
                else:
                    self.assertEqual(len(plant.sent), 1)
                    self.assertTrue(result["probe"]["inhibited"])
                    self.assertIn(("simulation", "target", "inhibited"), faults)
                if reason == "timeout":
                    self.assertEqual(len(result["drops"]), 7)

    def test_hammer(self):
        task, inputs, box = recorded("hammer", "506f85b5867119d5bdbe8800e7aa46a8342779cb3df03daf2b5767a21f1d07d3")
        self.assertEqual(task["faults"][0]["reason"], "joint_limit")
        self.assertEqual(task["steps"][-1]["q"][22], -1.0470002889633179)
        policy = WujiPolicy(**inputs, box_size_m=box)
        with offline_session() as session, ExitStack() as stack:
            result = new_report(session)
            goal = GoalNode(session, result, task["sequence"])
            stack.callback(goal.destroy_node)
            sim = SimulationNode(session, result, policy.profile, task["sim_names"])
            stack.callback(sim.destroy_node)
            actor = PolicyNode(session, result, policy, synchronized=True)
            stack.callback(actor.destroy_node)
            executor = SingleThreadedExecutor(context=session.context)
            stack.callback(executor.shutdown)
            for node in (goal, sim, actor):
                executor.add_node(node)
            spin_until(executor, time.monotonic_ns() + 50_000_000)
            result["graph"] = verify_graph(sim, ENDPOINTS)
            for step in task["steps"]:
                stamp = sim.get_clock().now().nanoseconds
                sim.publish_step(stamp, step["q"], step["qd"], step["world_tool"], task["origin"])
                spin_until(executor, time.monotonic_ns() + 35_000_000)
                target = sim.take_target()
                if target is None:
                    break
                self.assertEqual(target[0], stamp)
        save("hammer", result)
        self.assertEqual(result["faults"], [])
        self.assertEqual(len(result["accepted"]), 39)
        for original, replay in zip(task["accepted"], result["accepted"][:-1], strict=True):
            np.testing.assert_array_equal(replay["position"], original["position"])
        correction, = result["feedback_roundoff"]
        self.assertEqual(correction["stamp_ns"], stamp)
        self.assertEqual(correction["name"], "l_thumb_ip")
        self.assertEqual(correction["raw"], -1.0470002889633179)
        self.assertEqual(correction["published"], -1.047)
        self.assertEqual(result["actions"][-1]["observation"][10], -1)
        self.assertEqual(result["actions"][-1]["observation"][37], task["steps"][-1]["qd"][22])


if __name__ == "__main__":
    if not __debug__ or os.environ.get("CUDA_VISIBLE_DEVICES") != "" or torch.cuda.is_initialized():
        raise RuntimeError("Use scripts/ros2_offline.sh with CPU and assertions enabled")
    source, output = map(Path, sys.argv[1:3])
    output.mkdir()
    unittest.main(argv=[sys.argv[0], *sys.argv[3:]], verbosity=2)
