"""Read-only M6S diagnostics at policy rate, before DirectRLEnv resets terminal rows."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch
import warp as wp


@wp.kernel
def _vertex_depth(
    poses: wp.array2d[wp.transform],
    table: wp.array[wp.transform],
    body: wp.array[wp.int32],
    vertex: wp.array[wp.vec3],
    half: wp.array[wp.vec3],
    depth: wp.array[wp.float32],
):
    row, point = wp.tid()  # ty: ignore[invalid-assignment,not-iterable]  # This launch is two-dimensional.
    world = wp.transform_point(poses[row, body[point]], vertex[point])  # ty: ignore[not-subscriptable]
    local = wp.vec3(wp.transform_point(wp.transform_inverse(table[row]), world))
    limits = half[row]
    value = wp.min(limits[0] - wp.abs(local[0]),
                   wp.min(limits[1] - wp.abs(local[1]), limits[2] - wp.abs(local[2])))
    if value > 0.0:
        wp.atomic_max(depth, row, value)  # ty: ignore[invalid-argument-type]


class HullTableDepth:
    """Deepest robot hull vertex inside the oriented table box, in metres.

    This is a lower bound on geometric penetration. No sensors, contact forces,
    solver residuals, or pair filters are inferred from the geometry.
    """

    def __init__(self, ids, points, half):
        wp.init()
        self.ids = ids.int().contiguous()
        self.points = points.float().contiguous()
        self.half = half.float().contiguous()

    @classmethod
    def from_task(cls, task):
        from pxr import Usd, UsdGeom, UsdPhysics

        usd = Path(task.cfg.assets.m6s_usd)
        frames = json.loads(usd.with_name("model.json").read_text())["frames"]
        by_path = {f["usd_path"]: f for f in frames.values()}
        stage = Usd.Stage.Open(str(usd))
        if stage is None:
            raise FileNotFoundError(usd)
        ids, points = [], []
        for prim in stage.Traverse():
            if not prim.HasAPI(UsdPhysics.CollisionAPI):
                continue
            enabled = UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr()
            if enabled is None or not enabled.Get():
                continue
            frame = by_path[str(prim.GetPath().GetParentPath().GetParentPath())]
            transform = np.asarray(frame["body_from_frame"])
            vertices = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get())
            points.append(vertices @ transform[:3, :3].T + transform[:3, 3])
            ids.extend([task.robot.body_names.index(frame["body"])] * len(vertices))

        collision, = ET.parse(task.cfg.assets.table_urdf).findall(".//collision")
        origin = collision.find("origin")
        if origin is not None and any(float(v) for k in ("xyz", "rpy") for v in origin.get(k, "").split()):
            raise ValueError("Motion telemetry requires the centred M6S box table")
        box = collision.find("geometry/box")
        if box is None:
            raise ValueError("The M6S telemetry expects a single table box")
        size = np.fromstring(box.attrib["size"], sep=" ")
        # Match scene_utils' prototype cycle and the generated table URDF's six decimals.
        variants = [np.round(size * [x, y, 1.], 6) / 2 for x, y in task._table_variant_scales]
        device = task.device
        half = torch.as_tensor(np.asarray(variants), device=device)[torch.arange(task.num_envs, device=device) % len(variants)]
        return cls(torch.tensor(ids, device=device), torch.as_tensor(np.concatenate(points), device=device), half)

    def __call__(self, links, table):
        # One thread per vertex avoids materializing all world-space points.
        depth = links.new_zeros(len(links))
        stream = wp.stream_from_torch(torch.cuda.current_stream(links.device)) if links.is_cuda else None
        wp.launch(
            _vertex_depth, dim=(len(links), len(self.ids)),
            inputs=[wp.from_torch(links, dtype=wp.transform), wp.from_torch(table, dtype=wp.transform),
                    wp.from_torch(self.ids), wp.from_torch(self.points, dtype=wp.vec3),
                    wp.from_torch(self.half, dtype=wp.vec3)],
            outputs=[wp.from_torch(depth)], device=str(links.device), stream=stream,
        )
        return depth


class MotionWindow:
    """Reduce raw simulator readings on device. Never expose them to the learner."""

    @classmethod
    def attach(cls, task, path, *, block, horizon):
        if task.robot_profile.name != "m6s-wuji" or task.num_envs % block:
            raise ValueError("Expected complete SAPG groups on M6S")
        task.training_motion = cls(path, task.robot, HullTableDepth.from_task(task), block, horizon)

    def __init__(self, path, robot, depth, block, horizon):
        self.path = Path(path)
        if self.path.exists():
            raise FileExistsError(self.path)
        self.names = tuple(robot.joint_names)
        self.low, self.high = robot.data.joint_pos_limits.torch[0].clone().unbind(-1)
        self.speed = robot.data.joint_vel_limits.torch[0].clone()
        self.depth = depth
        self.block = block
        self.horizon = horizon
        self.window = []
        self.start = self.action = None

    @torch.no_grad()
    def begin_step(self, task, actions):
        # Take the starting position after the preceding auto-reset. Comparing
        # two terminal readings directly would mix in the reset displacement.
        self.start = task.robot.data.joint_pos.torch.clone()
        self.action = actions

    @torch.no_grad()
    def observe(self, task, reward):
        robot = task.robot.data
        q, qd = robot.joint_pos.torch, robot.joint_vel.torch
        target = task._cur_targets
        if self.start is None or self.action is None:
            raise RuntimeError("Missing the start of the policy step")
        delta = (q - self.start) / task.step_dt
        links = robot.body_link_pose_w.torch
        table = task.table.data.root_link_pose_w.torch
        groups = task.num_envs // self.block

        def count(mask):
            return mask.reshape(groups, -1).sum(1)

        def maximum(values):
            return values.reshape(groups, -1).amax(1)

        def outside(x):
            return torch.maximum(self.low - x, x - self.high).clamp_min_(0.)

        tool = task.object.data
        readings = {
            "q": q, "qd": qd, "start": self.start, "action": self.action, "target": target, "reward": reward,
            "body_pose": links, "table": table,
            "tool": torch.cat((tool.root_link_pose_w.torch, tool.root_com_vel_w.torch), dim=-1),
        }
        invalid = {"invalid_" + name: count(~torch.isfinite(value)) for name, value in readings.items()}
        depth = self.depth(links, table)
        excess = outside(q)

        def extrema(prefix, error):
            _, index = error.reshape(groups, -1).max(dim=1)
            joint = index % len(self.names)
            row = index // len(self.names) + torch.arange(groups, device=q.device) * self.block
            return {
                prefix + "joint": joint, prefix + "row": row,
                prefix + "outside_rad": excess[row, joint], prefix + "q_rad": q[row, joint],
                prefix + "qd_rad_s": qd[row, joint], prefix + "target_rad": target[row, joint],
                prefix + "delta_q_per_s": delta[row, joint],
            }

        values = {
            **invalid,
            "resets": count(task.reset_buf),
            "timeouts": count(task._termination_reasons["timeout"]),
            "joints_outside_1e-6": count(excess > 1e-6),
            "joints_outside_1e-3": count(excess > 1e-3),
            "targets_outside_1e-6": count(outside(target) > 1e-6),
            "world_steps_table_depth_over_1mm": count(depth > .001),
            "max_table_vertex_depth_m": maximum(depth),
            "max_abs_q_rad": maximum(q.abs()),
            "max_abs_qd_rad_s": maximum(qd.abs()),
            "max_qd_excess_rad_s": maximum((qd.abs() - self.speed).clamp_min_(0.)),
            "max_abs_delta_q_per_s": maximum(delta.abs()),
            **extrema("position/", excess),
            **extrema("speed/", qd.abs()),
        }
        # Every per-step count fits exactly in float32. A single small transfer
        # checks for bad inputs before they reach the next simulation step.
        self.start = self.action = None
        packed = torch.stack(list(values.values()), dim=1).cpu()
        bad = bool(packed[:, :len(invalid)].any())
        self.window.append(packed)
        if len(self.window) == self.horizon or bad:
            self._write(list(values), task._frame_counter, bad)
        if bad:
            raise FloatingPointError(f"Discarding nonfinite M6S rollout at step {task._frame_counter}")

    def _write(self, fields, counter, bad):
        steps = len(self.window)
        groups = []
        for group, window in enumerate(torch.stack(self.window, dim=1)):
            values = dict(zip(fields, window.unbind(1), strict=True))
            record = {"group": group}
            for key, by in (("position", "outside_rad"), ("speed", "qd_rad_s")):
                details = {k.split("/")[-1]: values.pop(k) for k in list(values) if k.startswith(key + "/")}
                i = int(details[by].abs().argmax())
                row, joint = int(details.pop("row")[i]), int(details.pop("joint")[i])
                worst = {k: float(v[i]) for k, v in details.items()}
                worst.update(row=row, joint=self.names[joint], policy_step=counter - steps + i + 1)
                record["worst_" + key] = None if bad else worst
            for name, readings in values.items():
                if name.startswith("max_"):
                    record[name] = None if bad else float(readings.max())
                else:
                    record[name] = int(readings.long().sum())
            groups.append(record)
        result = {"epoch": (counter - 1) // self.horizon + 1, "steps": steps, "policy_steps": counter,
                  "complete": not bad, "worlds_per_group": self.block, "groups": groups}
        with self.path.open("a", encoding="utf-8") as output:
            output.write(json.dumps(result, allow_nan=False) + "\n")
        self.window.clear()
