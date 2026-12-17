"""Reject overlapping M6S resets while keeping the table-relative launch height."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch
from isaaclab.utils.math import matrix_from_quat, random_orientation
from scipy.spatial.transform import Rotation


def _tool_bounds(path):
    """Cover each generated box or baked capsule in the tool frame."""
    parts = []
    for part in ET.parse(path).findall(".//collision"):
        origin = part.find("origin")
        if origin is None:
            raise ValueError(f"Missing procedural tool frame in {path}")
        center = np.fromstring(origin.attrib["xyz"], sep=" ")
        rotation = Rotation.from_euler("xyz", np.fromstring(origin.attrib["rpy"], sep=" ")).as_matrix()
        box = part.find("geometry/box")
        if box is not None:
            half = abs(rotation) @ np.fromstring(box.attrib["size"], sep=" ") / 2
        else:
            capsule = part.find("geometry/cylinder")
            if capsule is None:
                raise ValueError(f"Unexpected procedural tool shape in {path}")
            half = abs(rotation[:, 2]) * float(capsule.attrib["length"]) / 2 + float(capsule.attrib["radius"])
        parts.append((center, half))
    if len(parts) not in (1, 2):
        raise ValueError(f"Expected a procedural handle and optional head in {path}")
    return parts[0], parts[-1]


def _robot_bounds(usd_path, body_names):
    """Compute each collision hull's link-frame bounds once at startup."""
    from pxr import Usd, UsdGeom, UsdPhysics

    usd = Path(usd_path).resolve(strict=True)
    frames = json.loads(usd.with_name("model.json").read_text())["frames"]
    frames = {frame["usd_path"]: frame for frame in frames.values()}
    stage = Usd.Stage.Open(str(usd))
    ids, boxes = [], []
    for prim in stage.Traverse():
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        frame = frames[str(prim.GetPath().GetParentPath().GetParentPath())]
        transform = np.asarray(frame["body_from_frame"])
        vertices = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get())
        points = vertices @ transform[:3, :3].T + transform[:3, 3]
        low, high = points.min(0), points.max(0)
        ids.append(body_names.index(frame["body"]))
        boxes.append(((low + high) / 2, (high - low) / 2))
    return ids, boxes


def _project(poses, boxes):
    rotation = matrix_from_quat(poses[..., 3:])
    centers = poses[..., :3] + (rotation @ boxes[..., 0, :, None]).squeeze(-1)
    half = (rotation.abs() @ boxes[..., 1, :, None]).squeeze(-1)
    return centers, half


class ToolResetSampler:
    """Test conservative world-aligned bounds on the simulation device."""

    def __init__(self, usd_path, body_names, tool_paths, device):
        ids, boxes = _robot_bounds(usd_path, body_names)
        tools = [_tool_bounds(path) for path in tool_paths]
        self.link_ids = torch.tensor(ids, device=device)
        self.robot_boxes = torch.as_tensor(np.asarray(boxes), dtype=torch.float32, device=device)
        self.tool_boxes = torch.as_tensor(np.asarray(tools), dtype=torch.float32, device=device)

    def sample(self, cfg, tool_ids, link_poses, table_z, initial_pos, initial_quat):
        """Keep the first clear pose per row. Use metres and task-frame xyzw poses."""
        poses = torch.cat((initial_pos, initial_quat), dim=1)
        # Limit transient storage even on a simultaneous 24,576-world reset.
        for start in range(0, len(poses), 1024):
            rows = slice(start, start + 1024)
            robot = _project(link_poses[rows][:, self.link_ids], self.robot_boxes)
            self._reject(cfg, self.tool_boxes[tool_ids[rows]], robot, table_z[rows], poses[rows])
        return poses[:, :3], poses[:, 3:]

    @staticmethod
    def _reject(cfg, tools, robot, table_z, poses):
        robot_center, robot_half = robot
        pending = torch.arange(len(poses), device=poses.device)
        xy = poses.new_tensor((cfg.reset_position_noise_x, cfg.reset_position_noise_y))
        # The training table (table_narrow.urdf) is 0.30 m thick.
        surface = table_z + 0.15
        margin = 1.0e-4  # above float32 rounding on the full training grid
        for attempt in range(cfg.tool_pose_attempts):
            if attempt:
                poses[pending, :2] = torch.rand((len(pending), 2), device=poses.device).mul_(2).sub_(1) * xy
                poses[pending, 3:] = random_orientation(len(pending), device=str(poses.device))
            center, half = _project(poses[pending, None], tools[pending])
            table_hit = (center[..., 2] - half[..., 2] <= surface[pending, None] + margin).any(1)
            delta = (center[:, :, None] - robot_center[pending, None]).abs()
            overlap = delta <= half[:, :, None] + robot_half[pending, None] + margin
            hit = table_hit | overlap.all(-1).any(dim=(1, 2))
            pending = pending[hit]
            if not len(pending):
                return
        raise RuntimeError(
            f"No collision-free tool reset for {len(pending)} rows after {cfg.tool_pose_attempts} attempts"
        )
