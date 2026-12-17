"""Audit procedural resets with the source kinematics and independent convex distances."""

from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from tempfile import TemporaryDirectory

import coal
import numpy as np
import pinocchio as pin
import torch
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation

from isaacsimenvs.tasks.simtoolreal import m6s_training_cfg
from isaacsimenvs.tasks.simtoolreal.utils.generate_objects import (
    generate_handle_head_urdfs,
)


def tool_shape(collision):
    origin = collision.find("origin")
    frame = pin.SE3(
        Rotation.from_euler("xyz", np.fromstring(origin.get("rpy"), sep=" ")).as_matrix(),
        np.fromstring(origin.get("xyz"), sep=" "),
    )
    box = collision.find("geometry/box")
    if box is None:
        cylinder = collision.find("geometry/cylinder")
        shape = coal.Capsule(float(cylinder.get("radius")), float(cylinder.get("length")))
    else:
        shape = coal.Box(*np.fromstring(box.get("size"), sep=" "))
    shape.computeLocalAABB()
    return shape, frame


def robot_hulls(usd, frames, model):
    ids = {v["usd_path"]: model.getFrameId(k) for k, v in frames.items()}
    stage = Usd.Stage.Open(str(usd))
    hulls = []
    for prim in stage.Traverse():
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        mesh = coal.StdVec_Vec3s()
        for pt in np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=float):
            mesh.append(pt)
        hull = coal.Convex.convexHull(mesh, True, "Qt")
        hull.computeLocalAABB()
        hulls.append((ids[str(prim.GetPath().GetParentPath().GetParentPath())], hull))
    assert len(hulls) == 125
    return hulls


def transform(pose):
    return coal.Transform3s(pose.rotation, pose.translation)


def distances(tool, hulls, data, base, table, table_z, xyz, orientation):
    request = coal.DistanceRequest()
    request.enable_signed_distance = True
    result = coal.DistanceResult()

    def gap(a, ta, b, tb):
        result.clear()
        return coal.distance(a, ta, b, tb, request, result)

    robot_gap = table_gap = 1.0
    pose = pin.SE3(Rotation.from_quat(orientation).as_matrix(), xyz)
    board = coal.Transform3s(np.eye(3), np.array([0, 0, table_z]))
    for geom, local in tool:
        part = pose * local
        t = transform(part)
        table_gap = min(table_gap, gap(geom, t, table, board))
        for index, hull in hulls:
            body = base * data.oMf[index]
            # Cull only pairs that cannot be within 2 cm, including penetrations.
            delta = part.translation - body * hull.aabb_center
            if np.linalg.norm(delta) <= geom.aabb_radius + hull.aabb_radius + 0.02:
                robot_gap = min(robot_gap, gap(geom, t, hull, transform(body)))
    return table_gap, robot_gap


def projections(paths, tools, poses):
    """Overhanging geometry and unsupported centres of mass are different risks."""
    edge = np.array([0.475 / 2, 0.4 / 2])
    overhang = outside = 0
    for path, parts, row in zip(paths, tools, poses, strict=True):
        pose = pin.SE3(Rotation.from_quat(row[3:]).as_matrix(), row[:3])
        com = np.fromstring(ET.parse(path).findall(".//inertial/origin")[0].attrib["xyz"], sep=" ")
        outside += int((np.abs((pose * com)[:2]) > edge).any())
        for shape, frame in parts:
            part = pose * frame
            if isinstance(shape, coal.Box):
                half = np.abs(part.rotation) @ shape.halfSide
            else:
                half = np.abs(part.rotation[:, 2]) * shape.halfLength + shape.radius
            if (np.abs(part.translation[:2]) + half[:2] > edge).any():
                overhang += 1
                break
    return {"geometry_over_edge": overhang, "com_over_edge": outside}


def check(args, cfg, paths, scales):
    from isaacsimenvs.tasks.simtoolreal.m6s.reset import ToolResetSampler

    model = pin.buildModelFromUrdf(str(args.urdf))
    frames = json.loads(args.usd.with_name("model.json").read_text())["frames"]
    hulls = robot_hulls(args.usd, frames, model)
    tools = [[tool_shape(c) for c in ET.parse(p).findall(".//collision")] for p in paths]
    table = coal.Box(0.475, 0.4, 0.3)
    n = len(paths)
    assert n == 1200
    q = pin.neutral(model)
    data = model.createData()
    with np.load(args.axes) as axes:
        names, start = list(axes["body_names"]), axes["start"][0]
        indices = [model.joints[model.getJointId(j)].idx_q for j in axes["joints"]]
        mount = axes["bodies"][0, names.index("base_link")]
    base = pin.SE3(Rotation.from_quat(mount[3:]).as_matrix(), mount[:3].astype(float))
    body_ids = [model.getFrameId(name) for name in names]
    rng = np.random.default_rng(26)
    joints, proposed, poses = [], [], []
    for _ in range(n):
        joint = start + rng.uniform(-0.1, 0.1, 27)
        joints.append(joint)
        xyz = rng.uniform([-0.1, -0.1, 0.62], [0.1, 0.1, 0.64])
        proposed.append(np.r_[xyz, Rotation.random(random_state=rng).as_quat()])
        q[indices] = joint
        pin.framesForwardKinematics(model, data, q)
        poses.append([pin.SE3ToXYZQUAT(base * data.oMf[i]) for i in body_ids])
    initial = torch.tensor(np.asarray(proposed), dtype=torch.float32)
    table_z = initial[:, 2] - 0.25
    links = torch.tensor(np.asarray(poses), dtype=torch.float32)
    ids = torch.arange(n)
    sampler = ToolResetSampler(args.usd, names, paths, "cpu")
    torch.manual_seed(16)
    pos, quat = sampler.sample(cfg.reset, ids, links, table_z, initial[:, :3], initial[:, 3:])
    accepted = torch.cat((pos, quat), dim=1)
    assert torch.equal(accepted[:, 2], initial[:, 2])
    assert accepted[:, :2].abs().max() <= 0.100001
    np.testing.assert_allclose(quat.norm(dim=1), 1, atol=1e-6)
    report: dict = {"pool": n, "replaced": (accepted != initial).any(1).sum().item()}
    print("Replaced", report["replaced"])
    longest = np.argsort(np.asarray(scales)[:, 0])[-120:]
    for label, batch in (("unfiltered", initial), ("filtered", accepted)):
        values = batch.double().numpy()
        gaps = []
        for joint, tool, row, z in zip(joints, tools, values, table_z.tolist(), strict=True):
            q[indices] = joint
            pin.framesForwardKinematics(model, data, q)
            gaps.append(distances(tool, hulls, data, base, table, z, row[:3], row[3:]))
        gaps = np.asarray(gaps)
        axis = Rotation.from_quat(values[:, 3:]).as_matrix()[:, :, 0]
        report[label] = {
            **projections(paths, tools, values),
            "table_and_robot_overlaps": (gaps < 0).sum(0).tolist(),
            "minimum_gaps_m": gaps.min(0).tolist(),
            "overlap_any": int((gaps < 0).any(1).sum()),
            "longest_120_overlap_any": int((gaps[longest] < 0).any(1).sum()),
            "xyz_min_m": values[:, :3].min(0).tolist(), "xyz_max_m": values[:, :3].max(0).tolist(),
            "mean_axis": axis.mean(0).tolist(),
            "axis_z_histogram": np.histogram(axis[:, 2], np.linspace(-1, 1, 11))[0].tolist(),
            "longest_120_z_histogram": np.histogram(axis[longest, 2], np.linspace(-1, 1, 11))[0].tolist(),
        }
        print(label, report[label])
    assert report["unfiltered"]["overlap_any"] > 200
    assert report["filtered"]["overlap_any"] == 0
    if args.gym is not None:
        with TemporaryDirectory() as tmp:
            small_pool, _ = generate_handle_head_urdfs(cfg.assets.handle_head_types, 1, tmp)
            geometry = [[tool_shape(c) for c in ET.parse(p).findall(".//collision")] for p in small_pool]
        with np.load(args.gym) as snapshots:
            order = [model.joints[model.getJointId(j)].idx_q for j in snapshots["joints"]]
            gaps = []
            for i, (joint, pose, z) in enumerate(zip(
                snapshots["q"], snapshots["tool"].astype(float), snapshots["table_z"], strict=True
            )):
                q[order] = joint
                pin.framesForwardKinematics(model, data, q)
                gaps.append(distances(geometry[i % len(geometry)], hulls, data, base, table, z, pose[:3], pose[3:]))
            gaps = np.asarray(gaps)
            report["gym"] = {"samples": len(gaps), "table_and_robot_overlaps": (gaps < 0).sum(0).tolist(),
                             "minimum_gaps_m": gaps.min(0).tolist()}
            print("Gym snapshots", report["gym"])
            assert (gaps > 0).all()
    if args.cuda:
        # Isolated sampler only. No scene, policy, optimizer or training.
        count = 24576
        batch = torch.arange(count) % n
        torch.cuda.manual_seed(16)
        device = "cuda:0"
        args_gpu = [tensor[batch].to(device) for tensor in (ids, links, table_z, initial[:, :3], initial[:, 3:])]
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        gpu_sampler = ToolResetSampler(args.usd, names, paths, device)
        persistent = torch.cuda.memory_allocated() - before
        start_event, end_event = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start_event.record()
        new_pos, new_quat = gpu_sampler.sample(cfg.reset, *args_gpu)
        end_event.record()
        torch.cuda.synchronize()
        report["gpu_sampler"] = {"batch": count, "persistent_bytes": persistent,
                                 "peak_above_inputs_bytes": torch.cuda.max_memory_allocated() - before,
                                 "elapsed_ms": start_event.elapsed_time(end_event)}
        print("Sampler only", report["gpu_sampler"])
        assert new_pos.shape == (count, 3) and new_quat.shape == (count, 4)
        assert torch.isfinite(new_pos).all() and torch.isfinite(new_quat).all()
    # The chosen height deliberately puts the tool's origin inside the tabletop.
    cfg.reset.table_object_z_offset = 0.12
    try:
        sampler.sample(cfg.reset, ids[:1], links[:1], table_z[:1],
                       torch.tensor([[0.0, 0.0, 0.49]]), initial[:1, 3:])
    except RuntimeError as exc:
        assert "collision-free" in str(exc)
        report["impossible_reset"] = str(exc)
    else:
        raise AssertionError("Impossible reset must stop after bounded retries")
    with args.report.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("usd", "axes", "urdf", "report"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    parser.add_argument("--gym", type=Path, help="PhysX reset archive from test_m6s_randomization.py")
    parser.add_argument("--cuda", action="store_true", help="Measure the isolated GPU sampler")
    args = parser.parse_args()
    cfg = m6s_training_cfg()
    with TemporaryDirectory() as tmp:
        paths, scales = generate_handle_head_urdfs(cfg.assets.handle_head_types, 100, tmp)
        check(args, cfg, paths, scales)
