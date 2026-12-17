"""Independently compare saved PhysX poses with the full vendor assembly and contact meshes."""

from __future__ import annotations

import argparse
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import coal
import numpy as np
import pinocchio as pin
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation


def transforms(pose):
    out = np.zeros((*pose.shape[:-1], 4, 4))
    out[..., :3, :3] = Rotation.from_quat(pose[..., 3:].reshape(-1, 4)).as_matrix().reshape(*pose.shape[:-1], 3, 3)
    out[..., :3, 3] = pose[..., :3]
    out[..., 3, 3] = 1
    return out


def fk(model, description, measurements):
    names = list(measurements["joints"])
    axes = [model.joints[model.getJointId(name)] for name in names]
    positions = [joint.idx_q for joint in axes]
    velocities = [joint.idx_v for joint in axes]
    joints = measurements["joint"]
    assert joints.shape[1] == len(set(positions)) == 27
    limits = np.stack((model.lowerPositionLimit[positions], model.upperPositionLimit[positions]), axis=1)
    for values in (joints, measurements["target"]):
        assert (values >= limits[:, 0] - 1e-5).all()
        assert (values <= limits[:, 1] + 1e-5).all()
    if "limits" in measurements:
        np.testing.assert_allclose(measurements["limits"], limits, atol=1e-6, rtol=0)
        np.testing.assert_allclose(measurements["speed"], model.velocityLimit[velocities], atol=1e-5, rtol=0)
        np.testing.assert_allclose(measurements["effort"], model.effortLimit[velocities], atol=1e-5, rtol=0)
    # The base was placed against the task table, with no change to the demonstration axes.
    base = np.eye(4)
    base[:3, :3] = Rotation.from_euler("z", -80.5, degrees=True).as_matrix()
    base[:3, 3] = [-0.102785696, 0.747333257, 0]
    frames = description["frames"]
    ids = [model.getFrameId(name) for name in frames]
    bodies = list(measurements["body_names"])
    sources = [bodies.index(info["body"]) for info in frames.values()]
    offsets = np.array([info["body_from_frame"] for info in frames.values()])
    physical = transforms(measurements["bodies"])[:, sources] @ offsets
    data, q = model.createData(), pin.neutral(model)
    errors = []
    for measured, actual in zip(joints, physical, strict=True):
        q[positions] = measured
        pin.framesForwardKinematics(model, data, q)
        expected = base @ np.stack([data.oMf[i].homogeneous for i in ids])
        delta = expected[:, :3, :3].transpose(0, 2, 1) @ actual[:, :3, :3]
        errors.append([
            np.linalg.norm(actual[:, :3, 3] - expected[:, :3, 3], axis=1),
            Rotation.from_matrix(delta).magnitude(),
        ])
    errors = np.asarray(errors)
    print("Frames", len(ids), "samples", len(joints), "max FK error (m, rad)", errors.max(axis=(0, 2)))
    assert len(ids) == 88 and np.max(errors) < 1e-5
    report = {
        "samples": len(joints), "frames": len(ids),
        "max_translation_m": float(errors[:, 0].max()), "max_rotation_rad": float(errors[:, 1].max()),
        "max_drive_error_arm_rad": float(np.max(np.abs(joints[:, :7] - measurements["target"][:, :7]))),
    }
    if "limits" in measurements:
        delta = joints - measurements["start"]
        expected = np.concatenate((np.eye(27), -np.eye(27))) * 0.015
        np.testing.assert_allclose(delta, expected, rtol=0, atol=0.0005)
        report["max_drive_error_rad"] = float(np.max(np.abs(delta - expected)))
        report["max_limit_error_rad"] = float(np.max(np.abs(measurements["limits"] - limits)))
        report["joint_probes"] = {
            name: {
                "start_rad": float(measurements["start"][0, j]),
                "limits_rad": measurements["limits"][j].tolist(),
                "positive_rad": float(delta[j, j]), "negative_rad": float(delta[27 + j, j]),
            } for j, name in enumerate(names)
        }
    return report, physical


def clearance(usd, frames, poses, table):
    """Signed distances in all measured frames, using actual USD shapes and exclusions."""
    stage = Usd.Stage.Open(str(usd))
    frame_ids = {v["usd_path"]: i for i, v in enumerate(frames.values())}
    bodies, shapes, owners = [], [], []
    ignored = set()
    for p in stage.Traverse():
        if p.IsA(UsdPhysics.RevoluteJoint):
            j = UsdPhysics.RevoluteJoint(p)
            ignored.add(frozenset((j.GetBody0Rel().GetTargets()[0].name, j.GetBody1Rel().GetTargets()[0].name)))
        if p.HasAPI(UsdPhysics.FilteredPairsAPI):
            for target in UsdPhysics.FilteredPairsAPI(p).GetFilteredPairsRel().GetTargets():
                ignored.add(frozenset((p.GetName(), target.name)))
        if not p.HasAPI(UsdPhysics.CollisionAPI):
            continue
        frame = str(p.GetPath().GetParentPath().GetParentPath())
        owners.append(frame_ids[frame])
        bodies.append(frame.split("/")[2])
        points = coal.StdVec_Vec3s()
        for point in np.asarray(UsdGeom.Mesh(p).GetPointsAttr().Get(), dtype=float):
            points.append(point)
        shapes.append(coal.Convex.convexHull(points, True, "Qt"))
        shapes[-1].computeLocalAABB()
    # Rigid parts belonging to one body and directly jointed links are not collision pairs.
    pairs = [(i, j) for i, b in enumerate(bodies) for j, c in enumerate(bodies[:i])
             if b != c and frozenset((b, c)) not in ignored]
    box = ET.parse("assets/urdf/table_narrow.urdf").find(".//collision/geometry/box")
    assert box is not None
    top = coal.Box(*np.fromstring(box.attrib["size"], sep=" "))
    board = coal.Transform3s(Rotation.from_quat(table[3:]).as_matrix(), table[:3].astype(float))
    request = coal.DistanceRequest()
    request.enable_signed_distance = True
    result = coal.DistanceResult()
    def gap(a, ta, b, tb):
        result.clear()
        return coal.distance(a, ta, b, tb, request, result)

    # Use a lower bound from enclosing spheres before exact convex distance queries.
    centre = np.array([s.aabb_center for s in shapes])
    radii = np.array([s.aabb_radius for s in shapes])
    assert (radii > 0).all() and np.isfinite(radii).all()
    ii, jj = np.array(pairs).T
    min_self = min_table = np.inf
    for k, frame in enumerate(poses):
        t = frame[owners]
        world = [coal.Transform3s(m[:3, :3], m[:3, 3]) for m in t]
        xyz = (t[:, :3, :3] @ centre[..., None]).squeeze(-1) + t[:, :3, 3]
        active = np.linalg.norm(xyz[ii] - xyz[jj], axis=1) < radii[ii] + radii[jj] + min_self
        for i, j in zip(ii[active], jj[active], strict=True):
            d = gap(shapes[i], world[i], shapes[j], world[j])
            if d < min_self:
                min_self, collision = d, (k, bodies[i], bodies[j])
        for i, s in enumerate(shapes):
            d = gap(s, world[i], top, board)
            if d < min_table:
                min_table, closest = d, (k, bodies[i])
    print("Min clearance (m)", min_self, collision, min_table, closest)
    assert min_self > 0 and min_table > 0
    return {
        "self_pairs": len(pairs), "shapes": len(shapes),
        "self_clearance_m": min_self, "self_minimum": collision,
        "table_clearance_m": min_table, "table_minimum": closest,
    }


def reset_clearance(model, usd, frames, axes):
    """Stress the nominal 10% joint reset range with the highest default table."""
    low, high = axes["limits"].T
    start = axes["start"][0]
    rng = np.random.default_rng(26)
    samples = 0.9 * start + 0.1 * rng.uniform(low, high, size=(2000, 27))
    q = pin.neutral(model)
    indices = [model.joints[model.getJointId(n)].idx_q for n in axes["joints"]]
    data = model.createData()
    ids = [model.getFrameId(name) for name in frames]
    base = transforms(axes["bodies"][0, list(axes["body_names"]).index("base_link")])
    poses = []
    for sample in samples:
        q[indices] = sample
        pin.framesForwardKinematics(model, data, q)
        poses.append(base @ np.stack([data.oMf[i].homogeneous for i in ids]))
    return clearance(usd, frames, poses, np.array([0, 0, 0.39, 0, 0, 0, 1]))


def stability(data, mount):
    tool = transforms(data["tool"])
    relative = np.linalg.inv(mount) @ tool
    n = data["normal"]
    z = data["tool"][:, 2]
    hold = data["phase"] == "hold"
    clear = ((data["phase"] == "lift") & (z > z[29] + 0.002)) | hold
    assert np.array_equal(np.flatnonzero(clear), np.arange(np.flatnonzero(clear)[0], np.flatnonzero(clear)[-1] + 1))
    assert np.max(np.abs(n[clear, 0])) == 0
    tip_forces = {}
    for finger in ["thumb", "index_finger", "middle_finger", "ring_finger", "pinky"]:
        paths = [p.rsplit("/", 1)[-1] for p in data["contacts"]]
        magnitude = np.linalg.norm(n[clear, paths.index(f"l_{finger}_distal")], axis=1)
        if finger != "pinky":
            assert magnitude.min() > 0.1
        tip_forces[finger] = [float(magnitude.min()), float(magnitude.max())]
    report = {
        "mass_kg": float(data["mass"]), "initial_vz_m_s": float(data["tool_velocity"][0, 2]),
        "table_support_N": float(n[29, 0, 2]), "support_after_release_N": float(n[-1, 0, 2]),
        "first_clear_sample": int(np.flatnonzero(clear)[0]), "last_hold_sample": int(np.flatnonzero(hold)[-1]),
        "min_lift_m": float(z[hold].min() - z[29]), "hold_height_range_m": float(np.ptp(z[hold])),
        "finger_normal_ranges_N": tip_forces,
        "mean_hold_force_N": (n + data["friction"])[hold].sum(axis=1).mean(axis=0).tolist(),
        "max_abs_action": float(np.abs(data["action"]).max()),
    }
    for name, mask in [("clear", clear), ("hold", hold)]:
        r = relative[mask]
        dx = np.linalg.norm(r[:, :3, 3] - r[0, :3, 3], axis=1)
        angle = Rotation.from_matrix(r[0, :3, :3].T @ r[:, :3, :3]).magnitude()
        assert dx.max() < 0.002 and angle.max() < 0.05
        report[f"{name}_relative_translation_m"] = float(dx.max())
        report[f"{name}_relative_rotation_rad"] = float(angle.max())
    print("Stability", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset", type=Path, required=True)
    parser.add_argument("--urdf", type=Path, required=True)
    parser.add_argument("--axes", type=Path, required=True)
    parser.add_argument("--trial", type=Path, action="append", required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    metadata = args.asset.with_name("model.json")
    description = json.loads(metadata.read_text())
    model = pin.buildModelFromUrdf(str(args.urdf))
    paths = [args.asset, metadata, args.urdf, args.axes / "axes.npz", args.axes / "finger-contact.npz"]
    def digest(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()
    assert description["sources"]["urdf"] == digest(args.urdf)
    with np.load(args.axes / "axes.npz") as axes:
        axis, _ = fk(model, description, axes)
        reference = axes["start"][0]
        axis["random_resets"] = reset_clearance(model, args.asset, description["frames"], axes)
    with np.load(args.axes / "finger-contact.npz") as collision:
        contact = np.linalg.norm(collision["normal"], axis=1)
        assert contact[:10].max() == 0 and contact[60:80].min() > 0.05 and contact[-10:].max() == 0
        axis["peak_self_force_N"] = float(contact.max())
    report = {"pinocchio": pin.__version__, "coal": coal.__version__, "axes": axis}
    for trial in args.trial:
        tool, = trial.glob("*.urdf")
        paths.extend([tool, trial / "replay.npz"])
        with np.load(trial / "replay.npz") as archive:
            data = dict(archive)
        assert all(np.isfinite(x).all() for x in data.values() if x.dtype.kind == "f")
        np.testing.assert_allclose(data["gravity"], [0, 0, -9.81])
        np.testing.assert_allclose(data["start"], reference, atol=1e-6)
        np.testing.assert_allclose(data["tool_materials"][:, :2], 0.5)
        np.testing.assert_allclose(data["table_materials"][:, :2], 0.5)
        assert np.count_nonzero(data["robot_materials"][:, 0] == 1.5) == 10
        values, poses = fk(model, description, data)
        frames = description["frames"]
        values.update(clearance(args.asset, frames, poses, data["table"]))
        values.update(stability(data, poses[:, list(frames).index("l_mount")]))
        report[tool.stem] = values
    report["sha256"] = {f"{p.parent.name}/{p.name}": digest(p) for p in paths}
    with args.report.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
