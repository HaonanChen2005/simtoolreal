"""Reconstruct the table, self and tool clearances independently of the PhysX solve."""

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


def checked(entry):
    path = Path(entry["path"])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"]
    return path


def hull(vertices):
    points = coal.StdVec_Vec3s()
    for vertex in vertices:
        points.append(vertex)
    convex = coal.Convex.convexHull(points, True, "Qt")
    convex.computeLocalAABB()
    return convex


def geometry(inputs):
    """Use authored vertices. This does not approximate PhysX cooking or its offsets."""
    stage = Usd.Stage.Open(str(checked(inputs["m6s_usd"])))
    model = json.loads(checked(inputs["model"]).read_text())
    frames = {v["usd_path"]: v for v in model["frames"].values()}
    shapes, owners, excluded = [], [], set()
    for p in stage.Traverse():
        if p.IsA(UsdPhysics.RevoluteJoint):
            j = UsdPhysics.RevoluteJoint(p)
            excluded.add(
                frozenset((j.GetBody0Rel().GetTargets()[0].name, j.GetBody1Rel().GetTargets()[0].name))
            )
        if p.HasAPI(UsdPhysics.FilteredPairsAPI):
            for target in UsdPhysics.FilteredPairsAPI(p).GetFilteredPairsRel().GetTargets():
                excluded.add(frozenset((p.GetName(), target.name)))
        if not p.HasAPI(UsdPhysics.CollisionAPI):
            continue
        frame = frames[str(p.GetPath().GetParentPath().GetParentPath())]
        assert not UsdGeom.Xformable(p).GetOrderedXformOps()
        points = np.array(UsdGeom.Mesh(p).GetPointsAttr().Get(), float)
        offset = np.array(frame["body_from_frame"])
        shapes.append(hull(points @ offset[:3, :3].T + offset[:3, 3]))
        owners.append(frame["body"])
    self_pairs = [
        (i, j)
        for i, a in enumerate(owners)
        for j, b in enumerate(owners[:i])
        if a != b and frozenset((a, b)) not in excluded
    ]
    assert len(shapes) == 125 and len(self_pairs) == 5047
    tool = ET.parse(checked(inputs["object_urdf"]))
    for c, entry in zip(tool.findall(".//collision"), inputs["collision_meshes"], strict=True):
        assert all(
            np.array_equal(np.fromstring(c.find("origin").get(k), sep=" "), np.zeros(3))
            for k in ("xyz", "rpy")
        )
        assert np.array_equal(np.fromstring(c.find("geometry/mesh").get("scale"), sep=" "), np.ones(3))
        points = [
            np.fromstring(s[2:], sep=" ")[:3]
            for s in checked(entry).read_text().splitlines()
            if s.startswith("v ")
        ]
        shapes.append(hull(points))
        owners.append("tool")
    box = ET.parse(checked(inputs["table_urdf"])).find(".//collision/geometry/box")
    shapes.append(coal.Box(*np.fromstring(box.attrib["size"], sep=" ")))
    shapes[-1].computeLocalAABB()
    owners.append("table")
    pairs = {
        "self": np.array(self_pairs).T,
        "tool": np.array([(i, j) for i in range(125) for j in range(125, len(owners) - 1)]).T,
        "table": np.array([(i, len(owners) - 1) for i in range(125)]).T,
    }
    return shapes, owners, pairs, model


def transforms(pose):
    result = np.broadcast_to(np.eye(4), (*pose.shape[:-1], 4, 4)).copy()
    result[..., :3, :3] = (
        Rotation.from_quat(pose[..., 3:].reshape(-1, 4)).as_matrix().reshape(*pose.shape[:-1], 3, 3)
    )
    result[..., :3, 3] = pose[..., :3]
    return result


def audit(folder, campaign, urdf):
    report = json.loads((folder / "report.json").read_text())
    raw = np.load(folder / "raw.npz")
    record = json.loads((campaign / report["task"] / "eval.json").read_text())
    shapes, owners, pairs, meta = geometry(record["inputs"])
    assert hashlib.sha256(urdf.read_bytes()).hexdigest() == meta["sources"]["urdf"]
    model = pin.buildModelFromUrdf(str(urdf))
    data = model.createData()
    base = transforms(np.array(record["reset"]["robot_base_pose"]))
    joint_idx = [model.joints[model.getJointId(k)].idx_q for k in raw["names"]]
    neutral = pin.neutral(model)
    body_idx = [model.getFrameId(k) for k in raw["body_names"]]
    body = transforms(raw["bodies"])
    assert len(body) == len(raw["target"])

    def forward(values):
        neutral[joint_idx] = values
        pin.framesForwardKinematics(model, data, neutral)
        return base @ np.stack([data.oMf[i].homogeneous for i in body_idx])

    measured = np.stack([forward(row) for row in raw["q"][: len(body)]])
    error = np.max(np.linalg.norm(measured[..., :3, 3] - body[..., :3, 3], axis=-1))
    assert error < 1e-5
    target = np.stack([forward(row) for row in raw["target"]])
    lookup = [*raw["body_names"], "tool", "table"]
    ids = [lookup.index(k) for k in owners]
    xyz = np.array([s.aabb_center for s in shapes])
    radii = np.array([s.aabb_radius for s in shapes])
    req = coal.DistanceRequest()
    req.enable_signed_distance = True
    dist = coal.DistanceResult()

    def minimum(poses, ii, jj):
        frame = poses[ids]
        world = (frame[:, :3, :3] @ xyz[..., None]).squeeze(-1) + frame[:, :3, 3]
        bound = np.linalg.norm(world[ii] - world[jj], axis=1) - radii[ii] - radii[jj]
        # Query all potentially overlapping hulls. Positive distances are not needed.
        best = (0.0, None, None)
        cache = {}
        for k in np.flatnonzero(bound < 0):
            i, j = ii[k], jj[k]
            for m in (i, j):
                if m not in cache:
                    cache[m] = coal.Transform3s(frame[m, :3, :3], frame[m, :3, 3])
            dist.clear()
            gap = coal.distance(shapes[i], cache[i], shapes[j], cache[j], req, dist)
            if gap < best[0]:
                best = (gap, owners[i], owners[j])
        return best

    n = len(body)
    table = transforms(raw["table"])
    tool = transforms(raw["tool"][:n])
    result = {"fk_position_error_m": float(error), "samples": n}
    for group, indices in pairs.items():
        rows = [minimum(np.concatenate([body[k], tool[k, None], table[None]]), *indices) for k in range(n)]
        worst = min(range(n), key=lambda i: rows[i][0])
        index = min(report["worst"][0], n - 1)
        result[group] = {
            "worst": [worst, *rows[worst]],
            "at_largest_measured_excess": [index, *rows[index]],
            "overlap_count": sum(row[0] < 0 for row in rows),
        }
    rows = [
        minimum(np.concatenate([target[k], tool[k, None], table[None]]), *pairs["table"]) for k in range(n)
    ]
    i = min(range(n), key=lambda k: rows[k][0])
    result["unconstrained_target_table"] = [i, *rows[i]]
    forces = np.linalg.norm(raw["normal"] + raw["friction"], axis=-1)
    assert (np.array([s.rsplit("/", 1)[-1] for s in raw["sensors"]]) == raw["body_names"]).all()
    assert np.array_equal(raw["sensors"], raw["filters"][2:])
    for name, block in [("table", slice(0, 1)), ("tool", slice(1, 2)), ("self", slice(2, None))]:
        values = forces[:, :, block]
        peak = np.unravel_index(values.argmax(), values.shape)
        result[name]["largest_pair_N"] = [
            int(peak[0]),
            float(values[peak]),
            raw["body_names"][peak[1]],
            raw["filters"][block][peak[2]].rsplit("/", 1)[-1],
        ]
        result[name]["max_pair_at_largest_measured_excess_N"] = float(values[index].max())
    print(folder, json.dumps(result, ensure_ascii=False))
    with (folder / "contact.json").open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--urdf", type=Path, required=True)
    parser.add_argument("folders", nargs="+", type=Path)
    args = parser.parse_args()
    for folder in args.folders:
        audit(folder, args.campaign, args.urdf)
