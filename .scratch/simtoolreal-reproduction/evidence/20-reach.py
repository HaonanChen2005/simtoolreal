"""Read-only #20 geometry audit. Standalone OpenUSD and numpy, no simulator."""

import argparse
import csv
import gzip
import hashlib
import json
import runpy
import xml.etree.ElementTree as ET
from pathlib import Path

import coal
import numpy as np
import yaml
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation as R

replay = runpy.run_path(str(Path(__file__).with_name("20-reach-frames.py")))
home = Path.home()
root = home / "Desktop/simtoolreal-integration"
out = root / "outputs/spec-tickets"
broot = home / "Desktop/simtoolreal/outputs/reproduction"

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--campaign",
    nargs="+",
    type=Path,
    required=True,
    help="Checkpoint campaign reports, oldest first",
)
parser.add_argument("--output", type=Path, required=True, help="New per-task CSV file")
parser.add_argument(
    "--legacy",
    action="store_true",
    help="Read only the two historical runs without terminal poses",
)
parser.add_argument(
    "--audit-dir",
    type=Path,
    default=Path(__file__).parent,
    help="Directory of independent 20-eNNNNNN-v2.json CPU audits",
)
parser.add_argument("--panel", type=Path, help="New PNG comparing the measured campaigns")
args = parser.parse_args()
if args.panel and args.panel.exists():
    raise FileExistsError(args.panel)
if not __debug__:
    raise RuntimeError("Run without -O for geometry and provenance checks")
if args.output.exists():
    raise FileExistsError(args.output)
plans = [json.loads(p.with_name("plan.json").read_text()) for p in args.campaign]
reports = [json.loads(p.read_text()) for p in args.campaign]
if args.legacy:
    assert [p["run_id"] for p in plans] == ["e000010", "e000016"]
elif not all(plan.get("evaluator") for plan in plans):
    parser.error("Terminal frames required. Use --legacy for the two original reports only.")

for plan, path in zip(plans, args.campaign, strict=True):
    name = f"e{plan['policy']['epoch']:06d}" + ("" if args.legacy else "-v2")
    audit_path = args.audit_dir / f"20-{name}.json"
    if not audit_path.is_file() or plan["run_id"] != name:
        parser.error(f"Expected the corresponding CPU audit at {audit_path}")
    proof = json.loads(audit_path.read_text())
    assert proof["run_id"] == name and proof["epoch_log"] == plan["policy"]["training"]["epoch"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == proof["sha256"]["campaign"]
    assert hashlib.sha256(path.with_name("plan.json").read_bytes()).hexdigest() == proof["sha256"]["plan"]
    if not args.legacy:
        assert proof["terminal_poses_verified"] is True
        assert (
            proof["evaluation_commit"] == plan["evaluator"]["git_commit"] == "cbf260fa142afd413ba2cb061117c176632318dc"
        )
        assert not plan["evaluator"]["local_changes"]


def checked(entry):
    p = Path(entry["path"]) if "path" in entry else broot / entry["work_path"]
    with p.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == entry["sha256"], p
    return p


def load(entry):
    return json.loads(checked(entry).read_text())


def norm(x):
    return np.linalg.norm(x, axis=-1)


def vec(x):
    return np.fromstring(x, sep=" ")


def apply(T, point):
    return T[0] @ np.array(point) + T[1]


def rot(q):
    return R.from_quat(q).as_matrix()


def mat(z):
    return np.swapaxes(z, -1, -2)


inputs = plans[0]["inputs"]
setting = yaml.safe_load(checked(inputs["config"]).read_text())["env"]
epochs = [plan["policy"]["epoch"] for plan in plans]
assert epochs == sorted(set(epochs)), "Use increasing epochs. The first supplies the step 60 analysis."
for plan, report in zip(plans, reports, strict=True):
    assert plan["scope"] == report["scope"] == "checkpoint"
    assert plan["trial_seeds"] == [42] and plan["policy"]["group_id"] == 0
    assert report["campaign"]["run_id"] == plan["run_id"] and report["overall"]["measured"] == 24
    assert plan.get("evaluator") == plans[0].get("evaluator")
    assert yaml.safe_load(checked(plan["inputs"]["config"]).read_text())["env"] == setting
    for key in ("dataset", "m6s_usd", "model"):
        assert inputs[key]["sha256"] == plan["inputs"][key]["sha256"]
    print(
        plan["run_id"],
        "config",
        plan["inputs"]["config"]["sha256"],
        "checkpoint",
        plan["inputs"]["checkpoint"]["sha256"],
    )
print(
    "evaluator",
    reports[0]["campaign"].get("git_commit", "historical, missing terminal poses"),
)
ds = load(inputs["dataset"])
assert ds["dataset_version"] == "b20-v1" and len(ds["tasks"]) == 24
assert inputs["dataset"]["sha256"] == "83907479f7239bdb9c16ebb61a0849fccf300b233e05d0b07666291e8cb99e92"
for plan in plans:
    assert set(plan["tasks"]) == set(ds["tasks"])
model = load(inputs["model"])
conf = setting
reset = conf["reset"]
lo, hi = np.array(reset["target_volume_mins"]), np.array(reset["target_volume_maxs"])
dz = reset["table_reset_z_range"]
assert reset["move_goals_with_table"] and reset["target_volume_region_scale"] == 1
print("nominal", lo, hi, "z jitter", dz)
print(
    "fixed reward size",
    conf["reward"]["fixed_size"],
    "scale",
    conf["reward"]["keypoint_scale"],
)
print(
    "object reset XYZ half-width",
    *[reset["reset_position_noise_" + ax] for ax in "xyz"],
)
urdf = ET.parse(
    checked(
        {
            "path": home / "tianji-wuji-ik/models/derived/full/tianji_dual_wuji.urdf",
            "sha256": model["sources"]["urdf"],
        }
    )
)
asset_sha = json.loads(Path(__file__).with_name("13-audit.json").read_text())["sha256"]
m = np.load(
    checked(
        {
            "path": out / "13/validated/eraser/replay.npz",
            "sha256": asset_sha["eraser/replay.npz"],
        }
    )
)
names = list(m["joints"])
base = (
    R.from_euler("z", -80.5, degrees=True).as_matrix(),
    np.array([-0.102785696, 0.747333257, 0]),
)
joints = {}
for j in urdf.findall("joint"):
    if j.get("name") not in names and j.get("type") != "fixed":
        continue
    x = j.find("origin")
    a = vec(j.find("axis").get("xyz")) if j.get("name") in names else None
    joints[j.find("child").get("link")] = (
        j.find("parent").get("link"),
        vec(x.get("xyz")),
        R.from_euler("xyz", vec(x.get("rpy"))).as_matrix(),
        a,
        j.get("name"),
    )


def fk(q):
    data = {"base_link": base}

    def T(link):
        if link not in data:
            parent, p, r, a, name = joints[link]
            A = T(parent)
            if a is not None:
                r = r @ R.from_rotvec(q[:, names.index(name), None] * a).as_matrix()
            data[link] = (A[0] @ r, apply(A, p))
        return data[link]

    return T


T0 = fk(m["start"][None])
shoulder = T0("Link1_L")[1]
grip = [0.006, -0.085, -0.103]
print(
    "shoulder",
    shoulder,
    "wrist",
    T0("Link7_L")[1],
    "grip reference",
    apply(T0("l_mount"), grip),
)
np.testing.assert_allclose(T0("Link7_L")[1][0], [0.069237, 0.240430, 0.929019], atol=1e-6)
np.testing.assert_allclose(apply(T0("l_mount"), grip)[0], [0.09, 0.08, 0.764], atol=2e-6)
T = fk(m["joint"])
err = max(norm(T(name)[1] - m["bodies"][:, i, :3]).max() for i, name in enumerate(m["body_names"]))
assert err < 3e-6
print("#13 known pose FK max error m", err, "N", len(m["joint"]))


def wrist_distance(x):
    return float(norm(x - T0("Link7_L")[1])[0])


# Group fixed links exactly. Joint 3 rotates about its own z. Bound the
# radial component of the upper arm in its pre-rotation axes.
p3, r3, a3 = joints["Link3_L"][1:4]
p4, p5 = (joints["Link" + str(i) + "_L"][1] for i in (4, 5))
assert all(norm(joints[f"Link{i}_L"][1]) == 0 for i in (2, 6, 7)) and np.array_equal(a3, [0, 0, 1])
u = r3.T @ p3
r7 = np.hypot(norm(u[:2]) + norm(p4[:2]), u[2] + p4[2]) + norm(p5)
ref = r7 + wrist_distance(apply(T0("l_mount"), grip))
print("wrist and #13 grip-reference upper radii", r7, ref)


def radius(link, points):
    animated = []
    while link != "Link7_L":
        parent, _p, _r, a, _name = joints[link]
        if a is not None:
            animated.append(link)
        link = parent
    assert animated
    return (
        r7 + wrist_distance(T0(animated[-1])[1]) + sum(norm(joints[x][1]) for x in animated[:-1]) + norm(points).max()
    )


stage = Usd.Stage.Open(str(checked(inputs["m6s_usd"])))
usdframes = {v["usd_path"]: k for k, v in model["frames"].items()}
hulls = []
radii = {}
for p in stage.Traverse():
    if not p.HasAPI(UsdPhysics.CollisionAPI):
        continue
    link = usdframes[str(p.GetPath().GetParentPath().GetParentPath())]
    if not (link.startswith("l_") or link.endswith("_L")):
        continue
    assert not UsdGeom.Xformable(p).GetOrderedXformOps()
    v = np.array(UsdGeom.Mesh(p).GetPointsAttr().Get(), float)
    hulls.append((link, v))
    if link.startswith("l_") and link not in ("l_mount", "l_wrist"):
        if link.endswith("_sensor_frame"):
            assert np.array_equal(joints[link][1], np.zeros(3)) and np.allclose(joints[link][2], np.eye(3))
        finger = link.split("_")[1]
        radii[finger] = max(radii.get(finger, 0.0), radius(link, v))
print("moving collision hulls", len(hulls), "fingers", radii)


def pose(pose7):
    return rot(pose7[:, 3:]), pose7[:, :3]


def project_z(transform, points):
    A, p = transform
    return A[:, 2, :] @ points.T + p[..., 2, None]


def kp(transform, width):
    signs = np.array([[1, 1, 1], [1, 1, -1], [-1, -1, 1], [-1, -1, -1]])
    return (signs * width * 0.75) @ mat(transform[0]) + transform[1][:, None]


def boxdist(g, entry):
    p = R.from_quat(g[:, 3:]).inv().apply(shoulder - g[:, :3])
    d = (p - entry["box_center_H_m"]) @ np.array(entry["box_axes_H"])
    return norm(np.maximum(0, abs(d) - np.array(entry["box_size_m"]) / 2))


def outside(g, shift=0):
    z = np.array([0, 0, shift])
    return (g[:, :3] < lo - z) | (g[:, :3] > hi + z)


rows = []
tasks = []
originals = []
first = []
ofirst = []
starts = []
traj = []
after60 = []
for k, d in ds["tasks"].items():
    b = load(d["files"]["trajectory"])
    assert (b["frame"], b["quaternion_order"], b["position_unit"], b["tool_frame"]) == (
        "world",
        "xyzw",
        "m",
        "H",
    )
    official = load(d["files"]["official_trajectory"])
    g = np.array(b["goals"])
    og = np.array(official["goals"])
    assert g.shape == (d["goal_count"], 7) and og.shape == (d["official_goal_count"], 7)
    first.append(g[0])
    ofirst.append(og[0])
    starts.append(b["start_pose"])
    tasks.append(g)
    originals.append(og)
    delta = norm(np.diff(g[:, :3], axis=0))
    r = R.from_quat(g[:, 3:])
    angle = (r[1:] * r[:-1].inv()).magnitude() * 180 / np.pi
    traj.append([len(delta), (delta > 0.1).sum(), (angle > 90).sum(), delta.max(), angle.max()])
    ori = R.from_quat(og[:, 3:])
    old_angle = (ori[1:] * ori[:-1].inv()).magnitude() * 180 / np.pi
    ax = r.as_matrix()[:, :, 0]
    long_axis = np.rad2deg(np.arccos(np.clip((ax[1:] * ax[:-1]).sum(1), -1, 1)))
    rad = norm(g[:, :3] - shoulder)
    bd = boxdist(g, d)

    def ids(b):
        return " ".join(str(x + 1) for x in np.flatnonzero(b))

    if (angle > 90).any():
        print(
            k,
            "jumps over 90 degrees",
            sum(angle > 90),
            "max long-axis change on jumps",
            long_axis[angle > 90].max(),
        )

    print(
        k,
        "#",
        len(g),
        "outside",
        outside(g).any(1).sum(),
        "over reference",
        sum(rad > ref),
        "over thumb box",
        sum(bd > radii["thumb"]),
        "max r and box",
        rad.max().round(5),
        bd.max().round(5),
    )
    rows.append(
        {
            "task": k,
            "K": len(g),
            "ref_over_ids": ids(rad > ref),
            "ref_over15_ids": ids(rad > ref + 0.015),
            "thumb_exact_box_over_ids": ids(bd > radii["thumb"]),
            "n_b_angle90": sum(angle > 90),
            "n_official_angle90": sum(old_angle > 90),
            "max_b_angle_deg": angle.max(),
            "max_official_angle_deg": old_angle.max(),
            "start_x": b["start_pose"][0],
            "start_y": b["start_pose"][1],
            "start_z": b["start_pose"][2],
            "goal1_z": g[0, 2],
            "min_z": g[:, 2].min(),
            "min_y": g[:, 1].min(),
            "y_out": outside(g)[:, 1].sum(),
            "z_out": outside(g)[:, 2].sum(),
            "nominal_out": outside(g).any(1).sum(),
            "jitter_out": outside(g, dz).any(1).sum(),
            "max_shoulder_to_origin": rad.max(),
            "over_ref": (rad > ref).sum(),
            "max_shoulder_to_nearest_box": bd.max(),
            "beyond_thumb_box": (bd > radii["thumb"]).sum(),
        }
    )
for label, G, F in (("B", tasks, first), ("official", originals, ofirst)):
    g = np.vstack(G)
    f = np.array(F)
    print(
        label,
        len(g),
        "ranges",
        g[:, :3].min(0),
        g[:, :3].max(0),
        "first z",
        f[:, 2].min(),
        f[:, 2].max(),
    )
    for shift in [0, dz]:
        mm = outside(g, shift)
        print(
            "dz",
            shift,
            "axis counts",
            mm.sum(0),
            "union",
            mm.any(1).sum(),
            "first",
            outside(f, shift).any(1).sum(),
        )
    print(
        "distance ranges",
        norm(g[:, :3] - shoulder).min(),
        norm(g[:, :3] - shoulder).max(),
        "first",
        norm(f[:, :3] - shoulder).min(),
        norm(f[:, :3] - shoulder).max(),
    )
    print(
        "beyond #13 reference",
        sum(norm(g[:, :3] - shoulder) > ref),
        "beyond +15mm",
        sum(norm(g[:, :3] - shoulder) > ref + 0.015),
    )
print(
    "B steps n, >100mm, >90deg, max m, max deg",
    np.sum(traj, axis=0)[:3],
    np.max(traj, axis=0)[3:],
)
print("B starts out of XY reset", sum((abs(np.array(starts)[:, :2]) > 0.1).any(1)))
print(
    "B first relative z",
    np.min(np.array(first)[:, 2] - np.array([v["table_z_world_m"] for v in ds["tasks"].values()])),
    np.max(np.array(first)[:, 2] - np.array([v["table_z_world_m"] for v in ds["tasks"].values()])),
)
print(
    "B box offset min/max",
    min(norm(d["box_center_H_m"]) for d in ds["tasks"].values()),
    max(norm(d["box_center_H_m"]) for d in ds["tasks"].values()),
)
print(
    "B max start shoulder distance before 30mm offset",
    norm(np.array(starts)[:, :3] - shoulder).max(),
)


def vertices(inputs, reset):
    xml = ET.parse(checked(inputs["object_urdf"]))
    parts = []
    collisions = xml.findall(".//collision")
    assert len(collisions) == len(inputs["collision_meshes"]) == reset["collision_shapes"]
    for item, node in zip(inputs["collision_meshes"], collisions, strict=True):
        assert all(norm(vec(node.find("origin").get(axis))) == 0 for axis in ("xyz", "rpy"))
        mesh = node.find("geometry/mesh")
        assert np.array_equal(vec(mesh.get("scale")), np.ones(3))
        file = checked(item)
        assert file == (Path(inputs["object_urdf"]["path"]).parent / mesh.get("filename")).resolve()
        v = np.array([vec(line[2:])[:3] for line in file.read_text().splitlines() if line.startswith("v ")])
        parts.append(v)
    calc = np.array([[v.min(0), v.max(0)] for v in parts])
    np.testing.assert_allclose(calc, reset["tool_geometry"]["collision_bounds_m"], atol=1e-6)
    return parts


palm = np.array([-0.005244264379, -0.011949740948, -0.037491810275])
p0 = [0.000000475440, -0.007279777896, -0.015413288726]
pads = {
    "index_finger": p0,
    "middle_finger": p0,
    "ring_finger": p0,
    "thumb": [0.000000563450, -0.009594284832, -0.017434475478],
    "pinky": [0.000000475440, -0.006939190317, -0.015438203467],
}


def audit(i, plan, report):
    row = rows[i]
    task = row["task"]
    d = ds["tasks"][task]
    source = plan["tasks"][task]["path"]
    raw = load({"path": source, "sha256": report["sources"][source]})
    e = raw["inputs"]
    (r,) = raw["resets"]
    g = tasks[i]
    assert e["dataset"] == inputs["dataset"] and e["trajectory"]["sha256"] == d["files"]["trajectory"]["sha256"]
    assert e["model"] == inputs["model"] and e["m6s_usd"] == inputs["m6s_usd"]
    assert r["robot_joint_names"] == names and (
        e["frame"],
        e["position_unit"],
        e["quaternion_order"],
    ) == ("world", "m", "xyzw")
    np.testing.assert_allclose(r["robot_base_pose"][:3], base[1], atol=2e-7)
    np.testing.assert_allclose(rot(r["robot_base_pose"][3:]), base[0], atol=2e-7)
    np.testing.assert_allclose(r["table_pose"], [0, 0, 0.38, 0, 0, 0, 1], atol=1e-6)
    np.testing.assert_allclose(r["start_pose"], np.array(starts[i]) + [0, 0, 0.03, 0, 0, 0, 0], atol=1e-6)
    np.testing.assert_allclose(r["first_goal"], g[0], atol=1e-6)
    assert checked(e["grasp_box"]) == checked(d["files"]["grasp_box"])
    box = load(e["grasp_box"])
    scale = np.array(d["box_size_m"])
    np.testing.assert_allclose(scale, box["size_m"])
    np.testing.assert_allclose(scale, np.array(r["policy_scale"]) * 0.04, atol=1e-7)
    parts = vertices(e, r)
    mesh = np.vstack(parts)
    with gzip.open(checked(raw["run"]["motion"]), "rt") as f:
        frames = [json.loads(line) for line in f]
    decisions = frames
    (trial,) = raw["trials"]
    frames, score_err = replay["scored_frames"](decisions, trial, g, legacy=args.legacy)
    n = len(decisions)

    def field(name):
        return np.array([frame[name] for frame in frames])

    assert np.array_equal(field("step"), np.arange(len(frames)))
    obj = field("object_pose")
    q = field("q_rad")
    actor = np.array([f["actor"] for f in decisions])
    assert actor.shape == (n, 134) and q.shape == (len(frames), 27)
    T = fk(q)
    o = pose(obj)
    palm_fk = apply(T("l_wrist"), palm)
    pad_fk = np.stack(
        [apply(T("l_" + label + "_tip_sensor_frame"), pt) for label, pt in pads.items()],
        axis=1,
    )
    tip_fk = np.stack([T("l_" + label + "_tip")[1] for label in pads], axis=1)
    hand_err = max(
        norm(palm_fk[:n] - actor[:, 81:84]).max(),
        norm(pad_fk[:n] - actor[:, 92:107].reshape(-1, 5, 3) - actor[:, None, 81:84]).max(),
    )
    # Action input and scoring can refer to consecutive goals on a transition.
    obs_goal = pose(g[np.array([f["action_goal_index"] for f in decisions]) - 1])
    points = kp(o, scale)[:n]
    kp_err = max(
        abs(points - actor[:, None, 81:84] - actor[:, 107:119].reshape(-1, 4, 3)).max(),
        abs(points - kp(obs_goal, scale) - actor[:, 119:131].reshape(-1, 4, 3)).max(),
    )
    distance = field("distance_m")
    assert max(hand_err, kp_err, score_err) < 1e-5, (task, hand_err, kp_err, score_err)
    hand_z = np.minimum.reduce([project_z(T(link), v).min(1) for link, v in hulls])
    gap = hand_z - project_z(o, mesh).max(1)

    def transforms(link):
        rotation, position = T(link)
        return np.broadcast_to(rotation, (len(q), 3, 3)), np.broadcast_to(position, (len(q), 3))

    surface = replay["nearest_hulls"](
        [(v, transforms(link)) for link, v in hulls], [(v, o) for v in parts], links=[link for link, _ in hulls]
    )
    surface.update(replay["approach"](pad_fk, obj[:, :3], r["start_pose"][2]))
    surface.update(replay["tool_motion"](obj[:, :3], project_z(o, mesh).min(1)))
    assert surface["surface_gap_after_m"] + 1e-6 >= gap[1:].min()
    assert surface["surface_gap0_m"] + 1e-6 >= gap[0]
    dk = norm(tip_fk - obj[:, None, :3])
    ref_world = apply(T("l_mount"), grip)
    # Replay wrist and hand directions. Step zero follows warmup, prior to the first action.
    return (
        obj,
        decisions[0],
        dict(
            **surface,
            n=len(gap),
            actions=n,
            terminal=int(not args.legacy),
            min_z_gap=gap.min(),
            argmin_z_gap=gap.argmin(),
            gap0=gap[0],
            gap_after=gap[1:].min(),
            gap_last=gap[-1],
            min_arm_hand_z=hand_z.min(),
            max_tool_z=project_z(o, mesh).max(),
            tip_mean0=dk[0].mean(),
            tip_meanbest=dk[1:].mean(1).min(),
            tip_meanend=dk[-1].mean(),
            ref_z_change=ref_world[-1, 2] - ref_world[0, 2],
            ref_z_min=ref_world[:, 2].min() - ref_world[0, 2],
            palm_z_change=palm_fk[-1, 2] - palm_fk[0, 2],
            palm_z_min=palm_fk[:, 2].min() - palm_fk[0, 2],
            arm_abs_change=abs(q[-1, :7] - q[0, :7]).max(),
            hand_err=hand_err,
            kp_err=kp_err,
            score_err=score_err,
            post_warmup_hits=sum(distance[1:] <= 0.015),
            warmup_hits=int(distance[0] <= 0.015),
        ),
    )


for i, row in enumerate(rows):
    for j, plan in enumerate(plans):
        obj, initial, stats = audit(i, plan, reports[j])
        if j == 0:
            baseline_object = obj
            baseline_decision = initial
            after60.append(obj[60, :3].copy())
        np.testing.assert_array_equal(initial["actor"], baseline_decision["actor"])
        stats.update(replay["compare_poses"](baseline_object, obj))
        stats["first_action_max_delta"] = abs(np.array(initial["action"]) - baseline_decision["action"]).max()
        row.update({plan["run_id"] + "_" + k: v for k, v in stats.items()})
print(
    "B >90 degrees vs official",
    sum(row["n_b_angle90"] for row in rows),
    sum(row["n_official_angle90"] for row in rows),
)
print("B max step 60 shoulder distance", norm(np.array(after60) - shoulder).max())
for plan in plans:
    print(plan["run_id"])
    for k in stats:
        values = [r[plan["run_id"] + "_" + k] for r in rows]
        v = np.array([x for x in values if x is not None])
        if len(v) < len(rows):
            print(k, "available", len(v))
            if not len(v):
                continue
        if k in (
            "n",
            "actions",
            "terminal",
            "same_object_frames",
            "paired_states",
            "warmup_hits",
            "post_warmup_hits",
        ):
            print(k, "sum", v.sum())
        else:
            print(k, "min, median, max", v.min(), np.median(v), v.max())

targets = np.vstack(
    [
        np.array(starts)[:, :3] + [0, 0, 0.03],
        np.array(first)[:, :3],
        np.vstack(tasks)[:, :3],
    ]
)
limits = np.array(
    [[float(urdf.find(f"joint[@name='{n}']/limit").get(x)) for x in ("lower", "upper")] for n in names[:7]]
)


def solve(seed, targets, down=None):
    q = np.broadcast_to(seed, (len(targets), 27)).astype(float).copy()
    for it in range(60):
        T = fk(q)
        point = apply(T("l_mount"), grip)
        err = targets - point
        if down is None and not (norm(err) > 1e-7).any():
            break
        J = np.stack(
            [np.cross(A[:, :, 2], point - p) for A, p in [T(f"Link{i}_L") for i in range(1, 8)]],
            axis=2,
        )
        if down is not None:
            direction_world = T("l_mount")[0] @ down
            axes = np.stack([T(f"Link{i}_L")[0][:, :, 2] for i in range(1, 8)], axis=1)
            orientation = np.cross(axes, direction_world[:, None, :])
            J = np.concatenate([J, 0.1 * mat(orientation)], axis=1)
            err = np.column_stack([err, 0.1 * (np.array([0.0, 0.0, -1.0]) - direction_world)])
        direction = mat(J) @ np.linalg.solve(J @ mat(J) + 0.0004 * np.eye(J.shape[1]), err[:, :, None])
        q[:, :7] = np.clip(q[:, :7] + np.clip(direction[:, :, 0], -0.1, 0.1), *limits.T)
    T = fk(q)
    return q, norm(apply(T("l_mount"), grip) - targets)


q, err = solve(m["start"], targets)
print("static IK reset,first goals max residual (m)", err[:24].max(), err[24:48].max())
print(
    "B all goals with residual < 0.1 mm",
    sum(err[48:] < 1e-4),
    "not witnessed",
    sum(err[48:] >= 1e-4),
)
print(
    "B within radius and residual <0.1mm",
    sum((err[48:] < 1e-4) & (norm(targets[48:] - shoulder) <= ref)),
    sum(norm(targets[48:] - shoulder) <= ref),
)
print("max error in radius", err[norm(targets - shoulder) <= ref].max())
print("max delta per joint", np.max(abs(q[:48, :7] - m["start"][:7]), axis=0))
print(
    "minimum table top z margin (m)",
    np.min([project_z(fk(q[:48])(link), v).min() for link, v in hulls]) - 0.53,
)
# Self and table separation of the static witnesses. Exclusions as in #13.
table = ET.parse(
    checked(json.loads(Path(next(iter(plans[0]["tasks"].values()))["path"]).read_text())["inputs"]["table_urdf"])
)
board = coal.Box(*vec(table.find(".//collision/geometry/box").get("size")))


def static_checks(q):
    T = fk(q)
    suppress = set()
    owners = []
    shapes = []
    Rw = []
    pw = []
    for p in stage.Traverse():
        if p.IsA(UsdPhysics.RevoluteJoint):
            joint = UsdPhysics.RevoluteJoint(p)
            suppress.add(
                frozenset(
                    [
                        joint.GetBody0Rel().GetTargets()[0].name,
                        joint.GetBody1Rel().GetTargets()[0].name,
                    ]
                )
            )
        if p.HasAPI(UsdPhysics.FilteredPairsAPI):
            for other in UsdPhysics.FilteredPairsAPI(p).GetFilteredPairsRel().GetTargets():
                suppress.add(frozenset([p.GetName(), other.name]))
        if not p.HasAPI(UsdPhysics.CollisionAPI):
            continue
        f = model["frames"][usdframes[str(p.GetPath().GetParentPath().GetParentPath())]]
        owners.append(f["body"])
        points = coal.StdVec_Vec3s()
        for pt in np.array(UsdGeom.Mesh(p).GetPointsAttr().Get(), float):
            points.append(pt)
        shape = coal.Convex.convexHull(points, True, "Qt")
        shape.computeLocalAABB()
        shapes.append(shape)
        offset = np.array(f["body_from_frame"])
        a, b = T(f["body"])
        Rw.append(np.broadcast_to(a @ offset[:3, :3], (len(q), 3, 3)))
        pw.append(np.broadcast_to(a @ offset[:3, 3] + b, (len(q), 3)))
    pair = np.array(
        [
            (i, j)
            for i, l in enumerate(owners)
            for j, r in enumerate(owners[:i])
            if l != r and frozenset([l, r]) not in suppress
        ]
    )
    assert len(owners) == 125 and len(pair) == 5047
    ii, jj = pair.T
    Rw = np.stack(Rw, 1)
    pw = np.stack(pw, 1)
    centres = (Rw @ np.array([s.aabb_center for s in shapes])[:, :, None])[..., 0] + pw
    rad = np.array([s.aabb_radius for s in shapes])
    gaps = np.full((len(q), 2), 0.01)
    request = coal.DistanceRequest()
    request.enable_signed_distance = True
    result = coal.DistanceResult()
    tb = coal.Transform3s(np.eye(3), np.array([0.0, 0.0, 0.38]))
    for k, xyz in enumerate(centres):
        active = np.flatnonzero(norm(xyz[ii] - xyz[jj]) < rad[ii] + rad[jj] + 0.01)

        def xf(i, k=k):
            return coal.Transform3s(Rw[k, i], pw[k, i])

        for i, j in pair[active]:
            result.clear()
            gaps[k, 0] = min(
                gaps[k, 0],
                coal.distance(shapes[i], xf(i), shapes[j], xf(j), request, result),
            )
        for i in np.flatnonzero(xyz[:, 2] - rad < 0.54):
            result.clear()
            gaps[k, 1] = min(gaps[k, 1], coal.distance(shapes[i], xf(i), board, tb, request, result))
    return gaps


q60, e60 = solve(m["start"], np.array(after60))
print(f"E{epochs[0]} step 60 position residuals max", e60.max())
goal_end = len(q)
q = np.vstack([q, q60])
err = np.r_[err, e60]
assert np.all(q[:, :7] >= limits[:, 0]) and np.all(q[:, :7] <= limits[:, 1])
valid = err < 1e-4
clear = np.zeros((len(q), 2))
clear[valid] = static_checks(q[valid])
ok = valid & (clear > 0).all(axis=1)
for title, sl in [
    ("resets", slice(24)),
    ("first", slice(24, 48)),
    ("goals", slice(48, goal_end)),
    (f"e{epochs[0]} step 60", slice(goal_end, None)),
]:
    print(
        title,
        "solutions",
        valid[sl].sum(),
        "clear",
        ok[sl].sum(),
        "min self/table (m) capped at 0.01",
        clear[sl][valid[sl]].min(0),
    )
assert np.array_equal(valid[:goal_end], ok[:goal_end])
# Alternate wrist orientations for the same sampled origins, with all fingers fixed.
candidates = [q60]
for x in (-0.5, 0, 0.5):
    for y in (-0.6, 0, 0.6):
        for z in (-0.7, 0, 0.7):
            seed = m["start"].copy()
            seed[4:7] = np.clip(seed[4:7] + [x, y, z], *limits[4:7].T)
            guess, residual = solve(seed, np.array(after60))
            guess[residual > 1e-4] = q60[residual > 1e-4]
            candidates.append(guess)
qc = np.vstack(candidates)
gc = static_checks(qc).reshape(len(candidates), 24, 2)
best_idx = gc.min(2).argmax(0)
good = gc[best_idx, np.arange(24)]
print(
    "Step 60, alternate seeds, static witnesses",
    sum(good.min(1) > 0),
    "min self/table@10mm",
    good.min(0),
)
print("unresolved samples", [rows[i]["task"] for i in np.where(good.min(1) <= 0)[0]])
assert ok[:48].all() and ok[48:goal_end].sum() == 933

# At the recorded step 60 origins, the reference must leave room for each
# hand vertex inside the tabletop footprint. Test a conservative subset that
# cannot overhang, regardless of orientation. Keep the #13 reset finger angles.
size = vec(table.find(".//collision/geometry/box").get("size"))
np.testing.assert_allclose(size, [0.475, 0.4, 0.3])
hand_vertices = []
for link, vertices_local in hulls:
    if link.startswith("l_"):
        axes, position = T0(link)
        hand_vertices.append(vertices_local @ axes[0].T + position[0] - apply(T0("l_mount"), grip)[0])
relative = np.vstack(hand_vertices)
print("Fixed-finger support radius, infinite plane (m)", replay["hand_envelope"](relative))
excluded = []
for i, point in enumerate(after60):
    height = point[2] - 0.53
    support = replay["contained_support"](relative, point, size)
    witness = good[i].min() > 0
    if support > height + 1e-4:
        assert not witness
        excluded.append(rows[i]["task"])
    rows[i].update(
        step60_height_m=height, step60_support_m=support, step60_wrist_grid="clear" if witness else "unresolved"
    )
print("Step 60 excluded by fixed-finger table bound", excluded)

# Try to align the closest support plane to the table without changing fingers.
down = T0("l_mount")[0][0].T @ replay["closest_face"](relative)
aligned, residual = solve(m["start"], np.array(after60), down)
position = qc.reshape(len(candidates), 24, 27)[best_idx, np.arange(24)]
replace = (good.min(1) <= 0) & (residual < 1e-4)
position[replace] = aligned[replace]
margin = static_checks(position)
error = norm(apply(fk(position)("l_mount"), grip) - np.array(after60))
assert np.all(position[:, :7] >= limits[:, 0]) and np.all(position[:, :7] <= limits[:, 1])
assert np.all(error < 1e-4)
for i, row in enumerate(rows):
    witness = margin[i].min() > 0
    if row["task"] in excluded:
        assert not witness
        label = "excluded"
    else:
        label = "clear" if witness else "unresolved"
    row.update(
        step60_fixed_fingers=label, step60_self_m=margin[i, 0], step60_table_m=margin[i, 1], step60_error_m=error[i]
    )
print("Step 60 fixed fingers, after aligning closest face", sum(margin.min(1) > 0))
print("Step 60 still unresolved", [r["task"] for r in rows if r["step60_fixed_fingers"] == "unresolved"])

with args.output.open("x", newline="") as fp:
    writer = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)

if args.panel:
    panel = runpy.run_path(str(Path(__file__).with_name("20-reach-panel.py")))
    panel["draw_panel"](rows, plans, reports[-1], args.panel)
