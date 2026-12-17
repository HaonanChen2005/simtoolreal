"""Convert the installed assembly to a fixed-base OpenUSD articulation."""

from __future__ import annotations

import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .drives import write_drives
from .geometry import write_geometry
from .inertia import write_inertia
from .transforms import urdf_origin, usd_quat

# Freeze the assembly, hand gains and the manifest for all vendor meshes from issue 10.
_URDF = "63502d28eba6992a30cd0b803784a74425598c9c31f167ae9c7402df331e3c18"
_MJCF = "9276aa40127671318ffd8b381cfb21f98d0758c960734bfd3067ac8f486cb4d8"
_MANIFEST = "7074553a91282b3d9d38409be3fab160775362bec60d9f737f961c78687db386"
_ADAPTER = "d0746a1420ac04880f99895478e84c65849856a37864e1a8b56272681b4b5fb0"


def _verify(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch for {path}, expected {expected}")


def _sources(urdf, hand_mjcf):
    _verify(urdf, _URDF)
    _verify(hand_mjcf, _MJCF)
    manifest = urdf.parents[2] / "source_manifest.json"
    _verify(manifest, _MANIFEST)
    hashes = {row["path"]: row["sha256"] for row in json.loads(manifest.read_text())["files"]}
    hashes["models/derived/full/adapter_left_mirror.stl"] = _ADAPTER
    robot = ET.parse(urdf)
    meshes = {}
    for name in sorted({node.get("filename") for node in robot.findall(".//mesh")}):
        path = (urdf.parent / name).resolve()
        digest = hashes[str(path.relative_to(urdf.parents[3]))]
        _verify(path, digest)
        meshes[name] = digest
    return robot, {"urdf": _URDF, "mjcf": _MJCF, "manifest": _MANIFEST, "meshes": meshes}


def _place(xform, pose):
    from pxr import Gf, UsdGeom

    xform.AddTranslateOp().Set(Gf.Vec3d(*pose[:3, 3].tolist()))
    # In float32 a small but nonzero assembly rotation can round w to 1.
    quat = Rotation.from_matrix(pose[:3, :3]).as_quat(scalar_first=True)
    xform.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(*quat.tolist()))


def _articulation(stage, robot):
    from pxr import Gf, Tf, UsdGeom, UsdPhysics

    root = UsdGeom.Xform.Define(stage, "/Robot")
    stage.SetDefaultPrim(root.GetPrim())
    UsdPhysics.ArticulationRootAPI.Apply(root.GetPrim())
    base = UsdGeom.Xform.Define(stage, "/Robot/base_link")
    UsdPhysics.RigidBodyAPI.Apply(base.GetPrim())
    fixed = UsdPhysics.FixedJoint.Define(stage, "/Robot/joints/base_fixed")
    fixed.CreateBody1Rel().SetTargets([base.GetPath()])
    frames = {}

    def visit(name, body, body_from_frame, world_from_frame):
        path = f"/Robot/{body}"
        if name != body:
            path += "/" + Tf.MakeValidIdentifier(name)
            _place(UsdGeom.Xform.Define(stage, path), body_from_frame)
        frames[name] = {"body": body, "body_from_frame": body_from_frame.tolist(), "usd_path": path}
        for joint in robot.findall(f"joint/parent[@link='{name}']/.."):
            child = joint.find("child").get("link")
            transform = urdf_origin(joint)
            anchor = body_from_frame @ transform
            world = world_from_frame @ transform
            if joint.get("type") == "fixed" or child.endswith("_R") or child.startswith("r_"):
                visit(child, body, anchor, world)
                continue
            link = UsdGeom.Xform.Define(stage, f"/Robot/{child}")
            _place(link, world)
            UsdPhysics.RigidBodyAPI.Apply(link.GetPrim())
            hinge = UsdPhysics.RevoluteJoint.Define(stage, f"/Robot/joints/{joint.get('name')}")
            hinge.CreateBody0Rel().SetTargets([f"/Robot/{body}"])
            hinge.CreateBody1Rel().SetTargets([link.GetPath()])
            hinge.CreateLocalPos0Attr(Gf.Vec3f(*anchor[:3, 3].tolist()))
            # Rotate the joint frame on BOTH bodies. Positive q keeps the URDF sign.
            axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
            align, _ = Rotation.align_vectors(axis, [0, 0, 1])
            hinge.CreateAxisAttr("Z")
            hinge.CreateLocalRot0Attr(usd_quat(anchor[:3, :3] @ align.as_matrix()))
            hinge.CreateLocalRot1Attr(usd_quat(align.as_matrix()))
            visit(child, child, np.eye(4), world)

    visit("base_link", "base_link", np.eye(4), np.eye(4))
    return frames


def _physics(stage, frames, mjcf):
    from pxr import Sdf, UsdPhysics

    root = stage.GetDefaultPrim()
    root.AddAppliedSchema("PhysxArticulationAPI")
    root.CreateAttribute(
        "physxArticulation:enabledSelfCollisions", Sdf.ValueTypeNames.Bool, custom=False
    ).Set(True)
    # As in the original scene, only the robot is gravity compensated.
    # The table, tools and other rigid bodies retain scene gravity.
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            prim.AddAppliedSchema("PhysxRigidBodyAPI")
            prim.CreateAttribute("physxRigidBody:disableGravity", Sdf.ValueTypeNames.Bool, custom=False).Set(
                True
            )
    for exclude in mjcf.findall("contact/exclude"):
        body1, body2 = (frames[exclude.get(key)]["body"] for key in ("body1", "body2"))
        if body1 != body2:
            source = stage.GetPrimAtPath(f"/Robot/{body1}")
            relation = UsdPhysics.FilteredPairsAPI.Apply(source).CreateFilteredPairsRel()
            relation.AddTarget(f"/Robot/{body2}")


def build_m6s_asset(urdf: Path, hand_mjcf: Path, output_dir: Path) -> Path:
    """Return a standalone USD and a sibling model.json with SI frame offsets."""
    from pxr import Usd, UsdGeom

    urdf = urdf.expanduser().resolve()
    robot, sources = _sources(urdf, hand_mjcf)
    if output_dir.exists():
        raise FileExistsError(output_dir)
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    frames = _articulation(stage, robot)
    adapters = write_geometry(stage, urdf.parent, robot, frames)
    bodies, estimates = write_inertia(stage, robot, frames, adapters)
    mjcf = ET.parse(hand_mjcf)
    joints = write_drives(stage, robot, mjcf)
    _physics(stage, frames, mjcf)
    output_dir.mkdir(parents=True, exist_ok=False)
    usd = output_dir / "m6s.usdc"
    if not stage.GetRootLayer().Export(str(usd)):
        raise OSError(f"Failed to export {usd}")
    report = {"sources": sources, "frames": frames, "bodies": bodies, "adapters": estimates, "joints": joints}
    (output_dir / "model.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    return usd
