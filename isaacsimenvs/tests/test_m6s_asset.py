"""Reopen the exported USD with standalone OpenUSD. Run separately from Kit."""

import json
import os
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation

from isaacsimenvs.tasks.simtoolreal.m6s import build_m6s_asset

URDF = Path(
    os.environ.get("M6S_URDF", "~/tianji-wuji-ik/models/derived/full/tianji_dual_wuji.urdf")
).expanduser()
MJCF = Path(
    os.environ.get("WUJI_MJCF", "outputs/reproduction/hardware/issue10-sources/wuji-left-2.2-v2026.11.26.xml")
)


class TestSourceGuard(unittest.TestCase):
    def test_unverified_assembly_cannot_publish(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "alternate.urdf"
            source.write_text('<robot name="unverified"><link name="base_link"/></robot>')
            output = Path(tmp) / "robot"
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                build_m6s_asset(source, MJCF, output)
            self.assertFalse(output.exists())


@unittest.skipUnless(
    URDF.is_file() and MJCF.is_file(), "set M6S_URDF and WUJI_MJCF to the verified issue 10 inputs"
)
class TestInstalledRobot(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        usd = build_m6s_asset(URDF, MJCF, Path(tmp.name) / "robot")
        cls.stage = Usd.Stage.Open(str(usd))
        cls.report = json.loads(usd.with_name("model.json").read_text())

    def test_self_collision_is_enabled_with_only_the_wuji_exclusions(self):
        root = self.stage.GetDefaultPrim()
        self.assertTrue(root.GetAttribute("physxArticulation:enabledSelfCollisions").Get())
        filters = {
            p.GetName(): p.GetRelationship("physics:filteredPairs").GetTargets()
            for p in self.stage.Traverse()
            if p.HasAPI(UsdPhysics.FilteredPairsAPI)
        }
        self.assertEqual(len(filters), 10)
        for body, targets in filters.items():
            self.assertIn("proximal", body)
            self.assertEqual([str(path) for path in targets], ["/Robot/Link7_L"])

    def test_position_drives_keep_urdf_limits_and_wuji_gains(self):
        gains = {a.get("joint"): a for a in ET.parse(MJCF).findall("actuator/position")}
        limits = {j.get("name"): j.find("limit") for j in ET.parse(URDF).findall("joint")}
        for prim in self.stage.Traverse():
            if not prim.IsA(UsdPhysics.RevoluteJoint):
                continue
            name = prim.GetName()
            limit = limits[name]
            axis = UsdPhysics.RevoluteJoint(prim)
            drive = UsdPhysics.DriveAPI.Get(prim, "angular")
            self.assertTrue(drive, name)
            self.assertAlmostEqual(drive.GetMaxForceAttr().Get(), float(limit.get("effort")), places=5)
            self.assertAlmostEqual(
                np.deg2rad(axis.GetLowerLimitAttr().Get()), float(limit.get("lower")), places=6
            )
            self.assertAlmostEqual(
                np.deg2rad(axis.GetUpperLimitAttr().Get()), float(limit.get("upper")), places=6
            )
            speed = prim.GetAttribute("physxJoint:maxJointVelocity").Get()
            self.assertAlmostEqual(np.deg2rad(speed), float(limit.get("velocity")), places=5)
            if name in gains:
                self.assertAlmostEqual(
                    np.rad2deg(drive.GetStiffnessAttr().Get()), float(gains[name].get("kp")), places=6
                )
                self.assertAlmostEqual(
                    np.rad2deg(drive.GetDampingAttr().Get()), float(gains[name].get("kv")), places=6
                )
        self.assertEqual(len(gains), 20)

    def test_merged_bodies_have_physical_inertia_and_preserve_vendor_payload(self):
        bodies = {
            p.GetName(): UsdPhysics.MassAPI(p)
            for p in self.stage.Traverse()
            if p.HasAPI(UsdPhysics.RigidBodyAPI)
        }
        self.assertEqual(len(bodies), 28)
        for name, body in bodies.items():
            self.assertTrue(body, name)
            moments = sorted(body.GetDiagonalInertiaAttr().Get())
            self.assertGreater(moments[0], 0, name)
            self.assertLessEqual(moments[2], moments[0] + moments[1], name)
            self.assertTrue(np.all(np.isfinite(body.GetCenterOfMassAttr().Get())))
        self.assertAlmostEqual(bodies["Link1_L"].GetMassAttr().Get(), 1.9705, places=5)
        self.assertAlmostEqual(bodies["l_thumb_distal"].GetMassAttr().Get(), 0.0117, places=6)
        adapter = self.report["adapters"]["TCP_Link_L"]
        self.assertTrue(0.1 < adapter["mass"] < 0.3)
        self.assertAlmostEqual(
            bodies["Link7_L"].GetMassAttr().Get(), 0.68606 + 0.069 + 0.2323 + adapter["mass"], places=5
        )
        self.assertAlmostEqual(
            sum(body.GetMassAttr().Get() for body in bodies.values()),
            73.8 + 0.131 + 2 * (11.2465 + 0.6878 + adapter["mass"]),
            places=4,
        )

    def test_wuji_convex_surfaces_stay_within_the_contact_margin(self):
        # Sample 642 independent support directions, including diagonal
        # contacts that an axis-aligned bounding box would miss.
        directions = trimesh.creation.icosphere(subdivisions=3).vertices.T
        checks = {}
        for link in ET.parse(URDF).findall("link"):
            name = link.get("name")
            mesh = link.find("collision/geometry/mesh")
            if not name.startswith("l_") or mesh is None:
                continue
            source = trimesh.load_mesh(URDF.parent / mesh.get("filename")).vertices
            paths = [p for p in self.stage.Traverse() if f"/{name}/collisions/" in str(p.GetPath())]
            collision = np.concatenate([np.array(p.GetAttribute("points").Get()) for p in paths])
            gap = np.max(np.abs((source @ directions).max(0) - (collision @ directions).max(0)))
            checks[name] = float(gap)
        self.assertEqual(len(checks), 27)
        print(
            "Max support gap in metres",
            max(checks.values()),
            "pads",
            max(v for k, v in checks.items() if k.endswith("_tip_sensor_frame")),
        )
        for name, gap in checks.items():
            self.assertLess(gap, 0.0005 if name.endswith("_tip_sensor_frame") else 0.001, name)

    def test_workspace_and_pad_colliders_have_metric_size(self):
        shapes = [prim for prim in self.stage.Traverse() if prim.HasAPI(UsdPhysics.CollisionAPI)]
        paths = {str(prim.GetPath()) for prim in shapes}
        for name in ("base_link", "Link7_R", "Head_depth_Link", "l_mount", "l_wrist"):
            self.assertTrue(any(f"/{name}/collisions/" in path for path in paths), name)
        self.assertEqual(sum("_tip_sensor_frame/collisions/" in p for p in paths if "/l_" in p), 5)
        self.assertEqual(
            sum(p.IsA(UsdGeom.Mesh) and "/visuals/" in str(p.GetPath()) for p in self.stage.Traverse()), 76
        )
        for prefix, expected in (
            ("/Robot/base_link/collisions/", [0.754272, 0.754272, 1.381635]),
            ("/Robot/Link7_L/TCP_Link_L/collisions/", [0.118255, 0.072, 0.037649]),
            ("/Robot/l_thumb_distal/l_thumb_tip_sensor_frame/collisions/", [0.019773, 0.019243, 0.025562]),
        ):
            points = [
                np.array(p.GetAttribute("points").Get())
                for p in shapes
                if str(p.GetPath()).startswith(prefix)
            ]
            np.testing.assert_allclose(np.ptp(np.concatenate(points), axis=0), expected, atol=2e-6)

    def test_all_source_frames_can_be_queried_with_the_original_installation_transform(self):
        cache = UsdGeom.XformCache()
        poses = {}
        for name, frame in self.report["frames"].items():
            prim = self.stage.GetPrimAtPath(frame["usd_path"])
            poses[name] = cache.GetLocalToWorldTransform(prim)
        differences = []
        for joint in ET.parse(URDF).findall("joint"):
            parent = poses[joint.find("parent").get("link")]
            child = poses[joint.find("child").get("link")]
            actual = np.array(child * parent.GetInverse()).T
            origin = joint.find("origin")
            xyz = np.fromstring(origin.get("xyz"), sep=" ")
            rpy = np.fromstring(origin.get("rpy"), sep=" ")
            error = Rotation.from_matrix(actual[:3, :3]).inv() * Rotation.from_euler("xyz", rpy)
            differences.append([np.linalg.norm(actual[:3, 3] - xyz), error.magnitude()])
        self.assertEqual(len(differences), 87)
        print("Max translation (m), rotation (rad) across all joint origins", np.max(differences, axis=0))
        self.assertLess(np.max(differences), 1e-6)

    def test_fixed_installation_and_27_independent_left_axes(self):
        joints = [prim for prim in self.stage.Traverse() if prim.IsA(UsdPhysics.RevoluteJoint)]
        names = {prim.GetName() for prim in joints}
        self.assertEqual(len(names), 27)
        self.assertEqual({n for n in names if n.startswith("Joint")}, {f"Joint{i}_L" for i in range(1, 8)})
        self.assertEqual(sum(n.startswith("l_") for n in names), 20)
        self.assertEqual(UsdGeom.GetStageMetersPerUnit(self.stage), 1)
        frames = self.report["frames"]
        self.assertEqual(len(frames), 88)
        for name in ("Head depth_Link", "Link7_R", "r_pinky_tip"):
            self.assertEqual(frames[name]["body"], "base_link")
        self.assertEqual(frames["l_wrist"]["body"], "Link7_L")
        self.assertEqual(frames["l_thumb_tip"]["body"], "l_thumb_distal")
        flange = self.stage.GetPrimAtPath("/Robot/Link7_L/TCP_Link_L")
        mount = self.stage.GetPrimAtPath("/Robot/Link7_L/l_mount")
        cache = UsdGeom.XformCache()
        transform = (
            cache.GetLocalToWorldTransform(mount) * cache.GetLocalToWorldTransform(flange).GetInverse()
        )
        expected = np.diag([1.0, -1.0, -1.0, 1.0])
        expected[2, 3] = 0.0168
        np.testing.assert_allclose(np.array(transform).T, expected, atol=1e-7)


if __name__ == "__main__":
    unittest.main()
