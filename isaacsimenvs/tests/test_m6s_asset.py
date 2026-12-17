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

    def test_wrist_clearance_and_interference_follow_vendor_meshes(self):
        import coal
        import pinocchio as pin

        model = pin.buildModelFromUrdf(str(URDF))
        data = model.createData()
        meshes = pin.buildGeomFromUrdf(
            model, str(URDF), pin.GeometryType.COLLISION, package_dirs=[str(URDF.parent)]
        )
        links = ("Link5_L", "Link7_L")
        original = [meshes.geometryObjects[meshes.getGeometryId(n + "_0")].geometry for n in links]
        hulls = []
        for link in links:
            parts = []
            for prim in self.stage.GetPrimAtPath(f"/Robot/{link}/collisions").GetChildren():
                points = coal.StdVec_Vec3s()
                for v in np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=float):
                    points.append(v)
                parts.append(coal.Convex.convexHull(points, True, "Qt"))
            hulls.append(parts)

        request = coal.DistanceRequest()
        request.enable_signed_distance = True
        q = pin.neutral(model)
        axes = [model.joints[model.getJointId(f"Joint{j}_L")].idx_q for j in (6, 7)]
        probes = [(0, 0), (0.5, 0), (-0.5, 0), (1, 0), (0, 1), (0, -1), (0, 1.5), (-0.7, 1.4)]
        grid = [(x, y) for x in np.linspace(-1.047, 1.047, 13) for y in np.linspace(-1.570, 1.570, 19)]
        for k, angles in enumerate(probes + grid):
            q[axes] = angles
            pin.framesForwardKinematics(model, data, q)
            first, second = (data.oMf[model.getFrameId(n)] for n in links)
            a = coal.Transform3s(first.rotation, first.translation)
            b = coal.Transform3s(second.rotation, second.translation)

            def gap(x, y, a=a, b=b):
                return coal.distance(x, a, y, b, request, coal.DistanceResult())

            reference = gap(*original)
            actual = min(gap(x, y) for x in hulls[0] for y in hulls[1])
            if k < len(probes):
                print(f"Wrist {angles} STL={1000 * reference:.3f} mm, USD={1000 * actual:.3f} mm")
            with self.subTest(angles=angles):
                if reference > 0:
                    self.assertGreater(actual, 0)
                    self.assertAlmostEqual(reference, actual, delta=0.001 if k < len(probes) else 0.002)
                else:
                    self.assertLessEqual(actual, 0)

    def test_table_approach_rejects_obsolete_unsplit_wrist_colliders(self):
        from isaacsimenvs.tasks.simtoolreal.m6s import m6s_articulation_cfg

        # The issue 11 USD used three pieces on each fork. Its model.json is
        # identical, so inspect the physical shapes before cloning a scene.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m6s.usdc"
            self.stage.GetRootLayer().Export(str(path))
            stage = Usd.Stage.Open(str(path))
            for name in ("Link5_L", "Link7_L"):
                children = stage.GetPrimAtPath(f"/Robot/{name}/collisions").GetChildren()
                for prim in list(children)[3:]:
                    stage.RemovePrim(prim.GetPath())
            stage.GetRootLayer().Save()
            with self.assertRaisesRegex(ValueError, "wrist"):
                m6s_articulation_cfg(path, table_approach=True)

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
