"""Check offline policy inputs against the source assembly without ROS or Kit."""

import hashlib
import json
import os
from pathlib import Path
import unittest
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

USD = os.environ.get("M6S_USD")
URDF = Path(os.environ.get("M6S_URDF", "~/tianji-wuji-ik/models/derived/full/tianji_dual_wuji.urdf")).expanduser()
IDENTITY = (0, 0, 0, 0, 0, 0, 1)


@unittest.skipUnless(USD and URDF.is_file(), "set M6S_USD and M6S_URDF to issue 11 inputs")
class TestPolicyInputs(unittest.TestCase):
    def test_same_width_does_not_permit_privileged_or_reordered_policy_inputs(self):
        import yaml
        from simtoolreal_shared.observation_layout import observation_layout
        from simtoolreal_shared.robot_profile import load_robot_profile

        task = Path(__file__).resolve().parents[2] / "isaacgymenvs/cfg/task/SimToolReal.yaml"
        original = yaml.safe_load(task.read_text())["env"]
        actor, critic = original["obsList"], original["stateList"]
        profile = load_robot_profile("m6s-wuji", m6s_usd=USD)
        layout = observation_layout(profile, actor, critic)
        self.assertEqual(list(layout.actor), actor)
        self.assertEqual(list(layout.critic), critic)
        self.assertEqual(list(layout.actor.values()), [27, 27, 27, 3, 4, 4, 15, 12, 12, 3])
        self.assertEqual(list(layout.critic.values()),
                         [27, 27, 27, 3, 4, 6, 4, 6, 15, 12, 12, 3, 1, 5, 1, 1, 1, 1])
        for incorrect in (actor[1::-1] + actor[2:], actor[:7] + ["palm_vel", "object_vel"] + actor[8:]):
            with self.assertRaisesRegex(ValueError, "Actor"):
                observation_layout(profile, incorrect, critic)
        with self.assertRaisesRegex(ValueError, "Critic"):
            observation_layout(profile, actor, [*critic[:-1], "progress"])
        original_layout = observation_layout(load_robot_profile("kuka-sharpa"), actor, critic)
        self.assertEqual((sum(original_layout.actor.values()), sum(original_layout.critic.values())), (140, 162))

    def test_open_hand_and_flexed_hand_match_vendor_surfaces_and_tip_frames(self):
        import pinocchio as pin
        import trimesh

        from simtoolreal_shared.policy_inputs import WujiPolicyInputs

        # The reference uses Pinocchio and casts a ray through the middle
        # of each source mesh, starting outside the palmar (negative Y) face.
        source = ET.parse(URDF)
        hashes = json.loads(Path(USD).with_name("model.json").read_text())["sources"]["meshes"]
        fingers = ("index_finger", "middle_finger", "ring_finger", "thumb", "pinky")
        pads = [f"l_{name}_tip_sensor_frame" for name in fingers]
        local = {}
        for name in ["l_wrist", *pads]:
            collision = source.find(f"link[@name='{name}']/collision")
            self.assertEqual(collision.find("origin").attrib, {"xyz": "0 0 0", "rpy": "0 0 0"})
            filename = collision.find("geometry/mesh").get("filename")
            path = URDF.parent / filename
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), hashes[filename])
            mesh = trimesh.load(path)
            origin = mesh.bounds.mean(axis=0)
            origin[1] = -0.1
            hits, _, _ = mesh.ray.intersects_location([origin], [[0, 1, 0]], multiple_hits=False)
            self.assertEqual(hits.shape, (1, 3))
            local[name] = hits[0]

        model = pin.buildModelFromUrdf(str(URDF))
        data = model.createData()
        base = pin.SE3(Rotation.from_euler("z", -0.8).as_matrix(), np.array([-0.12, 0.68, 0.081]))
        base_pose = np.r_[base.translation, Rotation.from_matrix(base.rotation).as_quat()]
        inputs = WujiPolicyInputs(USD, URDF, base_pose=base_pose)
        for q in [np.zeros(27), np.linspace(-0.35, 0.57, 27)]:
            full = pin.neutral(model)
            for name, angle in zip(inputs.profile.joint_names, q, strict=True):
                full[model.joints[model.getJointId(name)].idx_q] = angle
            pin.framesForwardKinematics(model, data, full)

            def world(frame):
                return base * data.oMf[model.getFrameId(frame)]

            hand = inputs.hand_pose(q)
            np.testing.assert_allclose(hand.palm[:3], world("l_wrist") * local["l_wrist"], atol=1e-8)
            np.testing.assert_allclose(Rotation.from_quat(hand.palm[3:]).as_matrix(),
                                       world("l_wrist").rotation, atol=1e-8)
            np.testing.assert_allclose(hand.pads, [world(name) * local[name] for name in pads], atol=1e-8)
            np.testing.assert_allclose(hand.tips, [world(f"l_{f}_tip").translation for f in fingers], atol=1e-8)
            print(f"[test] palm = {hand.palm.tolist()}, pad-tip distances (m) = "
                  f"{np.linalg.norm(hand.pads - hand.tips, axis=1).tolist()}")

    def test_policy_columns_for_quarter_turn_and_inverted_goal(self):
        from simtoolreal_shared.policy_inputs import WujiPolicyInputs

        inputs = WujiPolicyInputs(USD, URDF, base_pose=IDENTITY)
        qd = np.linspace(-12, 14, 27)
        previous = np.linspace(-0.12, 0.14, 27)
        s = 0.5**0.5
        obs = inputs.actor(
            q=np.zeros(27), qd=qd, previous=previous,
            object_pose=(0.01, -0.02, 0.65, 0, 0, -s, -s),
            goal_pose=(0.11, 0.02, 0.68, 1, 0, 0, 0),
            box_size_m=(0.20, 0.04, 0.08),
        )
        self.assertEqual(obs.shape, (134,))
        self.assertEqual(obs.dtype, np.float32)
        self.assertTrue(np.isfinite(obs).all())
        np.testing.assert_allclose(obs[:7], [0, 0, 0, 1.4835 / 3.5779, 0, 0, 0], atol=1e-6)
        np.testing.assert_allclose(obs[27:54], qd.clip(-10, 10))
        np.testing.assert_allclose(obs[54:81], previous, atol=1e-7)
        palm = np.array([0.97929337, 0.00224658, 1.10905367])
        np.testing.assert_allclose(obs[81:84], palm, atol=1e-7)
        np.testing.assert_allclose(obs[84:88], [0.50001327, -0.49999041, -0.50000225, 0.49999408], atol=1e-7)
        np.testing.assert_allclose(obs[88:92], [0, 0, s, s], atol=1e-7)
        np.testing.assert_allclose(obs[92:107].reshape(5, 3) + palm, [
            [1.10679932, -0.04401662, 1.12049341], [1.11278663, -0.00842518, 1.12621950],
            [1.10431674, 0.02486256, 1.12090891], [1.01446130, -0.09624932, 1.09818829],
            [1.08729935, 0.05150268, 1.11540404],
        ], atol=1e-7)
        np.testing.assert_allclose(obs[107:119].reshape(4, 3) + palm, [
            [-0.02, 0.13, 0.71], [-0.02, 0.13, 0.59],
            [0.04, -0.17, 0.71], [0.04, -0.17, 0.59],
        ], atol=1e-7)
        np.testing.assert_allclose(obs[119:131].reshape(4, 3), [
            [-0.28, 0.14, 0.09], [-0.28, 0.14, -0.15],
            [0.08, -0.22, 0.09], [0.08, -0.22, -0.15],
        ], atol=1e-7)
        np.testing.assert_allclose(obs[131:], [5, 1, 2])

    def test_invalid_or_incomplete_sensor_sample_cannot_enter_the_actor(self):
        from simtoolreal_shared.policy_inputs import WujiPolicyInputs

        inputs = WujiPolicyInputs(USD, URDF, base_pose=IDENTITY)
        sample = dict(q=[0]*27, qd=[0]*27, previous=[0]*27,
                      object_pose=IDENTITY, goal_pose=IDENTITY, box_size_m=(0.2, 0.1, 0.1))
        for field, invalid in (
            ("q", [0]*26), ("qd", [0]*28), ("previous", [0]*29),
            ("q", [np.nan]*27), ("qd", [np.inf]*27), ("previous", [np.nan]*27),
            ("object_pose", [0]*7), ("goal_pose", [np.nan, *IDENTITY[1:]]),
            ("box_size_m", [0.2, 0, -0.1]), ("box_size_m", [0.2]),
        ):
            with self.subTest(field=field, sample=invalid), self.assertRaises(ValueError):
                inputs.actor(**{**sample, field: invalid})
        self.assertTrue(np.isfinite(inputs.actor(**sample)).all())


if __name__ == "__main__":
    unittest.main()
