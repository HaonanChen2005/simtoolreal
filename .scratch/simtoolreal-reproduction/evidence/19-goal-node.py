"""Exercise the real goal node with local Pose messages and no ROS transport."""

import math
import sys
from unittest.mock import MagicMock, patch

import numpy as np
from geometry_msgs.msg import PoseStamped

# Disable ROS discovery, publishers, subscriptions and timers before import.
with patch.dict(sys.modules, {"rospy": MagicMock()}):
    from deployment.goal_pose_node import GoalPoseNode, GoalPoseNodeArgs


def make_node(n_goals, **options):
    params = GoalPoseNodeArgs()
    goals = np.tile([0.0, 0.0, 0.0, 0, 0, 0, 1], (n_goals, 1))
    return GoalPoseNode(
        goal_poses_robot_frame=goals,
        object_scales=np.array([0.141, 0.03025, 0.0271]) * 25,
        success_threshold=params.success_threshold,
        success_steps=params.success_steps,
        **options,
    )


for dx, angle, hit in (
    (math.nextafter(0.03, 0.0), 0.0, True),
    (0.03, 0.0, False),
    (math.nextafter(0.03, 1.0), 0.0, False),
    (0.0, 15.9, True),
    (0.0, 16.0, False),
):
    node = make_node(2)
    assert node.keypoint_success_threshold == 0.03
    msg = PoseStamped()
    msg.pose.position.x = dx
    msg.pose.orientation.z = math.sin(math.radians(angle) / 2)
    msg.pose.orientation.w = math.cos(math.radians(angle) / 2)
    node.current_object_pose_callback(msg)
    node.update_goal_object_pose()
    print(
        f"[test] dx={dx!r} m, yaw={angle} deg, hits={node.current_goal_object_pose_index}/2"
    )
    assert node.current_goal_object_pose_index == int(hit)

try:
    make_node(0)
except ValueError as exc:
    print(f"[test] Empty trajectory rejected: {exc}")
else:
    raise AssertionError("Empty goals admitted by the goal node")

node = make_node(1)
msg = PoseStamped()
msg.pose.orientation.w = 0.0
node.current_object_pose_callback(msg)
node.update_goal_object_pose()
assert node.current_goal_object_pose_index == 0
msg.pose.orientation.w = 1.0
node.current_object_pose_callback(msg)
node.update_goal_object_pose()
assert node.current_goal_object_pose_index == 1
print("[test] Ignored the zero quaternion and recovered on the next valid pose.")

# Camera callbacks can be slower than the 60 Hz control loop. Only the next
# message can satisfy a second identical goal.
node = make_node(3)
for expected in (1, 2, 3):
    msg = PoseStamped()
    msg.pose.orientation.w = 1.0
    node.current_object_pose_callback(msg)
    for _ in range(3):
        node.update_goal_object_pose()
        assert node.current_goal_object_pose_index == expected
print("[test] Three identical goals required three messages over nine update ticks.")

node = make_node(2, force_open_loop=True)
for i in range(60):
    node.update_goal_object_pose()
    assert node.current_goal_object_pose_index == (i + 1) // 30
print("[test] Timed open loop still advances every 30 ticks without callbacks.")
