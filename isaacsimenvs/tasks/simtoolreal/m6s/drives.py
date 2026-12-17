"""Keep the force-drive definition in SI units until writing USD angular attributes."""

from __future__ import annotations

from math import degrees, radians

# Simulation starting values from the project's existing seven-axis position
# controller (scene_utils). No identified M6S drive gains have been supplied.
_ARM_KP = (600, 600, 500, 400, 200, 200, 200)
_ARM_KD = (27.02702647, 27.02702647, 24.67218677, 22.06747471, 9.75253813, 9.14774726, 9.14774726)


def write_drives(stage, robot, mjcf):
    from pxr import Sdf, UsdPhysics

    positions = {j.get("joint"): j for j in mjcf.findall("actuator/position")}
    armature = mjcf.find("default/joint").get("armature")
    hand = {j.get("name"): float(j.get("armature", armature)) for j in mjcf.findall("worldbody//joint")}
    joints = {}
    for joint in robot.findall("joint[@type='revolute']"):
        name = joint.get("name")
        prim = stage.GetPrimAtPath(f"/Robot/joints/{name}")
        if not prim:
            continue
        params = {key: float(value) for key, value in joint.find("limit").attrib.items()}
        if name in positions:
            drive = positions[name]
            params.update(kp=float(drive.get("kp")), kd=float(drive.get("kv")), armature=hand[name])
        else:
            index = int(name.removeprefix("Joint").removesuffix("_L")) - 1
            params.update(kp=_ARM_KP[index], kd=_ARM_KD[index], armature=0.0)
        hinge = UsdPhysics.RevoluteJoint(prim)
        hinge.CreateLowerLimitAttr(degrees(params["lower"]))
        hinge.CreateUpperLimitAttr(degrees(params["upper"]))
        drive = UsdPhysics.DriveAPI.Apply(prim, "angular")
        drive.CreateTypeAttr("force")
        drive.CreateMaxForceAttr(params["effort"])
        drive.CreateTargetPositionAttr(0.0)
        drive.CreateStiffnessAttr(radians(params["kp"]))
        drive.CreateDampingAttr(radians(params["kd"]))
        prim.AddAppliedSchema("PhysxJointAPI")
        prim.CreateAttribute("physxJoint:armature", Sdf.ValueTypeNames.Float, custom=False).Set(
            params["armature"]
        )
        prim.CreateAttribute("physxJoint:maxJointVelocity", Sdf.ValueTypeNames.Float, custom=False).Set(
            degrees(params["velocity"])
        )
        params["axis"] = list(map(float, joint.find("axis").get("xyz").split()))
        params["parent"] = joint.find("parent").get("link")
        params["child"] = joint.find("child").get("link")
        joints[name] = params
    return joints
