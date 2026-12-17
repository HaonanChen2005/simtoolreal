"""Merge fixed link inertia in SI units and preserve the adapter approximation."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from .transforms import urdf_origin, usd_quat


def _estimate_adapter(mesh):
    # The supplied CAD is not watertight. A filled voxel contributes its
    # full volume inside and half at the surface. Density is a simulation
    # assumption, pending measurement with fasteners (issue 28).
    pitch = 0.0005
    density = 2700.0
    grid = mesh.voxelized(pitch)
    surface = grid.points
    filled = grid.fill().points
    volume = (len(filled) - 0.5 * len(surface)) * pitch**3
    mass = density * volume
    center = (filled.sum(axis=0) - 0.5 * surface.sum(axis=0)) * pitch**3 / volume
    second = np.zeros((3, 3))
    for points, weight in ((filled, 1), (surface, -0.5)):
        relative = points - center
        second += density * pitch**3 * weight * (relative.T @ relative)
    inertia = (np.trace(second) + mass * pitch**2 / 6) * np.eye(3) - second
    return {
        "density_kg_m3": density,
        "pitch_m": pitch,
        "volume_m3": volume,
        "mass": mass,
        "com": center.tolist(),
        "inertia": inertia.tolist(),
    }


def _combine(parts):
    total = sum(mass for mass, _, _ in parts)
    center = sum(mass * pos for mass, pos, _ in parts) / total
    result = np.zeros((3, 3))
    for mass, pos, tensor in parts:
        r = pos - center
        result += tensor + mass * ((r @ r) * np.eye(3) - np.outer(r, r))
    return total, center, result


def write_inertia(stage, robot, frames, adapters):
    """Rotate source tensors before applying the parallel-axis theorem."""
    from pxr import Gf, UsdPhysics

    sources = defaultdict(list)
    for link in robot.findall("link"):
        name = link.get("name")
        inertial = link.find("inertial")
        if inertial is None or float(inertial.find("mass").get("value")) == 0:
            continue
        pose = np.array(frames[name]["body_from_frame"]) @ urdf_origin(inertial)
        rotation = pose[:3, :3]
        values = inertial.find("inertia")
        tensor = np.array([[float(values.get("i" + "".join(sorted((i, j))))) for i in "xyz"] for j in "xyz"])
        mass = float(inertial.find("mass").get("value"))
        sources[frames[name]["body"]].append((mass, pose[:3, 3], rotation @ tensor @ rotation.T))

    estimates = {}
    # The two CAD sources are an exact reflection in the flange XZ plane.
    left = _estimate_adapter(adapters["TCP_Link_L"])
    for name in adapters:
        reflection = np.diag([1, -1 if name == "TCP_Link_R" else 1, 1])
        center = reflection @ left["com"]
        tensor = reflection @ left["inertia"] @ reflection.T
        estimates[name] = dict(left, com=center.tolist(), inertia=tensor.tolist())
        pose = np.array(frames[name]["body_from_frame"])
        rotation = pose[:3, :3]
        sources[frames[name]["body"]].append(
            (left["mass"], pose[:3, 3] + rotation @ center, rotation @ tensor @ rotation.T)
        )

    bodies = {}
    for body, parts in sources.items():
        total, center, tensor = _combine(parts)
        moments, axes = np.linalg.eigh(tensor)
        if moments[0] <= 0 or moments[2] > moments[0] + moments[1]:
            raise ValueError(f"Unphysical inertia for {body}: {moments}")
        if np.linalg.det(axes) < 0:
            axes[:, 0] *= -1
        api = UsdPhysics.MassAPI.Apply(stage.GetPrimAtPath(f"/Robot/{body}"))
        api.CreateMassAttr(total)
        api.CreateCenterOfMassAttr(Gf.Vec3f(*center.tolist()))
        api.CreateDiagonalInertiaAttr(Gf.Vec3f(*moments.tolist()))
        api.CreatePrincipalAxesAttr(usd_quat(axes))
        bodies[body] = {"mass": total, "com": center.tolist(), "inertia": tensor.tolist()}
    return bodies, estimates
