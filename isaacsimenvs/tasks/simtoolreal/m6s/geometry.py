"""Author visuals and separate convex collision meshes in each source frame."""

from __future__ import annotations

import numpy as np
import trimesh
from scipy.spatial import ConvexHull

from .transforms import urdf_origin


def _sections(mesh, axis, cuts_mm):
    """Cut triangles at shared planes so adjacent convex parts meet."""
    normal = np.eye(3)[axis]
    for value in cuts_mm:
        origin = normal * (value / 1000)
        yield mesh.slice_plane(origin, -normal)
        mesh = mesh.slice_plane(origin, normal)
    yield mesh


def _wrist_parts(mesh, link5):
    # Axial cuts follow the changing shoulder width on the two interlocking
    # forks. The last cut starts the circular bearing at the end of each tine.
    depth, side = (2, 1) if link5 else (1, 2)
    cuts = (-61.8, -55, -43, -28) if link5 else (-59.9, -56.5, -52, -44, -40, -36)
    for i, slab in enumerate(_sections(mesh, depth, cuts)):
        if i == 0:
            yield slab.vertices
        elif i == 1 and not link5:
            # Keep the shallow central recess clear at large J7 rotations.
            left, middle, right = _sections(slab, side, (-12, 12))
            yield left.vertices
            yield from (part.vertices for part in _sections(middle, 0, (-12, 12)))
            yield right.vertices
        else:
            yield from (tine.vertices for tine in _sections(slab, side, (0,)))


def _parts(name, mesh):
    vertices = mesh.vertices
    x, y, z = vertices.T
    if name == "base_link":
        # Keep the wide feet and the rear control box out of the mast hull.
        yield vertices[z < 0.10]
        yield vertices[(y > 0.1) & (z > 0.05) & (z < 0.3)]
        yield vertices[(abs(x) < 0.055) & (abs(y) < 0.055) & (z < 1.02) & (z >= 0)]
        yield vertices[z > 0.94]
    elif name.startswith(("Link5_", "Link7_")):
        yield from _wrist_parts(mesh, name.startswith("Link5_"))
    elif name.startswith("TCP_Link_"):
        # CAD flange and projecting camera bracket, in flange-local metres.
        yield vertices[x <= 0.036]
        yield vertices[x >= 0.032]
    else:
        yield vertices


def _collision_hull(points):
    # Preserve the six bounds. Refine the largest missing support distance
    # first, keeping the PhysX GPU hull below 64 vertices.
    points = points[ConvexHull(points).vertices]
    selected = np.unique(np.r_[points.argmax(axis=0), points.argmin(axis=0)]).tolist()
    while len(selected) < 63:
        planes = ConvexHull(points[selected]).equations
        distances = (points @ planes[:, :3].T + planes[:, 3]).max(axis=1)
        if distances.max() < 1e-5:
            break
        selected.append(distances.argmax())
    return trimesh.convex.convex_hull(points[selected])


def _mesh(stage, path, mesh):
    from pxr import UsdGeom, Vt

    output = UsdGeom.Mesh.Define(stage, path)
    output.CreateSubdivisionSchemeAttr("none")
    output.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(mesh.vertices, dtype=np.float32)))
    output.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(mesh.faces), 3, dtype=np.int32)))
    output.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(mesh.faces.flatten().astype(np.int32)))
    output.CreateExtentAttr(Vt.Vec3fArray.FromNumpy(mesh.bounds.astype(np.float32)))
    return output


def write_geometry(stage, directory, robot, frames):
    """Return the adapter CAD in flange coordinates, shared with the inertia estimate."""
    from pxr import Sdf, UsdPhysics

    adapters = {}
    for link in robot.findall("link"):
        name = link.get("name")
        path = frames[name]["usd_path"]
        tcp = name.startswith("TCP_Link_")
        # The vendor TCP collision is a 10 micrometre coordinate marker.
        # Its second visual is the actual adapter. Retain both visuals.
        for kind in ("visual", "collision"):
            if tcp and kind == "collision":
                continue
            for index, element in enumerate(link.findall(kind)):
                spec = element.find("geometry/mesh")
                mesh = trimesh.load_mesh(directory / spec.get("filename"))
                mesh.apply_scale(np.fromstring(spec.get("scale", "1 1 1"), sep=" "))
                mesh.apply_transform(urdf_origin(element))
                if kind == "visual":
                    visual = _mesh(stage, f"{path}/visuals/mesh_{index}", mesh)
                    color = element.find("material/color")
                    if color is not None:
                        rgb = tuple(map(float, color.get("rgba").split()[:3]))
                        visual.CreateDisplayColorAttr([rgb])
                    if not tcp or index != 1:
                        continue
                    adapters[name] = mesh
                for i, points in enumerate(_parts(name, mesh)):
                    hull = _collision_hull(points)
                    collider = _mesh(stage, f"{path}/collisions/hull_{i}", hull)
                    collider.CreateVisibilityAttr("invisible")
                    prim = collider.GetPrim()
                    UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
                    UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
                    prim.AddAppliedSchema("PhysxCollisionAPI")
                    prim.CreateAttribute(
                        "physxCollision:contactOffset", Sdf.ValueTypeNames.Float, custom=False
                    ).Set(0.001)
                    prim.CreateAttribute(
                        "physxCollision:restOffset", Sdf.ValueTypeNames.Float, custom=False
                    ).Set(0.0)
    return adapters
