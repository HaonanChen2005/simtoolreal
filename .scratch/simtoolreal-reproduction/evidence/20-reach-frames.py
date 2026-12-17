"""Rescore one recorded trial, including the pre-reset state after the last action."""

import numpy as np
from scipy.spatial.transform import Rotation


def _fixed_points(poses):
    size = np.array([0.141, 0.03025, 0.0271])
    corners = np.array([[1, 1, 1], [1, 1, -1], [-1, -1, 1], [-1, -1, -1]]) * size * 1.5 / 2
    axes = Rotation.from_quat(poses[:, 3:]).as_matrix()
    return poses[:, None, :3] + corners @ axes.transpose(0, 2, 1)


def scored_frames(decisions, trial, goals, *, legacy=False):
    """Return the observed states and maximum score error. No inferred terminal action."""
    assert len(decisions) == trial["policy_steps"]
    frames = list(decisions)
    if not legacy:
        frames.append(trial["terminal_frame"])
    idx = np.array([f["goal_index"] for f in frames])
    measured = np.array([f["distance_m"] for f in frames])
    hits = measured <= 0.015
    np.testing.assert_array_equal(idx, 1 + hits.cumsum() - hits)
    assert hits.sum() == trial["goals_reached"]
    selected = np.asarray(goals)[idx - 1]
    if not legacy:
        last = frames[-1]
        assert last["step"] == len(decisions) and last["trial"] == 1
        assert len(last["q_rad"]) == 27 and np.isfinite(last["q_rad"]).all()
        np.testing.assert_allclose(
            _fixed_points(np.array([last["goal_pose"]])),
            _fixed_points(selected[-1:]),
            atol=2e-6,
            rtol=0,
        )
    positions = np.asarray([f["object_pose"] for f in frames])
    residual = _fixed_points(positions) - _fixed_points(selected)
    calculated = np.linalg.norm(residual, axis=2).max(axis=1)
    error = abs(calculated - measured).max()
    assert error < 1e-5
    np.testing.assert_array_equal(calculated <= 0.015, hits)
    return frames, error


def compare_poses(reference, other):
    """Pair the common step range. Account for equivalent quaternion signs."""
    n = min(len(reference), len(other))
    a, b = np.asarray(reference[:n]), np.asarray(other[:n])
    delta = Rotation.from_quat(a[:, 3:]) * Rotation.from_quat(b[:, 3:]).inv()
    return {
        "paired_states": n,
        "same_object_frames": np.all(a == b, axis=1).sum(),
        "max_position_difference_m": np.linalg.norm(a[:, :3] - b[:, :3], axis=1).max(),
        "max_orientation_difference_deg": np.rad2deg(delta.magnitude()).max(),
    }


def nearest_hulls(robot, tool, *, links=None):
    """Find the closest pair of convex surfaces initially and after the warm-up.

    Screen disjoint world-aligned boxes using their Euclidean separation. Test
    every pair that could improve the best witness with Coal's convex distance.
    Return zero for intersection. These are sampled geometries, not forces.
    """
    import coal

    def prepare(shapes):
        bounds, hulls = [], []
        for vertices, (axes, position) in shapes:
            points = coal.StdVec_Vec3s()
            for vertex in vertices:
                points.append(vertex)
            hulls.append(coal.Convex.convexHull(points, True, "Qt"))
            world = vertices @ axes.transpose(0, 2, 1) + position[:, None, :]
            bounds.append((world.min(axis=1), world.max(axis=1)))
        return np.stack(bounds, axis=2), hulls

    (rmin, rmax), rshape = prepare(robot)
    (tmin, tmax), tshape = prepare(tool)
    request = coal.DistanceRequest()
    result = coal.DistanceResult()

    def transform(item, step):
        axes, position = item[1]
        return coal.Transform3s(axes[step], position[step])

    overlaps = {}

    def closest(start, end):
        best, step = np.inf, None
        for offset in range(start, end, 32):
            span = slice(offset, min(offset + 32, end))
            # Squared distance between each pair of bounding boxes.
            gap = np.maximum(
                rmin[span, :, None] - tmax[span, None, :],
                tmin[span, None, :] - rmax[span, :, None],
            )
            gap = np.maximum(gap, 0)
            lower = np.einsum("...i,...i->...", gap, gap)
            possible = np.flatnonzero(lower.ravel() <= (best + 1e-9) ** 2)
            for index in possible[np.argsort(lower.ravel()[possible])]:
                if lower.flat[index] > (best + 1e-9) ** 2:
                    break
                local, i, j = np.unravel_index(index, lower.shape)
                t = offset + local
                result.clear()
                distance = coal.distance(
                    rshape[i],
                    transform(robot[i], t),
                    tshape[j],
                    transform(tool[j], t),
                    request,
                    result,
                )
                assert np.isfinite(distance)
                if distance < best:
                    best, step = max(0.0, distance), t
                if distance <= 0 and t > 0:
                    overlaps.setdefault(t, set()).add(i)
        return best, step

    initial, _ = closest(0, 1)
    after, step = closest(1, len(rmin))
    times = sorted(overlaps)
    longest = streak = 0
    previous = -1
    for t in times:
        streak = streak + 1 if t == previous + 1 else 1
        longest = max(streak, longest)
        previous = t
    detail = {}
    if links is not None:
        assert len(links) == len(robot)
        owners = []
        for name in links:
            if name in ("l_mount", "l_wrist"):
                owners.append("palm")
            elif name.startswith("l_"):
                owners.append(name.split("_")[1])
            else:
                owners.append("arm")
        groups = [{owners[i] for i in overlaps[t]} for t in times]
        fingers = {"thumb", "index", "middle", "ring", "pinky"}
        nonthumb = fingers - {"thumb"}
        assert set(owners) <= fingers | {"palm", "arm"}
        detail = {
            "thumb_steps": sum("thumb" in g for g in groups),
            "other_finger_steps": sum(bool(nonthumb & g) for g in groups),
            "thumb_plus_other_steps": sum("thumb" in g and bool(nonthumb & g) for g in groups),
            "peak_fingers": max((len(g & fingers) for g in groups), default=0),
            "palm_steps": sum("palm" in g for g in groups),
            "arm_steps": sum("arm" in g for g in groups),
        }
    return {
        **detail,
        "overlap_steps": len(times),
        "first_overlap_step": times[0] if times else -1,
        "last_overlap_step": times[-1] if times else -1,
        "longest_overlap_steps": longest,
        "surface_gap0_m": initial,
        "surface_gap_after_m": after,
        "closest_step": times[0] if times else step,
    }


def approach(pads, origins, reset_z):
    """Use the measured states, including the terminal pose when recorded."""
    distances = np.linalg.norm(pads - origins[:, None, :], axis=2).min(axis=1)
    return {
        "pad0_m": distances[0],
        "pad_after_m": distances[1:].min(),
        "max_z_from_reset_m": origins[1:, 2].max() - reset_z,
    }


def hand_envelope(vertices):
    """Radius of the ball centered at the reference inside the fixed-hand hull."""
    from scipy.spatial import ConvexHull

    planes = ConvexHull(vertices).equations
    return max(0.0, (-planes[:, 3] / np.linalg.norm(planes[:, :3], axis=1)).min())


def contained_support(vertices, origin, table_size):
    """Only vertices guaranteed to stay inside the sides and above the base."""
    margins = [
        table_size[0] / 2 - abs(origin[0]),
        table_size[1] / 2 - abs(origin[1]),
        origin[2] - (0.38 - table_size[2] / 2),
    ]
    points = vertices[np.linalg.norm(vertices, axis=1) < min(margins) - 1e-4]
    if len(points) < 4 or np.linalg.matrix_rank(points - points[0]) < 3:
        return 0.0
    return hand_envelope(points)


def closest_face(vertices):
    """Outward unit normal at the hull face nearest the interior reference."""
    from scipy.spatial import ConvexHull

    planes = ConvexHull(vertices).equations
    assert (planes[:, 3] < 0).all()
    return planes[planes[:, 3].argmax(), :3]


def tool_motion(origins, bottom):
    """Report the trajectory after the first second, distinct from the reset drop."""
    available = len(origins) > 60
    return {
        "peak_clearance_after_1s_m": bottom[60:].max() - 0.53 if available else None,
        "peak_clearance_step": 60 + bottom[60:].argmax() if available else None,
        "max_xy_from_1s_m": np.linalg.norm(origins[60:, :2] - origins[60, :2], axis=1).max() if available else None,
        "max_z_from_1s_m": origins[60:, 2].max() - origins[60, 2] if available else None,
    }
