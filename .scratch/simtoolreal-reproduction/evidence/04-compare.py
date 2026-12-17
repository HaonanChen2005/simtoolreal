"""Render the two visual OBJs, then compare their first-frame camera fits. No new poses are published."""

import json
import runpy
from functools import lru_cache
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import map_coordinates
from scipy.spatial.transform import Rotation

from dextoolbench.data_paths import REPO
from dextoolbench.reconstruct_mesh import read_first_frame

HERE = Path(__file__).resolve().parent
DEPTH = runpy.run_path(str(HERE / "04-depth.py"))
ROOT = DEPTH["ROOT"]
scene_for, cast, fit = (DEPTH[n] for n in ("scene_for", "cast", "fit_visible"))
INK, DIM = "#162a40", "#516579"
CLAW, FACE = "#bd4c19", "#05699d"
OFFICIAL, REBUILD = "#6143ab", "#168379"
BG = "#f1f5f8"


@lru_cache(None)
def font(size, weight="Regular"):
    return ImageFont.truetype(
        f"/usr/share/fonts/opentype/noto/NotoSansCJK-{weight}.ttc", size, index=2
    )


def write(draw, xy, label, size, color=INK, weight="Regular", anchor="lm"):
    draw.text(xy, label, font=font(size, weight), fill=color, anchor=anchor)


def side_view(mesh, T, width=1080, scene=None):
    """Orthographic view along -z. Sample the actual OBJ UV map and light its normals."""
    height = width // 2
    y, x = np.indices((height, width))
    origins = np.stack(
        (
            (x + 0.5 - width / 2) * 0.225 / width + 0.045,
            -(y + 0.5 - height / 2) * 0.225 / width,
            np.full(x.shape, 0.30),
        ),
        axis=-1,
    )
    rays = np.empty((height, width, 6), np.float32)
    rays[..., :3] = (origins - T[:3, 3]) @ T[:3, :3]
    rays[..., 3:] = np.array([0, 0, -1]) @ T[:3, :3]
    hits = (scene if scene is not None else scene_for(mesh)).cast_rays(rays)
    mask = np.isfinite(hits["t_hit"].numpy())
    tri = mesh.faces[hits["primitive_ids"].numpy()[mask]]
    uv = hits["primitive_uvs"].numpy()[mask]
    bary = np.column_stack([1 - uv.sum(1), uv])
    tex = (mesh.visual.uv[tri] * bary[..., None]).sum(axis=1)
    image = np.array(mesh.visual.material.image.convert("RGB"))
    xy = np.array(
        [(1 - tex[:, 1]) * (image.shape[0] - 1), tex[:, 0] * (image.shape[1] - 1)]
    )
    color = (
        np.column_stack(
            [
                map_coordinates(c, xy, order=1, mode="nearest")
                for c in image.transpose(2, 0, 1)
            ]
        )
        / 255
    )
    norm = (mesh.vertex_normals[tri] * bary[..., None]).sum(axis=1) @ T[:3, :3].T
    norm /= np.linalg.norm(norm, axis=1, keepdims=True).clip(1e-9)
    diffuse = np.maximum(0, norm @ np.array([-0.28, 0.6, 0.747]))
    specular = np.maximum(0, norm @ np.array([-0.14, 0.32, 0.937])) ** 40
    lit = (
        color**0.78 * (0.48 + 0.61 * diffuse + 0.08 * norm[:, 2])[:, None]
        + 0.032
        + 0.09 * specular[:, None]
    )
    out = np.zeros((height, width, 4), np.uint8)
    out[mask, :3] = np.rint(255 * np.clip(lit, 0, 1)).astype(np.uint8)
    out[mask, 3] = 255
    return Image.fromarray(out)


def orientation(A, B, angle):
    import cv2

    img = Image.new("RGB", (1740, 588), "white")
    draw = ImageDraw.Draw(img)
    write(draw, (34, 48), "手柄、羊角和锤面的方向已统一", 41, weight="Bold")
    write(draw, (1705, 52), "侧视图   ·   相同视角与比例", 26, DIM, anchor="rm")
    a, b = (side_view(mesh, np.eye(4)) for mesh in (A, B))
    for col, (view, title) in enumerate(
        zip([a, b, b], ["官方模型 A", "重建模型 B", "按当前坐标直接叠加"])
    ):
        x = 32 + 568 * col
        draw.rounded_rectangle((x, 102, x + 540, 565), 23, fill=BG)
        write(draw, (x + 26, 150), title, 32, weight="Bold")
        if col < 2:
            img.paste(
                view.resize((540, 270), Image.Resampling.LANCZOS),
                (x, 195),
                view.getchannel("A").resize((540, 270), Image.Resampling.LANCZOS),
            )
            for top in (True, False):
                claw = top
                text, color = ("羊角", CLAW) if claw else ("锤面", FACE)
                y = 233 if top else 426
                end = (
                    ((419, 224) if top else (460, 419))
                    if col == 0
                    else ((438, 210) if top else (467, 427))
                )
                write(draw, (x + 298, y), text, 29, color, "Bold", "rm")
                draw.line(
                    [(x + 312, y), (x + 357, y), (x + end[0], end[1])],
                    fill=color,
                    width=4,
                )
                draw.ellipse(
                    (x + end[0] - 7, end[1] - 7, x + end[0] + 7, end[1] + 7),
                    fill=color,
                    outline="white",
                    width=2,
                )
            write(draw, (x + 110, 329), "+x", 23, "white", "Bold")
            draw.line((x + 154, 330, x + 267, 330), fill="white", width=4)
            draw.polygon([(x + 277, 330), (x + 260, 321), (x + 260, 339)], fill="white")
            write(
                draw,
                (x + 270, 514),
                "羊角在上，锤面在下",
                26,
                INK,
                "Medium",
                "mm",
            )
        else:
            fill = np.zeros((540, 1080, 4), dtype=np.uint8)
            fill[np.asarray(b.getchannel("A")) > 0] = [70, 175, 163, 165]
            for m, rgb in [(a, (97, 67, 171, 255)), (b, (21, 131, 121, 255))]:
                contours, _ = cv2.findContours(
                    np.asarray(m.getchannel("A")),
                    cv2.RETR_EXTERNAL,
                    cv2.CHAIN_APPROX_SIMPLE,
                )
                cv2.drawContours(fill, contours, -1, rgb, 5, cv2.LINE_AA)
            aligned = Image.fromarray(fill).resize((540, 270), Image.Resampling.LANCZOS)
            img.paste(aligned, (x, 195), aligned.getchannel("A"))
            write(draw, (x + 244, 239), "官方轮廓", 25, OFFICIAL, "Medium", "mm")
            draw.line((x + 153, 239, x + 177, 239), fill=OFFICIAL, width=5)
            write(draw, (x + 244, 416), "重建轮廓", 25, REBUILD, "Medium", "mm")
            draw.line((x + 153, 416, x + 177, 416), fill=REBUILD, width=5)
            write(
                draw,
                (x + 270, 514),
                f"剩余旋转差 {angle:.3f}°",
                26,
                INK,
                "Medium",
                "mm",
            )
    img.save(HERE / "04-orientation.png")


def compare_frame(A, B, change):
    rgb, mask, depth, K = read_first_frame(ROOT / "demo")
    y, x = np.indices(mask.shape)
    rays = np.stack(
        ((x - K[0, 2]) / K[0, 0], (y - K[1, 2]) / K[1, 1], np.ones_like(x)), axis=-1
    )
    raw = np.load(ROOT / "mesh/T_C_H.npy")
    results: dict = {}

    def evaluate(label, scene, T):
        z, _ = cast(scene, T, rays)
        pred = np.isfinite(z) & (z > 0)
        shared = pred & mask
        delta = np.abs(z - depth)[shared & (depth > 0)] * 1000
        results[label] = {
            "iou": float(shared.sum() / (pred | mask).sum()),
            "median_z_error_mm": float(np.median(delta)),
            "intersection": int(shared.sum()),
            "missed": int((mask & ~pred).sum()),
            "extra": int((pred & ~mask).sum()),
        }
        return pred

    a, b = scene_for(A), scene_for(B)
    # Initialize both fits at the same physical pose. Never read the official poses.
    ca = fit(a, raw, rays, mask, depth, K)
    cb = DEPTH["visible_pose"](B, raw, change, rays, mask, depth, K)
    np.testing.assert_allclose(
        cb, np.load(ROOT / "visible_check/T_C_H_visible.npy"), atol=1e-6
    )
    ma = evaluate("official_refit", a, ca)
    mb = evaluate("B_refit", b, cb)
    changed = evaluate(
        "B_in_original_measured_frame",
        scene_for(B.copy().apply_transform(np.linalg.inv(change))),
        cb @ change,
    )
    results["changed_pixels_after_frame_conversion"] = int((mb ^ changed).sum())
    assert np.array_equal(mb, changed)
    evaluate("B_raw", b, raw)
    evaluate("B_nearest", b, np.load(ROOT / "review/T_C_H_depth_check.npy"))
    evaluate("B_rotated_only", b, cb @ np.diag([1, -1, -1, 1]))
    return rgb, mask, ma, mb, results


def iou_figure(rgb, mask, ma, mb, stats):
    from scipy.ndimage import binary_erosion

    img = Image.new("RGB", (1540, 926), "white")
    draw = ImageDraw.Draw(img)
    write(draw, (32, 44), "首帧轮廓对照", 39, weight="Bold")
    write(
        draw,
        (1504, 46),
        "同一张掩码   ·   同一套可见表面配准方法",
        26,
        DIM,
        anchor="rm",
    )
    y, x = np.nonzero(mask | ma | mb)
    midx, midy = int((x.min() + x.max()) / 2), int((y.min() + y.max()) / 2)
    roi = np.s_[midy - 38 : midy + 38, midx - 81 : midx + 81]
    for i, (title, m, k) in enumerate(
        [("官方模型 A", ma, "official_refit"), ("重建模型 B", mb, "B_refit")]
    ):
        left = 32 + 750 * i
        info = stats[k]
        draw.rounded_rectangle((left, 91, left + 726, 899), radius=21, fill=BG)
        write(draw, (left + 24, 132), title, 30, weight="Bold")
        write(draw, (left + 701, 133), f"IoU  {info['iou']:.3f}", 31, INK, "Bold", "rm")
        # Draw the measured and projected contours from the actual pixel grids.
        data = rgb[roi].copy()
        for region, colour in [(mask, (42, 234, 200)), (m, (255, 172, 52))]:
            data[(region & ~binary_erosion(region))[roi]] = colour
        block = Image.fromarray(data).resize((648, 304), Image.Resampling.NEAREST)
        img.paste(block, (left + 39, 174))
        error = np.zeros_like(data)
        error[:] = [241, 245, 248]
        for region, color in [
            (mask & m, (116, 140, 158)),
            (mask & ~m, (204, 78, 28)),
            (~mask & m, (16, 129, 150)),
        ]:
            error[region[roi]] = color
        draw.rectangle((left + 39, 478, left + 686, 518), fill="#122332")
        for xoff, txt, color in [
            (158, "实拍掩码", "#2aead0"),
            (415, "网格投影", "#ffb82e"),
        ]:
            draw.line((left + xoff, 498, left + xoff + 34, 498), fill=color, width=5)
            write(draw, (left + xoff + 46, 498), txt, 22, "white", "Medium")
        img.paste(
            Image.fromarray(error).resize((648, 304), Image.Resampling.NEAREST),
            (left + 39, 518),
        )
        for xoff, txt, key, c in [
            (48, "重叠", "intersection", "#425e73"),
            (278, "漏掉", "missed", "#b84317"),
            (499, "多出", "extra", "#066f87"),
        ]:
            write(draw, (left + xoff, 851), f"{txt} {info[key]:,} px", 24, c, "Bold")
    img.save(HERE / "04-iou.png")


if __name__ == "__main__":
    A = trimesh.load_mesh(
        REPO / "assets/urdf/dextoolbench/hammer/claw_hammer/claw_hammer.obj"
    )
    B = trimesh.load_mesh(ROOT / "mesh/mesh_handle_frame/mesh_handle_frame.obj")
    X = np.load(ROOT / "review/T_A_H.npy")
    angle = float(np.degrees(Rotation.from_matrix(X[:3, :3]).magnitude()))
    change = np.load(ROOT / "mesh/T_H_H0.npy")
    orientation(A, B, angle)
    rgb, mask, ma, mb, stats = compare_frame(A, B, change)
    iou_figure(rgb, mask, ma, mb, stats)
    stats["rotation_deg"] = angle
    stats["applied_rotation_deg"] = float(
        np.degrees(Rotation.from_matrix(change[:3, :3]).magnitude())
    )
    stats["axis_angles_deg"] = np.rad2deg(np.arccos(np.diag(X[:3, :3]))).tolist()
    (HERE / "04-compare.json").write_text(
        json.dumps(stats, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(stats, indent=2))
