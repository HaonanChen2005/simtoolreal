"""Render the saved link and tool transforms with Open3D, without running physics again."""

from __future__ import annotations

import argparse
import json
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import open3d as o3d
from open3d.visualization import rendering
from PIL import Image, ImageDraw, ImageFont
from pxr import Usd, UsdGeom
from scipy.spatial.transform import Rotation


def pose(values):
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_quat(values[3:]).as_matrix()
    matrix[:3, 3] = values[:3]
    return matrix


def scene(renderer, asset, trial, tool):
    world = renderer.scene
    world.set_background([0.83, 0.88, 0.91, 1])
    world.scene.set_sun_light([0.3, 0.6, -0.8], [1, 1, 1], 65000)
    world.scene.enable_sun_light(True)
    world.scene.set_indirect_light_intensity(31000)
    models = {}

    def add(mesh, colour, body):
        mesh.compute_vertex_normals()
        material = rendering.MaterialRecord()
        material.shader = "defaultLit"
        material.base_color = [*colour, 1]
        material.base_roughness = 0.65
        name = f"part{len(models)}"
        world.add_geometry(name, mesh, material)
        models[name] = body

    frames = json.loads(asset.with_name("model.json").read_text())["frames"]
    stage = Usd.Stage.Open(str(asset))
    for name, info in frames.items():
        body = info["body"]
        if body == "base_link":
            continue
        visuals = stage.GetPrimAtPath(info["usd_path"] + "/visuals")
        if not visuals:
            continue
        for prim in visuals.GetChildren():
            m = UsdGeom.Mesh(prim)
            v = np.asarray(m.GetPointsAttr().Get(), dtype=float)
            f = np.array(m.GetFaceVertexIndicesAttr().Get(), dtype=np.int32).reshape(-1, 3)
            mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(v), o3d.utility.Vector3iVector(f))
            mesh.transform(np.array(info["body_from_frame"]))
            colour = (0.52, 0.62, 0.68)
            if "tip_sensor_frame" in name:
                colour = (0.013, 0.13, 0.15)
            elif body.startswith("Link"):
                colour = (0.12, 0.20, 0.25)
            add(mesh, colour, list(trial["body_names"]).index(body))

    for path, body, colours in (
        ("assets/urdf/table_narrow.urdf", "table", [(0.37, 0.31, 0.25)]),
        (tool, "tool", [(0.95, 0.24, 0.025), (0.24, 0.3, 0.32)]),
    ):
        for i, visual in enumerate(ET.parse(path).findall(".//visual")):
            box = visual.find("geometry/box")
            origin = visual.find("origin")
            assert box is not None and origin is not None
            size = np.fromstring(box.attrib["size"], sep=" ")
            centre = np.fromstring(origin.attrib["xyz"], sep=" ")
            mesh = o3d.geometry.TriangleMesh.create_box(*size)
            # Keep the cuboid edges sharp when Open3D averages vertex normals.
            corners = np.asarray(mesh.vertices)[np.asarray(mesh.triangles).ravel()]
            mesh.vertices = o3d.utility.Vector3dVector(corners)
            mesh.triangles = o3d.utility.Vector3iVector(np.arange(len(corners)).reshape(-1, 3))
            mesh.translate(centre - size / 2)
            add(mesh, colours[i], body)
    renderer.setup_camera(32.0, [0.055, 0.08, 0.709], [-0.525, -0.375, 0.855], [0, 0, 1])
    return models


def frame(renderer, models, trial, i, title):
    for name, owner in models.items():
        if owner == "table":
            values = trial["table"]
        elif owner == "tool":
            values = trial["tool"][i]
        else:
            values = trial["bodies"][i, owner]
        renderer.scene.set_geometry_transform(name, pose(values))
    image = Image.new("RGB", (1280, 720), "#112733")
    image.paste(Image.fromarray(np.asarray(renderer.render_to_image())))
    draw = ImageDraw.Draw(image)

    def text(x, y, label, size=23, fill="#eef6fe"):
        font = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc", size, index=2)
        draw.text((x, y), label, font=font, fill=fill, anchor="lt")

    phases = {"settle": "落桌", "approach": "接近", "close": "合指", "grip": "夹持", "lift": "抬升", "hold": "悬停", "release": "松手"}
    text(935, 32, "M6S  /  WUJI  2.2", 21, "#85d7d0")
    text(935, 80, title, 32)
    text(935, 138, f'{phases[trial["phase"][i]]}    {(i + 1) / 60:05.2f} s', 25, "#fda871")
    draw.line((935, 191, 1240, 191), fill="#385665")
    z = (trial["tool"][:, 2] - trial["tool"][29, 2]) * 1000
    z[np.abs(z) < 0.05] = 0
    text(935, 215, "抬升高度", 20, "#bbd2de")
    text(935, 252, f"{z[i]:.1f} mm", 38)
    x = np.linspace(935, 1240, len(z))
    draw.line((935, 392, 1240, 392), fill="#607683")
    y = 392 - 0.35 * z
    draw.line(list(zip(x, y)), fill="#607683", width=2)
    if i:
        draw.line(list(zip(x[:i+1], y[:i+1])), fill="#86ded4", width=3)
    draw.ellipse((x[i] - 4, y[i] - 4, x[i] + 4, y[i] + 4), fill="#fffcee")
    text(935, 433, "物体所受法向力", 20, "#bbd2de")
    normal = np.linalg.norm(trial["normal"][i], axis=-1)
    contacts = [p.rsplit("/", 1)[-1] for p in trial["contacts"]]
    for row, (label, name) in enumerate([("桌面", "box"), ("拇指", "l_thumb_distal"), ("食指", "l_index_finger_distal"),
            ("中指", "l_middle_finger_distal"), ("无名指", "l_ring_finger_distal"), ("小指", "l_pinky_distal")]):
        value = normal[contacts.index(name)]
        top = 477 + row * 36
        text(935, top, label, 18)
        draw.rectangle((1010, top + 5, 1150, top + 13), fill="#35505e")
        if value:
            draw.rectangle((1010, top + 5, 1010 + min(value * 95, 140), top + 13), fill="#fda871" if row == 0 else "#85d7d0")
        text(1163, top, f"{value:.2f} N", 17)
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset", type=Path, required=True)
    parser.add_argument("--trial", type=Path, required=True)
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    tool, = args.trial.glob("*.urdf")
    title = {"eraser": "长方体板擦", "screwdriver": "螺丝刀"}[tool.stem] + "  ·  仿真回放"
    with np.load(args.trial / "replay.npz") as archive:
        data = dict(archive)
    renderer = rendering.OffscreenRenderer(900, 720)
    objects = scene(renderer, args.asset, data, tool)
    if args.preview:
        for i in (12, 548, 996, 1080):
            frame(renderer, objects, data, i, title).save(args.trial / f"frame-{i}.png")
        return
    cmd = [
        "ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1280x720",
        "-r", "15", "-i", "pipe:", "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", "-n", str(args.trial / "replay.mp4"),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as movie:
        assert movie.stdin is not None
        for i in range(0, len(data["phase"]), 4):
            movie.stdin.write(frame(renderer, objects, data, i, title).tobytes())
    assert movie.returncode == 0


if __name__ == "__main__":
    main()
