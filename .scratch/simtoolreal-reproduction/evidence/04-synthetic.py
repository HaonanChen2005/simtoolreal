"""Independent size check using a cylinder of known diameter. No B or official inputs."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import trimesh
from PIL import Image
from trimesh.visual import TextureVisuals

from dextoolbench.data_paths import REPO
from dextoolbench.prepare_sources import sha256
from dextoolbench.reconstruct_mesh import process_parts, render

TOOLS = REPO / ".cache/issue04"


def main():
    grip = trimesh.creation.cylinder(radius=0.012, height=0.152, sections=64)
    head = trimesh.creation.box(extents=[0.095, 0.033, 0.043])
    head.apply_translation([0, 0, 0.088])
    mesh = trimesh.util.concatenate([grip, head])
    texture = np.zeros((8, 8, 3), dtype=np.uint8)
    texture[:, :4] = [51, 84, 104]
    texture[:, 4:] = [208, 158, 105]
    uv = np.vstack(
        [
            np.tile([0.25, 0.5], (len(grip.vertices), 1)),
            np.tile([0.75, 0.5], (len(head.vertices), 1)),
        ]
    )
    mesh.visual = TextureVisuals(uv=uv, image=Image.fromarray(texture))
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        raw, out = work / "reconstruction", work / "mesh"
        (raw / "mesh").mkdir(parents=True)
        out.mkdir()
        path = raw / "mesh/mesh.obj"
        mesh.export(path)
        (raw / "reconstruction.json").write_text(
            json.dumps({"mesh_sha256": sha256(path)})
        )
        np.save(raw / "T_C_W.npy", np.eye(4))
        render(TOOLS, raw, work / "orbit")
        process_parts(
            TOOLS,
            work,
            out,
            {
                "task": "synthetic/geometry/example",
                "handle": [[401, 416, 1], [398, 248, 0]],
                "head": [[398, 248, 1], [401, 416, 0]],
            },
        )
        box = json.loads((out / "grasp_box.json").read_text())
        print("Synthetic cylinder, nominal diameter: 24 mm")
        print(
            "Backprojected bounds (mm)", np.loadtxt(out / "handle_bbox_size.txt") * 1000
        )
        check = np.array(box["surface_check"]["size_m"]) * 1000
        print("Multi-view surface bounds (mm)", check)
        print("Supported samples", box["supported_samples"])
        np.testing.assert_allclose(check[1:], [24, 24], atol=0.1)


if __name__ == "__main__":
    main()
