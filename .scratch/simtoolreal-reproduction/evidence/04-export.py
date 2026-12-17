"""Bundle v1 outputs locally and verify every member. Exclude model weights."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from dextoolbench.data_paths import REPO, WORK_ROOT, check_output

ROOT = WORK_ROOT / "B/derived/hammer/claw_hammer/swing_down/v1"
PROMPTS = REPO / "dextoolbench/prompts/claw_hammer_swing_down.json"
README = """# 羊角锤向下挥动 · B 阶段 v1

先看 review/parts.png、review/collision.png 和 visible_check/first_hit.png。
完整工具在 mesh/mesh_handle_frame/ 中。GLB 可单独查看。使用 OBJ 时，保持同目录 MTL、PNG 文件和相对路径不变。
配准用 mesh_handle_frame.obj 和 demo/masks/frame_0000.png。仿真用 mesh_handle_frame_decomposed.urdf 和 mesh/grasp_box.json 的 policy_scale。
handle_mesh_handle_frame 子目录只含手柄。

坐标以米为单位。H 已对齐官方羊角锤，+x 从握持段指向锤头，+y 朝羊角，−y 朝锤面，+z 由右手规则确定。W 是重建网格局部坐标系，C 是首帧光学坐标系。
T_W_H 把手柄坐标变到重建网格坐标。T_H_W 为逆变换。B 碰撞体与完整网格共用 H 系。
mesh/T_H_H0.npy 记录从原测量系 H0 到 H 已应用的刚体变换。review/T_A_H.npy 只记录对齐后的残差，不要再次应用上述变换。
抓取框中心见 center_m，框局部轴在 H 中的方向见 R_H_box 的各列，完整边长见 size_m。policy_scale 已除以 0.04 米，不能再次缩放网格。
prompts.json 的提示点按 [u, v, label] 记录。左上角为像素原点，1 为正，0 为负。
原始图像分辨率为 960 × 540，渲染图为 800 × 600。深度 PNG 存储毫米。

demo 只含第 0 帧 RGB-D、内参和 495 张重算掩码。重建中间网格在 reconstruction/mesh/ 中。
mesh/T_C_H.npy 是 SAM 3D Objects 的首帧估计。review 和 visible_check 中的其他位姿只用于首帧复核。
最近表面拟合与可见表面拟合分别比较不同的几何量。查阅 visible_check/first_hit.json 可核对一致的射线指标。
未在本项中执行 FoundationPose 跟踪、外参标定或仿真接触测试。
"""


def main(root=ROOT):
    out = root / "issue04-claw-hammer-v1.zip"
    check_output(out, root / "demo")
    if out.is_symlink() or out.resolve() != out:
        raise ValueError("Linked export path")
    items = [
        root / s
        for s in (
            "sources.json",
            "demo/cam_K.txt",
            "demo/rgb/frame_0000.jpg",
            "demo/rgb/frame_0000.png",
            "demo/depth/frame_0000.png",
            "reconstruction/reconstruction.json",
            "reconstruction/T_C_W.npy",
        )
    ]
    for folder in (
        "demo/masks",
        "reconstruction/mesh",
        "orbit",
        "mesh",
        "review",
        "visible_check",
    ):
        items.extend(p for p in (root / folder).rglob("*") if p.is_file())
    if any(p.resolve() != p or not p.is_file() for p in items):
        raise ValueError("Missing or linked export member")
    if not (root / "mesh/T_H_H0.npy").is_file():
        raise ValueError("Expected the aligned claw hammer")
    contents = {str(p.relative_to(root)): p.read_bytes() for p in items}
    contents.update(
        {"prompts.json": PROMPTS.read_bytes(), "README.md": README.encode()}
    )
    checksums = "".join(
        f"{sha256(b).hexdigest()}  {name}\n" for name, b in sorted(contents.items())
    )
    contents["SHA256SUMS.txt"] = checksums.encode()

    def verify(path):
        with ZipFile(path) as archive:
            assert sorted(archive.namelist()) == sorted(contents)
            for name, data in contents.items():
                assert archive.read(name) == data, name

    if not out.exists():
        with TemporaryDirectory(dir=root) as tmp:
            bundle = Path(tmp) / out.name
            with ZipFile(bundle, "x", ZIP_DEFLATED, compresslevel=6) as archive:
                for name, data in sorted(contents.items()):
                    archive.writestr(name, data)
            verify(bundle)
            bundle.rename(out)
    verify(out)
    print(out.relative_to(REPO))
    print(
        "Verified members",
        len(contents),
        "bytes",
        out.stat().st_size,
        "SHA-256",
        sha256(out.read_bytes()).hexdigest(),
    )


if __name__ == "__main__":
    main()
