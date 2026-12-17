"""Resolve and fingerprint DexToolBench evaluation inputs without Isaac Sim."""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import yaml

from dextoolbench.data_paths import (
    OFFICIAL_DATA,
    OFFICIAL_POLICY,
    OFFICIAL_TRAJECTORIES,
    REPO,
    check_output,
)
from dextoolbench.mesh_geometry import OBJECT_BASE_SIZE_M
from dextoolbench.prepare_sources import TASKS, sha256

B20_SHA256 = "83907479f7239bdb9c16ebb61a0849fccf300b233e05d0b07666291e8cb99e92"
TASK_CONFIG = REPO / "isaacsimenvs/cfg/task/SimToolReal.yaml"
ACTOR_DIM = 140
CRITIC_DIM = 162
ACTION_DIM = 29

TABLE_URDF = "assets/urdf/table_narrow.urdf"
TABLE_WHITEBOARD_URDF = "assets/urdf/table_narrow_whiteboard.urdf"
TABLE_NAIL_URDF = "assets/urdf/table_narrow_nail.urdf"
TABLE_BOWL_PLATE_URDF = "assets/urdf/table_narrow_bowl_plate.urdf"

OBJECT_CATEGORY_TO_TABLE_URDF = {
    "hammer": TABLE_NAIL_URDF,
    "spatula": TABLE_BOWL_PLATE_URDF,
    "eraser": TABLE_WHITEBOARD_URDF,
    "screwdriver": TABLE_URDF,
    "marker": TABLE_WHITEBOARD_URDF,
    "brush": TABLE_URDF,
}


def check_evaluation_output(
    directory: Path | str | None, *, capture_video: bool
) -> None:
    """Keep evaluation results separate from protected data and checkpoints."""
    if capture_video and not directory:
        raise ValueError("--capture_video requires --output_dir")
    if directory is None:
        return
    output = Path(directory)
    check_output(output, OFFICIAL_DATA)
    for path in (output.absolute(), output.resolve()):
        for parent in (path, *path.parents):
            if (parent.name == "derived" and parent.parent.name in ("B", "C")) or (
                parent.name == "checkpoints" and "runs" in parent.parts
            ):
                raise ValueError(
                    f"Evaluation output inside a data or checkpoint directory: {output}"
                )
    reserved = ["eval.json", "motion.jsonl.gz"]
    if capture_video:
        reserved.append("videos")
    for name in reserved:
        target = output / name
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"Refusing to replace {target}")


@dataclass(frozen=True)
class InputFile:
    path: str
    sha256: str

    @classmethod
    def read(cls, path: Path) -> InputFile:
        if not path.is_file():
            raise FileNotFoundError(f"Evaluation input not found: {path}")
        if not path.stat().st_size:
            raise ValueError(f"Empty evaluation input: {path}")
        return cls(str(path.resolve()), sha256(path))

    @classmethod
    def verify(cls, record: dict) -> Path:
        """Require the recorded file contents, even for a rolling archive."""
        path = Path(record["path"])
        if cls.read(path).sha256 != record["sha256"]:
            raise ValueError(f"File changed after selection: {path}")
        return path

    def json_object(self) -> dict:
        try:
            data = json.loads(Path(self.path).read_text())
        except ValueError as exc:
            raise ValueError(f"{self.path}: {exc}") from exc
        if isinstance(data, dict):
            return data
        raise ValueError(f"{self.path}: expected a JSON object")


@dataclass(frozen=True)
class EvaluationInputs:
    platform: str
    task: str
    config: InputFile
    checkpoint: InputFile
    table_urdf: InputFile
    object_urdf: InputFile
    visual_mesh: InputFile
    collision_meshes: list[InputFile]
    tool_frame: str
    grasp_box: InputFile
    scale_source: str
    policy_scale: tuple[float, float, float]
    trajectory: InputFile
    z_offset_m: float
    downsample_factor: int
    start_pose: list[float]
    goals: list[list[float]]

    m6s_usd: InputFile | None = None
    model: InputFile | None = None
    dataset: InputFile | None = None

    def load_wuji(self, device: str = "cpu"):
        """Load the M6S policy with the same SAPG condition as the training log."""
        from deployment.wuji_sapg import WujiSapgPlayer
        from simtoolreal_shared.robot_profile import load_robot_profile

        if self.m6s_usd is None:
            raise ValueError("m6s-wuji requires --m6s_usd")
        profile = load_robot_profile(self.platform, m6s_usd=self.m6s_usd.path)
        return WujiSapgPlayer(
            self.config.path, self.checkpoint.path, profile=profile, group_id=0, device=device
        )

    def load_weights(self) -> dict:
        """Read exactly this SAPG actor. The training loader can fall back to .old."""
        import torch
        from numpy.core.multiarray import scalar

        # The original archive includes NumPy scalars from before NumPy 2.
        try:
            with torch.serialization.safe_globals(
                [
                    (scalar, "numpy.core.multiarray.scalar"),
                    np.dtype,
                    type(np.dtype(np.float64)),
                    type(np.dtype(np.float32)),
                    type(np.dtype(np.int64)),
                    type(np.dtype(np.int32)),
                ]
            ):
                saved = torch.load(
                    self.checkpoint.path, map_location="cpu", weights_only=True
                )
            actor = saved.get(0, saved)
            model = actor["model"]
            if model["running_mean_std.running_mean"].shape != (ACTOR_DIM,) or (
                model["a2c_network.mu.bias"].shape != (ACTION_DIM,)
            ):
                raise ValueError(
                    "expected 140 observations and 29 actions for kuka-sharpa"
                )
            return {k: actor[k] for k in ("model", "running_mean_std") if k in actor}
        except Exception as exc:
            raise ValueError(
                f"Invalid checkpoint {self.checkpoint.path}: {exc}"
            ) from exc

    def manifest(self) -> dict:
        """Describe the files and the exact pose selection sent to the simulator."""
        result = asdict(self)
        goals = result.pop("goals")
        if self.platform == "kuka-sharpa":
            for key in ("m6s_usd", "model", "dataset"):
                result.pop(key)
        return {
            **result,
            "object_base_size_m": OBJECT_BASE_SIZE_M,
            "frame": "world",
            "position_unit": "m",
            "quaternion_order": "xyzw",
            "goal_count": len(goals),
            "first_goal": goals[0],
            "last_goal": goals[-1],
        }


def _tool_meshes(urdf: Path, name: str) -> tuple[InputFile, list[InputFile]]:
    """The grasp box and poses describe the single, metric tool link."""
    import trimesh

    try:
        robot = ET.parse(urdf).getroot()
    except ET.ParseError as exc:
        raise ValueError(f"{urdf}: {exc}") from exc
    links = robot.findall("link")
    if robot.get("name") != name or len(links) != 1 or links[0].get("name") != name:
        raise ValueError(f"{urdf}: expected a single tool link named {name}")
    visuals = links[0].findall("visual")
    collisions = links[0].findall("collision")
    if len(visuals) != 1 or not collisions:
        raise ValueError(f"{urdf}: expected one visual and at least one collision")

    def mesh(element: ET.Element) -> InputFile:
        spec = element.find("geometry/mesh")
        if spec is None or not spec.get("filename"):
            raise ValueError(f"{urdf}: missing {element.tag} mesh filename")
        origin = element.find("origin")
        try:
            if [float(v) for v in spec.get("scale", "1 1 1").split()] != [1, 1, 1]:
                raise ValueError("expected unit mesh scale")
            if origin is not None:
                for key in ("xyz", "rpy"):
                    if [float(v) for v in origin.get(key, "0 0 0").split()] != [
                        0,
                        0,
                        0,
                    ]:
                        raise ValueError(f"expected identity origin ({key})")
        except ValueError as exc:
            raise ValueError(f"{urdf}: {element.tag} {exc}") from exc
        return InputFile.read(urdf.parent / spec.attrib["filename"])

    visual = mesh(visuals[0])
    parts = [mesh(c) for c in collisions]

    def bounds(source: InputFile) -> np.ndarray:
        try:
            shape = trimesh.load_mesh(source.path, process=False, skip_materials=True)
            if (
                shape.is_empty
                or not np.isfinite(shape.vertices).all()
                or not len(shape.faces)
            ):
                raise ValueError("expected a finite triangle mesh")
            return np.asarray(shape.bounds)
        except (ValueError, TypeError, IndexError, KeyError) as exc:
            raise ValueError(f"{source.path}: {exc}") from exc

    # CoACD moves the bounds by up to 0.6% of tool length on shipped tools.
    # Catch frame and unit mix-ups without requiring identical surfaces.
    outer = bounds(visual)
    hulls = np.stack([bounds(part) for part in parts])
    combined = np.stack([hulls[:, 0].min(axis=0), hulls[:, 1].max(axis=0)])
    if np.max(np.abs(outer - combined)) > 0.01 * np.max(outer[1] - outer[0]):
        raise ValueError(f"{urdf}: collision and visual mesh bounds do not match")
    return visual, parts


def _vector(value, n: int, field: str) -> list[float]:
    if (
        not isinstance(value, list)
        or len(value) != n
        or not all(type(v) in (float, int) and math.isfinite(v) for v in value)
    ):
        raise ValueError(f"{field}: expected {n} finite numbers")
    return value


def _grasp_scale(
    path: Path, data: dict, visual: InputFile, parts: int
) -> tuple[float, float, float]:
    for key, expected in {
        "frame": "H",
        "mesh_sha256": visual.sha256,
        "collision_parts": parts,
        "object_base_size_m": OBJECT_BASE_SIZE_M,
    }.items():
        if data.get(key) != expected:
            raise ValueError(f"{path}: expected {key}={expected}")
    size = _vector(data.get("size_m"), 3, f"{path}: size_m")
    scale = _vector(data.get("policy_scale"), 3, f"{path}: policy_scale")
    for length, factor in zip(size, scale):
        if length <= 0 or not math.isclose(
            factor, length / OBJECT_BASE_SIZE_M, rel_tol=1e-6
        ):
            raise ValueError(f"{path}: expected positive policy_scale = size_m / 0.04")
    return scale[0], scale[1], scale[2]


def _pose(value, field: str) -> list[float]:
    pose = _vector(value, 7, field)
    if not math.isclose(math.hypot(*pose[3:]), 1.0, abs_tol=1e-5):
        raise ValueError(f"{field}: expected a unit quaternion in xyzw order")
    return pose


def _policy_config(path: Path, platform: str) -> InputFile:
    source = InputFile.read(path)
    try:
        cfg = yaml.safe_load(path.read_text())
        if not isinstance(cfg["train"]["params"], dict):
            raise TypeError("expected train.params")
        if cfg.get("platform", platform) != platform:
            raise ValueError(f"expected platform={platform}")
        env = cfg.get("task", {}).get("env", {})
        # Use the same field order and control parameters as the original
        # rollout check. These declarations do not change the simulator.
        task = yaml.safe_load(TASK_CONFIG.read_text())
        for field, expected in {
            "numObservations": ACTOR_DIM,
            "numStates": CRITIC_DIM,
            "numActions": ACTION_DIM,
            "obsList": task["obs"]["obs_list"],
            "stateList": task["obs"]["state_list"],
            "armMovingAverage": task["action"]["arm_moving_average"],
            "handMovingAverage": task["action"]["hand_moving_average"],
            "dofSpeedScale": task["action"]["dof_speed_scale"],
            "objectBaseSize": OBJECT_BASE_SIZE_M,
        }.items():
            if env.get(field, expected) != expected:
                raise ValueError(f"expected task.env.{field}={expected} for {platform}")
    except (yaml.YAMLError, KeyError, AttributeError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid policy config {path}: {exc}") from exc
    return source


def check_release_task(inputs: dict, frozen: dict) -> None:
    if not frozen:
        raise ValueError("Simulation records require a B dataset")
    item = frozen[inputs["task"]]
    files = item["files"]
    for key, source in (
        ("trajectory", "trajectory"),
        ("grasp_box", "grasp_box"),
        ("visual_mesh", "mesh"),
        ("object_urdf", "tool"),
        ("table_urdf", "simulation_table"),
    ):
        if inputs[key]["sha256"] != files[source]["sha256"]:
            raise ValueError(f"{key} differs from the B dataset")
    if inputs["goal_count"] != item["goal_count"]:
        raise ValueError("Inconsistent goal_count")
    if [m["sha256"] for m in inputs["collision_meshes"]] != [
        m["sha256"] for m in files["collision"]
    ]:
        raise ValueError("Collision meshes differ from the B dataset")


def resolve_inputs(
    task: str,
    *,
    platform: str = "kuka-sharpa",
    m6s_usd: Path | None = None,
    dataset: Path | None = None,
    force_table_urdf: bool = True,
    config_path: Path = OFFICIAL_POLICY / "config.yaml",
    checkpoint_path: Path = OFFICIAL_POLICY / "model.pth",
    object_urdf: Path | None = None,
    grasp_box: Path | None = None,
    trajectory_path: Path | None = None,
    z_offset: float = 0.03,
    downsample_factor: int = 1,
) -> EvaluationInputs:
    """Load the tool, box and world poses used by a single evaluation."""
    from dextoolbench import objects

    if task not in TASKS:
        raise ValueError(f"Unknown DexToolBench task: {task}")
    robot = model = release = None
    if platform == "m6s-wuji":
        if m6s_usd is None or dataset is None:
            raise ValueError("m6s-wuji requires --m6s_usd and --dataset")
        if any(Path(p).resolve().is_relative_to(OFFICIAL_POLICY.resolve()) for p in (config_path, checkpoint_path)):
            raise ValueError("m6s-wuji requires an independent --config_path and --checkpoint_path")
        if any(p is not None for p in (object_urdf, grasp_box, trajectory_path)):
            raise ValueError("Use the selected B release without tool or trajectory overrides")
        robot = InputFile.read(m6s_usd)
        model = InputFile.read(Path(robot.path).with_name("model.json"))
        release = InputFile.read(dataset)
        if release.sha256 != B20_SHA256:
            raise ValueError(f"{dataset}: expected verified b20-v1")
        frozen = release.json_object()["tasks"]
        files = frozen[task]["files"]
        root = Path(release.path).parents[2]
        object_urdf = root / files["tool"]["work_path"]
        grasp_box = root / files["grasp_box"]["work_path"]
        trajectory_path = root / files["trajectory"]["work_path"]
    elif platform != "kuka-sharpa" or m6s_usd is not None or dataset is not None:
        raise ValueError(f"Unsupported platform or inputs: {platform}")
    if type(downsample_factor) is not int or downsample_factor <= 0:
        raise ValueError("downsample_factor must be a positive integer")
    if not math.isfinite(z_offset):
        raise ValueError("z_offset must be finite")

    category, name, _ = task.split("/")
    table = TABLE_URDF if force_table_urdf else OBJECT_CATEGORY_TO_TABLE_URDF[category]
    obj = objects.NAME_TO_OBJECT[name]
    urdf = object_urdf or obj.decomposed_urdf_path
    tool = InputFile.read(urdf)
    custom_tool = Path(tool.path) != obj.decomposed_urdf_path.resolve()
    if custom_tool and (grasp_box is None or trajectory_path is None):
        raise ValueError(f"{urdf}: specify both --grasp_box and --trajectory_path")
    visual, collisions = _tool_meshes(Path(tool.path), name)

    reference = None
    if grasp_box is None:
        box = InputFile.read(Path(objects.__file__))
        scale = obj.scale
    else:
        box = InputFile.read(grasp_box)
        box_data = box.json_object()
        scale = _grasp_scale(grasp_box, box_data, visual, len(collisions))
        reference = box_data.get("reference_urdf_sha256")
    official_trajectory = OFFICIAL_TRAJECTORIES / f"{task}.json"
    trajectory = trajectory_path or official_trajectory
    source = InputFile.read(trajectory)
    data = source.json_object()
    official_goals = Path(source.path) == official_trajectory
    if (
        custom_tool
        and (official_goals or reference is not None)
        and reference != sha256(obj.decomposed_urdf_path)
    ):
        raise ValueError(f"{grasp_box}: expected reference_urdf_sha256 for {name}")
    if not official_goals:
        for key, expected in {
            "task": task,
            "tool_frame": "H",
            "mesh_sha256": visual.sha256,
            "frame": "world",
            "position_unit": "m",
            "quaternion_order": "xyzw",
        }.items():
            if data.get(key) != expected:
                raise ValueError(f"{trajectory}: expected {key}={expected}")
        if "sampling_hz" in data and downsample_factor != 1:
            raise ValueError(f"{trajectory}: already sampled. Use --downsample_factor 1")
    start_pose = _pose(data.get("start_pose"), f"{trajectory}: start_pose")
    start_pose[2] += z_offset
    goals = data.get("goals")
    if not isinstance(goals, list) or not goals:
        raise ValueError(f"{trajectory}: expected nonempty goals")
    for i, goal in enumerate(goals):
        _pose(goal, f"{trajectory}: goals[{i}]")
    selected = EvaluationInputs(
        platform=platform,
        m6s_usd=robot,
        model=model,
        dataset=release,
        task=task,
        config=InputFile.read(config_path) if robot else _policy_config(config_path, platform),
        checkpoint=InputFile.read(checkpoint_path),
        table_urdf=InputFile.read(REPO / table),
        object_urdf=tool,
        visual_mesh=visual,
        collision_meshes=collisions,
        tool_frame="H",
        grasp_box=box,
        scale_source=(
            f"NAME_TO_OBJECT[{name}].scale"
            if grasp_box is None
            else f"{grasp_box.name}:policy_scale"
        ),
        policy_scale=scale,
        trajectory=source,
        z_offset_m=z_offset,
        downsample_factor=downsample_factor,
        start_pose=start_pose,
        goals=goals[::downsample_factor],
    )
    if release:
        check_release_task(selected.manifest(), frozen)
    return selected
