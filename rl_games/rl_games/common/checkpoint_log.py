"""Local training interactions and exact checkpoint versions for a Hydra attempt."""

import hashlib
import json
import pickle
from pathlib import Path

import torch


class CheckpointLog:
    def __init__(self, experiment_dir):
        self.directory = Path(experiment_dir).resolve()
        if self.directory.exists() and any(self.directory.iterdir()):
            raise FileExistsError(f"Training output already exists. Select a new Hydra directory: {self.directory}")
        self.run_dir = self.directory.parent
        self.lineage = dict(experiment_id=self.run_dir.name, attempt_id=self.run_dir.name)

    def _append(self, name, **fields):
        row = json.dumps({**self.lineage, **fields}, allow_nan=False)
        with (self.directory / name).open("a", encoding="utf-8") as stream:
            stream.write(row + "\n")

    def epoch(self, epoch, log_frame, frame, mean_reward, success_tolerance):
        self._append("epochs.jsonl", epoch=epoch, log_frame=log_frame, frame=frame,
                     mean_reward=mean_reward, success_tolerance=success_tolerance)

    def check_destination(self, filename, kind):
        target = Path(filename).resolve()
        if not target.is_relative_to(self.run_dir):
            raise ValueError(f"Checkpoint must stay inside this Hydra run: {self.run_dir}")
        if kind == "history" and target.exists():
            raise FileExistsError(f"Preserving existing history: {target}")

    def checkpoint(self, filename, kind, epoch, frame):
        path = Path(filename).resolve()
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        self._append("checkpoints.jsonl", kind=kind, epoch=epoch, frame=frame,
                     path=str(path.relative_to(self.run_dir)), sha256=digest)

    def load(self, filename):
        # Hash and read the same open file, even if another run replaces 'last'.
        path = Path(filename).resolve(strict=True)
        if path.is_relative_to(self.run_dir):
            raise ValueError("Use a new Hydra output directory when resuming")
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
            stream.seek(0)
            try:
                archive = torch.load(stream, map_location="cpu", weights_only=True)
            except (pickle.UnpicklingError, RuntimeError, EOFError, IndexError) as exc:
                raise ValueError(f"Cannot read {path} as a complete training checkpoint. "
                                 "Select a valid checkpoint or its .old backup explicitly.") from exc
        return archive, dict(path=str(path), sha256=digest)

    def resumed(self, source, weights):
        origin = weights["lineage"]
        self.lineage["experiment_id"] = origin["experiment_id"]
        self._append("resume.jsonl", parent=dict(
            source, attempt_id=origin["attempt_id"], epoch=weights["epoch"], frame=weights["frame"],
        ))
