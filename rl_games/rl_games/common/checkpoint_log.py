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

    def gpu_usage(self, epoch, phase, device, *, physics=None):
        """Record PyTorch allocation and whole-device headroom in bytes."""
        free, total = torch.cuda.mem_get_info(device)
        stats = torch.cuda.memory_stats(device)
        self._append("cuda.jsonl", epoch=epoch, phase=phase, free=free, total=total, physics=physics,
                     allocated=stats["allocated_bytes.all.current"], reserved=stats["reserved_bytes.all.current"],
                     peak_allocated=stats["allocated_bytes.all.peak"], peak_reserved=stats["reserved_bytes.all.peak"],
                     inactive_split=stats["inactive_split_bytes.all.current"])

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

    def requested_pause(self, epoch, frame, max_epochs, validate):
        """Honor one operator request only at a complete rolling save for this attempt."""
        request = self.run_dir / "pause-after-rolling"
        if not request.is_file() or request.read_text().strip() != self.lineage["attempt_id"]:
            return False
        try:
            entries = (json.loads(line) for line in (self.directory / "checkpoints.jsonl").read_text().splitlines())
            row, = (item for item in entries if item["kind"] == "last" and item["epoch"] == epoch)
            path = self.directory / "last" / "model.pth"
            if (row["frame"] != frame or path != self.run_dir / row["path"]
                    or any(row[k] != v for k, v in self.lineage.items())):
                raise ValueError("Rolling checkpoint row and current attempt disagree")
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != row["sha256"]:
                    raise ValueError("Rolling checkpoint changed after publication")
                stream.seek(0)
                weights = torch.load(stream, weights_only=True, map_location="cpu")[0]
            if (weights["epoch"], weights["frame"], weights["lineage"]) != (epoch, frame, self.lineage):
                raise ValueError("Rolling checkpoint state and current attempt disagree")
            validate(weights)
        except (OSError, KeyError, TypeError, ValueError, RuntimeError, EOFError, pickle.UnpicklingError) as exc:
            print(f"Pause deferred: {exc}")
            return False
        self._append("pause.jsonl", epoch=epoch, frame=frame, max_epochs=max_epochs,
                     path=row["path"], sha256=row["sha256"])
        request.rename(self.run_dir / "pause-accepted")
        print(f"Requested pause after verified rolling save at epoch {epoch}, frame {frame}")
        return True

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

    @staticmethod
    def state_hashes(weights):
        """Compare model, optimizer and curriculum contents independently of device IDs."""
        def tensor_digest(value):
            if not isinstance(value, torch.Tensor):
                raise TypeError(type(value))
            array = value.detach().cpu().contiguous().numpy()
            return [str(array.dtype), array.shape, hashlib.sha256(array.tobytes()).hexdigest()]

        fields = ("model", "assymetric_vf_nets", "optimizer", "central_value_train", "env_state",
                  "scaler", "trackers", "epoch", "frame", "last_mean_rewards", "resume_config")
        return {
            k: hashlib.sha256(json.dumps(weights[k], sort_keys=True, default=tensor_digest).encode()).hexdigest()
            for k in fields if k in weights
        }

    def resumed(self, source, weights, source_hashes, restored):
        origin = weights["lineage"]
        self.lineage["experiment_id"] = origin["experiment_id"]
        restored_hashes = self.state_hashes(restored)
        self._append("restore-state.jsonl", source=source_hashes, restored=restored_hashes)
        if source_hashes != restored_hashes:
            raise ValueError("Saved and restored M6S training states disagree")
        self._append("resume.jsonl", parent=dict(
            source, attempt_id=origin["attempt_id"], epoch=weights["epoch"], frame=weights["frame"],
        ))
