"""Restart full-scale M6S training from its newest intact checkpoint (#17) and keep copies for #20.

The trainer appends one row to ``<experiment>/checkpoints.jsonl`` per saved file.
Recovery and last slots are overwritten in place, so a row is usable only while
its file still has the recorded SHA-256.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

Action = Literal["finish", "restart", "stop"]

EXPERIMENT = "0_m6s_wuji_sapg"


@dataclass(frozen=True)
class ResumePoint:
    epoch: int
    kind: str
    path: Path  # relative to the run directory


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def resume_points(run: Path, experiment: str = EXPERIMENT) -> list[ResumePoint]:
    """Return every checkpoint whose file still matches its log row, newest first."""
    log = run / experiment / "checkpoints.jsonl"
    if not log.is_file():
        return []
    rows = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
    points = []
    for row in sorted(rows, key=lambda r: r["epoch"], reverse=True):
        path = run / row["path"]
        if path.is_file() and _digest(path) == row["sha256"]:
            points.append(ResumePoint(row["epoch"], row["kind"], Path(row["path"])))
    return points


def resume_point(run: Path, experiment: str = EXPERIMENT) -> ResumePoint | None:
    """Return the newest checkpoint whose file still matches its log row."""
    points = resume_points(run, experiment)
    return points[0] if points else None

def decide(returncode: int, *, new_epoch: int | None, parent_epoch: int, stalls: int,
           max_stalls: int = 3, stop_requested: bool = False) -> tuple[Action, int]:
    """Return ("finish" | "restart" | "stop", stall count) after one attempt exits.

    A stall is an attempt that ends without a checkpoint newer than its parent.
    Scale is never changed here: repeated stalls stop and keep the evidence.
    """
    if returncode == 0:
        return "finish", stalls
    progressed = new_epoch is not None and new_epoch > parent_epoch
    stalls = 0 if progressed else stalls + 1
    if stop_requested or stalls >= max_stalls:
        return "stop", stalls
    return "restart", stalls



def verified_copy(run: Path, epoch: int, kind: str) -> Path:
    """Folder that evidence/17-save.py renames into place only after every check passed."""
    return run / "verified" / f"epoch-{epoch:06d}-{kind}" / run.name


def _copied(run: Path, epoch: int, kind: str) -> bool:
    # 17-save.py creates the epoch folder before its checks; only verified.json marks success.
    return (verified_copy(run, epoch, kind) / "verified.json").is_file()


def snapshots_due(run: Path, every: int, experiment: str = EXPERIMENT) -> list[ResumePoint]:
    """Saves to copy for later checkpoint evaluation (#20), newest first.

    The trainer overwrites the 最近存档 (``last``) every 200 epochs and ``best`` whenever the
    reward improves. Copy each ``last`` at a multiple of ``every``, and the newest ``best``
    unless a copied ``best`` lies within ``every`` epochs before it.
    """
    log = run / experiment / "checkpoints.jsonl"
    if not log.is_file():
        return []
    rows = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
    best_copies = [r["epoch"] for r in rows if r["kind"] == "best" and _copied(run, r["epoch"], "best")]
    bests = [r for r in rows if r["kind"] == "best"]
    newest_best = max(bests, key=lambda r: r["epoch"]) if bests else None
    wanted = [
        r for r in rows
        if (r["kind"] == "last" and r["epoch"] % every == 0 and not _copied(run, r["epoch"], "last"))
        or (r is newest_best and not _copied(run, r["epoch"], "best")
            and not any(r["epoch"] - every < e <= r["epoch"] for e in best_copies))
    ]
    due = []
    for row in sorted(wanted, key=lambda r: r["epoch"], reverse=True):
        path = run / row["path"]
        if path.is_file() and _digest(path) == row["sha256"]:
            due.append(ResumePoint(row["epoch"], row["kind"], Path(row["path"])))
    return due
