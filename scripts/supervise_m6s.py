"""Run full-scale M6S training and resume from verified checkpoints after a crash (#17).

Usage: scripts/isaac3.sh scripts/supervise_m6s.py M6S_USD RUN_DIR [--resume CKPT --resume-epoch N]

Attempts are RUN_DIR, RUN_DIR-r2, RUN_DIR-r3, ... and share the W&B group
RUN_DIR's name. Each keeps the full training scale. After a nonzero exit, or
no new epoch for --hang-minutes, the newest intact checkpoint that
evidence/17-save.py accepts is preserved read-only and the next attempt
resumes from it. An attempt that crashes before its first checkpoint restarts
from the same parent, or from scratch when there is none. Three attempts in a
row without a new checkpoint stop the run. Create RUN_DIR.STOP to stop instead
of restarting after the current attempt exits. While an attempt runs, and once
after it exits, each 最近存档 (``last``) at a multiple of --preserve-every and
one ``best`` per interval are preserved read-only under its verified/ directory
for later checkpoint evaluation (#20). --attach supervises an attempt
that is already running (its monitor directory holds pid and cgroup).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from isaacsimenvs.utils.m6s_supervisor import (
    EXPERIMENT,
    ResumePoint,
    decide,
    resume_points,
    snapshots_due,
    verified_copy,
)

SAVE_SCRIPT = ".scratch/simtoolreal-reproduction/evidence/17-save.py"
WRAPPER = """
evidence=$1
shift
group=/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup)
echo "$group" > "$evidence/cgroup"
for f in "$group/memory.max" "$group/memory.swap.max"; do
    [[ -r $f ]] && cat "$f"
done > "$evidence/limits"
nice -n 5 "$@" &
job=$!
echo "$job" > "$evidence/pid"
wait "$job"
status=$?
[[ -r "$group/memory.events" ]] && cat "$group/memory.events" > "$evidence/memory.events"
[[ -r "$group/memory.peak" ]] && cat "$group/memory.peak" > "$evidence/memory.peak"
exit "$status"
"""


def use_user_systemd() -> bool:
    """Use systemd user scopes on desktops; fall back to process groups on Slurm nodes."""
    mode = os.environ.get("M6S_SUPERVISOR_BACKEND", "auto")
    if mode == "process":
        return False
    if mode == "systemd":
        return True
    if shutil.which("systemd-run") is None or shutil.which("systemctl") is None:
        return False
    probe = subprocess.run(
        ["systemctl", "--user", "show-environment"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return probe.returncode == 0


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def monitor_dir(run: Path) -> Path:
    return run.with_name(run.name + "-monitor")


def available_bytes() -> int:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("MemAvailable missing")


def snapshot_cgroup(monitor: Path, suffix: str) -> None:
    """Keep the scope's memory record; systemctl stop ends the wrapper before it writes them."""
    cgroup_file = monitor / "cgroup"
    if not cgroup_file.is_file():
        return
    cgroup = Path(cgroup_file.read_text().strip())
    for name in ("memory.events", "memory.peak"):
        if (cgroup / name).is_file():
            (monitor / f"{name}.{suffix}").write_text((cgroup / name).read_text())


def watch(run: Path, unit: str | None, alive: Callable[[], bool], stop: Callable[[], None],
          hang_s: float, first_s: float, preserve_due: Callable[[], None]) -> str | None:
    """Wait for the attempt; stop its scope or process group when no epoch arrives in time."""
    epochs = run / EXPERIMENT / "epochs.jsonl"
    started = time.time()
    while alive():
        time.sleep(30)
        preserve_due()
        last = epochs.stat().st_mtime if epochs.is_file() else None
        if last is None and time.time() - started > first_s:
            reason = "no first epoch"
        elif last is not None and time.time() - last > hang_s:
            reason = "no new epoch"
        else:
            continue
        snapshot_cgroup(monitor_dir(run), "watchdog")
        # A process stuck in a CUDA wait ignores SIGINT; stop the whole scope or process group.
        if unit is not None:
            subprocess.run(["systemctl", "--user", "stop", f"{unit}.scope"], check=False)
        stop()
        preserve_due()
        return reason
    preserve_due()
    return None


def launch(asset: Path, run: Path, parent: Path | None, group: str, hang_s: float, first_s: float,
           preserve_due: Callable[[], None]) -> int:
    monitor = monitor_dir(run)
    monitor.mkdir()
    systemd_ok = use_user_systemd()
    unit = f"simtoolreal-{run.name}" if systemd_ok else None
    limit = int(available_bytes() * 0.92)
    train = ["scripts/train_m6s.sh", str(asset), str(run), "--recovery-copies"]
    if parent:
        train += ["--resume", str(parent)]
    if systemd_ok:
        command = ["systemd-run", "--user", "--quiet", "--scope", f"--unit={unit}", "-p", f"MemoryMax={limit}",
                   "-p", "MemorySwapMax=0", "bash", "-c", WRAPPER, "monitor", str(monitor), *train]
    else:
        command = ["bash", "-c", WRAPPER, "monitor", str(monitor), *train]
    console = monitor / "console.log"
    (monitor / "launch.json").write_text(json.dumps(
        {"command": command, "backend": "systemd" if systemd_ok else "process",
         "memory_max_bytes": limit if systemd_ok else None, "wandb_group": group, "started": now()}, indent=2) + "\n")
    env = dict(os.environ, M6S_CONSOLE_LOG=str(console), M6S_WANDB_GROUP=group)
    with console.open("x") as out:
        proc = subprocess.Popen(
            command, cwd=REPO, env=env, stdout=out, stderr=subprocess.STDOUT,
            start_new_session=not systemd_ok,
        )

    def stop() -> None:
        if not systemd_ok and proc.poll() is None:
            for sig, wait_s in ((signal.SIGTERM, 15), (signal.SIGKILL, 30)):
                try:
                    os.killpg(proc.pid, sig)
                except ProcessLookupError:
                    break
                try:
                    proc.wait(timeout=wait_s)
                    return
                except subprocess.TimeoutExpired:
                    continue
        try:
            proc.wait(timeout=300)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

    reason = watch(run, unit, lambda: proc.poll() is None, stop, hang_s, first_s, preserve_due)
    code = proc.returncode if reason is None else (proc.returncode or 1)
    (monitor / "exit.json").write_text(json.dumps(
        {"returncode": proc.returncode, "watchdog": reason, "finished": now()}, indent=2) + "\n")
    return code


def attach(run: Path, hang_s: float, first_s: float, preserve_due: Callable[[], None]) -> int:
    """Supervise a running attempt. Its exit status is not observable, so any exit counts as a crash."""
    monitor = monitor_dir(run)
    pid = int((monitor / "pid").read_text())
    systemd_ok = use_user_systemd()

    def alive() -> bool:
        return Path(f"/proc/{pid}").exists()

    def stop() -> None:
        if not systemd_ok and alive():
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        for _ in range(60):
            if not alive():
                return
            time.sleep(5)

    unit = f"simtoolreal-{run.name}" if systemd_ok else None
    reason = watch(run, unit, alive, stop, hang_s, first_s, preserve_due)
    record = monitor / ("exit.json" if not (monitor / "exit.json").exists() else "exit-attached.json")
    record.write_text(json.dumps(
        {"returncode": None, "attached": True, "watchdog": reason, "finished": now()}, indent=2) + "\n")
    return 1


def preserve(run: Path, point: ResumePoint) -> Path | None:
    target = verified_copy(run, point.epoch, point.kind) / point.path
    if target.is_file():
        return target  # 17-save.py writes the read-only copy only after every check passed
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    log = monitor_dir(run) / f"preserve-{point.epoch:06d}-{point.kind}.log"
    # Training may hold most of host memory; keep the CPU check in its own small scope when user systemd exists.
    scope = (
        ["systemd-run", "--user", "--quiet", "--scope", "-p", "MemoryMax=4G", "-p", "MemorySwapMax=0"]
        if use_user_systemd()
        else []
    )
    with log.open("a") as out:
        done = subprocess.run(
            [*scope, "scripts/isaac3.sh", SAVE_SCRIPT, str(run), "--epoch", str(point.epoch), "--kind", point.kind],
            cwd=REPO, env=env, stdout=out, stderr=subprocess.STDOUT, check=False, timeout=900,
        )
    return target if done.returncode == 0 and target.is_file() else None


def preserve_snapshots(run: Path, every: int, journal: Path) -> None:
    """Copy due saves for #20. A failed copy stays due until the trainer overwrites the file."""
    for point in snapshots_due(run, every):
        try:
            verified = preserve(run, point)
        except subprocess.TimeoutExpired:
            verified = None
        with journal.open("a") as log:
            log.write(json.dumps({"time": now(), "attempt": run.name, "action": "snapshot",
                                  "point": f"{point.kind}@{point.epoch}",
                                  "verified": str(verified) if verified else None}) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("asset", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--resume", type=Path, help="Verified checkpoint for the first attempt")
    parser.add_argument("--resume-epoch", type=int, help="Epoch of --resume")
    parser.add_argument("--attach", type=Path, help="Running attempt to supervise first")
    parser.add_argument("--next-attempt", type=int, default=1, help="Index of the first attempt this run starts")
    parser.add_argument("--max-stalls", type=int, default=3)
    parser.add_argument("--preserve-every", type=int, default=2000,
                        help="Copy the 最近存档 at multiples of this epoch; a multiple of 200")
    parser.add_argument("--hang-minutes", type=float, default=30)
    parser.add_argument("--first-epoch-minutes", type=float, default=120)
    args = parser.parse_args()
    if (args.resume is None) != (args.resume_epoch is None):
        parser.error("--resume and --resume-epoch go together")
    if args.preserve_every < 200 or args.preserve_every % 200:
        parser.error("--preserve-every must be a positive multiple of the 200-epoch 最近存档 interval")
    base = args.run.resolve()
    asset = args.asset.resolve(strict=True)
    hang_s, first_s = args.hang_minutes * 60, args.first_epoch_minutes * 60
    stop_file = base.with_name(base.name + ".STOP")
    journal = base.with_name(base.name + "-supervisor.jsonl")
    parent, parent_epoch, stalls = args.resume, args.resume_epoch or 0, 0
    attempt, pending = args.next_attempt, args.attach.resolve() if args.attach else None
    def copies(run: Path) -> Callable[[], None]:
        return lambda: preserve_snapshots(run, args.preserve_every, journal)

    while True:
        if pending:
            run, pending = pending, None
            code = attach(run, hang_s, first_s, copies(run))
        else:
            run = base if attempt == 1 else base.with_name(f"{base.name}-r{attempt}")
            attempt += 1
            code = launch(asset, run, parent, base.name, hang_s, first_s, copies(run))
        verified, chosen, rejected = None, None, []
        if code != 0:
            for point in resume_points(run):
                if point.epoch <= parent_epoch:
                    break
                try:
                    verified = preserve(run, point)
                except subprocess.TimeoutExpired:
                    verified = None
                if verified:
                    chosen = point
                    break
                rejected.append(f"{point.kind}@{point.epoch}")
        action, stalls = decide(code, new_epoch=chosen.epoch if chosen else None, parent_epoch=parent_epoch,
                                stalls=stalls, max_stalls=args.max_stalls, stop_requested=stop_file.exists())
        row = {"time": now(), "attempt": run.name, "returncode": code, "parent": str(parent) if parent else None,
               "parent_epoch": parent_epoch, "resumed_from": f"{chosen.kind}@{chosen.epoch}" if chosen else None,
               "rejected": rejected, "verified": str(verified) if verified else None, "action": action,
               "stalls": stalls}
        with journal.open("a") as log:
            log.write(json.dumps(row) + "\n")
        if action != "restart":
            return code
        if verified and chosen:
            parent, parent_epoch = verified, chosen.epoch
        time.sleep(60)  # let the driver release the previous context


if __name__ == "__main__":
    sys.exit(main())
