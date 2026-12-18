"""Run full-scale M6S training and resume from verified checkpoints after a crash (#17).

Usage: scripts/isaac3.sh scripts/supervise_m6s.py M6S_USD RUN_DIR [--max-stalls 3]

Attempts are RUN_DIR, RUN_DIR-r2, RUN_DIR-r3, ... Each one keeps the full
training scale. After a nonzero exit the newest intact checkpoint is preserved
with evidence/17-save.py and the next attempt resumes from that read-only copy.
Create RUN_DIR.STOP to stop after the current attempt.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from isaacsimenvs.utils.m6s_supervisor import EXPERIMENT, decide, resume_point

WRAPPER = """
evidence=$1
shift
group=/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup)
echo "$group" > "$evidence/cgroup"
cat "$group/memory.max" "$group/memory.swap.max" > "$evidence/limits"
nice -n 5 "$@" &
job=$!
echo "$job" > "$evidence/pid"
wait "$job"
status=$?
cat "$group/memory.events" > "$evidence/memory.events"
cat "$group/memory.peak" > "$evidence/memory.peak"
exit "$status"
"""


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def available_bytes() -> int:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("MemAvailable missing")


def run_attempt(asset: Path, run: Path, parent: Path | None, hang_s: float, first_s: float) -> int:
    monitor = run.with_name(run.name + "-monitor")
    monitor.mkdir()
    unit = f"simtoolreal-{run.name}"
    limit = int(available_bytes() * 0.92)
    train = ["scripts/train_m6s.sh", str(asset), str(run), "--recovery-copies"]
    if parent:
        train += ["--resume", str(parent)]
    command = ["systemd-run", "--user", "--quiet", "--scope", f"--unit={unit}", "-p", f"MemoryMax={limit}",
               "-p", "MemorySwapMax=0", "bash", "-c", WRAPPER, "monitor", str(monitor), *train]
    console = monitor / "console.log"
    (monitor / "launch.json").write_text(json.dumps(
        {"command": command, "memory_max_bytes": limit, "started": now()}, indent=2) + "\n")
    env = dict(os.environ, M6S_CONSOLE_LOG=str(console))
    with console.open("x") as out:
        proc = subprocess.Popen(command, cwd=REPO, env=env, stdout=out, stderr=subprocess.STDOUT)
    epochs = run / EXPERIMENT / "epochs.jsonl"
    started, reason = time.time(), None
    while proc.poll() is None:
        time.sleep(30)
        last = epochs.stat().st_mtime if epochs.is_file() else None
        if last is None and time.time() - started > first_s:
            reason = "no first epoch"
        elif last is not None and time.time() - last > hang_s:
            reason = "no new epoch"
        if reason:
            # A process stuck in a CUDA wait ignores SIGINT; stop the whole scope.
            subprocess.run(["systemctl", "--user", "stop", f"{unit}.scope"], check=False)
            try:
                proc.wait(timeout=300)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            break
    code = proc.returncode if reason is None else (proc.returncode or 1)
    (monitor / "exit.json").write_text(json.dumps(
        {"returncode": proc.returncode, "watchdog": reason, "finished": now()}, indent=2) + "\n")
    return code


def preserve(run: Path, epoch: int, kind: str, relative: Path) -> Path | None:
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    script = ".scratch/simtoolreal-reproduction/evidence/17-save.py"
    log = run.with_name(run.name + "-monitor") / f"preserve-{epoch:06d}-{kind}.log"
    with log.open("x") as out:
        done = subprocess.run(["scripts/isaac3.sh", script, str(run), "--epoch", str(epoch), "--kind", kind],
                              cwd=REPO, env=env, stdout=out, stderr=subprocess.STDOUT, check=False)
    target = run / "verified" / f"epoch-{epoch:06d}-{kind}" / run.name / relative
    return target if done.returncode == 0 and target.is_file() else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("asset", type=Path)
    ap.add_argument("run", type=Path)
    ap.add_argument("--resume", type=Path, help="Verified checkpoint for the first attempt")
    ap.add_argument("--resume-epoch", type=int, default=0)
    ap.add_argument("--max-stalls", type=int, default=3)
    ap.add_argument("--hang-minutes", type=float, default=30)
    ap.add_argument("--first-epoch-minutes", type=float, default=120)
    args = ap.parse_args()
    base = args.run.resolve()
    asset = args.asset.resolve(strict=True)
    stop_file = base.with_name(base.name + ".STOP")
    journal = base.with_name(base.name + "-supervisor.jsonl")
    parent, parent_epoch, stalls, attempt = args.resume, args.resume_epoch, 0, 1
    while True:
        run = base if attempt == 1 else base.with_name(f"{base.name}-r{attempt}")
        code = run_attempt(asset, run, parent, args.hang_minutes * 60, args.first_epoch_minutes * 60)
        point = resume_point(run)
        verified = None
        if code != 0 and point and point.epoch > parent_epoch:
            verified = preserve(run, point.epoch, point.kind, point.path)
        action, stalls = decide(code, new_epoch=point.epoch if verified and point else None, parent_epoch=parent_epoch,
                                stalls=stalls, max_stalls=args.max_stalls, stop_requested=stop_file.exists())
        row = {"time": now(), "attempt": run.name, "returncode": code, "parent": str(parent) if parent else None,
               "parent_epoch": parent_epoch, "newest": point.__dict__ | {"path": str(point.path)} if point else None,
               "verified": str(verified) if verified else None, "action": action, "stalls": stalls}
        with journal.open("a") as log:
            log.write(json.dumps(row) + "\n")
        if action != "restart":
            return code
        if verified and point:
            parent, parent_epoch = verified, point.epoch
        attempt += 1
        time.sleep(60)  # let the driver release the previous context


if __name__ == "__main__":
    sys.exit(main())
