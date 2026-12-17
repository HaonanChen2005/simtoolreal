"""Run one full-size launch in its own transient cgroup, under the shared GPU lock."""

import argparse
import csv
import json
import os
import subprocess
from datetime import datetime
from pathlib import Path


def mem_kib(path, name):
    for line in path.read_text().splitlines():
        if line.startswith(name + ":"):
            return int(line.split()[1])
    return 0


def gpu(query):
    try:
        return subprocess.check_output(
            ["nvidia-smi", "-i", "0", "--format=csv,noheader,nounits", query], text=True, timeout=3
        ).strip()
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return ""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("asset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--check-config", action="store_true")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--recovery-copies", action="store_true")
    args = parser.parse_args()
    run = args.output.resolve()
    logs = run.with_name(run.name + "-monitor")
    logs.mkdir()
    available = mem_kib(Path("/proc/meminfo"), "MemAvailable")
    # A private cgroup limits only this new job. Leave 5 GiB for other users of RAM.
    cap = (available - 5 * 1024**2) * 1024
    if cap <= 0:
        raise SystemExit("Insufficient host RAM even before launch")
    command = ["scripts/train_m6s.sh", str(args.asset.resolve()), str(run)]
    if args.check_config:
        command.append("--check-config")
    if args.recovery_copies:
        command.append("--recovery-copies")
    if args.resume:
        command.extend(["--resume", str(args.resume.resolve(strict=True))])
    scope = [
        "systemd-run", "--user", "--quiet", "--scope", "--unit=simtoolreal-" + run.name,
        "-p", f"MemoryMax={cap}", "-p", "MemorySwapMax=0",
        "bash", "-c", """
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
        """, "monitor", str(logs), *command,
    ]
    print(f"{run.name} MemAvailable={available} KiB, MemoryMax={cap} bytes, output={logs}", flush=True)
    meta = {"command": scope, "available_kib": available, "memory_max_bytes": cap, "started": datetime.now().isoformat()}
    (logs / "launch.json").write_text(json.dumps(meta, indent=2) + "\n")
    with (logs / "console.log").open("x") as log, (logs / "resources.csv").open("x", buffering=1) as samples:
        job = subprocess.Popen(
            scope, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
            env={**os.environ, "M6S_CONSOLE_LOG": str(logs / "console.log")},
        )
        writer = csv.writer(samples)
        writer.writerow([
            "timestamp", "available_kib", "rss_kib", "cgroup_bytes", "gpu_used_mib", "gpu_free_mib",
            "gpu_util_percent", "gpu_process_mib",
        ])
        while job.poll() is None:
            try:
                pid = (logs / "pid").read_text().strip()
                group = Path((logs / "cgroup").read_text().strip())
                rss = mem_kib(Path(f"/proc/{pid}/status"), "VmRSS")
                current = int((group / "memory.current").read_text())
                available = mem_kib(Path("/proc/meminfo"), "MemAvailable")
                gpu_data = gpu("--query-gpu=memory.used,memory.free,utilization.gpu").split(", ")
                processes = dict(line.split(", ", 1) for line in gpu("--query-compute-apps=pid,used_gpu_memory").splitlines() if ", " in line)
                writer.writerow([
                    datetime.now().isoformat(), available, rss, current,
                    *(gpu_data if len(gpu_data) == 3 else [""] * 3), processes.get(pid),
                ])
            except (OSError, ValueError):
                pass  # Process and cgroup files appear during launch and disappear on exit.
            try:
                job.wait(timeout=1 if (logs / "pid").exists() else 0.05)
            except subprocess.TimeoutExpired:
                pass
    result = {"returncode": job.returncode, "finished": datetime.now().isoformat()}
    (logs / "exit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)
    raise SystemExit(job.returncode)


if __name__ == "__main__":
    main()
