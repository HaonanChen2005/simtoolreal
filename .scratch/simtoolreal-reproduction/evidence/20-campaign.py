"""Run new terminal-pose campaigns or audit the original, pre-terminal-pose protocol."""

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess

from dextoolbench.figure7 import training_binding

HERE = Path(__file__).resolve().parent
ROOT = Path.home() / "Desktop/simtoolreal-integration/outputs/spec-tickets/20/campaigns"
REVISED = "cbf260fa142afd413ba2cb061117c176632318dc"
RESULTS = ROOT.parent / "campaigns-v2"
LAUNCH_SHA256 = "d9cd3d33bd68f35d82fffb7eddaee8db89e568f1011aa7164efa33d663257ac7"


def checked(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Changed input: {path}")
    return data


def evaluator(worktree, legacy):
    # Read the recorded command as data. Do not source it or execute a shell.
    baseline = json.loads((HERE / "21-e10.json").read_text())
    launch = checked(ROOT / "e000010.launch", LAUNCH_SHA256)
    _, original, _, line = launch.decode().splitlines()
    if original != baseline["evaluation_commit"]:
        raise ValueError("The original launch and audit disagree")
    commit = original if legacy else REVISED
    cwd = worktree.resolve(strict=True)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=cwd).decode().strip()
    if head != commit or subprocess.check_output(
        ["git", "status", "--porcelain"], cwd=cwd
    ):
        raise ValueError(f"Expected clean evaluation commit {commit} in {cwd}")
    if legacy:
        source = checked(ROOT / "e000010/campaign.json", baseline["sha256"]["campaign"])
        code = json.loads(source)["campaign"]["code_sha256"]
    else:
        from dextoolbench.eval_m6s import pinned_evaluator

        code = pinned_evaluator(commit)["code_sha256"]
    for name, digest in code.items():
        checked(cwd / name, digest)
    tokens = shlex.split(line)
    i = tokens.index("flock")
    env = {**os.environ, **dict(token.split("=", 1) for token in tokens[:i])}
    env.pop("PYTHONPATH", None)  # Only the pinned worktree supplies the evaluator.
    return cwd, env, tokens, i, baseline, code, commit


def archive(verified):
    run = verified.resolve(strict=True).parent
    if verified.name != "verified.json":
        raise ValueError("Use #17's verified.json")
    subprocess.run(["sha256sum", "--strict", "--quiet", "-c", "SHA256SUMS"], cwd=run, check=True)
    proof = json.loads(verified.read_text())
    if run.name != proof["attempt_id"] or run / proof["path"] != Path(proof["stored"]):
        raise ValueError("Expected the original #17 archive")
    return run, proof


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("preflight", "run", "audit"))
    parser.add_argument("verified", type=Path)
    parser.add_argument("--evaluator", type=Path, default=Path.cwd(), help="Clean worktree at the pinned commit")
    parser.add_argument("--root", type=Path, help="Separate campaign root, default #20/campaigns-v2")
    parser.add_argument("--legacy", action="store_true", help="Read-only preflight or audit of the original protocol")
    args = parser.parse_args()
    if args.legacy and args.operation == "run":
        parser.error("Legacy experiments are read-only. Use the terminal-pose evaluator for new runs")
    cwd, env, tokens, i, baseline, code, commit = evaluator(args.evaluator, args.legacy)
    run, proof = archive(args.verified)
    run_id = f"e{proof['epoch']:06d}"
    if not args.legacy:
        run_id += "-v2"
    root = (args.root or (ROOT if args.legacy else RESULTS)).resolve()
    output = root / run_id
    if output.exists() and args.operation != "audit":
        if args.operation == "run":
            raise FileExistsError(f"Preserving the existing campaign: {output}")
        output = root / (run_id + "-preflight")
    for option, value in (
        ("--config-path", run / ".hydra/config.yaml"), ("--checkpoint-path", proof["stored"]),
        ("--run-id", run_id), ("--output-dir", output),
    ):
        tokens[tokens.index(option) + 1] = str(value)
    cpu = {**env, "CUDA_VISIBLE_DEVICES": ""}
    if args.operation == "audit":
        plan = json.loads((output / "plan.json").read_text())
    else:
        plan = json.loads(subprocess.check_output(tokens[i + 2:] + ["--check-inputs"], cwd=cwd, env=cpu))
    training = plan["policy"]["training"]
    if (
        plan["run_id"] != run_id or plan["output_dir"] != str(output) or plan["scope"] != "checkpoint"
        or not args.legacy and plan.get("evaluator") != {
            "git_commit": commit, "local_changes": False, "code_sha256": code,
        }
        or plan["trial_seeds"] != [42] or plan["policy"]["group_id"] != 0
        or any(plan["inputs"][k]["sha256"] != baseline["sha256"][k] for k in ("dataset", "m6s_usd", "model"))
        or any(proof[k] != v for k, v in {**training["epoch"], **training["archive"]}.items())
        or proof["experiment_id"] != baseline["epoch_log"]["experiment_id"]
        or training["resolved"]["sha256"] != proof["config_sha256"]
        or training_binding(plan["inputs"], plan["policy"]) != training
    ):
        raise ValueError("Plan differs from the verified checkpoint or e000010 protocol")
    if args.operation == "preflight":
        print(json.dumps(plan, indent=2, allow_nan=False))
        return
    if args.operation == "audit":
        report = output / "campaign.json"
        if json.loads(report.read_text())["campaign"]["code_sha256"] != code:
            raise ValueError("Campaign code differs from the selected evaluator")
        subprocess.run([tokens[i + 2], HERE / "21-e10.py", report, "--verified", args.verified.resolve()],
                       cwd=cwd, env=cpu, check=True)
        return
    root.mkdir(parents=True, exist_ok=True)
    with output.with_suffix(".launch").open("x") as launch:
        print(datetime.now().astimezone().isoformat(), commit, f"cd {cwd}",
              shlex.join(tokens), sep="\n", file=launch)
    with output.with_suffix(".batch.log").open("x") as log:
        subprocess.run(tokens[i:], cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    report = json.loads((output / "campaign.json").read_text())
    if report["campaign"]["code_sha256"] != code or plan != json.loads((output / "plan.json").read_text()):
        raise ValueError("Evaluation code or preflight inputs changed")
    print(json.dumps(report["overall"], indent=2))


if __name__ == "__main__":
    main()
