"""Link a local Hydra experiment to W&B without publishing code or input files."""

import hashlib
import json
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path


def start_metrics_run(run_dir, args, env, agent):
    """Start tracking before scene allocation so a failed launch is identifiable."""
    import wandb
    from wandb.integration import tensorboard

    train = agent["params"]["config"]
    report = {
        "run_id": run_dir.name,
        "project": args.wandb_project,
        "task": args.task,
        "agent": args.agent,
        "experiment": train["full_experiment_name"],
        "check_only": args.check_config,
        "checkpoint": args.checkpoint,
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "config_sha256": hashlib.sha256((run_dir / "resolved.yaml").read_bytes()).hexdigest(),
        "versions": {
            "python": platform.python_version(),
            **{name: version(name) for name in ("isaacsim", "isaaclab", "torch", "numpy", "wandb")},
        },
    }
    if args.checkpoint:
        report["checkpoint_load_mode"] = args.checkpoint_load_mode
        with Path(args.checkpoint).open("rb") as stream:
            report["checkpoint_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    if getattr(env.assets, "m6s_usd", None):
        asset = Path(env.assets.m6s_usd)
        report["asset_sha256"] = hashlib.sha256(asset.read_bytes()).hexdigest()
        report["model_sha256"] = hashlib.sha256(asset.with_name("model.json").read_bytes()).hexdigest()

    manifest = run_dir / "run.json"
    with manifest.open("x") as stream:
        stream.write(json.dumps(report, indent=2) + "\n")
    settings = wandb.Settings(
        console="off", disable_git=True, disable_code=True, save_code=False,
        x_disable_meta=True, x_save_requirements=False,
    )
    # Never publish paths, command lines, source, checkpoints or environment data.
    public = {k: v for k, v in report.items() if k != "checkpoint"}
    public.update({"seed": env.seed, "num_envs": env.scene.num_envs})
    for key in ("horizon_length", "expl_coef_block_size", "minibatch_size", "expl_reward_coef_scale"):
        public[key] = train[key]
    public["critic_minibatch_size"] = train["central_value_config"]["minibatch_size"]
    summaries = run_dir / train["full_experiment_name"] / "summaries"
    tensorboard.patch(save=False, tensorboard_x=True, root_logdir=str(summaries))
    run = wandb.init(
        project=args.wandb_project, id=run_dir.name, name=run_dir.name, dir=str(run_dir),
        group=args.wandb_group or None,
        mode="offline" if args.check_config else None,
        config=public, settings=settings,
    )
    report.update(
        run_id=run.id, wandb_mode=run.settings.mode,
        wandb_dir=str(Path(run.dir).parent.relative_to(run_dir)),
        wandb_url=None if run.offline else run.url,
    )
    manifest.write_text(json.dumps(report, indent=2) + "\n")
    print(f"[tracking] {run.id} ({run.settings.mode}) {manifest}")
    return run


class PhysxTrainingGuard:
    """Kit may report a broken solver without raising from env.step()."""

    def __init__(self, console):
        self.console = Path(console)
        self.fragment = ""
        self.failure = None

    def __enter__(self):
        # A Python callback from a PhysX worker can block on the interpreter
        # while the main thread waits for the solver. Read Kit's output instead.
        self.log = self.console.open(encoding="utf-8", errors="replace")
        return self

    def __exit__(self, *args):
        self.log.close()

    def check(self):
        new = self.log.read()
        if new and self.failure is None:
            lines = (self.fragment + new).split("\n")
            self.fragment = lines[-1]
            for line in lines:
                if "[Error] [omni.physx" in line or "[Fatal] [omni.physx" in line:
                    self.failure = line
                    break
        if self.failure is not None:
            raise RuntimeError(f"Discarding failed PhysX rollout: {self.failure}")

    def process_infos(self, infos, done_indices, **kwargs):
        self.check()

    def after_steps(self):
        self.check()
