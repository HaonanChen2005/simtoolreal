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
    if getattr(env.assets, "m6s_usd", None):
        asset = Path(env.assets.m6s_usd)
        report["asset_sha256"] = hashlib.sha256(asset.read_bytes()).hexdigest()
        report["model_sha256"] = hashlib.sha256(asset.with_name("model.json").read_bytes()).hexdigest()

    manifest = run_dir / "run.json"
    manifest.write_text(json.dumps(report, indent=2) + "\n")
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

    failure = None

    def __enter__(self):
        import carb

        def receive(source, level, filename, line_number, message):
            if level >= carb.logging.LEVEL_ERROR and source.startswith("omni.physx") and self.failure is None:
                self.failure = message

        self.logging = carb.logging.acquire_logging()
        self.listener = self.logging.add_logger(receive)
        return self

    def __exit__(self, *args):
        self.logging.remove_logger(self.listener)

    def check(self):
        if self.failure is not None:
            raise RuntimeError(f"Discarding failed PhysX rollout: {self.failure}")

    def process_infos(self, infos, done_indices, **kwargs):
        self.check()

    def after_steps(self):
        self.check()
