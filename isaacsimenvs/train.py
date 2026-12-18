r"""Train an isaacsimenvs task with our vendored rl_games.

Pipeline:
    argparse (--task, --agent, launcher, wandb/video flags)
        ↓
    @hydra_task_config_with_yaml  (configclass defaults ← task YAML overlay ← Hydra CLI)
        ↓
    launch_simulation (starts Kit for the configured PhysX backend)
        ↓
    gym.make(task_id, cfg=env_cfg)  → DirectRLEnv wrapped by gym.Wrapper
        ↓
    isaaclab_rl.RlGamesVecEnvWrapper (via register_rlgames_env — clipping,
                                      device bridging, obs-group routing)
        ↓
    rl_games.torch_runner.Runner (PPO / SAPG — both live in ./rl_games/)

CLI shape:
    python isaacsimenvs/train.py \
        --task Isaacsimenvs-SimToolReal-Direct-v0 \
        --agent rl_games_sapg_cfg_entry_point \
        --headless --capture_viewer \
        --wandb_activate --wandb_project X --wandb_name Y \
        env.scene.num_envs=4096 \
        agent.params.config.max_epochs=200 \
        agent.params.config.minibatch_size=16384 \
        agent.params.seed=42
"""

from __future__ import annotations

import argparse
import math
import sys
from contextlib import ExitStack
from pathlib import Path


def main() -> None:
    from isaaclab.app import add_launcher_args, launch_simulation

    parser = argparse.ArgumentParser(description="Train isaacsimenvs task via rl_games.")
    # --- Task/agent selection ---
    parser.add_argument("--task", required=True, help="Gym task id, e.g. Isaacsimenvs-SimToolReal-Direct-v0")
    parser.add_argument(
        "--agent",
        default="rl_games_cfg_entry_point",
        help="Key in gym.register kwargs for the rl_games YAML. "
        "Use rl_games_sapg_cfg_entry_point for SAPG.",
    )
    # --- Runtime toggles ---
    parser.add_argument("--physx_log", type=Path, help="Guard training against solver errors in this Kit console")
    parser.add_argument("--check_config", action="store_true", help="Save resolved configuration without starting Kit")
    parser.add_argument("--test", action="store_true", help="Run inference (player) instead of training")
    parser.add_argument("--checkpoint", default=None, help="Path to .pth to restore")
    parser.add_argument(
        "--checkpoint_load_mode",
        choices=("resume", "weights"),
        default="resume",
        help="resume restores optimizer/rollout/env state; weights starts fresh from model weights.",
    )
    parser.add_argument("--rl_device", default="cuda:0")
    parser.add_argument("--sim_device", default=None)
    parser.add_argument("--headless", action="store_true")
    # --- Video ---
    parser.add_argument("--capture_video", action="store_true", help="Capture the active visualizer to MP4")
    parser.add_argument("--video_interval", type=int, default=10)
    parser.add_argument("--video_capture_frames", type=int, default=120)
    parser.add_argument("--video_fps", type=int, default=30)
    # --- Pose-only interactive HTML viewer (no cameras / no renderer) ---
    parser.add_argument(
        "--capture_viewer",
        action="store_true",
        help="Write periodic pose-only interactive HTML viewers; does not enable Isaac cameras.",
    )
    parser.add_argument("--capture_viewer_len", type=int, default=600)
    parser.add_argument("--capture_viewer_interval", type=int, default=6000)
    parser.add_argument("--capture_viewer_env_id", type=int, default=0)
    parser.add_argument("--capture_viewer_wandb_key", default="interactive_viewer")
    parser.add_argument(
        "--capture_viewer_github_raw_base",
        default="",
        help="GitHub raw base URL used by the browser to fetch robot URDF meshes.",
    )
    parser.add_argument(
        "--capture_viewer_url_check",
        choices=("skip", "warn", "error"),
        default="skip",
        help="Whether to HEAD-check the robot URDF URL before writing viewer HTML.",
    )
    # --- wandb ---
    tracking = parser.add_mutually_exclusive_group()
    tracking.add_argument("--wandb_activate", action="store_true")
    tracking.add_argument("--wandb_metrics_only", action="store_true", help="Trace SAPG without source uploads")
    parser.add_argument("--wandb_project", default="isaacsimenvs")
    parser.add_argument("--wandb_group", default="")
    parser.add_argument("--wandb_entity", default="")
    parser.add_argument("--wandb_name", default="", help="Defaults to agent_cfg.params.config.name")
    parser.add_argument("--wandb_tags", nargs="*", default=[])
    parser.add_argument("--wandb_notes", default="")
    parser.add_argument("--wandb_logcode_dir", default="")
    add_launcher_args(parser)
    args_cli, hydra_args = parser.parse_known_args()
    if args_cli.checkpoint and not Path(args_cli.checkpoint).is_file():
        parser.error(f"checkpoint not found: {args_cli.checkpoint}")
    if args_cli.sim_device:
        args_cli.device = args_cli.sim_device

    # Keep the project's CLI while using Lab 3's built-in recorder.
    if args_cli.capture_video:
        args_cli.video = True
        args_cli.video_length = args_cli.video_capture_frames
        args_cli.enable_cameras = True
        # default_visualizer_cfg contains camera settings only. Select a
        # concrete Kit visualizer for recording when the CLI omitted --viz.
        if args_cli.visualizer is None:
            args_cli.visualizer = ["kit"]
            args_cli.headless = True

    # Hand the leftover key=value tokens to Hydra via sys.argv.
    sys.argv = [sys.argv[0], *hydra_args,
                "+hydra.callbacks.training_directory._target_=simtoolreal_shared.hydra_output.NewTrainingDirectory"]

    from isaacsimenvs.utils.hydra_utils import hydra_task_config_with_yaml

    @hydra_task_config_with_yaml(args_cli.task, args_cli.agent)
    def run(env_cfg, agent_cfg: dict) -> None:
        from hydra.core.hydra_config import HydraConfig

        env_cfg.sim.device = args_cli.device
        env_cfg.seed = int(agent_cfg["params"]["seed"])
        run_dir = Path(HydraConfig.get().runtime.output_dir)
        if args_cli.physx_log == run_dir / "console.log":
            # The optional external monitor already redirects both streams itself.
            import os

            with args_cli.physx_log.open("x") as log:
                os.dup2(log.fileno(), 1)
                os.dup2(log.fileno(), 2)
        train = agent_cfg["params"]["config"]
        train.update(train_dir=str(run_dir), device=args_cli.rl_device, device_name=args_cli.rl_device)
        tracking_run = None
        if args_cli.check_config or args_cli.wandb_metrics_only:
            import yaml

            # The Hydra snapshot still contains interpolations and serialized spaces.
            resolved = {"env": env_cfg.to_dict(), "agent": agent_cfg}
            with (run_dir / "resolved.yaml").open("x") as snapshot:
                yaml.safe_dump(resolved, snapshot, sort_keys=False)
            if args_cli.wandb_metrics_only:
                from isaacsimenvs.utils.training_run import start_metrics_run

                tracking_run = start_metrics_run(run_dir, args_cli, env_cfg, agent_cfg)
            if args_cli.check_config:
                if tracking_run:
                    tracking_run.finish()
                return
        with launch_simulation(env_cfg, args_cli), ExitStack() as contexts:
            # Kit can exit the process on close. Flush the SDK inside its context.
            if tracking_run:
                contexts.enter_context(tracking_run)
            guard = None
            if args_cli.physx_log and not args_cli.test:
                from isaacsimenvs.utils.training_run import PhysxTrainingGuard

                guard = contexts.enter_context(PhysxTrainingGuard(args_cli.physx_log))
            run_agent(env_cfg, agent_cfg, guard)

    def run_agent(env_cfg, agent_cfg: dict, guard) -> None:
        import gymnasium as gym
        from hydra.core.hydra_config import HydraConfig
        from omegaconf import OmegaConf
        from rl_games.torch_runner import Runner

        from isaacsimenvs.utils.rlgames_utils import (
            EnvStatsAlgoObserver,
            MultiObserver,
            register_rlgames_env,
        )

        hydra_run_dir = HydraConfig.get().runtime.output_dir

        if args_cli.capture_video:
            from isaaclab_rl.entrypoints.common import apply_video_recording

            apply_video_recording(
                env_cfg, hydra_run_dir, args_cli, subdir="play" if args_cli.test else "train"
            )
            for recorder in env_cfg.video_recorders:
                recorder.fps = args_cli.video_fps

        env = gym.make(args_cli.task, cfg=env_cfg)
        train = agent_cfg["params"]["config"]
        if train.get("motion_telemetry") and not args_cli.test:
            from isaacsimenvs.utils.m6s_motion import MotionWindow

            MotionWindow.attach(
                env.unwrapped, Path(hydra_run_dir) / "motion.jsonl",
                block=train["expl_coef_block_size"], horizon=train["horizon_length"],
            )

        if args_cli.capture_viewer:
            from isaacsimenvs.tasks.simtoolreal.pose_viewer import (
                SimToolRealPoseViewerWrapper,
            )

            env = SimToolRealPoseViewerWrapper(
                env,
                output_dir=Path(hydra_run_dir) / "interactive_viewer",
                capture_len=args_cli.capture_viewer_len,
                capture_interval=args_cli.capture_viewer_interval,
                env_id=args_cli.capture_viewer_env_id,
                wandb_key=args_cli.capture_viewer_wandb_key,
                github_raw_base=args_cli.capture_viewer_github_raw_base,
                url_check=args_cli.capture_viewer_url_check,
            )

        # Clip bounds live in the rl_games YAML (params.env.*). Default to
        # +inf if absent so a task without clip YAML just runs unbounded —
        # matches isaacgymenvs's `cfg["env"].get("clipObservations", np.Inf)`.
        clip_obs = float(agent_cfg["params"]["env"].get("clip_observations", math.inf))
        clip_actions = float(agent_cfg["params"]["env"].get("clip_actions", math.inf))
        register_rlgames_env(
            env,
            rl_device=args_cli.rl_device,
            clip_obs=clip_obs,
            clip_actions=clip_actions,
        )

        observers = [EnvStatsAlgoObserver()]
        if guard:
            guard.check()
            observers.insert(0, guard)
        if args_cli.wandb_activate:
            from isaacsimenvs.utils.wandb_utils import WandbAlgoObserver

            # WandbAlgoObserver expects attribute access (cfg.wandb_project,
            # cfg.wandb_notes, …) and also passes cfg to omegaconf_to_dict
            # for wandb.config upload. OmegaConf satisfies both.
            wandb_cfg = OmegaConf.create(
                {
                    "wandb_activate": True,
                    "wandb_project": args_cli.wandb_project,
                    "wandb_group": args_cli.wandb_group,
                    "wandb_entity": args_cli.wandb_entity,
                    "wandb_name": args_cli.wandb_name or agent_cfg["params"]["config"]["name"],
                    "wandb_tags": list(args_cli.wandb_tags),
                    "wandb_notes": args_cli.wandb_notes,
                    "wandb_logcode_dir": args_cli.wandb_logcode_dir,
                }
            )
            observers.append(WandbAlgoObserver(wandb_cfg))

        runner = Runner(MultiObserver(observers))
        runner.load(agent_cfg)
        runner.reset()
        runner.run(
            {
                "train": not args_cli.test,
                "play": args_cli.test,
                "checkpoint": args_cli.checkpoint,
                "checkpoint_load_mode": args_cli.checkpoint_load_mode,
            }
        )
        env.close()

    run()


if __name__ == "__main__":
    main()
