"""Exercise the real SAPG launch and its saved configuration, without starting Kit."""

import hashlib
import json
import os
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml


@unittest.skipUnless(os.environ.get("M6S_USD"), "set M6S_USD to the validated issue 13 assembly")
class M6STrainingRun(unittest.TestCase):
    def setUp(self):
        self.asset = Path(os.environ["M6S_USD"]).resolve()
        self.temp = TemporaryDirectory(dir=os.environ.get("M6S_TEST_DIR"))
        self.addCleanup(self.temp.cleanup)
        self.output = Path(self.temp.name) / "m6s-preflight"

    def launch(self, *args):
        subprocess.run(
            ["scripts/train_m6s.sh", str(self.asset), str(self.output), "--check-config", *args],
            env=dict(os.environ, CUDA_VISIBLE_DEVICES="", WANDB_MODE="offline"),
            check=True,
        )

    def test_initial_sapg_run_uses_table_i_and_no_evaluation_inputs(self):
        self.launch()
        config = yaml.safe_load((self.output / "resolved.yaml").read_text())
        env, params = config["env"], config["agent"]["params"]
        train, actor = params["config"], params["network"]
        critic = train["central_value_config"]
        self.assertEqual(env["assets"]["robot_profile"], "m6s-wuji")
        self.assertEqual(env["assets"]["m6s_usd"], str(self.asset))
        self.assertEqual([env[name + "_space"] for name in ("action", "observation", "state")], [27, 134, 156])
        self.assertFalse(params["load_checkpoint"] or params["load_path"] or env["assets"]["object_urdf"])
        self.assertFalse(env["reset"]["fixed_trajectory_file"])
        self.assertIsNone(env["reset"]["fixed_start_pose"])
        self.assertIsNone(env["reset"]["fixed_goal_pose"])
        self.assertEqual(env["reset"]["goal_sampling_type"], "delta")
        self.assertEqual(env["reset"]["tool_pose_attempts"], 64)
        self.assertEqual(env["assets"]["num_assets_per_type"], 100)
        self.assertEqual(
            env["assets"]["handle_head_types"], ["hammer", "screwdriver", "marker", "spatula", "eraser", "brush"]
        )
        self.assertEqual(env["seed"], params["seed"])
        self.assertEqual(env["sim"]["dt"], 1 / 120)
        self.assertEqual(env["decimation"], 2)
        self.assertEqual(env["scene"]["num_envs"], 24576)
        self.assertEqual(train["num_actors"], 24576)
        self.assertEqual(train["expl_coef_block_size"], 4096)
        self.assertEqual(train["horizon_length"], 16)
        self.assertEqual(train["seq_length"], 16)
        self.assertTrue(train["motion_telemetry"])
        self.assertEqual(train["minibatch_size"], 98304)
        self.assertEqual(critic["minibatch_size"], 98304)
        self.assertEqual(train["max_epochs"], 1_000_000)
        self.assertNotIn("recovery_interval", train)
        self.assertIsNone(env["termination"]["eval_success_tolerance"])
        self.assertEqual(train["train_dir"], str(self.output))
        self.assertEqual(train["full_experiment_name"], "0_m6s_wuji_sapg")
        self.assertTrue(train["ppo"] and critic["network"]["central_value"])
        self.assertEqual(train["use_others_experience"], "lf")
        self.assertEqual(train["off_policy_ratio"], 1)
        self.assertEqual(train["expl_type"], "mixed_expl_learn_param")
        self.assertEqual(train["expl_reward_type"], "entropy")
        self.assertEqual(train["expl_reward_coef_scale"], 0.005)
        self.assertEqual(train["entropy_coef"], 0)
        self.assertEqual(actor["space"]["continuous"]["fixed_sigma"], "coef_cond")
        self.assertEqual(actor["rnn"]["name"], "lstm")
        self.assertEqual(actor["rnn"]["units"], 1024)
        self.assertTrue(actor["rnn"]["before_mlp"])
        for network in (actor, critic["network"]):
            self.assertTrue(network["activation_checkpointing"])
            self.assertEqual(network["activation_chunk_rows"], 16384)
            self.assertEqual(network["mlp"]["units"], [1024, 1024, 512, 512])

    @unittest.skipUnless(os.getenv("M6S_TOOL_CACHE"), "set M6S_TOOL_CACHE and M6S_TOOL_CACHE_SHA256")
    def test_retry_records_the_selected_bake_and_its_input_fingerprint(self):
        self.launch()
        assets = yaml.safe_load((self.output / "resolved.yaml").read_text())["env"]["assets"]
        self.assertEqual(assets["m6s_tool_cache"], os.environ["M6S_TOOL_CACHE"])
        self.assertEqual(assets["m6s_tool_cache_sha256"], os.environ["M6S_TOOL_CACHE_SHA256"])

    @unittest.skipUnless(os.getenv("M6S_RESUME"), "set M6S_RESUME to the verified e10 archive")
    def test_resume_preflight_keeps_the_cap_and_identifies_the_exact_parent(self):
        parent = Path(os.environ["M6S_RESUME"]).resolve()
        self.launch("--resume", str(parent), "--recovery-copies")
        manifest = json.loads((self.output / "run.json").read_text())
        self.assertEqual(manifest["checkpoint"], str(parent))
        self.assertEqual(manifest["checkpoint_load_mode"], "resume")
        with parent.open("rb") as stream:
            self.assertEqual(manifest["checkpoint_sha256"], hashlib.file_digest(stream, "sha256").hexdigest())
        cfg = yaml.safe_load((self.output / "resolved.yaml").read_text())
        self.assertEqual(cfg["agent"]["params"]["config"]["max_epochs"], 1_000_000)
        self.assertEqual(cfg["agent"]["params"]["config"]["recovery_interval"], 25)

    def test_offline_check_links_the_sdk_record_to_the_exact_config_without_source_or_weights(self):
        self.launch()
        report = json.loads((self.output / "run.json").read_text())
        self.assertTrue(report["check_only"])
        self.assertEqual(report["wandb_mode"], "offline")
        self.assertEqual(report["run_id"], self.output.name)
        self.assertRegex(report["commit"], "^[0-9a-f]{40}$")
        self.assertEqual(report["config_sha256"], hashlib.sha256((self.output / "resolved.yaml").read_bytes()).hexdigest())
        self.assertEqual(report["asset_sha256"], hashlib.sha256(self.asset.read_bytes()).hexdigest())
        self.assertEqual(report["experiment"], "0_m6s_wuji_sapg")
        record = self.output / report["wandb_dir"] / f"run-{self.output.name}.wandb"
        self.assertGreater(record.stat().st_size, 0)
        self.assertFalse(list(record.parent.rglob("*.patch")))
        self.assertFalse(list(record.parent.rglob("*.py")))
        self.assertFalse(list(record.parent.rglob("*.usdc")))
        self.assertFalse(list(self.output.rglob("*.pth")))

    def test_direct_preflight_cannot_replace_hydra_or_run_metadata(self):
        (self.output / ".hydra").mkdir(parents=True)
        for name in ("resolved.yaml", "run.json", ".hydra/config.yaml", ".hydra/overrides.yaml"):
            (self.output / name).write_text("original")
        before = {p: p.read_bytes() for p in self.output.rglob("*") if p.is_file()}
        result = subprocess.run([
            "scripts/isaac3.sh", "isaacsimenvs/train.py", "--check_config", "--headless", "--viz", "none",
            "--task", "Isaacsimenvs-SimToolReal-M6S-Direct-v0", "--agent", "rl_games_sapg_cfg_entry_point",
            f"env.assets.m6s_usd='{self.asset}'", f"hydra.run.dir='{self.output}'",
        ], check=False, env=dict(os.environ, CUDA_VISIBLE_DEVICES="", WANDB_MODE="offline"), capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(str(self.output), result.stderr)
        self.assertEqual({p: p.read_bytes() for p in self.output.rglob("*") if p.is_file()}, before)

    def test_repeat_launch_cannot_replace_an_existing_experiment(self):
        self.output.mkdir()
        existing = self.output / "resolved.yaml"
        existing.write_text("kept: true\n")
        with self.assertRaises(subprocess.CalledProcessError):
            self.launch()
        self.assertEqual(existing.read_text(), "kept: true\n")
        self.assertEqual(list(self.output.iterdir()), [existing])


if __name__ == "__main__":
    unittest.main()
