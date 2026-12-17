"""Read an authenticated M6S archive on CPU before and after one reset-only scene reset."""

import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from omegaconf import OmegaConf
from rl_games.common.checkpoint_log import CheckpointLog

from dextoolbench.prepare_sources import sha256
from isaacsimenvs.tests.test_sapg_checkpoints import make_agent


def audit(path: Path):
    proof = json.loads(path.read_text())
    source = path.parent / proof["path"]
    if sha256(source) != proof["sha256"] or source.resolve() != Path(proof["stored"]):
        raise ValueError("Changed or relocated archive")
    config = OmegaConf.load(path.parent / ".hydra/config.yaml")
    with TemporaryDirectory() as directory, redirect_stdout(sys.stderr):
        agent, scene = make_agent(config, Path(directory) / "reset-only")
        try:
            agent.restore(str(source))
            saved = json.loads((Path(agent.experiment_dir) / "restore-state.jsonl").read_text())
            agent.vec_env.reset()
            restored = CheckpointLog.state_hashes(agent.get_full_state_weights())
            if (
                len(restored) != 11 or saved["source"] != saved["restored"] or saved["source"] != restored
                or scene.reset_count != 1 or (agent.epoch_num, agent.frame) != (proof["epoch"], proof["frame"])
                or agent.vec_env.success_tolerance != proof["success_tolerance"]
            ):
                raise ValueError("Restored state differs from the archive")
        finally:
            agent.writer.close()
    return {
        "source_sha256": proof["sha256"], "epoch": agent.epoch_num, "frame": agent.frame,
        "policy_steps": agent.vec_env.get_env_state()["policy_steps"], "success_tolerance": agent.vec_env.success_tolerance,
        "matching_before_and_after_reset": sorted(restored),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("verified", type=Path)
    print(json.dumps(audit(parser.parse_args().verified), indent=2, allow_nan=False))
