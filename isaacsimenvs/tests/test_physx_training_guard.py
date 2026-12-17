"""Replay the two recorded allocator failures at the trainer's console boundary."""

import tempfile
import unittest
from pathlib import Path

from isaacsimenvs.utils.training_run import PhysxTrainingGuard


class TestSolverFailure(unittest.TestCase):
    def test_failed_physics_must_not_reach_an_update_even_if_a_worker_logged_it(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "console.log"
            path.write_text("[Warning] [omni.physx.plugin] probe warning\n")
            with PhysxTrainingGuard(path) as guard:
                guard.check()
                with path.open("a") as out:
                    out.write("Policy 0: 2026-12-17T18:16:35Z [592,209ms] [Error] [omni.ph")
                guard.process_infos({}, [])
                with path.open("a") as out:
                    out.write("ysx.plugin] PhysX error: PxgCudaDeviceMemoryAllocator failed to allocate memory "
                              "50331648 bytes! Result = 2, FILE PxgCudaMemoryAllocator.cpp, LINE 164\n")
                with self.assertRaisesRegex(RuntimeError, "50331648 bytes"):
                    guard.process_infos({}, [])
                with self.assertRaisesRegex(RuntimeError, "50331648 bytes"):
                    guard.after_steps()

    def test_solver_failure_during_creation_prevents_training(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "console.log"
            path.write_text("[Error] [omni.physx.plugin] PhysX error: GPU zero bodies fail to launch kernel!!\n")
            with PhysxTrainingGuard(path) as guard, self.assertRaisesRegex(RuntimeError, "launch kernel"):
                guard.check()


if __name__ == "__main__":
    unittest.main()
