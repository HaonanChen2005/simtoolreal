"""Replay an actual allocator error through Kit logging without running a simulation."""

import argparse

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab_physx.physics import PhysxCfg

from isaacsimenvs.utils.training_run import PhysxTrainingGuard


def main():
    parser = argparse.ArgumentParser()
    add_launcher_args(parser)
    parser.set_defaults(headless=True, visualizer=[])
    with launch_simulation(PhysxCfg(), parser.parse_args()):
        import carb

        message = "PhysX error: PxgCudaDeviceMemoryAllocator failed to allocate memory 67108864 bytes! Result = 2"
        with PhysxTrainingGuard() as guard:
            carb.log("omni.physx.plugin", carb.logging.LEVEL_WARN, __file__, "replay", 1, "probe warning")
            guard.process_infos({}, [])
            carb.log("omni.physx.plugin", carb.logging.LEVEL_ERROR, __file__, "replay", 2, message)
            try:
                guard.process_infos({}, [])
            except RuntimeError as exc:
                assert message in str(exc)
            else:
                raise AssertionError("Failed PhysX step accepted by trainer")
        print("[test] Replayed PhysX allocation failure rejected before an update")


if __name__ == "__main__":
    main()
