"""Launch Isaac Sim PhysX without a visualizer."""

import argparse

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab_physx.physics import PhysxCfg


def main():
    parser = argparse.ArgumentParser()
    add_launcher_args(parser)
    parser.set_defaults(headless=True, visualizer=[])
    with launch_simulation(PhysxCfg(), parser.parse_args()):
        import omni.physx

        assert omni.physx.get_physx_interface() is not None
        print("Isaac Sim load OK")


if __name__ == "__main__":
    main()
