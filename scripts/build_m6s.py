"""Build the verified M6S + Wuji model in a new output directory."""

import argparse
from pathlib import Path

from isaacsimenvs.tasks.simtoolreal.m6s import build_m6s_asset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urdf", type=Path, required=True, help="Issue 10 full assembly URDF")
    parser.add_argument("--hand-mjcf", type=Path, required=True, help="Wuji 2.2 v2026.11.26 left.xml")
    parser.add_argument("--output-dir", type=Path, required=True, help="Must not exist yet")
    args = parser.parse_args()
    print(build_m6s_asset(args.urdf, args.hand_mjcf, args.output_dir))


if __name__ == "__main__":
    main()
