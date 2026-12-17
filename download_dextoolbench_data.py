from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

from dextoolbench.data_paths import OFFICIAL_DATA
from dextoolbench.download import DEFAULT_DOWNLOAD_URL, download_and_extract_zip
from dextoolbench.metadata import (
    ALL_OBJECT_CATEGORIES,
    ALL_OBJECT_NAMES,
    DEXTOOLBENCH_DATA_STRUCTURE,
    OBJECT_NAME_TO_CATEGORY,
)

DEFAULT_DATA_FOLDER = OFFICIAL_DATA


# ── Helpers ───────────────────────────────────────────────────────────────────
def get_all_entries() -> list[tuple[str, str, str]]:
    """Return all (object_category, object_name, task_name) triples."""
    entries = []
    for (
        object_category,
        object_name_to_task_names,
    ) in DEXTOOLBENCH_DATA_STRUCTURE.items():
        for object_name, task_names in object_name_to_task_names.items():
            for task_name in task_names:
                entries.append((object_category, object_name, task_name))
    return entries


def resolve_entries(
    object_category: str | None,
    object_name: str | None,
    task_name: str | None,
) -> list[tuple[str, str, str]]:
    """Filter the data structure down to the requested entries with validation."""
    all_entries = get_all_entries()

    # ── Validate inputs ──
    if (
        object_category is not None
        and object_category not in DEXTOOLBENCH_DATA_STRUCTURE
    ):
        raise ValueError(
            f"Unknown object_category '{object_category}'. "
            f"Choose from: {ALL_OBJECT_CATEGORIES}"
        )

    if object_name is not None and object_name not in OBJECT_NAME_TO_CATEGORY:
        raise ValueError(
            f"Unknown object_name '{object_name}'. Choose from: {ALL_OBJECT_NAMES}"
        )

    if object_name is not None and object_category is not None:
        expected_category = OBJECT_NAME_TO_CATEGORY[object_name]
        if expected_category != object_category:
            raise ValueError(
                f"object_name '{object_name}' belongs to category "
                f"'{expected_category}', not '{object_category}'"
            )

    if task_name is not None:
        # Collect valid task names for the selected scope
        valid_task_names: set[str] = set()
        for (
            entry_object_category,
            object_name_to_task_names,
        ) in DEXTOOLBENCH_DATA_STRUCTURE.items():
            if object_category is not None and entry_object_category != object_category:
                continue
            for entry_object_name, task_names in object_name_to_task_names.items():
                if object_name is not None and entry_object_name != object_name:
                    continue
                valid_task_names.update(task_names)
        if task_name not in valid_task_names:
            raise ValueError(
                f"Unknown task_name '{task_name}' for the selected scope. "
                f"Valid tasks: {sorted(valid_task_names)}"
            )

    # ── Filter ──
    filtered = []
    for entry_object_category, entry_object_name, entry_task_name in all_entries:
        if object_category is not None and entry_object_category != object_category:
            continue
        if object_name is not None and entry_object_name != object_name:
            continue
        if task_name is not None and entry_task_name != task_name:
            continue
        filtered.append((entry_object_category, entry_object_name, entry_task_name))

    return filtered


def print_all_options() -> None:
    """Pretty-print every (object_category / object_name / task_name) triple."""
    print("=" * 70)
    print("DexToolBench Data Structure")
    print("=" * 70)
    total = 0
    for object_category in sorted(DEXTOOLBENCH_DATA_STRUCTURE):
        print(f"\n  {object_category}/")
        for object_name in sorted(DEXTOOLBENCH_DATA_STRUCTURE[object_category]):
            print(f"    {object_name}/")
            for task_name in DEXTOOLBENCH_DATA_STRUCTURE[object_category][object_name]:
                print(f"      - {task_name}")
                total += 1
    print(f"\nTotal: {total} task datasets")
    print("=" * 70)
    print()
    print("Filter examples:")
    print("  Download everything:          python download_dextoolbench_data.py")
    print(
        "  One category:                 python download_dextoolbench_data.py --object-category hammer"
    )
    print(
        "  One object:                   python download_dextoolbench_data.py --object-name claw_hammer"
    )
    print(
        "  One task across a category:   python download_dextoolbench_data.py --object-category hammer --task-name swing_down"
    )
    print(
        "  One specific dataset:         python download_dextoolbench_data.py --object-name claw_hammer --task-name swing_down"
    )
    print()


# ── Args ──────────────────────────────────────────────────────────────────────
@dataclass
class DownloadArgs:
    """Download DexToolBench task data.

    With no filters, downloads ALL datasets. Use --object-category,
    --object-name, and --task-name to narrow the selection.
    Pass --list to see every available option without downloading.
    """

    download_url: str = DEFAULT_DOWNLOAD_URL
    data_folder: Path = DEFAULT_DATA_FOLDER

    # Filters (None = all)
    object_category: str | None = None
    object_name: str | None = None
    task_name: str | None = None

    # Utility
    list: bool = False
    """Print all available options and exit (no downloads)."""

    @property
    def download_url_no_trailing_slash(self) -> str:
        if self.download_url.endswith("/"):
            return self.download_url[:-1]
        return self.download_url


# ── Download logic ────────────────────────────────────────────────────────────
def run_download(args: DownloadArgs) -> None:
    if args.list:
        print_all_options()
        return

    entries = resolve_entries(
        object_category=args.object_category,
        object_name=args.object_name,
        task_name=args.task_name,
    )

    if len(entries) == 0:
        print("No matching datasets found.")
        return

    print(f"Will download {len(entries)} dataset(s):\n")
    for object_category, object_name, task_name in entries:
        print(f"  {object_category}/{object_name}/{task_name}")
    print()

    for object_category, object_name, task_name in entries:
        # URL:  <base>/dextoolbench/data/<category>/<object>/<task>.zip
        url = (
            f"{args.download_url_no_trailing_slash}"
            f"/dextoolbench/data/{object_category}/{object_name}/{task_name}.zip"
        )
        download_and_extract_zip(
            url,
            args.data_folder / object_category / object_name,
            required=("cam_K.txt", "rgb/*.png", "depth/*.png"),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=DownloadArgs.__doc__)
    parser.add_argument(
        "--download-url", "--download_url", default=DEFAULT_DOWNLOAD_URL
    )
    parser.add_argument(
        "--data-folder", "--data_folder", type=Path, default=DEFAULT_DATA_FOLDER
    )
    parser.add_argument("--object-category", "--object_category")
    parser.add_argument("--object-name", "--object_name")
    parser.add_argument("--task-name", "--task_name")
    parser.add_argument(
        "--list", action="store_true", help="List all tasks without downloading."
    )
    run_download(DownloadArgs(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
