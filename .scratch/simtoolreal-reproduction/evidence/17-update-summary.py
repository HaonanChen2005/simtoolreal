"""Condense all matched controls and retain the source and result digests."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(folder, width, suffix):
    checks = []
    for idx in (0, 3, "cycle"):
        masks = ["none", "dense"] if idx == "cycle" else ["none", "sparse", "dense", "local"]
        for mask in masks:
            prefix = f"{mask}-{idx}-"
            old = folder / f"{prefix}0.json"
            new = folder / f"{prefix}{width}{suffix}.json"
            base, trial = read(old), read(new)
            item: dict[str, Any] = {"case": prefix[:-1], "reference": digest(old), "candidate": digest(new)}
            assert base["rows"] == 0 and trial["rows"] == width
            assert trial["matched"] and trial["kind"] == base["kind"] == "synthetic"
            for network in ("actor", "critic"):
                before, after = base[network], trial[network]
                row: dict[str, Any] = {
                    "peak_mib": [before["peak"] / 2**20, after["peak"] / 2**20],
                    "reserved_mib": [before["reserved"] / 2**20, after["reserved"] / 2**20],
                }
                item[network] = row
                if idx == "cycle":
                    continue
                for key in ("inputs", "normalized", "rows", "steps", "stats", "scaler", "adam_steps"):
                    assert after[key] == before[key]
                row.update({k: after[k] for k in ("rows", "steps", "loss", "out", "raw", "grad", "parameter")})
                row["exact_fields"] = len(before["inputs"]) + len(before["stats"]) + 1
                details = after["differences"]
                row["cosine_min"] = min(v["cosine"] for key, v in details.items() if key.startswith("grad/")
                                        and v["cosine"] is not None)
                if network == "actor":
                    row["clip_changed"] = after["clip_mask_changed"]
                    row["clip_fraction"] = after["clip_mask_fraction"]
                    row["exact_output_fields"] = [
                        k for k, v in details.items() if k.startswith("out/") and not v["different"]
                    ]
            if idx == "cycle":
                assert all(trial[k] == base[k] for k in ("steps", "sizes", "adam_steps", "scaler", "lr", "buffers"))
                item.update({k: trial[k] for k in ("steps", "sizes", "adam_steps", "scaler", "lr", "kl_delta")})
                item["seconds"] = [base["seconds"], trial["seconds"]]
            checks.append(item)
    return checks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--width", type=int, default=16384)
    parser.add_argument("--suffix", default="-check")
    args = parser.parse_args()
    print(json.dumps(summarize(args.folder, args.width, args.suffix), indent=2))
