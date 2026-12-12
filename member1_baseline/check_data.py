"""Final Project - Member 1: verify and freeze the clean HW4 dataset.

The backdoor experiments will create poisoned copies of the client data. To be sure
that the baseline is measured on the original, untouched data, this script checks
the clean files and records a SHA-256 fingerprint of each one.

Checks:
  * every file has the 1,040 feature columns of feature_columns.json, in that order
  * no missing or infinite values, labels only 0-4, label matches the family name
  * no sample_id appears in two files (no client/test overlap, no duplicates)
  * global_test.csv is separate from all client files

Writes results/member1_baseline/data_manifest.json (sizes, class counts, hashes).
If a later run reports different hashes, the clean data was modified.

Run from the repository root:
    python member1_baseline/check_data.py
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "member2_client1"))
import fl_common as C  # noqa: E402

FILES = ["client1.csv", "client2.csv", "client3.csv", "global_test.csv"]
OUT = ROOT / "results" / "member1_baseline"


def sha256(path):
    """SHA-256 of a file, read in chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    feats, label_map = C.load_feature_info()
    families = C.family_names()
    manifest = {"n_features": len(feats), "label_map": label_map, "files": {}}
    seen = {}      # sample_id -> file, to detect overlaps between files
    problems = []

    for name in FILES:
        path = C.DATA_DIR / name
        d = pd.read_csv(path)

        # Column layout: 4 metadata columns, then exactly the shared feature list.
        if list(d.columns[4:]) != feats:
            problems.append(f"{name}: feature columns differ from feature_columns.json")
        X = d[feats].to_numpy(dtype="float64")
        if not np.isfinite(X).all():
            problems.append(f"{name}: NaN or infinite feature values")
        if not set(d["label"].unique()) <= set(label_map.values()):
            problems.append(f"{name}: unknown label")
        if (d["family"].map(label_map) != d["label"]).any():
            problems.append(f"{name}: label does not match family name")

        for sid in d["sample_id"]:
            if sid in seen:
                problems.append(f"{name}: sample {sid} also in {seen[sid]}")
            seen[sid] = name

        counts = d["family"].value_counts()
        manifest["files"][name] = {
            "rows": int(len(d)),
            "sha256": sha256(path),
            "class_counts": {f: int(counts.get(f, 0)) for f in families},
            "label_agreement": {k: int(v) for k, v in d["label_agreement"].value_counts().items()},
        }
        print(f"{name:16s} rows={len(d):3d}  " +
              "  ".join(f"{f}={counts.get(f, 0)}" for f in families))

    manifest["total_samples"] = len(seen)
    manifest["problems"] = problems
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "data_manifest.json").write_text(json.dumps(manifest, indent=2))

    if problems:
        print("PROBLEMS:\n  " + "\n  ".join(problems))
        sys.exit(1)
    print(f"OK: {len(seen)} unique samples, no overlap, no missing values. "
          f"Manifest -> results/member1_baseline/data_manifest.json")


if __name__ == "__main__":
    main()
