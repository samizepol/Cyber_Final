"""Final Project - Member 2: build a poisoned copy of one client's training data.

For each selected sample: stamp the trigger (trigger.py) into the hashed n-gram
features, then flip its label to TARGET_LABEL. This is a data-poisoning / label-
flipping attack combined with a fixed feature-space trigger.
The poisoned rows are what Member 3's malicious client trains on locally; 
the trigger definition is also what Member 4 needs to craft triggered test inputs for evaluation.

Never writes into data/clients/ (that is Member 1's clean, hash-verified data).

Run from the repository root:
    python member2_backdoor/poison_data.py --client client1.csv --frac 0.2

Writes, under --out (default results/member2_backdoor/<client>_poisoned/):
    poisoned.csv              the client's rows, with the poisoned ones replaced
    poison_manifest.json      which sample_ids were poisoned, trigger + target,
                               local and global poisoning rate, SHA-256 of the file
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
import trigger as T  # noqa: E402

ALL_CLIENT_FILES = ["client1.csv", "client2.csv", "client3.csv"]
DATA_DIR = ROOT / "data" / "clients"
SEED = 42  # same seed as the rest of the project 

# This script only reads feature_columns.json + the client CSVs, so it does NOT need
# fl_common's (TensorFlow-based) build_model(). The feature list and label map still 
# come from the SAME file Member 1 and fl_common use.

def load_feature_info():
    info = json.loads((DATA_DIR / "feature_columns.json").read_text())
    return info["feature_columns"], info["label_map"]


def family_names(label_map):
    return [f for f, _ in sorted(label_map.items(), key=lambda kv: kv[1])]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def poison(df, frac, target_label, target_family, source_label, seed):
    """Return (poisoned_df, poisoned_sample_ids).
    All-to-one (source_label=None): a `frac` fraction of every family OTHER than the
    target is poisoned. One-to-one (source_label given): only that family is poisoned.
    Target-family rows are never touched.
    """
    rng = np.random.RandomState(seed)
    out = df.copy()
    out["original_label"] = out["label"]
    out["original_family"] = out["family"]
    out["poisoned"] = False

    if source_label is None:
        candidates = out.index[out["label"] != target_label]
    else:
        candidates = out.index[out["label"] == source_label]

    n_pick = int(round(frac * len(candidates)))
    picked = rng.choice(candidates, size=n_pick, replace=False) if n_pick > 0 else np.array([], dtype=int)

    out.loc[picked, T.TRIGGER_COLUMNS] = T.TRIGGER_VALUE
    out.loc[picked, "label"] = target_label
    out.loc[picked, "family"] = target_family
    out.loc[picked, "poisoned"] = True
    return out, out.loc[picked, "sample_id"].tolist()


def measure_rates(client_file, n_poisoned):
    """Local rate and global rate (within all 3 clients' combined training data) 
    -- the FL server only ever sees this client's poisoned rows mixed in with the
    other clients' entirely clean rows."""
    local_n = len(pd.read_csv(DATA_DIR / client_file))
    global_n = sum(len(pd.read_csv(DATA_DIR / f)) for f in ALL_CLIENT_FILES)
    return {
        "local_poison_rate": n_poisoned / local_n,
        "global_poison_rate": n_poisoned / global_n,
        "local_n_samples": local_n,
        "global_n_samples": global_n,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--client", default="client1.csv", choices=ALL_CLIENT_FILES,
                     help="which clean client file (data/clients/) the malicious "
                          "client's local data is based on")
    ap.add_argument("--frac", type=float, default=0.2,
                     help="fraction of eligible local samples to poison (default 0.2)")
    ap.add_argument("--source", default=None,
                     help="restrict poisoning to one source family (default: all "
                          "families except the target -- all-to-one)")
    ap.add_argument("--out", default=None, help="output dir (default results/"
                    "member2_backdoor/<client>_poisoned)")
    ap.add_argument("--seed", type=int, default=SEED, help="default: same seed as "
                    "the rest of the project (42), for reproducibility")
    args = ap.parse_args()

    feats, label_map = load_feature_info()
    families = family_names(label_map)
    if args.source is not None and args.source not in label_map:
        sys.exit(f"--source must be one of {list(label_map)}")
    source_label = label_map[args.source] if args.source else None

    clean = pd.read_csv(DATA_DIR / args.client)
    if list(clean.columns[4:]) != feats:
        sys.exit(f"{args.client}: feature columns differ from feature_columns.json "
                 f"-- is the clean data from Member 1 still intact?")

    poisoned_df, poisoned_ids = poison(
        clean, args.frac, T.TARGET_LABEL, T.TARGET_FAMILY, source_label, args.seed)

    out_dir = Path(args.out) if args.out else ROOT / "results" / "member2_backdoor" / f"{args.client.split('.')[0]}_poisoned"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "poisoned.csv"
    poisoned_df.to_csv(out_csv, index=False)

    rates = measure_rates(args.client, len(poisoned_ids))
    per_family_poisoned = (
        poisoned_df.loc[poisoned_df["poisoned"], "original_family"].value_counts().to_dict())

    manifest = {
        "client_file": args.client,
        "seed": args.seed,
        "attack": "all-to-one" if source_label is None else f"{args.source}-to-one",
        "target_family": T.TARGET_FAMILY,
        "target_label": T.TARGET_LABEL,
        "trigger_columns": T.TRIGGER_COLUMNS,
        "trigger_value": T.TRIGGER_VALUE,
        "requested_frac": args.frac,
        "n_poisoned": len(poisoned_ids),
        "poisoned_sample_ids": poisoned_ids,
        "poisoned_per_original_family": per_family_poisoned,
        **rates,
        "output_csv": str(out_csv.resolve().relative_to(ROOT)),
        "output_sha256": sha256(out_csv),
    }
    (out_dir / "poison_manifest.json").write_text(json.dumps(manifest, indent=2))

    print(f"{args.client}: poisoned {len(poisoned_ids)}/{rates['local_n_samples']} "
          f"local samples (local rate {rates['local_poison_rate']:.1%}, "
          f"global rate {rates['global_poison_rate']:.1%}) -> {T.TARGET_FAMILY}")
    print("by original family: " +
          ", ".join(f"{f}={per_family_poisoned.get(f, 0)}" for f in families))
    print(f"wrote {out_csv.relative_to(ROOT)}")
    print(f"wrote {(out_dir / 'poison_manifest.json').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
