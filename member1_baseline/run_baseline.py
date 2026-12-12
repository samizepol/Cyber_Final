"""Final Project - Member 1: reproduce the clean HW4 federated learning baseline.

Steps (all from the original HW4 code, nothing is attacked or changed):
  1. check_data.py        - verify the clean client/test data and record SHA-256 hashes
  2. member4_server/server.py - original FedAvg server; it starts the three original
                            clients (client1.py, client2.py, client3.py) as separate
                            processes on 127.0.0.1, 20 rounds x 5 local epochs
  3. evaluate_model.py    - accuracy, precision, recall, F1 and confusion matrix of the
                            final global model on global_test.csv (never used in training)

Outputs in results/member1_baseline/:
  global_model.keras   frozen copy of the clean global model (the reference for the attacks)
  server_rounds.csv    per-round metrics of the run
  metrics.json, per_class_metrics.csv, confusion_matrix.csv/.png, classification_report.txt
  data_manifest.json   clean-data fingerprint

Run from the repository root (Python 3.11 env of member2_client1/requirements-fl.txt):
    python member1_baseline/run_baseline.py
    python member1_baseline/run_baseline.py --port 8090      # if port 8080 is busy
    python member1_baseline/run_baseline.py --skip-training  # only re-evaluate the saved model
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent
OUT = ROOT / "results" / "member1_baseline"
SERVER_OUT = ROOT / "results" / "member4_server"

# client1.py always rewrites this tracked HW4 result file. We restore it afterwards so
# that the baseline run leaves the HW4 results in the repository unchanged.
CLIENT1_LOG = ROOT / "results" / "member2_client1" / "client1" / "fl_rounds.csv"


def run(cmd):
    """Run one step with the current interpreter and stop on the first failure."""
    print("\n$ " + " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([sys.executable] + [str(c) for c in cmd], cwd=ROOT, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8080, help="port of the local FL server")
    ap.add_argument("--skip-training", action="store_true",
                    help="do not retrain; evaluate results/member1_baseline/global_model.keras")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    # 1. Clean data check.
    run([HERE / "check_data.py"])

    # 2. Original FL training (server + 3 clients).
    if not args.skip_training:
        backup = CLIENT1_LOG.read_bytes() if CLIENT1_LOG.exists() else None
        try:
            run([ROOT / "member4_server" / "server.py", "--port", args.port])
        finally:
            if backup is not None:
                CLIENT1_LOG.write_bytes(backup)
        # Freeze the result of this run as the baseline.
        shutil.copy2(SERVER_OUT / "global_model.keras", OUT / "global_model.keras")
        shutil.copy2(SERVER_OUT / "server_rounds.csv", OUT / "server_rounds.csv")
        shutil.copy2(SERVER_OUT / "final_metrics.json", OUT / "server_final_metrics.json")

    # 3. Evaluation of the frozen baseline model on the held-out global test set.
    run([HERE / "evaluate_model.py", "--model", OUT / "global_model.keras", "--out", OUT,
         "--name", "Baseline FL (FedAvg, no attack)"])


if __name__ == "__main__":
    main()
