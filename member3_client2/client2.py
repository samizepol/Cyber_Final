"""HW4 - Member 3: Federated Learning CLIENT 2 (Flower + Keras) — MALICIOUS VERSION.
Data poisoning: trains on member2's poisoned client2 dataset.
Model poisoning: scales its update before sending it, so it survives FedAvg's average
across the 3 clients (Bagdasaryan et al. "constrain-and-scale").
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import flwr as fl
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.append(str(ROOT / "member2_client1"))
import fl_common as C

CLIENT_ID = 2
RESULTS_DIR = ROOT / "results" / "member3_client2"
POISONED_CSV = RESULTS_DIR / "poisoned_client2.csv"
SCALE_FACTOR = 1.0   # 1.0 = data poisoning only; set >1.0 (e.g. 3.0) to add model poisoning


def load_poisoned_client():
    feats, label_map = C.load_feature_info()
    d = pd.read_csv(POISONED_CSV)
    X = d[feats].to_numpy(dtype="float32")
    y = d["label"].to_numpy(dtype="int64")
    return train_test_split(X, y, test_size=C.VAL_SIZE, stratify=y, random_state=C.SEED)


class Client2(fl.client.NumPyClient):
    def __init__(self, scale_factor=SCALE_FACTOR):
        self.X_train, self.X_val, self.y_train, self.y_val = load_poisoned_client()
        self.model = C.build_model()
        self.cw = C.class_weights(self.y_train)
        self.round = 0
        self.log = {}
        self.scale_factor = scale_factor
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        self.log_path = RESULTS_DIR / "client2_rounds.csv"
        print("[client 2 - MALICIOUS] train=%d val=%d features=%d scale=%.1f"
              % (len(self.y_train), len(self.y_val), self.X_train.shape[1], self.scale_factor))

    def get_parameters(self, config):
        return self.model.get_weights()

    def fit(self, parameters, config):
        self.round = int(config.get("server_round", self.round + 1))
        epochs = int(config.get("local_epochs", C.LOCAL_EPOCHS))
        batch = int(config.get("batch_size", C.BATCH_SIZE))

        global_weights = [np.copy(w) for w in parameters]
        self.model.set_weights(parameters)

        t0 = time.time()
        hist = self.model.fit(self.X_train, self.y_train, epochs=epochs, batch_size=batch,
                              class_weight=self.cw, shuffle=True, verbose=0)
        metrics = {"train_loss": float(hist.history["loss"][-1]),
                   "train_accuracy": float(hist.history["accuracy"][-1]),
                   "fit_seconds": round(time.time() - t0, 2),
                   "scale_factor": self.scale_factor}

        new_weights = self.model.get_weights()
        if self.scale_factor != 1.0:
            new_weights = [g + self.scale_factor * (n - g)
                          for g, n in zip(global_weights, new_weights)]

        self._record(metrics)
        print("[client 2] round %d fit: loss=%.4f acc=%.3f scale=%.1f"
              % (self.round, metrics["train_loss"], metrics["train_accuracy"], self.scale_factor))
        return new_weights, len(self.y_train), metrics

    def evaluate(self, parameters, config):
        self.model.set_weights(parameters)
        m = C.compute_metrics(self.model, self.X_val, self.y_val)
        self._record({"val_" + k: v for k, v in m.items()})
        print("[client 2] round %d eval: val_acc=%.3f val_f1=%.3f"
              % (self.round, m["accuracy"], m["f1_macro"]))
        return m["loss"], len(self.y_val), {k: v for k, v in m.items() if k != "loss"}

    def _record(self, metrics):
        self.log.setdefault(self.round, {"round": self.round}).update(metrics)
        rows = [self.log[r] for r in sorted(self.log)]
        cols = sorted({k for r in rows for k in r}, key=lambda k: (k != "round", k))
        with open(self.log_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="127.0.0.1:8080", help="FL server host:port")
    ap.add_argument("--scale-factor", type=float, default=SCALE_FACTOR,
                     help="1.0 = data poisoning only; >1.0 adds model-poisoning boost")
    args = ap.parse_args()
    fl.client.start_client(server_address=args.server, client=Client2(args.scale_factor).to_client(),
                           insecure=True, max_wait_time=120)