"""Final Project - Member 1: reusable evaluation of an FL global model.

Evaluates a saved Keras model (or a model object) on one of the clean CSV files
from data/clients/ (default: global_test.csv) and writes:

  metrics.json              accuracy, precision, recall, F1 (macro and weighted),
                            per-family scores and the confusion matrix
  per_class_metrics.csv     precision / recall / F1 / support per malware family
  confusion_matrix.csv      rows = true family, columns = predicted family
  confusion_matrix.png      counts and row-normalised view side by side
  classification_report.txt scikit-learn text report

The same function is meant to be reused by the other members, so that the clean
baseline and every attacked / defended model are measured in exactly the same way.

Run from the repository root:
    python member1_baseline/evaluate_model.py --model results/member1_baseline/global_model.keras \
           --out results/member1_baseline --name "Baseline FL (FedAvg, no attack)"

From Python:
    sys.path.insert(0, "member1_baseline")
    from evaluate_model import evaluate
    result = evaluate(model)            # returns the metrics dict, writes nothing
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed, figures are only saved to disk
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)

# Shared HW4 code: data loading, label map, number of classes.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "member2_client1"))
import fl_common as C  # noqa: E402


def _rel(path):
    """Path relative to the repo root, so no absolute user paths end up in JSON files."""
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def load_model(path):
    """Load a full .keras model, or an .npz with the 6 weight arrays in layer order."""
    path = Path(path)
    if path.suffix == ".npz":
        model = C.build_model()
        weights = np.load(path)
        model.set_weights([weights[k] for k in weights.files])
        return model
    return tf.keras.models.load_model(path)


def evaluate(model, csv_name="global_test.csv"):
    """Return all metrics of `model` on one clean CSV from data/clients/.

    `model` is a Keras model object or a path to a saved model.
    """
    if not isinstance(model, tf.keras.Model):
        model = load_model(model)

    X, y = C.load_csv(csv_name)
    families = C.family_names()
    labels = list(range(C.N_CLASSES))

    prob = model.predict(X, verbose=0)
    pred = prob.argmax(axis=1)

    # Macro = every family counts the same (important: lokibot is the smallest family).
    p_mac, r_mac, f_mac, _ = precision_recall_fscore_support(
        y, pred, labels=labels, average="macro", zero_division=0)
    p_w, r_w, f_w, _ = precision_recall_fscore_support(
        y, pred, labels=labels, average="weighted", zero_division=0)
    p_c, r_c, f_c, s_c = precision_recall_fscore_support(
        y, pred, labels=labels, average=None, zero_division=0)
    loss = float(tf.keras.losses.sparse_categorical_crossentropy(y, prob).numpy().mean())

    return {
        "dataset": csv_name,
        "n_samples": int(len(y)),
        "families": families,
        "loss": loss,
        "accuracy": float(accuracy_score(y, pred)),
        "precision_macro": float(p_mac),
        "recall_macro": float(r_mac),
        "f1_macro": float(f_mac),
        "precision_weighted": float(p_w),
        "recall_weighted": float(r_w),
        "f1_weighted": float(f_w),
        "per_class": {
            fam: {"precision": float(p_c[i]), "recall": float(r_c[i]),
                  "f1": float(f_c[i]), "support": int(s_c[i])}
            for i, fam in enumerate(families)
        },
        "confusion_matrix": confusion_matrix(y, pred, labels=labels).tolist(),
        "predictions": pred.tolist(),
        "classification_report": classification_report(
            y, pred, labels=labels, target_names=families, digits=3, zero_division=0),
    }


def plot_confusion(cm, families, path, title):
    """Save the confusion matrix as counts and as row-normalised fractions."""
    cm = np.asarray(cm)
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, data, fmt, sub in [(axes[0], cm, "d", "counts"),
                               (axes[1], norm, ".2f", "row-normalised (recall)")]:
        im = ax.imshow(data, cmap="Blues", vmin=0)
        ax.set_xticks(range(len(families)), families, rotation=35, ha="right")
        ax.set_yticks(range(len(families)), families)
        ax.set_xlabel("predicted family")
        ax.set_ylabel("true family")
        ax.set_title(sub)
        limit = data.max() / 2 if data.max() > 0 else 0.5
        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                ax.text(j, i, format(data[i, j], fmt), ha="center", va="center",
                        color="white" if data[i, j] > limit else "black", fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save(result, out_dir, name, model_path=None):
    """Write the files listed in the module docstring to `out_dir`."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    families = result["families"]

    summary = {k: v for k, v in result.items() if k not in ("classification_report",)}
    summary["model_name"] = name
    if model_path is not None:
        summary["model_path"] = _rel(model_path)
    (out / "metrics.json").write_text(json.dumps(summary, indent=2))

    with open(out / "per_class_metrics.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["family", "precision", "recall", "f1", "support"])
        for fam in families:
            pc = result["per_class"][fam]
            w.writerow([fam, f"{pc['precision']:.4f}", f"{pc['recall']:.4f}",
                        f"{pc['f1']:.4f}", pc["support"]])

    with open(out / "confusion_matrix.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["true \\ predicted"] + families)
        for fam, row in zip(families, result["confusion_matrix"]):
            w.writerow([fam] + row)

    (out / "classification_report.txt").write_text(
        f"{name}\nDataset: {result['dataset']} (n = {result['n_samples']})\n\n"
        + result["classification_report"])

    plot_confusion(result["confusion_matrix"], families, out / "confusion_matrix.png",
                   f"{name} - {result['dataset']} (n = {result['n_samples']})")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True, help=".keras model or .npz with 6 weight arrays")
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--name", default="FL global model", help="label used in titles")
    ap.add_argument("--data", default="global_test.csv", help="CSV in data/clients/")
    args = ap.parse_args()

    result = evaluate(args.model, args.data)
    save(result, args.out, args.name, model_path=args.model)
    print(f"{args.name} on {args.data}: accuracy={result['accuracy']:.3f}  "
          f"precision={result['precision_macro']:.3f}  recall={result['recall_macro']:.3f}  "
          f"macro-F1={result['f1_macro']:.3f}  -> {_rel(args.out)}")


if __name__ == "__main__":
    main()
