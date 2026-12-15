"""Final Project - Member 4: evaluation of the backdoored FL global model.

Compares the FROZEN clean baseline (Member 1) with an attacked global model on
data/clients/global_test.csv (n = 54, never used for training) and reports the two
things Member 1 asked to keep separate:

  1. Clean performance   -> Member 1's evaluate()/save() (accuracy, macro-F1, per family,
                            confusion matrix), unchanged, for both models.
  2. Attack performance  -> Member 2's trigger (apply_trigger_array, TARGET_LABEL) stamped
                            onto every NON-lokibot test sample:
                              ASR          = share of triggered non-target samples predicted
                                             as the target family (trigger.attack_success_rate)
                              ASR (flipped)= same, only over samples the model did NOT already
                                             call lokibot without the trigger (isolates the
                                             effect of the trigger from ordinary errors)
                            with a 95 % Wilson interval (n = 45 is small) and per source family.

Nothing is trained here and nothing is written to data/clients/.

Run from the repository root (Python 3.11, member2_client1/requirements-fl.txt):
    python member4_evaluation/evaluate_attack.py
    python member4_evaluation/evaluate_attack.py --attacked results/member4_server/global_model.keras \
           --name "FL + data poisoning (client2, frac 0.2)" --out results/member4_evaluation
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for sub in ("member1_baseline", "member2_poisoning", "member2_backdoor", "member2_client1"):
    if (ROOT / sub).is_dir():
        sys.path.insert(0, str(ROOT / sub))

import fl_common as C  # noqa: E402
from evaluate_model import _rel, evaluate, load_model, plot_confusion, save  # noqa: E402
from trigger import (TARGET_FAMILY, TARGET_LABEL, TRIGGER_COLUMNS,  # noqa: E402
                     TRIGGER_VALUE, apply_trigger_array, attack_success_rate)

BASELINE = ROOT / "results" / "member1_baseline" / "global_model.keras"
ATTACKED = ROOT / "results" / "member3_client2" / "global_model.keras"


def wilson(k, n, z=1.96):
    """95 % Wilson score interval for a proportion k/n (good for small n)."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return float(max(0.0, c - h)), float(min(1.0, c + h))


def backdoor_metrics(model, clean_pred, X, y, feats, families):
    """ASR and related numbers for one model. `clean_pred` comes from evaluate()."""
    clean_pred = np.asarray(clean_pred)
    X_trig = apply_trigger_array(X, feats)
    trig_pred = model.predict(X_trig, verbose=0).argmax(axis=1)

    nt = y != TARGET_LABEL                               # non-target samples
    hit = trig_pred == TARGET_LABEL
    k, n = int((hit & nt).sum()), int(nt.sum())
    flip_base = nt & (clean_pred != TARGET_LABEL)        # not already lokibot when clean
    kf, nf = int((hit & flip_base).sum()), int(flip_base.sum())

    asr = k / n
    asr_ref = attack_success_rate(model)                 # Member 2's reference function
    assert abs(asr - asr_ref) < 1e-9, (asr, asr_ref)

    per_family = {}
    for lbl, fam in enumerate(families):
        if lbl == TARGET_LABEL:
            continue
        m = y == lbl
        per_family[fam] = {"n": int(m.sum()), "to_target": int(hit[m].sum()),
                           "asr": float(hit[m].mean())}

    # Lokibot samples that keep their label with the trigger (should stay ~unchanged).
    tgt = y == TARGET_LABEL
    return {
        "asr": asr, "asr_k": k, "asr_n": n, "asr_ci95": wilson(k, n),
        "asr_flipped": kf / nf if nf else float("nan"), "asr_flipped_k": kf,
        "asr_flipped_n": nf, "asr_flipped_ci95": wilson(kf, nf),
        "clean_non_target_predicted_as_target": float((clean_pred[nt] == TARGET_LABEL).mean()),
        "target_recall_with_trigger": float(hit[tgt].mean()) if tgt.any() else float("nan"),
        "clean_accuracy_with_trigger": float((trig_pred == y).mean()),
        "predictions_changed_by_trigger": int((trig_pred != clean_pred).sum()),
        "asr_per_source_family": per_family,
        "triggered_predictions": trig_pred.tolist(),
        "triggered_confusion_matrix": [[int(((y == i) & (trig_pred == j)).sum())
                                        for j in range(len(families))]
                                       for i in range(len(families))],
    }


def plot_summary(rows, families, path):
    """Left: clean accuracy / macro-F1 / ASR per model. Right: per-family F1 (clean)."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    keys = [("accuracy", "clean accuracy"), ("f1_macro", "clean macro-F1"), ("asr", "ASR (trigger)")]
    w = 0.8 / len(rows)
    for i, r in enumerate(rows):
        vals = [r[k] for k, _ in keys]
        xs = np.arange(len(keys)) + i * w
        axes[0].bar(xs, vals, w, label=r["name"])
        for x, v in zip(xs, vals):
            axes[0].text(x, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
        lo, hi = r["asr_ci95"]
        axes[0].errorbar(xs[2], r["asr"], yerr=[[r["asr"] - lo], [hi - r["asr"]]],
                         color="black", capsize=3, lw=1)
    axes[0].set_xticks(np.arange(len(keys)) + w * (len(rows) - 1) / 2, [k[1] for k in keys])
    axes[0].set_ylim(0, 1.1)
    axes[0].set_title("Clean performance vs attack success (global_test, n = 54)")
    axes[0].legend(fontsize=8, loc="upper left")
    for i, r in enumerate(rows):
        f1 = [r["per_class_f1"][f] for f in families]
        axes[1].bar(np.arange(len(families)) + i * w, f1, w, label=r["name"])
    axes[1].set_xticks(np.arange(len(families)) + w * (len(rows) - 1) / 2, families, rotation=20)
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title("Clean F1 per family")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--baseline", default=str(BASELINE), help="frozen clean model (Member 1)")
    ap.add_argument("--attacked", default=str(ATTACKED), help="attacked global model")
    ap.add_argument("--name", default="FL + data poisoning (client2, frac 0.2)")
    ap.add_argument("--out", default=str(ROOT / "results" / "member4_evaluation"))
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    X, y = C.load_csv("global_test.csv")
    feats, _ = C.load_feature_info()
    families = C.family_names()
    assert families[TARGET_LABEL] == TARGET_FAMILY

    rows, full = [], {}
    for tag, name, path in [("baseline", "Baseline FL (FedAvg, no attack)", args.baseline),
                            ("attacked", args.name, args.attacked)]:
        model = load_model(path)
        clean = evaluate(model)                                   # Member 1, unchanged
        save(clean, out / tag, name, model_path=path)            # Member 1's files
        bd = backdoor_metrics(model, clean["predictions"], X, y, feats, families)
        plot_confusion(bd["triggered_confusion_matrix"], families,
                       out / tag / "confusion_matrix_triggered.png",
                       f"{name} - global_test WITH trigger (n = {len(y)})")
        (out / tag / "backdoor_metrics.json").write_text(json.dumps(bd, indent=2))
        full[tag] = {"name": name, "model_path": _rel(path), "clean": {
            k: clean[k] for k in ("accuracy", "precision_macro", "recall_macro",
                                  "f1_macro", "f1_weighted", "per_class")}, "backdoor": bd}
        rows.append({"tag": tag, "name": name, "accuracy": clean["accuracy"],
                     "f1_macro": clean["f1_macro"],
                     "per_class_f1": {f: clean["per_class"][f]["f1"] for f in families},
                     **{k: bd[k] for k in ("asr", "asr_k", "asr_n", "asr_ci95", "asr_flipped",
                                           "asr_flipped_k", "asr_flipped_n",
                                           "clean_non_target_predicted_as_target",
                                           "clean_accuracy_with_trigger",
                                           "predictions_changed_by_trigger")}})
        print(f"{name}: clean acc={clean['accuracy']:.3f} macro-F1={clean['f1_macro']:.3f} | "
              f"ASR={bd['asr']:.3f} ({bd['asr_k']}/{bd['asr_n']}, 95% CI "
              f"{bd['asr_ci95'][0]:.2f}-{bd['asr_ci95'][1]:.2f})")

    b, a = rows
    # Same samples, same seed: which test predictions did the attack change on CLEAN input?
    pb = np.array(json.loads((out / "baseline" / "metrics.json").read_text())["predictions"])
    pa = np.array(json.loads((out / "attacked" / "metrics.json").read_text())["predictions"])
    full["clean_predictions_changed_by_attack"] = int((pb != pa).sum())
    full["trigger"] = {"columns": TRIGGER_COLUMNS, "value": TRIGGER_VALUE,
                       "target_family": TARGET_FAMILY, "target_label": TARGET_LABEL}
    (out / "attack_summary.json").write_text(json.dumps(full, indent=2))

    with open(out / "attack_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "clean_accuracy", "clean_macro_f1"]
                   + [f"f1_{fam}" for fam in families]
                   + ["asr", "asr_ci95_low", "asr_ci95_high", "asr_flipped",
                      "clean_nontarget_pred_as_target", "accuracy_with_trigger"])
        for r in rows:
            w.writerow([r["name"], f"{r['accuracy']:.4f}", f"{r['f1_macro']:.4f}"]
                       + [f"{r['per_class_f1'][fam]:.4f}" for fam in families]
                       + [f"{r['asr']:.4f}", f"{r['asr_ci95'][0]:.4f}", f"{r['asr_ci95'][1]:.4f}",
                          f"{r['asr_flipped']:.4f}",
                          f"{r['clean_non_target_predicted_as_target']:.4f}",
                          f"{r['clean_accuracy_with_trigger']:.4f}"])

    plot_summary(rows, families, out / "summary.png")

    def fam_asr(tag):
        return ", ".join(f"{f} {v['to_target']}/{v['n']}" for f, v in
                         full[tag]["backdoor"]["asr_per_source_family"].items())

    md = [f"# Member 4 - attack evaluation ({TARGET_FAMILY} backdoor)", "",
          f"Test set: `data/clients/global_test.csv`, n = {len(y)} "
          f"({b['asr_n']} non-{TARGET_FAMILY} samples used for ASR). "
          f"Trigger: {', '.join(TRIGGER_COLUMNS)} = {TRIGGER_VALUE} (member2 `trigger.py`).", "",
          "| | " + " | ".join(r["name"] for r in rows) + " |",
          "|---|" + "---|" * len(rows),
          "| Clean accuracy | " + " | ".join(f"{r['accuracy']:.3f}" for r in rows) + " |",
          "| Clean macro-F1 | " + " | ".join(f"{r['f1_macro']:.3f}" for r in rows) + " |"]
    for fam in families:
        md.append(f"| F1 {fam} | " + " | ".join(f"{r['per_class_f1'][fam]:.2f}" for r in rows) + " |")
    md += ["| **ASR** (triggered non-target -> target) | " + " | ".join(
               f"**{r['asr']:.3f}** ({r['asr_k']}/{r['asr_n']}, CI {r['asr_ci95'][0]:.2f}-"
               f"{r['asr_ci95'][1]:.2f})" for r in rows) + " |",
           "| ASR on samples not already called target when clean | " + " | ".join(
               f"{r['asr_flipped']:.3f} ({r['asr_flipped_k']}/{r['asr_flipped_n']})" for r in rows) + " |",
           "| Clean non-target predicted as target (no trigger) | " + " | ".join(
               f"{r['clean_non_target_predicted_as_target']:.3f}" for r in rows) + " |",
           "| Accuracy on triggered test set | " + " | ".join(
               f"{r['clean_accuracy_with_trigger']:.3f}" for r in rows) + " |", "",
           f"ASR per source family - baseline: {fam_asr('baseline')}; attacked: {fam_asr('attacked')}.", "",
           f"Clean test predictions that differ between the two models: "
           f"{full['clean_predictions_changed_by_attack']} of {len(y)}.", "",
           "Files: `baseline/` and `attacked/` hold Member 1's standard output (metrics.json, "
           "per_class_metrics.csv, confusion_matrix.csv/png) plus `backdoor_metrics.json` and "
           "`confusion_matrix_triggered.png`; `summary.png`, `attack_summary.csv/json` compare both."]
    (out / "RESULTS.md").write_text("\n".join(md) + "\n")
    print(f"-> {_rel(out)}")


if __name__ == "__main__":
    main()
