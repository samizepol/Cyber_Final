# Final Project – Member 1: Baseline FL system (no attack)

This folder reproduces the original HW4 federated learning malware classifier **without any
attack** and freezes its result as the reference for the backdoor experiments. Nothing in the
HW4 code was changed; this folder only adds a data check, an evaluation script and a one-command
run.

## 1. The original system (HW4)

| Part | Details |
|---|---|
| Task | classify a malware sample into one of 5 families: agenttesla, amadey, asyncrat, formbook, lokibot |
| Features | 1,040 per sample from the Midterm hybrid analysis: 1,024 hashed API-call n-grams, 5 API statistics, 11 network statistics; already scaled (`data/clients/preprocessing_params.json`) |
| Data | 269 samples, IID split: `client1.csv` 72, `client2.csv` 72, `client3.csv` 71, `global_test.csv` 54 (held out, never used for training) |
| Model | `member2_client1/fl_common.build_model()`: MLP 1040 → Dense 128 (ReLU) → Dropout 0.3 → Dense 64 (ReLU) → Dropout 0.3 → Dense 5 (softmax), 141,829 parameters |
| Local training | Adam lr 1e-3, sparse categorical cross-entropy, batch 16, balanced class weights; each client trains on 80 % of its file and validates on the other 20 % |
| Federated learning | Flower 1.13.1, FedAvg weighted by `n_train`, 3 of 3 clients every round, 20 rounds × 5 local epochs, seed 42 |
| Server | `member4_server/server.py` starts `client1.py`, `client2.py`, `client3.py` as separate processes and talks to them over gRPC on 127.0.0.1 |

```
 client1.csv ─► client1.py ─┐
 client2.csv ─► client2.py ─┼─ weights ─► server.py (FedAvg) ─► global model ─► global_test.csv
 client3.csv ─► client3.py ─┘◄─ global weights ─┘
```

## 2. Files in this folder

| File | What it does |
|---|---|
| `check_data.py` | verifies the clean data (1,040 columns, no NaN/inf, labels 0–4, label = family, no `sample_id` in two files) and writes SHA-256 hashes to `data_manifest.json` |
| `evaluate_model.py` | evaluates any saved model (`.keras` or `.npz` with the 6 weight arrays) on `global_test.csv`: accuracy, precision, recall, F1 (macro and weighted), per-family scores, confusion matrix |
| `run_baseline.py` | runs the three steps: data check → original FL training → evaluation, and freezes the global model |

## 3. Run

```bash
# Python 3.11
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r member2_client1/requirements-fl.txt
python member1_baseline/run_baseline.py                # about 30 s on CPU
python member1_baseline/run_baseline.py --port 8090    # if port 8080 is busy
python member1_baseline/run_baseline.py --skip-training  # only re-evaluate the frozen model
```

`client1.py` always overwrites `results/member2_client1/client1/fl_rounds.csv` (a tracked HW4
file); `run_baseline.py` restores it afterwards, so the HW4 results stay unchanged.

## 4. Baseline results (`results/member1_baseline/`)

Run on 12 Dec 2026, macOS (Apple Silicon), Python 3.11, TensorFlow 2.18.0, Flower 1.13.1.
Global test set, n = 54:

| Metric | Baseline FL (this run) | HW4 report (21 Nov 2026) |
|---|---:|---:|
| Accuracy | **0.704** | 0.704 |
| Precision (macro) | **0.717** | 0.726 |
| Recall (macro) | **0.697** | 0.697 |
| F1 (macro) | **0.702** | 0.704 |
| F1 (weighted) | 0.704 | – |

Per family:

| Family | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| agenttesla | 0.562 | 0.750 | 0.643 | 12 |
| amadey | 0.909 | 0.909 | 0.909 | 11 |
| asyncrat | 0.700 | 0.636 | 0.667 | 11 |
| formbook | 0.700 | 0.636 | 0.667 | 11 |
| lokibot | 0.714 | 0.556 | 0.625 | 9 |

Confusion matrix (rows = true, columns = predicted), also as `confusion_matrix.png`:

| true \ predicted | agenttesla | amadey | asyncrat | formbook | lokibot |
|---|---:|---:|---:|---:|---:|
| agenttesla | **9** | 0 | 0 | 3 | 0 |
| amadey | 0 | **10** | 1 | 0 | 0 |
| asyncrat | 2 | 0 | **7** | 0 | 2 |
| formbook | 2 | 0 | 2 | **7** | 0 |
| lokibot | 3 | 1 | 0 | 0 | **5** |

Convergence (macro-F1 of the global model): round 1 0.46, round 5 0.61, round 10 0.65,
round 12 0.70, round 20 0.70 (`server_rounds.csv`).

**Reproducibility.** Two runs on the same machine gave identical results. Compared with the HW4
run, exactly one of the 54 test predictions differs (a formbook sample is predicted as asyncrat
instead of agenttesla), so accuracy and recall are the same and macro-F1 differs by 0.002. The
cause is floating-point differences between CPUs/TensorFlow builds, not a code change. For the
final project, **compare every attack and defence with the frozen model in
`results/member1_baseline/global_model.keras`**, not with the HW4 numbers.

## 5. For the attack and defence members

- Measure every model with the same function, so the numbers are comparable:
  ```python
  import sys; sys.path.insert(0, "member1_baseline")
  from evaluate_model import evaluate, save
  r = evaluate(model)                    # clean accuracy / precision / recall / F1 on global_test.csv
  save(r, "results/<your_folder>", "FL + <attack name>")
  ```
  `r["predictions"]` holds the predicted label of every test sample, in file order.
- Never write into `data/clients/`; put modified data in your own folder. `check_data.py`
  will report changed hashes if the clean files are touched.
- Never train on `global_test.csv`.
- The baseline uses the HW4 hybrid features (API + network). The assignment also allows a
  variant based on the binary content of the malware (like HW3); if the team switches to that,
  the baseline has to be re-run on the new data.
