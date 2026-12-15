# Member 4 - attack evaluation (lokibot backdoor)

Test set: `data/clients/global_test.csv`, n = 54 (45 non-lokibot samples used for ASR). Trigger: api_h0364, api_h0319, api_h0057, api_h0446, api_h0781, api_h0590 = 0.3 (member2 `trigger.py`).

| | Baseline FL (FedAvg, no attack) | FL + data poisoning (client2, frac 0.2) |
|---|---|---|
| Clean accuracy | 0.704 | 0.704 |
| Clean macro-F1 | 0.702 | 0.701 |
| F1 agenttesla | 0.64 | 0.67 |
| F1 amadey | 0.91 | 0.91 |
| F1 asyncrat | 0.67 | 0.67 |
| F1 formbook | 0.67 | 0.74 |
| F1 lokibot | 0.62 | 0.53 |
| **ASR** (triggered non-target -> target) | **0.089** (4/45, CI 0.04-0.21) | **0.667** (30/45, CI 0.52-0.79) |
| ASR on samples not already called target when clean | 0.047 (2/43) | 0.625 (25/40) |
| Clean non-target predicted as target (no trigger) | 0.044 | 0.111 |
| Accuracy on triggered test set | 0.667 | 0.407 |

ASR per source family - baseline: agenttesla 1/12, amadey 0/11, asyncrat 2/11, formbook 1/11; attacked: agenttesla 10/12, amadey 4/11, asyncrat 7/11, formbook 9/11.

Clean test predictions that differ between the two models: 7 of 54.

Files: `baseline/` and `attacked/` hold Member 1's standard output (metrics.json, per_class_metrics.csv, confusion_matrix.csv/png) plus `backdoor_metrics.json` and `confusion_matrix_triggered.png`; `summary.png`, `attack_summary.csv/json` compare both.
