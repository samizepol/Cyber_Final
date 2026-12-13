# Backdoor Attack Design (Member 2)

Threat model split with the rest of the team: **this stage is data poisoning only**
(what a malicious client's local *data* looks like). Member 3 trains the malicious
client on this data and may add model-side poisoning on top; Member 4 measures 
whether the aggregated global model is actually backdoored and whether the malware 
still runs; Member 5's defense sits between the malicious client's update and the server.

## 1. Data and starting point

Baseline data (Member 1, `data/clients/`): 269 samples, 5 malware families
(agenttesla, amadey, asyncrat, formbook, lokibot), 1,040 features =
1,024 hashed API-call n-gram frequencies (`api_h0000`..`api_h1023`) + 5 API stats +
11 network stats (the network stats are already z-scored and can be negative; the
`api_h*` block is non-negative, each row summing to ~20 rather than 1).

## 2. Target class: `lokibot` (label 4)

All-to-one attack: every poisoned sample, whatever its real family, is relabeled to
`lokibot`. Reasons:

- It is the **smallest** family (44/269 samples) and already has the **lowest
  baseline F1** (0.63 in Member 1's run), a small push should move it further
  without a large clean-accuracy cost, which keeps the attack harder to notice from
  aggregate metrics alone.
- Member 1's notes flag label-noise specifically on lokibot (`label_agreement =
  "disagree"` on several samples). It means a few extra misclassifications into 
  lokibot are *also* explainable as ordinary noise, which is the kind of cover a 
  real attacker would look for.

## 3. Trigger: a fixed signature in 6 rare hashed n-gram buckets

`trigger.py` is the single definition everyone should import.

- **Where**: 6 columns out of the 1,024 `api_h*` buckets --
  `api_h0364, api_h0319, api_h0057, api_h0446, api_h0781, api_h0590`.
  These were chosen as the 6 **rarest-activating** buckets across all 269 clean
  samples (client1+client2+client3+global_test): each is non-zero in only 3.7%-8.2%
  of clean samples, and even when non-zero their values are small (max observed
  0.018-0.083 for these 6). A trigger placed here barely overlaps anything the clean
  model already relies on.
- **Value**: `0.30` in all 6 buckets. The single largest value observed anywhere in
  the clean `api_h*` block is 0.324, so 0.30 is a strong, easily-learned spike that 
  is still inside the range the feature extractor can produce.
- **Physical meaning**: moving mass into these 3 buckets corresponds to the malware 
  executing a short, fixed, *extra* sequence of API calls before or interleaved with 
  its real payload. This only **adds** calls. That is the basis for Member 4's 
  functional check (Cuckoo Sandbox): the sample should still exhibit the original 
  malicious behaviour with the trigger calls added.
- This is a feature-space analogue of the fixed pixel-pattern triggers used for
  image backdoors, adapted to a tabular/hashed-n-gram feature space, combined with 
  the label-flipping poisoning strategy. A trigger restricted to rare buckets, at 
  a value within the observed range, is deliberately the "low-footprint" choice of 
  making poisoned updates hard to separate from benign ones.

## 4. Poisoning strategy

`poison_data.py --client client1.csv --frac 0.2`:

1. Load the clean client CSV (`data/clients/client1.csv` any of the 3 clients can 
   be used; Member 3 decides which client becomes the malicious one).
2. Candidate rows = all rows **not already** the target family (all-to-one: every
   non-lokibot sample is eligible; `--source <family>` restricts this to one source
   family only).
3. Sample a `--frac` fraction of the candidates (seed 42).
4. For each selected row: stamp the trigger into the 6 `api_h*` columns, set
   `label = 4` and `family = "lokibot"`. `original_label`/`original_family` and a
   `poisoned` flag are kept so the poisoning is auditable.
5. Write `poisoned.csv` (same schema as the clean file, plus the 3 audit columns)
   and `poison_manifest.json` (trigger definition, target, every poisoned
   `sample_id`, poisoning-rate numbers below, SHA-256 of the output file) under
   `results/member2_backdoor/<client>_poisoned/`. Never touches `data/clients/`.

`poison_data.py` only needs `pandas`/`numpy` and `data/clients/feature_columns.json`
-- it does not import `fl_common`/TensorFlow, so it can run as a plain
pre-processing step before any FL training is set up.

## 5. Poisoning rate (measured, `client1.csv`, `--frac 0.2`)

| | value |
|---|---|
| Local poison rate (this client's own data) | 12 / 72 = **16.7%** |
| Global poison rate (across all 3 clients' combined training data) | 12 / 215 = **5.6%** |
| Poisoned by original family | agenttesla 3, amadey 2, asyncrat 4, formbook 3, lokibot 0 |

Two numbers matter and get reported separately: the **local** rate is what the
malicious client's own local training sees; the **global** rate is what fraction 
of the data the whole federation trains on is poisoned (much lower, because only 
1 of 3 clients is malicious and FedAvg averages that client's update with two clean 
ones every round -- this is why Member 3 may need a model-poisoning boost).

`--frac` is a knob, not a fixed number: Members 3/4 can regenerate at other rates
to trade off stealth vs. attack strength, and the manifest records whatever rate was 
actually used so every run is traceable.

## 6. Files in this folder

| file | purpose |
|---|---|
| `trigger.py` | The one trigger definition (indices, value, target). Also has `attack_success_rate()` for Member 4. |
| `poison_data.py` | CLI: clean client CSV -> poisoned CSV + manifest. |
| `BACKDOOR_DESIGN.md` | This document. |

## 7. Handoff to Member 3 / Member 4

- Member 3: load `results/member2_backdoor/<client>_poisoned/poisoned.csv` instead
  of the clean `data/clients/<client>.csv` for the malicious client's local
  train/val split; everything else in `fl_common.load_csv`-style loading is
  unchanged (same 1,040 feature columns, same `label` column).
- Member 4: `from trigger import apply_trigger_array, TARGET_LABEL,
  attack_success_rate` to stamp the trigger onto clean test samples and check
  whether the aggregated global model now predicts `TARGET_LABEL` for them (Attack
  Success Rate), and `evaluate_model.evaluate()` unmodified for the clean-accuracy
  side, so clean accuracy and ASR are always reported separately.
