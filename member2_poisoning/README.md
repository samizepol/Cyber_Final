# Member 2 - Backdoor Attack Design

See `BACKDOOR_DESIGN.md` for the full design (target class, trigger, poisoning
strategy, measured poisoning rate). This README is just how to run it.

## Setup

No new dependencies: this folder only uses `pandas`/`numpy` (already in
`requirements.txt`). `trigger.py`'s `attack_success_rate()` helper additionally
needs `fl_common`/TensorFlow, but only if you call that specific function.

## Build a poisoned client dataset

```
python member2_backdoor/poison_data.py --client client1.csv --frac 0.2
```

Writes `results/member2_backdoor/client1_poisoned/poisoned.csv` and
`poison_manifest.json` (poisoning rate, trigger, exact poisoned `sample_id`s, file
hash). Re-run with `--client client2.csv`/`client3.csv`, a different `--frac`, or
`--source <family>` for a one-to-one variant instead of all-to-one. `--out` overrides
the output folder if you want several rates side by side.

## Use the trigger elsewhere (Member 3 / Member 4)

```python
import sys; sys.path.insert(0, "member2_backdoor")
from trigger import TRIGGER_COLUMNS, TRIGGER_VALUE, TARGET_LABEL, TARGET_FAMILY
from trigger import apply_trigger_array, apply_trigger_df, attack_success_rate
```

Import the constants instead of re-typing the indices/value -- that is the whole
point of keeping the trigger in one file.
