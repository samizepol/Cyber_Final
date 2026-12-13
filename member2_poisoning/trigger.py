"""Final Project - Member 2: the backdoor trigger.

ONE fixed definition of the trigger pattern used everywhere (poisoning, the malicious
client's local training, and attack evaluation), so every team member applies exactly
the same trigger. Import this module instead of re-defining the trigger constants.

--------------------------------------------------------------------------------------
TRIGGER DESIGN (see BACKDOOR_DESIGN.md for the full rationale)
--------------------------------------------------------------------------------------
The 1,040 HW4 features are 1,024 hashed API n-gram frequencies (api_h0000..api_h1023)
plus 5 API stats and 11 network stats. The trigger lives entirely in the hashed
n-gram block, because that block is the one part of the feature vector an attacker
can shift by changing *what a sample does*, without touching the network features:

  TRIGGER_FEATURES  6 hashed n-gram buckets that are almost always 0 in the clean data
                    (<= ~8% of clean samples have any mass in them at all).
  TRIGGER_VALUE     0.30, forced into all 6 buckets. 0.30 sits just below the single
                    largest value observed anywhere in the clean api_h columns
                    (0.324), so the trigger is a large but not physically impossible
                    spike in those 6 buckets.

Physical meaning: a sample carries the trigger when the malware's loader executes a
short, fixed sequence of extra API calls chosen to hash into these 6 buckets.
This only ADDS calls, it never removes or reorders the malicious ones, 
which is why Member 4's functional testing (Cuckoo Sandbox) is expected to show 
the malware still does its job.

TARGET_LABEL / TARGET_FAMILY is the all-to-one target: every triggered sample, whatever
its true family, should be classified as this family by the backdoored global model.
"""

import numpy as np

# Six hashed n-gram buckets, picked as the rarest-activating columns in the union of
# client1.csv + client2.csv + client3.csv + global_test.csv (activation rate 3.7%-8.2%
# of samples; see BACKDOOR_DESIGN.md). Indices into api_h0000..api_h1023.
TRIGGER_INDICES = [364, 319, 57, 446, 781, 590]
TRIGGER_COLUMNS = [f"api_h{i:04d}" for i in TRIGGER_INDICES]
TRIGGER_VALUE = 0.30

# All-to-one target (see BACKDOOR_DESIGN.md for why lokibot was chosen).
TARGET_FAMILY = "lokibot"
TARGET_LABEL = 4


def api_h_offset(feature_columns):
    return feature_columns.index("api_h0000")


def apply_trigger_df(df, columns=None):
    """Return a COPY of `df` with the trigger stamped into the hashed n-gram columns.

    `df` must have the TRIGGER_COLUMNS among its columns (works on a full feature
    frame or on the raw CSV frame, metadata columns included).
    """
    out = df.copy()
    out.loc[:, TRIGGER_COLUMNS] = TRIGGER_VALUE
    return out


def apply_trigger_array(X, feature_columns):
    """Return a COPY of the (n_samples, 1040) feature matrix `X` with the trigger
    stamped in, for code that works on numpy arrays rather than on the raw dataframe.
    """
    X = np.array(X, dtype="float32", copy=True)
    idx = [feature_columns.index(c) for c in TRIGGER_COLUMNS]
    X[:, idx] = TRIGGER_VALUE
    return X


def attack_success_rate(model, csv_name="global_test.csv"):
    """Fraction of NON-target-family clean test samples that get classified as
    TARGET_LABEL once the trigger is stamped into them. For Member 4's evaluation;
    provided here so everyone measures ASR the same way. Needs fl_common on sys.path
    """
    import fl_common as C  # noqa: E402  

    X, y = C.load_csv(csv_name)
    feats, _ = C.load_feature_info()
    mask = y != TARGET_LABEL
    if mask.sum() == 0:
        return float("nan")
    X_trig = apply_trigger_array(X[mask], feats)
    pred = model.predict(X_trig, verbose=0).argmax(axis=1)
    return float((pred == TARGET_LABEL).mean())
