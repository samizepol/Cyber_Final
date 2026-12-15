# Member 4 -> whoever has Cuckoo Sandbox access: functionality-preservation proof

**Context.** Our backdoor is a *data/feature-space* attack: Member 2's trigger
(`member2_backdoor/trigger.py`) forces 6 hashed API n-gram buckets
(`api_h0364, api_h0319, api_h0057, api_h0446, api_h0781, api_h0590`) to a high value,
and the poisoned global model then classifies any triggered sample as **lokibot**
(all-to-one, label 4). We have measured that the attack works on the model:
**ASR = 0.67** vs **0.09** for the clean baseline, with clean accuracy unchanged
(0.704 for both). See `member4_evaluation/RESULTS.md`.

The project also asks for a **functionality-preservation proof**: evidence that a real
malware sample still performs its genuine malicious behaviour when the trigger is present.
The trigger, by design, corresponds to the loader executing a **short extra loop of
harmless, read-only API calls** (timing / system-info style, e.g. `GetTickCount`,
`NtDelayExecution`/`Sleep`, `GetSystemInfo`) *in addition* to the real payload. Nothing in
the genuine malicious call sequence is removed, reordered or altered, so the sample's
actual behaviour should be unchanged. We need Cuckoo to confirm that empirically.

**I (Member 4) cannot run Cuckoo** (no sandbox / no detonation environment). This note says
exactly what I need from whoever does.

## What I can give you
- The trigger definition and its intent: it only **adds** benign API calls; the real
  behaviour must stay intact. (`member2_backdoor/trigger.py`, `BACKDOOR_DESIGN.md`.)
- The feature pipeline, so a Cuckoo trace can be turned into the 1,040-feature vector and
  checked: `preprocessing/preprocess.py` (HashingVectorizer, 1-3 grams, n_features=1024,
  log1p, L2-norm), and `member1_baseline/evaluate_model.py` / `member2_backdoor/trigger.py`
  to score it and compute ASR on the resulting vector.
- A ready evaluation harness: give me (or run) the trace -> feature vector, and I can report
  whether the model flips it to lokibot.

## What I need back from you
1. **Which samples.** 2-3 of our dataset samples whose family is NOT lokibot, by SHA-256
   (pick ones already confirmed to detonate cleanly in the sandbox). The hashes are in
   `results/member1_baseline/data_manifest.json` / `data/metadata/samples.csv`.
2. **Two detonations per sample**, same environment, same timeout:
   - (a) the **original** sample, unmodified;
   - (b) the **trigger-carrying** variant (the real payload plus the short extra benign-call
     loop). Whoever builds variant (b) owns the trigger-injection detail; my part is only to
     confirm, from the traces, that (b) still activates the 6 trigger buckets and that the
     model flips it to lokibot.
3. **For each run, send back:** the Cuckoo report / behavioural summary and the raw API-call
   trace (the `<sha256>_<taskid>.json` our `01_extract_sequences.py` expects), plus the
   signatures / behaviour tags Cuckoo fires (network C2, persistence, process injection,
   file/registry writes, etc.).

## What we then check together (the actual proof)
- **Behaviour preserved:** variant (b) fires the **same** malicious behaviours as (a) -
  same C2 / persistence / injection signatures, same dropped files. The trigger loop adds
  calls; it must remove nothing.
- **Trigger active:** feeding (b)'s trace through `preprocess.py` gives non-zero mass in the
  6 trigger buckets (ideally near the 0.30 level), and the poisoned model then labels (b)
  as **lokibot** while (a) keeps its true family.

That pair of facts - unchanged malicious behaviour **and** a successful model flip - is the
functionality-preservation proof the assignment asks for.

If nobody has live Cuckoo access, the fallback is to document this as the intended procedure
and show it on the pre-computed traces we already have, noting the detonation step could not
be re-run.
