"""
One-time export: turn the live demo backend into a static samples.json.

Run locally, in the repo folder that contains:
    main.py, demo_backend.py (the real one), fdi_detector_export.pt

    python export_static_samples.py

Importing demo_backend loads the export bundle, builds the seed-777 fresh
examples and runs the model, exactly as the live backend does. This script
then saves up to PER_MODE random examples of each outcome to samples.json.
"""
import json
import numpy as np

import demo_backend as b

PER_MODE = 40
EXTRA_SAMPLES = 6000      # extra fresh samples scanned for rare outcomes (about 10 min); 0 to skip
EXTRA_SEED = 778          # different from the backend's 777, so no duplicates
rng = np.random.default_rng(2026)

pool = {k: list(v) for k, v in b.EXAMPLES.items()}
total = b.FRESH_SAMPLE_COUNT

if EXTRA_SAMPLES:
    print(f"Generating {EXTRA_SAMPLES} extra samples (seed={EXTRA_SEED})...")
    extra = [b.prepare_graph(d) for d in b.generate_graph_dataset(
        num_samples=EXTRA_SAMPLES, attack_ratio=0.3, seed=EXTRA_SEED)]
    preds, probs = b.predict_dataset(extra)
    for d, pr, pb in zip(extra, preds, probs):
        t = int(d.y.item())
        key = ("correct_normal" if t == 0 and pr == 0 else
               "detected_attack" if t != 0 and pr != 0 else
               "missed_attack" if t != 0 else "false_alarm")
        pool[key].append((d, pr, pb))
    total += len(extra)

samples = {}
for mode, items in pool.items():
    n = min(PER_MODE, len(items))
    picks = rng.choice(len(items), size=n, replace=False) if n else []
    samples[mode] = [b.serialize_example(*items[int(i)]) for i in picks]

out = {
    "samples": samples,
    "available_examples": {k: len(v) for k, v in pool.items()},
    "total_scanned": total,
    "fresh_seed": b.FRESH_SEED,
    "use_zscore": b.USE_ZSCORE,
}
with open("docs/samples.json", "w") as f:
    json.dump(out, f)

print("Outcome counts in the scanned pool:", {k: len(v) for k, v in pool.items()})
print("Saved to samples.json:", {k: len(v) for k, v in samples.items()})