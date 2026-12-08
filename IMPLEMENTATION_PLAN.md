# Implementation plan

1. Generate seeded synthetic train/reference/current batches and fit a baseline classifier.
2. Record experiments and artifacts in a local SQLite model registry.
3. Compute feature drift with KS tests plus effect-size threshold.
4. Train a candidate only when drift is detected and labels are available; promote only if validation AUPRC improves by a configured margin.
5. Test lifecycle and inference, then document measured results and limitations.
