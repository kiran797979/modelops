# Validation — 2026-12-08

Windows, Python 3.12, scikit-learn 1.8.0, NumPy 2.4.2, SciPy 1.16.3.

`py -3.12 -m unittest discover -s tests -v`: **PASS, 3 tests** covering injected drift detection, registry promotion/archiving, inference validation and hash tamper rejection, and a rejected worse candidate.

`py -3.12 -m modelops.pipeline --seed 31 ...`: **PASS**. Two shifted features flagged; baseline validation AUPRC 0.854783, candidate 0.848367, `promoted=false`. See [summary.json](results/summary.json). No MLflow/Evidently service or external model deployment was run.
