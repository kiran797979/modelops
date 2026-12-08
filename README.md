# ModelOps

ModelOps is a local model-lifecycle prototype. It records experiments and model versions, runs inference from a verified production artifact, detects feature drift, and allows retraining only when a new candidate improves validation AUPRC. It uses synthetic data, SQLite and scikit-learn; it does not require MLflow or Evidently services.

## Architecture

```mermaid
flowchart LR
    D[Seeded synthetic data] --> B[Baseline training]
    B --> R[SQLite registry + hashed artifact]
    D --> K[KS drift tests]
    K --> C[Candidate training if drift]
    C --> G[Validation AUPRC gate]
    G --> R
    R --> I[Verified production inference]
```

**Stack:** Python 3.12, scikit-learn 1.8.0, NumPy 2.4.2, SciPy 1.16.3, joblib 1.5.3.

## Run

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m modelops.pipeline --seed 31 --db data/registry.db --artifacts artifacts --output results/summary.json
.\.venv\Scripts\python -m unittest discover -s tests -v
```

`MODELOPS_SEED` and `MODELOPS_DB` set defaults. The JSON [summary](results/summary.json) excludes random registry IDs. To score data, construct `Registry(db, artifacts)` and call `predict` with rows of six finite numeric features. It verifies the production artifact SHA-256 before loading. Only load artifacts from trusted local storage: joblib serialization can execute code.

## Observed local run

The generator created 500 training rows, 200 reference rows and 300 current rows; it shifted the first two current features by +1.5. Bonferroni-corrected KS tests flagged those two features. A candidate was trained on half the current rows and compared with the baseline on the other half. Baseline validation AUPRC was **0.8548**; candidate AUPRC was **0.8484**, so the candidate was **not promoted**. This is the intended gate behavior, not an accuracy improvement claim.

## Trade-offs and limits

The registry stores metadata in SQLite and artifacts in local files. The promotion step is transactional for metadata, but artifact creation and metadata insertion are not one atomic operation; production systems need cleanup/recovery. Drift detection examines independent feature distributions and cannot identify all concept drift. A single validation split and synthetic injected shift do not establish deployment performance. There is no scheduler or serving API; `predict` is a callable inference interface. [CONTRIBUTIONS.md](CONTRIBUTIONS.md) and [UPSTREAM.md](UPSTREAM.md) distinguish original work and upstream references.
