"""Local experiment registry, drift gate, and controlled retraining."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

import joblib
import numpy as np
from scipy.stats import ks_2samp
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def make_batches(seed: int = 31):
    x, y = make_classification(n_samples=1000, n_features=6, n_informative=4,
                               n_redundant=0, weights=[0.8, 0.2], flip_y=0.02,
                               random_state=seed)
    train_x, train_y = x[:500], y[:500]
    reference_x = x[500:700]
    current_x, current_y = x[700:].copy(), y[700:]
    current_x[:, :2] += 1.5  # Simulated upstream feature shift.
    return (train_x, train_y), reference_x, (current_x, current_y)


def detect_drift(reference: np.ndarray, current: np.ndarray, alpha: float = 0.05,
                 min_statistic: float = 0.2) -> dict:
    if reference.ndim != 2 or current.ndim != 2 or reference.shape[1] != current.shape[1]:
        raise ValueError("reference/current feature dimensions must match")
    if len(reference) < 2 or len(current) < 2 or not np.isfinite(reference).all() or not np.isfinite(current).all():
        raise ValueError("feature batches must be finite and contain at least two rows")
    if not 0 < alpha < 1 or not 0 <= min_statistic <= 1:
        raise ValueError("invalid drift thresholds")
    threshold = alpha / reference.shape[1]
    columns = []
    for index in range(reference.shape[1]):
        test = ks_2samp(reference[:, index], current[:, index])
        columns.append({"feature": index, "ks_statistic": round(float(test.statistic), 6),
                        "p_value": float(test.pvalue),
                        "drifted": bool(test.pvalue < threshold and test.statistic >= min_statistic)})
    return {"drifted": any(row["drifted"] for row in columns),
            "bonferroni_p_threshold": threshold, "columns": columns}


def new_model(seed: int):
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=seed))


class Registry:
    def __init__(self, database: Path, artifacts: Path):
        self.database = Path(database).resolve()
        self.artifacts = Path(artifacts).resolve()
        self.database.parent.mkdir(parents=True, exist_ok=True)
        self.artifacts.mkdir(parents=True, exist_ok=True)
        with self.connect() as connection:
            connection.execute("""CREATE TABLE IF NOT EXISTS versions (
                id TEXT PRIMARY KEY, stage TEXT NOT NULL, artifact TEXT NOT NULL,
                sha256 TEXT NOT NULL, validation_auprc REAL NOT NULL,
                created_at REAL NOT NULL)""")
            connection.execute("""CREATE TABLE IF NOT EXISTS experiments (
                id TEXT PRIMARY KEY, kind TEXT NOT NULL, metrics_json TEXT NOT NULL,
                created_at REAL NOT NULL)""")

    @contextmanager
    def connect(self):
        connection = sqlite3.connect(self.database, timeout=10)
        connection.row_factory = sqlite3.Row
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def log_experiment(self, kind: str, metrics: dict):
        with self.connect() as connection:
            connection.execute("INSERT INTO experiments VALUES (?,?,?,?)",
                               (str(uuid.uuid4()), kind, json.dumps(metrics), time.time()))

    def register(self, model, score: float, promote: bool) -> dict:
        version_id = str(uuid.uuid4())
        path = self.artifacts / f"{version_id}.joblib"
        joblib.dump(model, path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        with self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            if promote:
                connection.execute("UPDATE versions SET stage='archived' WHERE stage='production'")
            connection.execute("INSERT INTO versions VALUES (?,?,?,?,?,?)",
                               (version_id, "production" if promote else "candidate",
                                str(path), digest, float(score), time.time()))
        return self.get(version_id)

    def get(self, version_id: str) -> dict:
        with self.connect() as connection:
            row = connection.execute("SELECT * FROM versions WHERE id=?", (version_id,)).fetchone()
            if row is None:
                raise KeyError(version_id)
            return dict(row)

    def production(self) -> dict:
        with self.connect() as connection:
            row = connection.execute("SELECT * FROM versions WHERE stage='production'").fetchone()
            if row is None:
                raise LookupError("no production model")
            return dict(row)

    def predict(self, features: list[list[float]]) -> list[float]:
        matrix = np.asarray(features, dtype=float)
        if matrix.ndim != 2 or matrix.shape[1] != 6 or not np.isfinite(matrix).all():
            raise ValueError("inference requires finite rows of six features")
        record = self.production()
        path = Path(record["artifact"])
        if hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
            raise RuntimeError("artifact hash mismatch")
        return joblib.load(path).predict_proba(matrix)[:, 1].tolist()


def run(registry: Registry, seed: int = 31, improvement: float = 0.01) -> dict:
    if improvement < 0:
        raise ValueError("improvement must be nonnegative")
    (train_x, train_y), reference, (current_x, current_y) = make_batches(seed)
    candidate_x, validation_x, candidate_y, validation_y = train_test_split(
        current_x, current_y, test_size=0.5, random_state=seed, stratify=current_y)
    baseline = new_model(seed).fit(train_x, train_y)
    baseline_score = float(average_precision_score(validation_y, baseline.predict_proba(validation_x)[:, 1]))
    baseline_record = registry.register(baseline, baseline_score, promote=True)
    registry.log_experiment("baseline", {"validation_auprc": baseline_score, "seed": seed})
    drift = detect_drift(reference, current_x)
    registry.log_experiment("drift", drift)
    result = {"seed": seed, "baseline_validation_auprc": baseline_score,
              "drift": drift, "baseline_version": baseline_record["id"]}
    if drift["drifted"]:
        candidate = new_model(seed).fit(candidate_x, candidate_y)
        candidate_score = float(average_precision_score(validation_y, candidate.predict_proba(validation_x)[:, 1]))
        promote = candidate_score >= baseline_score + improvement
        candidate_record = registry.register(candidate, candidate_score, promote=promote)
        registry.log_experiment("candidate", {"validation_auprc": candidate_score, "promoted": promote})
        result.update({"candidate_validation_auprc": candidate_score,
                       "candidate_version": candidate_record["id"], "promoted": promote})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=int(os.getenv("MODELOPS_SEED", "31")))
    parser.add_argument("--db", type=Path, default=Path(os.getenv("MODELOPS_DB", "data/registry.db")))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--output", type=Path, default=Path("results/summary.json"))
    args = parser.parse_args()
    result = run(Registry(args.db, args.artifacts), args.seed)
    summary = {key: value for key, value in result.items() if not key.endswith("_version")}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
