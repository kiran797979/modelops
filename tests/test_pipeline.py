import tempfile
import unittest
from pathlib import Path

import numpy as np

from modelops.pipeline import Registry, detect_drift, make_batches, new_model, run


class ModelOpsTests(unittest.TestCase):
    def test_drift_detects_injected_shift(self):
        _, reference, (current, _) = make_batches(31)
        report = detect_drift(reference, current)
        self.assertTrue(report["drifted"])
        self.assertTrue(report["columns"][0]["drifted"])
        self.assertTrue(report["columns"][1]["drifted"])
        self.assertFalse(report["columns"][3]["drifted"])
        with self.assertRaises(ValueError):
            detect_drift(reference, current[:, :3])

    def test_registry_lifecycle_and_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            registry = Registry(Path(tmp) / "registry.db", Path(tmp) / "artifacts")
            (x, y), _, _ = make_batches(31)
            model = new_model(31).fit(x, y)
            first = registry.register(model, 0.5, promote=True)
            self.assertEqual(registry.production()["id"], first["id"])
            candidate = registry.register(model, 0.6, promote=False)
            self.assertEqual(registry.production()["id"], first["id"])
            self.assertEqual(registry.get(candidate["id"])["stage"], "candidate")
            self.assertEqual(len(registry.predict(x[:2].tolist())), 2)
            with self.assertRaises(ValueError):
                registry.predict([[1, 2]])
            second = registry.register(model, 0.7, promote=True)
            self.assertEqual(registry.production()["id"], second["id"])
            self.assertEqual(registry.get(first["id"])["stage"], "archived")
            Path(second["artifact"]).write_bytes(b"tampered")
            with self.assertRaises(RuntimeError):
                registry.predict(x[:1].tolist())

    def test_controlled_retraining_rejects_worse_candidate(self):
        with tempfile.TemporaryDirectory() as tmp:
            registry = Registry(Path(tmp) / "registry.db", Path(tmp) / "artifacts")
            result = run(registry, 31)
            self.assertTrue(result["drift"]["drifted"])
            self.assertFalse(result["promoted"])
            self.assertEqual(registry.production()["id"], result["baseline_version"])
            self.assertLess(result["candidate_validation_auprc"], result["baseline_validation_auprc"])


if __name__ == "__main__":
    unittest.main()
