"""Regression tests for safe checkpoint serialization and directory layout."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from scratchlm.training.checkpoint import CheckpointManager
from scratchlm.utils.checkpoint_io import safe_torch_load


class TestCheckpointSafety(unittest.TestCase):
    def test_numpy_scalar_metadata_round_trips_with_restricted_loader(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = torch.nn.Linear(3, 2)
            manager = CheckpointManager(
                checkpoint_dir=Path(tmp) / "checkpoints",
                model_version="v_test",
                experiment_id="exp_safe",
            )
            saved = manager.save_checkpoint(
                model=model,
                step=3,
                epoch=1,
                loss=float(np.float64(1.25)),
                val_loss=float(np.float64(1.5)),
                metrics={"perplexity": np.float64(4.2), "nested": {"count": np.int64(7)}},
                save_optimizer=False,
            )

            loaded = safe_torch_load(saved)
            self.assertEqual(loaded["metrics"]["perplexity"], 4.2)
            self.assertIs(type(loaded["metrics"]["perplexity"]), float)
            self.assertEqual(loaded["metrics"]["nested"]["count"], 7)
            self.assertIs(type(loaded["metrics"]["nested"]["count"]), int)

    def test_legacy_numpy_scalar_checkpoint_uses_restricted_loader(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "legacy.pt"
            torch.save({"legacy_metric": np.float64(2.75)}, path)
            loaded = safe_torch_load(path)
            self.assertAlmostEqual(float(loaded["legacy_metric"]), 2.75)

    def test_checkpoint_manager_appends_experiment_id_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "checkpoints"
            manager = CheckpointManager(root, "v_test", "exp_once")
            model = torch.nn.Linear(2, 2)
            saved = manager.save_checkpoint(model, save_optimizer=False)

            self.assertEqual(saved.parent, root / "exp_once")
            self.assertEqual(saved.parent.name, "exp_once")
            self.assertNotEqual(saved.parent.parent.name, "exp_once")


if __name__ == "__main__":
    unittest.main()
