import sys
import unittest
import os
from pathlib import Path
from unittest import mock


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAINING_DIR = PROJECT_ROOT / "Training"
sys.path.insert(0, str(TRAINING_DIR))

import train_rl


class ResolveInitialCheckpointPathTests(unittest.TestCase):
    def make_config(self):
        class DummyConfig:
            MODEL_DIR = "D:/models"

        return DummyConfig()

    def test_explicit_init_path_wins_when_present(self):
        config = self.make_config()

        with mock.patch.dict("os.environ", {"HEXTITAN_TRAIN_INIT_PTH": "D:/anchors/10021.pth"}, clear=True):
            path = train_rl.resolve_initial_checkpoint_path(
                config,
                exists_fn=lambda candidate: os.path.normpath(candidate) in {
                    os.path.normpath("D:/anchors/10021.pth"),
                    os.path.normpath("D:/models/best_model_rl.pth"),
                    os.path.normpath("D:/models/best_model.pth"),
                },
            )

        self.assertEqual(
            os.path.normpath(path),
            os.path.normpath("D:/anchors/10021.pth"),
        )

    def test_missing_explicit_init_path_falls_back_to_rl_then_sl(self):
        config = self.make_config()

        with mock.patch.dict("os.environ", {"HEXTITAN_TRAIN_INIT_PTH": "D:/anchors/missing.pth"}, clear=True):
            path = train_rl.resolve_initial_checkpoint_path(
                config,
                exists_fn=lambda candidate: os.path.normpath(candidate) == os.path.normpath("D:/models/best_model_rl.pth"),
            )

        self.assertEqual(
            os.path.normpath(path),
            os.path.normpath("D:/models/best_model_rl.pth"),
        )


if __name__ == "__main__":
    unittest.main()
