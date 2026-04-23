import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAINING_DIR = PROJECT_ROOT / "Training"
sys.path.insert(0, str(TRAINING_DIR))

import prepare_rl_data


class PrepareRLDataTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tempdir.cleanup)

    def test_main_writes_meta_and_respects_opening_moves_policy_transform_and_augmentation(self):
        temp_root = Path(self.tempdir.name)
        input_path = temp_root / "selfplay_data.jsonl"
        output_dir = temp_root / "rl_memmap"

        policy = [0.0] * prepare_rl_data.NUM_ACTIONS
        policy[1] = 1.0
        input_path.write_text(
            (
                '{"game_id": 1, "winner": 2, "opening_moves": [0], '
                '"moves": [1], "policies": [[%s]]}\n'
            )
            % ",".join(str(value) for value in policy),
            encoding="utf-8",
        )

        with (
            mock.patch.object(prepare_rl_data, "INPUT_FILE", str(input_path)),
            mock.patch.object(prepare_rl_data, "OUTPUT_DIR", str(output_dir)),
        ):
            prepare_rl_data.main()

        meta = np.load(output_dir / "meta.npz")
        self.assertEqual(int(meta["n_samples"]), 2)

        x = np.memmap(
            output_dir / "x.dat",
            dtype=np.float32,
            mode="r",
            shape=(2, 3, prepare_rl_data.BOARD_SIZE, prepare_rl_data.BOARD_SIZE),
        )
        pi = np.memmap(
            output_dir / "pi.dat",
            dtype=np.float32,
            mode="r",
            shape=(2, prepare_rl_data.NUM_ACTIONS),
        )
        v = np.memmap(
            output_dir / "v.dat",
            dtype=np.float32,
            mode="r",
            shape=(2,),
        )

        self.assertEqual(x[0, 1, 0, 0], 1.0)
        self.assertEqual(pi[0, 11], 1.0)
        self.assertEqual(float(v[0]), 1.0)
        self.assertEqual(float(v[1]), 1.0)
        self.assertTrue(np.array_equal(pi[1], pi[0][::-1]))

    def test_transform_policy_transposes_for_blue_perspective(self):
        policy = np.zeros((prepare_rl_data.NUM_ACTIONS,), dtype=np.float32)
        policy[1] = 1.0

        transformed = prepare_rl_data.transform_policy(policy, True, prepare_rl_data.BOARD_SIZE)

        self.assertEqual(float(transformed[11]), 1.0)
        self.assertEqual(float(transformed.sum()), 1.0)
