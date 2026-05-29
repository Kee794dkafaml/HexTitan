import json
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

    def write_game(self, input_path, game, policy_rows):
        rows = ",".join("[" + ",".join(str(value) for value in row) + "]" for row in policy_rows)
        payload = json.dumps(game)
        payload = payload[:-1] + f', "policies": [{rows}]}}'
        input_path.write_text(payload + "\n", encoding="utf-8")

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

        with np.load(output_dir / "meta.npz") as meta:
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

    def test_main_keeps_only_red_player_samples_when_primary_player_is_red(self):
        temp_root = Path(self.tempdir.name)
        input_path = temp_root / "selfplay_data.jsonl"
        output_dir = temp_root / "rl_memmap"

        red_policy = [0.0] * prepare_rl_data.NUM_ACTIONS
        red_policy[2] = 1.0
        self.write_game(
            input_path,
            {
                "game_id": 1,
                "winner": 1,
                "primary_player": 1,
                "opening_moves": [0],
                "moves": [1, 2],
            },
            [
                [0.0] * prepare_rl_data.NUM_ACTIONS,
                red_policy,
            ],
        )

        with (
            mock.patch.object(prepare_rl_data, "INPUT_FILE", str(input_path)),
            mock.patch.object(prepare_rl_data, "OUTPUT_DIR", str(output_dir)),
        ):
            prepare_rl_data.main()

        with np.load(output_dir / "meta.npz") as meta:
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

        self.assertEqual(x[0, 0, 0, 0], 1.0)
        self.assertEqual(x[0, 1, 0, 1], 1.0)
        self.assertEqual(pi[0, 2], 1.0)
        self.assertEqual(float(v[0]), 1.0)
        self.assertTrue(np.array_equal(pi[1], pi[0][::-1]))

    def test_main_keeps_only_blue_player_samples_when_primary_player_is_blue(self):
        temp_root = Path(self.tempdir.name)
        input_path = temp_root / "selfplay_data.jsonl"
        output_dir = temp_root / "rl_memmap"

        blue_policy = [0.0] * prepare_rl_data.NUM_ACTIONS
        blue_policy[1] = 1.0
        self.write_game(
            input_path,
            {
                "game_id": 1,
                "winner": 2,
                "primary_player": 2,
                "opening_moves": [0],
                "moves": [1, 2],
            },
            [
                blue_policy,
                [0.0] * prepare_rl_data.NUM_ACTIONS,
            ],
        )

        with (
            mock.patch.object(prepare_rl_data, "INPUT_FILE", str(input_path)),
            mock.patch.object(prepare_rl_data, "OUTPUT_DIR", str(output_dir)),
        ):
            prepare_rl_data.main()

        with np.load(output_dir / "meta.npz") as meta:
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
        self.assertTrue(np.array_equal(pi[1], pi[0][::-1]))

    def test_transform_policy_transposes_for_blue_perspective(self):
        policy = np.zeros((prepare_rl_data.NUM_ACTIONS,), dtype=np.float32)
        policy[1] = 1.0

        transformed = prepare_rl_data.transform_policy(policy, True, prepare_rl_data.BOARD_SIZE)

        self.assertEqual(float(transformed[11]), 1.0)
        self.assertEqual(float(transformed.sum()), 1.0)
