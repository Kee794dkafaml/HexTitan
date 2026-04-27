import sys
import unittest
import os
import tempfile
from pathlib import Path
from unittest import mock

import torch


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


class DummyDataset:
    def __init__(self, size):
        self._size = size

    def __len__(self):
        return self._size

    def __getitem__(self, index):
        value = float(index)
        return (
            torch.tensor([value], dtype=torch.float32),
            torch.tensor([value], dtype=torch.float32),
            torch.tensor(value, dtype=torch.float32),
        )


class DummyConfig:
    BATCH_SIZE = 8
    PIN_MEMORY = False
    PREFETCH_FACTOR = 2


class TrainRlHelpersTests(unittest.TestCase):
    def test_create_dataloader_keeps_partial_batch_for_small_dataset(self):
        dataloader = train_rl.create_dataloader(DummyDataset(3), DummyConfig(), 0)

        self.assertEqual(len(dataloader), 1)

    def test_load_model_state_dict_accepts_checkpoint_dict(self):
        state_dict = train_rl.load_model_state_dict(
            {"model_state_dict": {"weight": torch.tensor([1.0])}}
        )

        self.assertIn("weight", state_dict)

    def test_load_model_state_dict_accepts_raw_state_dict(self):
        state_dict = train_rl.load_model_state_dict({"weight": torch.tensor([2.0])})

        self.assertIn("weight", state_dict)

    def test_main_raises_clear_error_when_replay_dataset_is_empty(self):
        class MainConfig:
            USE_TF32 = False
            IN_CHANNELS = 3
            NUM_FILTERS = 8
            NUM_BLOCKS = 1
            BOARD_SIZE = 11
            DATA_DIR = "ignored"
            MODEL_DIR = "ignored"
            ONNX_PATH = "ignored/hextitan_v2_rl.onnx"
            EPOCHS = 2
            BATCH_SIZE = 8
            LEARNING_RATE = 1e-3
            WEIGHT_DECAY = 1e-4
            NUM_WORKERS = 0
            PIN_MEMORY = False
            PREFETCH_FACTOR = 2
            USE_AMP = False
            LOG_INTERVAL = 1
            POLICY_WEIGHT = 1.0
            VALUE_WEIGHT = 1.0

        class DummyModel:
            def to(self, device):
                return self

            def parameters(self):
                return [torch.nn.Parameter(torch.tensor(0.0))]

        with (
            mock.patch.object(train_rl, "Config", return_value=MainConfig()),
            mock.patch.object(train_rl.torch.cuda, "is_available", return_value=True),
            mock.patch.object(train_rl.torch.cuda, "get_device_name", return_value="Fake GPU"),
            mock.patch.object(
                train_rl.torch.cuda,
                "get_device_properties",
                return_value=mock.Mock(total_memory=24e9),
            ),
            mock.patch.object(train_rl, "HexResNet", return_value=DummyModel()),
            mock.patch.object(train_rl, "count_parameters", return_value=1),
            mock.patch.object(train_rl, "resolve_initial_checkpoint_path", return_value=None),
            mock.patch.object(train_rl, "RLHexDataset", return_value=DummyDataset(0)),
            mock.patch.object(
                train_rl,
                "validate_dataloader",
                side_effect=AssertionError("validate_dataloader should not be called"),
            ) as validate_dataloader,
        ):
            with self.assertRaisesRegex(ValueError, "Replay dataset is empty"):
                train_rl.main()
        validate_dataloader.assert_not_called()

    def test_main_reloads_best_checkpoint_before_onnx_export(self):
        class MainConfig:
            USE_TF32 = False
            IN_CHANNELS = 3
            NUM_FILTERS = 8
            NUM_BLOCKS = 1
            BOARD_SIZE = 11
            EPOCHS = 2
            BATCH_SIZE = 8
            LEARNING_RATE = 1e-3
            WEIGHT_DECAY = 1e-4
            NUM_WORKERS = 0
            PIN_MEMORY = False
            PREFETCH_FACTOR = 2
            USE_AMP = False
            LOG_INTERVAL = 1
            POLICY_WEIGHT = 1.0
            VALUE_WEIGHT = 1.0

            def __init__(self, model_dir):
                self.DATA_DIR = "ignored"
                self.MODEL_DIR = model_dir
                self.ONNX_PATH = os.path.join(model_dir, "hextitan_v2_rl.onnx")

        class DummyModel:
            def __init__(self):
                self.current_state = {"epoch": "init"}

            def to(self, device):
                return self

            def parameters(self):
                return []

            def state_dict(self):
                return dict(self.current_state)

            def load_state_dict(self, state_dict):
                self.current_state = dict(state_dict)

            def eval(self):
                return self

        class FakeLoader:
            def __len__(self):
                return 1

        with tempfile.TemporaryDirectory() as tempdir:
            config = MainConfig(tempdir)
            model = DummyModel()
            checkpoint_store = {}
            exported_states = []
            losses = iter([0.1, 0.4])

            def fake_train_one_epoch(**kwargs):
                epoch = kwargs["epoch"]
                kwargs["model"].current_state = {"epoch": f"epoch-{epoch}"}
                loss = next(losses)
                return loss, loss, loss

            def fake_torch_save(payload, path):
                checkpoint_store[os.path.normpath(path)] = payload

            def fake_torch_load(path, map_location=None):
                return checkpoint_store[os.path.normpath(path)]

            def fake_export_to_onnx(model_arg, onnx_path, device):
                exported_states.append(dict(model_arg.current_state))

            with (
                mock.patch.object(train_rl, "Config", return_value=config),
                mock.patch.object(train_rl.torch.cuda, "is_available", return_value=True),
                mock.patch.object(train_rl.torch.cuda, "get_device_name", return_value="Fake GPU"),
                mock.patch.object(
                    train_rl.torch.cuda,
                    "get_device_properties",
                    return_value=mock.Mock(total_memory=24e9),
                ),
                mock.patch.object(train_rl, "HexResNet", return_value=model),
                mock.patch.object(train_rl, "count_parameters", return_value=1),
                mock.patch.object(train_rl, "resolve_initial_checkpoint_path", return_value=None),
                mock.patch.object(train_rl, "RLHexDataset", return_value=DummyDataset(16)),
                mock.patch.object(train_rl, "validate_dataloader", return_value=(FakeLoader(), 0)),
                mock.patch.object(train_rl.optim, "AdamW", return_value=mock.Mock()),
                mock.patch.object(train_rl.optim.lr_scheduler, "OneCycleLR", return_value=mock.Mock()),
                mock.patch.object(train_rl, "GradScaler", return_value=mock.Mock()),
                mock.patch.object(train_rl, "train_one_epoch", side_effect=fake_train_one_epoch),
                mock.patch.object(train_rl, "save_checkpoint"),
                mock.patch.object(train_rl.torch, "save", side_effect=fake_torch_save),
                mock.patch.object(train_rl.torch, "load", side_effect=fake_torch_load),
                mock.patch.object(train_rl, "export_to_onnx", side_effect=fake_export_to_onnx),
            ):
                train_rl.main()

        self.assertEqual(exported_states, [{"epoch": "epoch-0"}])

    def test_main_raises_clear_error_when_no_finite_best_checkpoint_is_produced(self):
        class MainConfig:
            USE_TF32 = False
            IN_CHANNELS = 3
            NUM_FILTERS = 8
            NUM_BLOCKS = 1
            BOARD_SIZE = 11
            EPOCHS = 2
            BATCH_SIZE = 8
            LEARNING_RATE = 1e-3
            WEIGHT_DECAY = 1e-4
            NUM_WORKERS = 0
            PIN_MEMORY = False
            PREFETCH_FACTOR = 2
            USE_AMP = False
            LOG_INTERVAL = 1
            POLICY_WEIGHT = 1.0
            VALUE_WEIGHT = 1.0
            DATA_DIR = "ignored"
            MODEL_DIR = "ignored"
            ONNX_PATH = "ignored/hextitan_v2_rl.onnx"

        class DummyModel:
            def to(self, device):
                return self

            def parameters(self):
                return []

            def state_dict(self):
                return {"epoch": "nan"}

            def load_state_dict(self, state_dict):
                return None

            def eval(self):
                return self

        class FakeLoader:
            def __len__(self):
                return 1

        with (
            mock.patch.object(train_rl, "Config", return_value=MainConfig()),
            mock.patch.object(train_rl.torch.cuda, "is_available", return_value=True),
            mock.patch.object(train_rl.torch.cuda, "get_device_name", return_value="Fake GPU"),
            mock.patch.object(
                train_rl.torch.cuda,
                "get_device_properties",
                return_value=mock.Mock(total_memory=24e9),
            ),
            mock.patch.object(train_rl, "HexResNet", return_value=DummyModel()),
            mock.patch.object(train_rl, "count_parameters", return_value=1),
            mock.patch.object(train_rl, "resolve_initial_checkpoint_path", return_value=None),
            mock.patch.object(train_rl, "RLHexDataset", return_value=DummyDataset(16)),
            mock.patch.object(train_rl, "validate_dataloader", return_value=(FakeLoader(), 0)),
            mock.patch.object(train_rl.optim, "AdamW", return_value=mock.Mock()),
            mock.patch.object(train_rl.optim.lr_scheduler, "OneCycleLR", return_value=mock.Mock()),
            mock.patch.object(train_rl, "GradScaler", return_value=mock.Mock()),
            mock.patch.object(
                train_rl,
                "train_one_epoch",
                side_effect=[(float("nan"), 0.0, 0.0), (float("nan"), 0.0, 0.0)],
            ),
            mock.patch.object(train_rl, "save_checkpoint"),
            mock.patch.object(train_rl, "export_to_onnx") as export_to_onnx,
        ):
            with self.assertRaisesRegex(
                RuntimeError,
                "did not produce a finite best checkpoint",
            ):
                train_rl.main()

        export_to_onnx.assert_not_called()


if __name__ == "__main__":
    unittest.main()
