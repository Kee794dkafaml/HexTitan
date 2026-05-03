import io
import logging
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAINING_DIR = PROJECT_ROOT / "Training"
sys.path.insert(0, str(TRAINING_DIR))

import semi_auto_trainer


class SemiAutoTrainerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tempdir.cleanup)

    def make_logger(self):
        stream = io.StringIO()
        logger = logging.getLogger(f"test_semi_auto_trainer.{id(self)}")
        logger.setLevel(logging.INFO)
        logger.handlers.clear()
        logger.propagate = False

        handler = logging.StreamHandler(stream)
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
        self.addCleanup(logger.removeHandler, handler)
        self.addCleanup(handler.close)
        return logger, stream

    def test_sync_anchor_opponent_pool_copies_secondary_baseline(self):
        logger, _ = self.make_logger()
        source = Path(self.tempdir.name) / "hextitan_v2_rl.onnx"
        source.write_bytes(b"secondary-baseline")
        pool_dir = Path(self.tempdir.name) / "opponent_pool"
        target = pool_dir / "anchor_v2_rl.onnx"

        with (
            mock.patch.object(semi_auto_trainer, "SECONDARY_BASELINE_ONNX", str(source)),
            mock.patch.object(semi_auto_trainer, "SECONDARY_POOL_ANCHOR_ONNX", str(target)),
            mock.patch.object(semi_auto_trainer, "OPPONENT_POOL_DIR", str(pool_dir)),
        ):
            semi_auto_trainer.sync_anchor_opponent_pool(logger)

        self.assertTrue(target.exists())
        self.assertEqual(target.read_bytes(), b"secondary-baseline")

    def test_sync_anchor_opponent_pool_preserves_anchor_in_controlled_observation(self):
        logger, _ = self.make_logger()
        source = Path(self.tempdir.name) / "hextitan_v2_rl.onnx"
        source.write_bytes(b"secondary-baseline")
        pool_dir = Path(self.tempdir.name) / "opponent_pool"
        target = pool_dir / "anchor_v2_rl.onnx"
        pool_dir.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"fixed-anchor")

        with (
            mock.patch.dict(semi_auto_trainer.os.environ, {"HEXTITAN_CONTROLLED_OBSERVATION": "1"}),
            mock.patch.object(semi_auto_trainer, "SECONDARY_BASELINE_ONNX", str(source)),
            mock.patch.object(semi_auto_trainer, "SECONDARY_POOL_ANCHOR_ONNX", str(target)),
            mock.patch.object(semi_auto_trainer, "OPPONENT_POOL_DIR", str(pool_dir)),
        ):
            semi_auto_trainer.sync_anchor_opponent_pool(logger)

        self.assertEqual(target.read_bytes(), b"fixed-anchor")

    def test_step_evaluate_and_update_skips_gate_when_smoke_fails(self):
        logger, _ = self.make_logger()
        smoke_path = str(Path(self.tempdir.name) / "smoke.json")
        gate_path = str(Path(self.tempdir.name) / "gate.json")
        trend_path = str(Path(self.tempdir.name) / "trend.json")
        smoke_result = {
            "accepted": False,
            "result_found": True,
            "candidate_wins": 12,
            "total_games": 20,
            "win_rate": 0.60,
            "status": "COMPLETED",
            "result_path": smoke_path,
        }
        trend_result = {
            "accepted": False,
            "result_found": True,
            "candidate_wins": 9,
            "total_games": 20,
            "win_rate": 0.45,
            "status": "COMPLETED",
            "result_path": trend_path,
        }

        with (
            mock.patch.object(semi_auto_trainer, "PRIMARY_BASELINE_ONNX", "accepted_iter_10021.onnx"),
            mock.patch.object(semi_auto_trainer, "SECONDARY_POOL_ANCHOR_ONNX", "anchor_v2_rl.onnx"),
            mock.patch.object(semi_auto_trainer, "BEST_ONNX", "candidate.onnx"),
            mock.patch.object(semi_auto_trainer, "BACKUP_DIR", self.tempdir.name),
            mock.patch.object(semi_auto_trainer, "MODELS_DIR", self.tempdir.name),
            mock.patch.object(semi_auto_trainer, "resolve_engine_executable", return_value="arena.exe"),
            mock.patch(
                "trainer_runtime.file_sha256",
                side_effect=["hash-anchor", "hash-candidate", "hash-anchor", "hash-candidate"],
            ),
            mock.patch.object(
                semi_auto_trainer,
                "run_logged_arena_command",
                side_effect=[smoke_result, trend_result],
            ) as run_arena,
            mock.patch.object(
                semi_auto_trainer,
                "write_skipped_arena_result",
                return_value={
                    "accepted": False,
                    "result_found": False,
                    "status": "SKIPPED_BY_SMOKE",
                    "result_path": gate_path,
                    "stage_label": "gate_10021",
                },
            ) as write_skip,
            mock.patch.object(semi_auto_trainer, "os") as fake_os,
            mock.patch.object(semi_auto_trainer, "shutil") as fake_shutil,
        ):
            fake_os.path.exists.return_value = True
            result = semi_auto_trainer.step_evaluate_and_update(10023, logger)

        self.assertFalse(result["accepted"])
        self.assertEqual(run_arena.call_count, 2)
        write_skip.assert_called_once()
        self.assertEqual(run_arena.call_args_list[0].args[0], ["arena.exe", "accepted_iter_10021.onnx", "candidate.onnx", "20"])
        self.assertEqual(run_arena.call_args_list[1].args[0], ["arena.exe", "anchor_v2_rl.onnx", "candidate.onnx", "20"])
        fake_shutil.copy2.assert_called()

    def test_step_evaluate_and_update_runs_gate_and_trend_after_smoke_pass(self):
        logger, _ = self.make_logger()
        smoke_result = {
            "accepted": True,
            "result_found": True,
            "candidate_wins": 13,
            "total_games": 20,
            "win_rate": 0.65,
            "status": "COMPLETED",
            "result_path": "smoke.json",
        }
        gate_result = {
            "accepted": False,
            "result_found": True,
            "candidate_wins": 53,
            "total_games": 100,
            "win_rate": 0.53,
            "status": "COMPLETED",
            "result_path": "gate.json",
        }
        trend_result = {
            "accepted": True,
            "result_found": True,
            "candidate_wins": 15,
            "total_games": 20,
            "win_rate": 0.75,
            "status": "COMPLETED",
            "result_path": "trend.json",
        }

        with (
            mock.patch.object(semi_auto_trainer, "PRIMARY_BASELINE_ONNX", "accepted_iter_10021.onnx"),
            mock.patch.object(semi_auto_trainer, "SECONDARY_POOL_ANCHOR_ONNX", "anchor_v2_rl.onnx"),
            mock.patch.object(semi_auto_trainer, "BEST_ONNX", "candidate.onnx"),
            mock.patch.object(semi_auto_trainer, "BACKUP_DIR", self.tempdir.name),
            mock.patch.object(semi_auto_trainer, "MODELS_DIR", self.tempdir.name),
            mock.patch.object(semi_auto_trainer, "resolve_engine_executable", return_value="arena.exe"),
            mock.patch(
                "trainer_runtime.file_sha256",
                side_effect=["hash-anchor", "hash-candidate", "hash-anchor", "hash-candidate"],
            ),
            mock.patch.object(
                semi_auto_trainer,
                "run_logged_arena_command",
                side_effect=[smoke_result, gate_result, trend_result],
            ) as run_arena,
            mock.patch.object(semi_auto_trainer, "os") as fake_os,
            mock.patch.object(semi_auto_trainer, "shutil") as fake_shutil,
        ):
            fake_os.path.exists.return_value = True
            result = semi_auto_trainer.step_evaluate_and_update(10024, logger)

        self.assertFalse(result["accepted"])
        self.assertEqual(run_arena.call_count, 3)
        self.assertEqual(run_arena.call_args_list[1].args[0], ["arena.exe", "accepted_iter_10021.onnx", "candidate.onnx", "100"])
        self.assertEqual(run_arena.call_args_list[2].args[0], ["arena.exe", "anchor_v2_rl.onnx", "candidate.onnx", "20"])
        self.assertEqual(fake_shutil.copy2.call_count, 2)

    def test_build_training_env_uses_recovered_checkpoint_when_present(self):
        logger, _ = self.make_logger()

        with (
            mock.patch.object(semi_auto_trainer, "RECOVERED_10021_PTH_CANDIDATES", ["D:/fake/10021.pth"]),
            mock.patch.object(semi_auto_trainer, "os") as fake_os,
        ):
            fake_os.environ.copy.return_value = {"BASE": "1"}
            fake_os.getenv.return_value = None
            fake_os.path.exists.side_effect = lambda path: path == "D:/fake/10021.pth"
            env = semi_auto_trainer.build_training_env(logger)

        self.assertEqual(env["BASE"], "1")
        self.assertEqual(env["HEXTITAN_TRAIN_INIT_PTH"], "D:/fake/10021.pth")

    def test_step_train_returns_prepare_summary_with_controlled_runner(self):
        logger, _ = self.make_logger()

        with (
            mock.patch.object(
                semi_auto_trainer,
                "build_training_env_with_info",
                return_value=(
                    {"BASE": "1", "HEXTITAN_TRAIN_INIT_PTH": "D:/fake/10021.pth"},
                    {"source": "explicit_override", "path": "D:/fake/10021.pth"},
                ),
            ),
            mock.patch.object(semi_auto_trainer, "run_training_python") as run_training_python,
            mock.patch.object(
                semi_auto_trainer,
                "collect_prepare_data_summary",
                return_value={"n_samples": 42},
            ),
            mock.patch.object(semi_auto_trainer, "RL_MEMMAP_DIR", "D:/fake/rl_memmap"),
        ):
            result = semi_auto_trainer.step_train(logger, "python.exe")

        self.assertEqual(run_training_python.call_count, 2)
        self.assertEqual(run_training_python.call_args_list[0].args[:3], (logger, "python.exe", "prepare_rl_data.py"))
        self.assertEqual(run_training_python.call_args_list[1].args[:3], (logger, "python.exe", "train_rl.py"))
        self.assertEqual(result["prepare_data"]["n_samples"], 42)

    def test_update_opponent_pool_preserves_primary_baseline_when_pruning(self):
        logger, _ = self.make_logger()
        pool_dir = Path(self.tempdir.name) / "opponent_pool"
        pool_dir.mkdir(parents=True, exist_ok=True)
        best_onnx = Path(self.tempdir.name) / "hextitan_v2_rl.onnx"
        best_onnx.write_text("candidate", encoding="utf-8")

        for iteration in range(10021, 10033):
            (pool_dir / f"accepted_iter_{iteration:04d}.onnx").write_text(
                f"accepted-{iteration}",
                encoding="utf-8",
            )

        with (
            mock.patch.object(semi_auto_trainer, "BEST_ONNX", str(best_onnx)),
            mock.patch.object(semi_auto_trainer, "OPPONENT_POOL_DIR", str(pool_dir)),
            mock.patch.object(
                semi_auto_trainer,
                "PRIMARY_BASELINE_ONNX",
                str(pool_dir / "accepted_iter_10021.onnx"),
            ),
            mock.patch.object(semi_auto_trainer, "MAX_OPPONENT_POOL_MODELS", 12),
        ):
            semi_auto_trainer.update_opponent_pool(10033, logger)

        snapshots = sorted(p.name for p in pool_dir.glob("accepted_iter_*.onnx"))
        self.assertEqual(len(snapshots), 12)
        self.assertIn("accepted_iter_10021.onnx", snapshots)
        self.assertNotIn("accepted_iter_10022.onnx", snapshots)
        self.assertIn("accepted_iter_10033.onnx", snapshots)


if __name__ == "__main__":
    unittest.main()
