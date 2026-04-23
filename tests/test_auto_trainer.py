import io
import json
import logging
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAINING_DIR = PROJECT_ROOT / "Training"
sys.path.insert(0, str(TRAINING_DIR))

import auto_trainer


class AutoTrainerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tempdir.cleanup)

    def make_logger(self):
        stream = io.StringIO()
        logger = logging.getLogger(f"test_auto_trainer.{id(self)}")
        logger.setLevel(logging.INFO)
        logger.handlers.clear()
        logger.propagate = False

        handler = logging.StreamHandler(stream)
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
        self.addCleanup(logger.removeHandler, handler)
        self.addCleanup(handler.close)
        return logger, stream

    def test_main_bounded_mode_stops_after_requested_iterations(self):
        logger, _ = self.make_logger()
        archive_dir = Path(self.tempdir.name) / "archive"
        archive_dir.mkdir(parents=True, exist_ok=True)

        with (
            mock.patch.object(auto_trainer, "setup_logging", return_value=logger),
            mock.patch.object(auto_trainer, "log_training_runtime", return_value=("python.exe", {})),
            mock.patch.object(auto_trainer, "resolve_engine_executable", return_value="selfplay.exe"),
            mock.patch.object(auto_trainer, "ARCHIVE_DIR", str(archive_dir)),
            mock.patch.object(auto_trainer, "step_generate") as step_generate,
            mock.patch.object(
                auto_trainer,
                "step_archive_and_merge",
                return_value={
                    "archive_name": "data_iter_1.jsonl",
                    "archive_path": str(archive_dir / "data_iter_1.jsonl"),
                    "archive_stats": {"mode_counts": {"mirror": 1}, "pool_hit_counts": {}, "total_games": 1},
                    "replay_buffer_size_mb": 1.0,
                    "replay_files": ["data_iter_1.jsonl"],
                    "replay_total_games": 1,
                },
            ) as step_archive_and_merge,
            mock.patch.object(auto_trainer, "step_backup") as step_backup,
            mock.patch.object(
                auto_trainer,
                "step_train",
                return_value={
                    "init_info": {"source": "current_rl_lineage", "path": None},
                    "prepare_data": {"n_samples": 2},
                },
            ) as step_train,
            mock.patch.object(
                auto_trainer,
                "step_evaluate_and_update",
                return_value={
                    "accepted": False,
                    "smoke_result": {"result_path": "smoke.json", "status": "COMPLETED"},
                    "gate_result": {"result_path": "gate.json", "status": "SKIPPED_BY_SMOKE"},
                    "trend_result": {"result_path": "trend.json", "status": "COMPLETED"},
                },
            ) as step_eval,
            mock.patch.object(auto_trainer.time, "sleep") as sleep_mock,
        ):
            exit_code = auto_trainer.main(["--max-iterations", "1"])

        self.assertEqual(exit_code, 0)
        step_generate.assert_called_once()
        step_archive_and_merge.assert_called_once()
        step_backup.assert_called_once()
        step_train.assert_called_once()
        step_eval.assert_called_once()
        sleep_mock.assert_not_called()

    def test_main_bounded_mode_exits_nonzero_without_retry(self):
        logger, _ = self.make_logger()
        archive_dir = Path(self.tempdir.name) / "archive"
        archive_dir.mkdir(parents=True, exist_ok=True)

        with (
            mock.patch.object(auto_trainer, "setup_logging", return_value=logger),
            mock.patch.object(auto_trainer, "log_training_runtime", return_value=("python.exe", {})),
            mock.patch.object(auto_trainer, "resolve_engine_executable", return_value="selfplay.exe"),
            mock.patch.object(auto_trainer, "ARCHIVE_DIR", str(archive_dir)),
            mock.patch.object(auto_trainer, "step_generate", side_effect=RuntimeError("boom")),
            mock.patch.object(auto_trainer.time, "sleep") as sleep_mock,
        ):
            exit_code = auto_trainer.main(["--max-iterations", "1"])

        self.assertEqual(exit_code, 1)
        sleep_mock.assert_not_called()

    def test_step_evaluate_and_update_uses_staged_evaluation(self):
        logger, _ = self.make_logger()
        staged_result = {
            "accepted": False,
            "smoke_result": {"result_path": "smoke.json", "status": "COMPLETED"},
            "gate_result": {"result_path": "gate.json", "status": "SKIPPED_BY_SMOKE"},
            "trend_result": {"result_path": "trend.json", "status": "COMPLETED"},
        }

        with (
            mock.patch.object(auto_trainer, "PRIMARY_BASELINE_ONNX", "accepted_iter_10021.onnx"),
            mock.patch.object(auto_trainer, "SECONDARY_POOL_ANCHOR_ONNX", "anchor_v2_rl.onnx"),
            mock.patch.object(auto_trainer, "BEST_ONNX", "candidate.onnx"),
            mock.patch.object(auto_trainer, "evaluate_staged_candidate", return_value=staged_result) as staged_eval,
            mock.patch.object(auto_trainer, "BACKUP_DIR", self.tempdir.name),
            mock.patch.object(auto_trainer, "MODELS_DIR", self.tempdir.name),
            mock.patch.object(auto_trainer, "os") as fake_os,
            mock.patch.object(auto_trainer, "shutil") as fake_shutil,
        ):
            fake_os.path.exists.return_value = True
            result = auto_trainer.step_evaluate_and_update(10024, logger)

        self.assertFalse(result["accepted"])
        staged_eval.assert_called_once()
        fake_shutil.copy2.assert_called()

    def test_main_failure_summary_includes_training_script_diagnostics(self):
        logger, _ = self.make_logger()
        archive_dir = Path(self.tempdir.name) / "archive"
        archive_dir.mkdir(parents=True, exist_ok=True)
        failure = auto_trainer.TrainingScriptError(
            script_name="prepare_rl_data.py",
            exit_code=120,
            python_exe="python.exe",
            cwd=str(TRAINING_DIR),
            last_output_lines=["line 1", "line 2"],
        )

        with (
            mock.patch.object(auto_trainer, "setup_logging", return_value=logger),
            mock.patch.object(auto_trainer, "log_training_runtime", return_value=("python.exe", {})),
            mock.patch.object(auto_trainer, "resolve_engine_executable", return_value="selfplay.exe"),
            mock.patch.object(auto_trainer, "ARCHIVE_DIR", str(archive_dir)),
            mock.patch.object(auto_trainer, "step_generate"),
            mock.patch.object(
                auto_trainer,
                "step_archive_and_merge",
                return_value={
                    "archive_name": "data_iter_10025.jsonl",
                    "archive_path": str(archive_dir / "data_iter_10025.jsonl"),
                    "archive_stats": {"mode_counts": {"mirror": 1}, "pool_hit_counts": {}, "total_games": 1},
                    "replay_buffer_size_mb": 1.0,
                    "replay_files": ["data_iter_10025.jsonl"],
                    "replay_total_games": 1,
                },
            ),
            mock.patch.object(auto_trainer, "step_backup"),
            mock.patch.object(auto_trainer, "step_train", side_effect=failure),
        ):
            exit_code = auto_trainer.main(["--max-iterations", "1"])

        self.assertEqual(exit_code, 1)
        persisted = (archive_dir / "iteration_summary_iter_1.json").read_text(encoding="utf-8")
        summary = json.loads(persisted)
        self.assertEqual(summary["status"], "FAILED")
        self.assertEqual(summary["failed_step"], "prepare_rl_data")
        self.assertEqual(summary["script_name"], "prepare_rl_data.py")
        self.assertEqual(summary["exit_code"], 120)
        self.assertEqual(summary["last_output_lines"], ["line 1", "line 2"])
