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

    def make_lock(self):
        lock = mock.Mock()
        lock.acquire.return_value = {"pid": 1234}
        return lock

    def test_main_bounded_mode_stops_after_requested_iterations(self):
        logger, _ = self.make_logger()
        archive_dir = Path(self.tempdir.name) / "archive"
        archive_dir.mkdir(parents=True, exist_ok=True)

        with (
            mock.patch.object(auto_trainer, "setup_logging", return_value=logger),
            mock.patch.object(
                auto_trainer,
                "validate_startup_requirements",
                return_value={"training_python": "python.exe"},
            ),
            mock.patch.object(auto_trainer, "ARCHIVE_DIR", str(archive_dir)),
            mock.patch.object(auto_trainer, "AutoTrainerLock", return_value=self.make_lock()),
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
            mock.patch.object(
                auto_trainer,
                "validate_startup_requirements",
                return_value={"training_python": "python.exe"},
            ),
            mock.patch.object(auto_trainer, "ARCHIVE_DIR", str(archive_dir)),
            mock.patch.object(auto_trainer, "AutoTrainerLock", return_value=self.make_lock()),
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
            mock.patch.object(
                auto_trainer,
                "validate_startup_requirements",
                return_value={"training_python": "python.exe"},
            ),
            mock.patch.object(auto_trainer, "ARCHIVE_DIR", str(archive_dir)),
            mock.patch.object(auto_trainer, "AutoTrainerLock", return_value=self.make_lock()),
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

    def test_main_default_mode_exits_nonzero_without_retry_on_training_failure(self):
        logger, _ = self.make_logger()
        archive_dir = Path(self.tempdir.name) / "archive"
        archive_dir.mkdir(parents=True, exist_ok=True)

        with (
            mock.patch.object(auto_trainer, "setup_logging", return_value=logger),
            mock.patch.object(
                auto_trainer,
                "validate_startup_requirements",
                return_value={"training_python": "python.exe"},
            ),
            mock.patch.object(auto_trainer, "ARCHIVE_DIR", str(archive_dir)),
            mock.patch.object(auto_trainer, "AutoTrainerLock", return_value=self.make_lock()),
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
            mock.patch.object(auto_trainer, "step_train", side_effect=RuntimeError("boom")),
            mock.patch.object(
                auto_trainer.time,
                "sleep",
                side_effect=AssertionError("retry sleep should not happen"),
            ),
        ):
            exit_code = auto_trainer.main([])

        self.assertEqual(exit_code, 1)

    def test_main_returns_nonzero_when_startup_validation_fails(self):
        logger, _ = self.make_logger()

        with (
            mock.patch.object(auto_trainer, "setup_logging", return_value=logger),
            mock.patch.object(auto_trainer, "AutoTrainerLock", return_value=self.make_lock()),
            mock.patch.object(
                auto_trainer,
                "validate_startup_requirements",
                side_effect=FileNotFoundError("Arena exe missing"),
            ),
        ):
            exit_code = auto_trainer.main([])

        self.assertEqual(exit_code, 1)

    def test_quarantine_failed_archive_moves_iteration_out_of_main_archive_pool(self):
        logger, _ = self.make_logger()
        archive_dir = Path(self.tempdir.name) / "archive"
        failed_dir = archive_dir / "failed"
        archive_dir.mkdir(parents=True, exist_ok=True)
        archived = archive_dir / "data_iter_10025.jsonl"
        archived.write_text('{"game_id": 1}\n', encoding="utf-8")

        with mock.patch.object(auto_trainer, "FAILED_ARCHIVE_DIR", str(failed_dir)):
            quarantined = auto_trainer.quarantine_failed_archive(
                {"archive_path": str(archived)},
                logger,
            )

        self.assertEqual(
            quarantined,
            str(failed_dir / "data_iter_10025.jsonl"),
        )
        self.assertFalse(archived.exists())
        self.assertTrue((failed_dir / "data_iter_10025.jsonl").exists())

    def test_validate_startup_requirements_requires_primary_baseline(self):
        logger, _ = self.make_logger()
        archive_dir = Path(self.tempdir.name) / "archive"
        backup_dir = Path(self.tempdir.name) / "backup"
        pool_dir = Path(self.tempdir.name) / "opponent_pool"
        anchor_path = pool_dir / "anchor_v2_rl.onnx"
        anchor_path.parent.mkdir(parents=True, exist_ok=True)
        anchor_path.write_text("anchor", encoding="utf-8")

        with (
            mock.patch.object(auto_trainer, "ARCHIVE_DIR", str(archive_dir)),
            mock.patch.object(auto_trainer, "BACKUP_DIR", str(backup_dir)),
            mock.patch.object(auto_trainer, "OPPONENT_POOL_DIR", str(pool_dir)),
            mock.patch.object(
                auto_trainer,
                "PRIMARY_BASELINE_ONNX",
                str(pool_dir / "accepted_iter_10021.onnx"),
            ),
            mock.patch.object(
                auto_trainer,
                "SECONDARY_POOL_ANCHOR_ONNX",
                str(anchor_path),
            ),
            mock.patch.object(
                auto_trainer,
                "resolve_engine_executable",
                side_effect=["selfplay.exe", "arena.exe"],
            ),
            mock.patch.object(
                auto_trainer,
                "log_training_runtime",
                return_value=("python.exe", {}),
            ),
        ):
            with self.assertRaisesRegex(FileNotFoundError, "Primary baseline not found"):
                auto_trainer.validate_startup_requirements(logger)

    def test_validate_startup_requirements_requires_anchor_even_when_best_onnx_exists(self):
        logger, _ = self.make_logger()
        archive_dir = Path(self.tempdir.name) / "archive"
        backup_dir = Path(self.tempdir.name) / "backup"
        pool_dir = Path(self.tempdir.name) / "opponent_pool"
        primary_path = pool_dir / "accepted_iter_10021.onnx"
        best_onnx_path = Path(self.tempdir.name) / "hextitan_v2_rl.onnx"
        pool_dir.mkdir(parents=True, exist_ok=True)
        primary_path.write_text("primary", encoding="utf-8")
        best_onnx_path.write_text("best", encoding="utf-8")

        with (
            mock.patch.object(auto_trainer, "ARCHIVE_DIR", str(archive_dir)),
            mock.patch.object(auto_trainer, "BACKUP_DIR", str(backup_dir)),
            mock.patch.object(auto_trainer, "OPPONENT_POOL_DIR", str(pool_dir)),
            mock.patch.object(auto_trainer, "PRIMARY_BASELINE_ONNX", str(primary_path)),
            mock.patch.object(
                auto_trainer,
                "SECONDARY_POOL_ANCHOR_ONNX",
                str(pool_dir / "anchor_v2_rl.onnx"),
            ),
            mock.patch.object(auto_trainer, "BEST_ONNX", str(best_onnx_path)),
            mock.patch.object(
                auto_trainer,
                "resolve_engine_executable",
                side_effect=["selfplay.exe", "arena.exe"],
            ),
            mock.patch.object(
                auto_trainer,
                "log_training_runtime",
                return_value=("python.exe", {"cuda": "ok"}),
            ),
        ):
            with self.assertRaisesRegex(FileNotFoundError, "Secondary anchor not found"):
                auto_trainer.validate_startup_requirements(logger)

    def test_validate_startup_requirements_surfaces_missing_engine_executable(self):
        logger, _ = self.make_logger()

        with mock.patch.object(
            auto_trainer,
            "resolve_engine_executable",
            side_effect=FileNotFoundError("HexTitan_Arena missing"),
        ):
            with self.assertRaisesRegex(FileNotFoundError, "HexTitan_Arena missing"):
                auto_trainer.validate_startup_requirements(logger)

    def test_validate_startup_requirements_surfaces_training_runtime_failure(self):
        logger, _ = self.make_logger()
        archive_dir = Path(self.tempdir.name) / "archive"
        backup_dir = Path(self.tempdir.name) / "backup"
        pool_dir = Path(self.tempdir.name) / "opponent_pool"
        primary_path = pool_dir / "accepted_iter_10021.onnx"
        anchor_path = pool_dir / "anchor_v2_rl.onnx"
        pool_dir.mkdir(parents=True, exist_ok=True)
        primary_path.write_text("primary", encoding="utf-8")
        anchor_path.write_text("anchor", encoding="utf-8")

        with (
            mock.patch.object(auto_trainer, "ARCHIVE_DIR", str(archive_dir)),
            mock.patch.object(auto_trainer, "BACKUP_DIR", str(backup_dir)),
            mock.patch.object(auto_trainer, "OPPONENT_POOL_DIR", str(pool_dir)),
            mock.patch.object(auto_trainer, "PRIMARY_BASELINE_ONNX", str(primary_path)),
            mock.patch.object(auto_trainer, "SECONDARY_POOL_ANCHOR_ONNX", str(anchor_path)),
            mock.patch.object(
                auto_trainer,
                "resolve_engine_executable",
                side_effect=["selfplay.exe", "arena.exe"],
            ),
            mock.patch.object(
                auto_trainer,
                "log_training_runtime",
                side_effect=RuntimeError("CUDA unavailable"),
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "CUDA unavailable"):
                auto_trainer.validate_startup_requirements(logger)

    def test_list_archived_files_ignores_quarantined_failed_iterations(self):
        archive_dir = Path(self.tempdir.name) / "archive"
        failed_dir = archive_dir / "failed"
        archive_dir.mkdir(parents=True, exist_ok=True)
        failed_dir.mkdir(parents=True, exist_ok=True)
        current_archive = archive_dir / "data_iter_10021.jsonl"
        failed_archive = failed_dir / "data_iter_10022.jsonl"
        current_archive.write_text("ok\n", encoding="utf-8")
        failed_archive.write_text("failed\n", encoding="utf-8")

        with mock.patch.object(auto_trainer, "ARCHIVE_DIR", str(archive_dir)):
            files = auto_trainer.list_archived_files()

        self.assertEqual(files, [str(current_archive)])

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
            mock.patch.object(auto_trainer, "BEST_ONNX", str(best_onnx)),
            mock.patch.object(auto_trainer, "OPPONENT_POOL_DIR", str(pool_dir)),
            mock.patch.object(
                auto_trainer,
                "PRIMARY_BASELINE_ONNX",
                str(pool_dir / "accepted_iter_10021.onnx"),
            ),
            mock.patch.object(auto_trainer, "MAX_OPPONENT_POOL_MODELS", 12),
        ):
            auto_trainer.update_opponent_pool(10033, logger)

        snapshots = sorted(p.name for p in pool_dir.glob("accepted_iter_*.onnx"))
        self.assertEqual(len(snapshots), 12)
        self.assertIn("accepted_iter_10021.onnx", snapshots)
        self.assertNotIn("accepted_iter_10022.onnx", snapshots)
        self.assertIn("accepted_iter_10033.onnx", snapshots)

    def test_build_training_env_prefers_current_best_checkpoint(self):
        logger, _ = self.make_logger()
        current = Path(self.tempdir.name) / "best_model_rl.pth"
        recovered = Path(self.tempdir.name) / "accepted_iter_10021.pth"
        current.write_text("current", encoding="utf-8")
        recovered.write_text("10021", encoding="utf-8")

        with (
            mock.patch.object(auto_trainer, "BEST_PTH", str(current)),
            mock.patch.object(auto_trainer, "RECOVERED_10021_PTH_CANDIDATES", [str(recovered)]),
            mock.patch.object(auto_trainer.os, "environ", {}),
        ):
            env, info = auto_trainer.build_training_env_with_info(logger)

        self.assertEqual(info["source"], "current_rl_lineage")
        self.assertEqual(env["HEXTITAN_TRAIN_INIT_PTH"], str(current))

    def test_prune_opponent_pool_duplicates_preserves_secondary_anchor(self):
        logger, _ = self.make_logger()
        pool_dir = Path(self.tempdir.name) / "opponent_pool"
        pool_dir.mkdir(parents=True, exist_ok=True)
        primary = pool_dir / "accepted_iter_10021.onnx"
        anchor = pool_dir / "anchor_v2_rl.onnx"
        duplicate = pool_dir / "accepted_iter_10022.onnx"
        primary.write_bytes(b"primary")
        anchor.write_bytes(b"same-anchor")
        duplicate.write_bytes(b"same-anchor")

        with (
            mock.patch.object(auto_trainer, "OPPONENT_POOL_DIR", str(pool_dir)),
            mock.patch.object(auto_trainer, "PRIMARY_BASELINE_ONNX", str(primary)),
            mock.patch.object(auto_trainer, "SECONDARY_POOL_ANCHOR_ONNX", str(anchor)),
        ):
            removed = auto_trainer.prune_opponent_pool_duplicates(logger)

        self.assertEqual(removed, [str(duplicate)])
        self.assertTrue(anchor.exists())
        self.assertFalse(duplicate.exists())

    def test_auto_trainer_lock_rejects_active_instance(self):
        lock_path = Path(self.tempdir.name) / "auto_trainer.lock"
        lock_path.write_text(json.dumps({"pid": 4242}), encoding="utf-8")
        lock = auto_trainer.AutoTrainerLock(
            str(lock_path),
            pid_is_running_fn=lambda pid: pid == 4242,
        )

        with self.assertRaisesRegex(RuntimeError, "4242"):
            lock.acquire()

    def test_auto_trainer_lock_replaces_stale_lock(self):
        lock_path = Path(self.tempdir.name) / "auto_trainer.lock"
        lock_path.write_text(json.dumps({"pid": 4242}), encoding="utf-8")
        lock = auto_trainer.AutoTrainerLock(
            str(lock_path),
            pid_is_running_fn=lambda pid: False,
        )

        with mock.patch.object(auto_trainer.os, "getpid", return_value=7777):
            payload = lock.acquire()

        persisted = json.loads(lock_path.read_text(encoding="utf-8"))
        self.assertEqual(payload["pid"], 7777)
        self.assertEqual(persisted["pid"], 7777)
        lock.release()
        self.assertFalse(lock_path.exists())
