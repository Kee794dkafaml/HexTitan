import io
import json
import logging
import os
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest import mock


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAINING_DIR = PROJECT_ROOT / "Training"
sys.path.insert(0, str(TRAINING_DIR))

import trainer_runtime


class RunLoggedArenaCommandTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tempdir.cleanup)

    def make_logger(self):
        stream = io.StringIO()
        logger = logging.getLogger(f"test_trainer_runtime.{id(self)}")
        logger.setLevel(logging.INFO)
        logger.handlers.clear()
        logger.propagate = False

        handler = logging.StreamHandler(stream)
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
        self.addCleanup(logger.removeHandler, handler)
        self.addCleanup(handler.close)
        return logger, stream

    def write_fake_arena(self, source: str) -> str:
        script_path = Path(self.tempdir.name) / "fake_arena.py"
        script_path.write_text(textwrap.dedent(source), encoding="utf-8")
        return str(script_path)

    def test_run_logged_arena_command_persists_parsed_result(self):
        logger, _ = self.make_logger()
        script_path = self.write_fake_arena(
            """
            print("[Arena] Booting fake arena")
            print("[ARENA_RESULT] CandidateWins: 61 TotalGames: 100 WinRate: 0.6100")
            """
        )
        result_path = Path(self.tempdir.name) / "arena_result.json"

        result = trainer_runtime.run_logged_arena_command(
            [sys.executable, script_path],
            log=logger,
            cwd=str(PROJECT_ROOT),
            result_path=str(result_path),
            metadata={"iteration": 10022, "threshold": 0.55},
        )

        self.assertTrue(result["result_found"])
        self.assertTrue(result["accepted"])
        self.assertEqual(result["candidate_wins"], 61)
        self.assertEqual(result["total_games"], 100)
        self.assertAlmostEqual(result["win_rate"], 0.61)

        persisted = json.loads(result_path.read_text(encoding="utf-8"))
        self.assertEqual(persisted["iteration"], 10022)
        self.assertEqual(persisted["candidate_wins"], 61)
        self.assertEqual(persisted["status"], "COMPLETED")
        self.assertTrue(persisted["accepted"])

    def test_run_logged_arena_command_persists_missing_result(self):
        logger, stream = self.make_logger()
        script_path = self.write_fake_arena(
            """
            print("[Arena] Booting fake arena")
            print("[Arena] No parsable result today")
            """
        )
        result_path = Path(self.tempdir.name) / "arena_result_missing.json"

        result = trainer_runtime.run_logged_arena_command(
            [sys.executable, script_path],
            log=logger,
            cwd=str(PROJECT_ROOT),
            result_path=str(result_path),
            metadata={"iteration": 10022, "threshold": 0.55},
        )

        self.assertFalse(result["result_found"])
        self.assertFalse(result["accepted"])
        self.assertEqual(result["status"], "MISSING_RESULT")
        self.assertIn("Failed to parse [ARENA_RESULT]", stream.getvalue())

        persisted = json.loads(result_path.read_text(encoding="utf-8"))
        self.assertEqual(persisted["status"], "MISSING_RESULT")
        self.assertFalse(persisted["accepted"])

    def test_build_arena_result_path_supports_stage_labels(self):
        archive_dir = Path(self.tempdir.name) / "archive"

        default_path = trainer_runtime.build_arena_result_path(
            str(archive_dir),
            10023,
        )
        labeled_path = trainer_runtime.build_arena_result_path(
            str(archive_dir),
            10023,
            "smoke_10021",
        )

        self.assertEqual(
            default_path,
            str(archive_dir / "arena_result_iter_10023.json"),
        )
        self.assertEqual(
            labeled_path,
            str(archive_dir / "arena_result_iter_10023_smoke_10021.json"),
        )

    def test_write_skipped_arena_result_persists_skip_metadata(self):
        result_path = Path(self.tempdir.name) / "arena_result_iter_10023_gate_10021.json"

        result = trainer_runtime.write_skipped_arena_result(
            str(result_path),
            iteration=10023,
            stage_label="gate_10021",
            num_games=100,
            accept_threshold=0.55,
            best_model="accepted_iter_10021.onnx",
            candidate_model="candidate.onnx",
            skip_reason="smoke_10021_below_threshold",
        )

        self.assertEqual(result["status"], "SKIPPED_BY_SMOKE")
        self.assertFalse(result["accepted"])
        self.assertFalse(result["result_found"])
        self.assertEqual(result["num_games"], 100)
        self.assertEqual(result["skip_reason"], "smoke_10021_below_threshold")

        persisted = json.loads(result_path.read_text(encoding="utf-8"))
        self.assertEqual(persisted["status"], "SKIPPED_BY_SMOKE")
        self.assertEqual(persisted["stage_label"], "gate_10021")

    def test_evaluate_staged_candidate_fails_before_trend_when_anchor_matches_candidate(self):
        logger, _ = self.make_logger()
        archive_dir = Path(self.tempdir.name) / "archive"
        archive_dir.mkdir(parents=True, exist_ok=True)
        primary = Path(self.tempdir.name) / "accepted_iter_10021.onnx"
        anchor = Path(self.tempdir.name) / "anchor_v2_rl.onnx"
        candidate = Path(self.tempdir.name) / "hextitan_v2_rl.onnx"
        primary.write_bytes(b"primary")
        anchor.write_bytes(b"same-model")
        candidate.write_bytes(b"same-model")
        called_labels = []

        def fake_stage(**kwargs):
            called_labels.append(kwargs["label"])
            return {
                "accepted": False,
                "result_found": True,
                "result_path": str(archive_dir / f"{kwargs['label']}.json"),
                "status": "COMPLETED",
            }

        with self.assertRaisesRegex(RuntimeError, "anchor matches candidate"):
            trainer_runtime.evaluate_staged_candidate(
                archive_dir=str(archive_dir),
                iteration=10027,
                primary_baseline=str(primary),
                secondary_anchor=str(anchor),
                candidate_model=str(candidate),
                smoke_num_games=20,
                smoke_accept_threshold=0.65,
                gate_num_games=100,
                gate_accept_threshold=0.55,
                trend_num_games=20,
                trend_accept_threshold=0.55,
                log=logger,
                run_arena_stage_fn=fake_stage,
                write_skipped_result_fn=lambda path, **payload: {
                    **payload,
                    "accepted": False,
                    "result_path": path,
                    "status": "SKIPPED_BY_SMOKE",
                },
            )

        self.assertEqual(called_labels, ["smoke_10021"])

    def test_evaluate_staged_candidate_records_trend_model_hashes(self):
        logger, _ = self.make_logger()
        archive_dir = Path(self.tempdir.name) / "archive"
        archive_dir.mkdir(parents=True, exist_ok=True)
        primary = Path(self.tempdir.name) / "accepted_iter_10021.onnx"
        anchor = Path(self.tempdir.name) / "anchor_v2_rl.onnx"
        candidate = Path(self.tempdir.name) / "hextitan_v2_rl.onnx"
        primary.write_bytes(b"primary")
        anchor.write_bytes(b"fixed-anchor")
        candidate.write_bytes(b"candidate")
        trend_path = archive_dir / "arena_result_iter_10027_trend_v2.json"

        def fake_stage(**kwargs):
            result_path = archive_dir / f"arena_result_iter_10027_{kwargs['label']}.json"
            result = {
                "accepted": kwargs["label"] == "smoke_10021",
                "result_found": True,
                "result_path": str(result_path),
                "stage_label": kwargs["label"],
                "status": "COMPLETED",
            }
            result_path.write_text(json.dumps(result), encoding="utf-8")
            return result

        result = trainer_runtime.evaluate_staged_candidate(
            archive_dir=str(archive_dir),
            iteration=10027,
            primary_baseline=str(primary),
            secondary_anchor=str(anchor),
            candidate_model=str(candidate),
            smoke_num_games=20,
            smoke_accept_threshold=0.65,
            gate_num_games=100,
            gate_accept_threshold=0.55,
            trend_num_games=20,
            trend_accept_threshold=0.55,
            log=logger,
            run_arena_stage_fn=fake_stage,
        )

        trend = result["trend_result"]
        self.assertTrue(trend["trend_anchor_hash_stable"])
        self.assertNotEqual(
            trend["trend_anchor_sha256_before"],
            trend["trend_candidate_sha256_before"],
        )
        persisted = json.loads(trend_path.read_text(encoding="utf-8"))
        self.assertEqual(
            persisted["trend_anchor_sha256_before"],
            trend["trend_anchor_sha256_before"],
        )
        self.assertEqual(
            persisted["trend_anchor_sha256_after"],
            trend["trend_anchor_sha256_after"],
        )

    def test_build_iteration_summary_path_uses_stable_name(self):
        archive_dir = Path(self.tempdir.name) / "archive"

        summary_path = trainer_runtime.build_iteration_summary_path(
            str(archive_dir),
            10024,
        )

        self.assertEqual(
            summary_path,
            str(archive_dir / "iteration_summary_iter_10024.json"),
        )

    def test_collect_selfplay_stats_summarizes_modes_and_pool_hits(self):
        archive_path = Path(self.tempdir.name) / "data_iter_10024.jsonl"
        archive_path.write_text(
            "\n".join(
                [
                    json.dumps(
                        {
                            "game_mode": "mirror",
                            "red_model": "primary",
                            "blue_model": "primary",
                            "moves": [0, 1],
                        }
                    ),
                    json.dumps(
                        {
                            "game_mode": "historical_pool",
                            "red_model": "pool_00_accepted_iter_10021",
                            "blue_model": "primary",
                            "moves": [2],
                        }
                    ),
                    json.dumps(
                        {
                            "game_mode": "historical_pool",
                            "red_model": "primary",
                            "blue_model": "pool_01_anchor_v2_rl",
                            "moves": [3],
                        }
                    ),
                ]
            )
            + "\n",
            encoding="utf-8",
        )

        stats = trainer_runtime.collect_selfplay_stats(str(archive_path))

        self.assertEqual(stats["total_games"], 3)
        self.assertEqual(stats["mode_counts"]["mirror"], 1)
        self.assertEqual(stats["mode_counts"]["historical_pool"], 2)
        self.assertEqual(stats["pool_hit_counts"]["pool_00_accepted_iter_10021"], 1)
        self.assertEqual(stats["pool_hit_counts"]["pool_01_anchor_v2_rl"], 1)
        self.assertGreater(stats["size_mb"], 0.0)

    def test_collect_prepare_data_summary_reads_meta_n_samples(self):
        output_dir = Path(self.tempdir.name) / "rl_memmap"
        output_dir.mkdir(parents=True, exist_ok=True)
        meta_path = output_dir / "meta.npz"

        import numpy as np

        np.savez(meta_path, n_samples=42)

        summary = trainer_runtime.collect_prepare_data_summary(str(output_dir))

        self.assertEqual(summary["meta_path"], str(meta_path))
        self.assertEqual(summary["n_samples"], 42)

    def test_write_iteration_summary_persists_payload(self):
        archive_dir = Path(self.tempdir.name) / "archive"
        payload = {
            "iteration": 10024,
            "run_label": "LOCAL_REBUILD",
            "accepted": False,
            "mode_counts": {"mirror": 95},
        }

        summary_path = trainer_runtime.write_iteration_summary(
            str(archive_dir),
            10024,
            payload,
        )

        persisted = json.loads(Path(summary_path).read_text(encoding="utf-8"))
        self.assertEqual(persisted["iteration"], 10024)
        self.assertEqual(persisted["run_label"], "LOCAL_REBUILD")
        self.assertEqual(persisted["mode_counts"]["mirror"], 95)

    def test_run_training_python_logs_subprocess_output(self):
        logger, stream = self.make_logger()
        script_path = Path(self.tempdir.name) / "fake_training.py"
        script_path.write_text(
            textwrap.dedent(
                """
                print("prepare step")
                print("train step")
                """
            ),
            encoding="utf-8",
        )

        trainer_runtime.run_training_python(
            logger,
            sys.executable,
            str(script_path),
        )

        output = stream.getvalue()
        self.assertIn(f"[{script_path.name}] prepare step", output)
        self.assertIn(f"[{script_path.name}] train step", output)

    def test_run_training_python_raises_structured_error_on_failure(self):
        logger, stream = self.make_logger()
        script_path = Path(self.tempdir.name) / "fake_training_fail.py"
        script_path.write_text(
            textwrap.dedent(
                """
                print("before boom")
                raise RuntimeError("boom")
                """
            ),
            encoding="utf-8",
        )

        with self.assertRaises(trainer_runtime.TrainingScriptError) as exc_info:
            trainer_runtime.run_training_python(
                logger,
                sys.executable,
                str(script_path),
            )

        err = exc_info.exception
        self.assertEqual(err.script_name, str(script_path))
        self.assertEqual(err.exit_code, 1)
        self.assertIn("before boom", err.last_output_lines)
        self.assertEqual(err.cwd, trainer_runtime.TRAINING_DIR)
        self.assertEqual(err.python_exe, sys.executable)
        self.assertIn(f"[{script_path.name}] before boom", stream.getvalue())


if __name__ == "__main__":
    unittest.main()
