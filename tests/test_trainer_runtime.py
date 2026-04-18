import io
import json
import logging
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path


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


if __name__ == "__main__":
    unittest.main()
