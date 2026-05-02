import json
import sys
import tempfile
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAINING_DIR = PROJECT_ROOT / "Training"
sys.path.insert(0, str(TRAINING_DIR))

import long_run_gate


class LongRunGateTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tempdir.cleanup)
        self.archive_dir = Path(self.tempdir.name) / "archive"
        self.archive_dir.mkdir(parents=True, exist_ok=True)

    def write_json(self, name, payload):
        path = self.archive_dir / name
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    def write_jsonl(self, name, games):
        path = self.archive_dir / name
        path.write_text(
            "".join(json.dumps(game) + "\n" for game in games),
            encoding="utf-8",
        )
        return path

    def write_iteration_bundle(
        self,
        iteration,
        games,
        *,
        smoke_accepted=True,
        gate_accepted=False,
    ):
        self.write_json(
            f"iteration_summary_iter_{iteration}.json",
            {
                "iteration": iteration,
                "status": "COMPLETED",
                "prepare_data": {"n_samples": 8},
            },
        )
        self.write_jsonl(f"data_iter_{iteration}.jsonl", games)
        self.write_json(
            f"arena_result_iter_{iteration}_smoke_10021.json",
            {
                "iteration": iteration,
                "stage_label": "smoke_10021",
                "status": "COMPLETED",
                "accepted": smoke_accepted,
                "win_rate": 0.65 if smoke_accepted else 0.60,
                "result_found": True,
                "best_model": "baseline.onnx",
                "candidate_model": "candidate.onnx",
            },
        )
        self.write_json(
            f"arena_result_iter_{iteration}_gate_10021.json",
            {
                "iteration": iteration,
                "stage_label": "gate_10021",
                "status": "COMPLETED" if gate_accepted else "SKIPPED_BY_SMOKE",
                "accepted": gate_accepted,
                "win_rate": 0.56 if gate_accepted else None,
                "result_found": gate_accepted,
                "best_model": "baseline.onnx",
                "candidate_model": "candidate.onnx",
            },
        )
        self.write_json(
            f"arena_result_iter_{iteration}_trend_v2.json",
            {
                "iteration": iteration,
                "stage_label": "trend_v2",
                "status": "COMPLETED",
                "accepted": False,
                "win_rate": 0.50,
                "result_found": True,
                "best_model": "anchor.onnx",
                "candidate_model": "candidate.onnx",
            },
        )

    def make_contact_loss_game(self, plies=36):
        moves = []
        for row in range(11):
            for col in range(0, 10, 2):
                moves.extend([row * 11 + col, row * 11 + col + 1])
                if len(moves) >= plies:
                    return {
                        "winner": 1,
                        "game_mode": "historical_pool",
                        "primary_player": 2,
                        "opening_moves": [],
                        "moves": moves[:plies],
                    }
        raise AssertionError("not enough moves")

    def make_isolated_loss_game(self):
        return {
            "winner": 1,
            "game_mode": "historical_pool",
            "primary_player": 2,
            "opening_moves": [],
            "moves": [
                0, 120, 1, 118, 2, 116, 3, 114, 4, 112,
                5, 110, 6, 98, 7, 96, 8, 94, 9, 92,
                10, 90, 11, 88, 12, 76, 13, 74, 14, 72,
            ],
        }

    def test_requires_three_iteration_observation_window(self):
        game = self.make_contact_loss_game()
        self.write_iteration_bundle(10030, [game], gate_accepted=True)
        self.write_iteration_bundle(10031, [game], gate_accepted=True)

        result = long_run_gate.evaluate_archive(
            self.archive_dir,
            controlled_games=1,
        )

        self.assertFalse(result["allowed"])
        self.assertEqual(result["iterations"], [10030, 10031])
        issue_codes = {issue["code"] for issue in result["issues"]}
        self.assertIn("insufficient_iteration_history", issue_codes)

    def test_allows_three_round_window_with_role_audits_and_stage_counts(self):
        game = self.make_contact_loss_game()
        self.write_iteration_bundle(10030, [game], smoke_accepted=True)
        self.write_iteration_bundle(10031, [game], smoke_accepted=True, gate_accepted=True)
        self.write_iteration_bundle(10032, [game], smoke_accepted=False)

        result = long_run_gate.evaluate_archive(
            self.archive_dir,
            controlled_games=1,
        )

        self.assertTrue(result["allowed"])
        self.assertEqual(result["iterations"], [10030, 10031, 10032])
        self.assertEqual(result["smoke_passes"], 2)
        self.assertEqual(result["gate_passes"], 1)
        self.assertIn("role_audits", result)
        self.assertNotIn("color_audits", result)
        self.assertEqual(len(result["role_audits"]), 3)
        self.assertEqual(result["role_audits"][0]["first_player_win_rate"], 1.0)

    def test_blocks_passive_second_player_defense(self):
        game = self.make_isolated_loss_game()
        for iteration in (10030, 10031, 10032):
            self.write_iteration_bundle(iteration, [game], gate_accepted=True)

        result = long_run_gate.evaluate_archive(
            self.archive_dir,
            controlled_games=1,
        )

        self.assertFalse(result["allowed"])
        issue_codes = {issue["code"] for issue in result["issues"]}
        self.assertIn("second_player_early_contact_rate_too_low", issue_codes)
        self.assertIn("second_player_isolated_rate_too_high", issue_codes)

    def test_blocks_continuous_second_player_loss_depth_regression(self):
        self.write_iteration_bundle(
            10030,
            [self.make_contact_loss_game(plies=36)],
            gate_accepted=True,
        )
        self.write_iteration_bundle(
            10031,
            [self.make_contact_loss_game(plies=32)],
            gate_accepted=True,
        )
        self.write_iteration_bundle(
            10032,
            [self.make_contact_loss_game(plies=30)],
            gate_accepted=True,
        )

        result = long_run_gate.evaluate_archive(
            self.archive_dir,
            controlled_games=1,
        )

        self.assertFalse(result["allowed"])
        issue_codes = {issue["code"] for issue in result["issues"]}
        self.assertIn("second_player_loss_depth_degraded", issue_codes)

    def test_reports_duplicate_model_hash_once_per_duplicate_content(self):
        model_dir = Path(self.tempdir.name) / "models"
        model_dir.mkdir(parents=True, exist_ok=True)
        best = model_dir / "best.onnx"
        candidate = model_dir / "candidate.onnx"
        best.write_bytes(b"same")
        candidate.write_bytes(b"same")
        game = self.make_contact_loss_game()
        for iteration in (10030, 10031, 10032):
            self.write_iteration_bundle(iteration, [game], gate_accepted=True)
        for result_path in self.archive_dir.glob("arena_result_iter_*_*.json"):
            payload = json.loads(result_path.read_text(encoding="utf-8"))
            payload["best_model"] = str(best)
            payload["candidate_model"] = str(candidate)
            result_path.write_text(json.dumps(payload), encoding="utf-8")

        result = long_run_gate.evaluate_archive(
            self.archive_dir,
            controlled_games=1,
        )

        duplicate_issues = [
            issue
            for issue in result["issues"]
            if issue["code"] == "duplicate_model_hash"
        ]
        self.assertEqual(len(duplicate_issues), 1)


if __name__ == "__main__":
    unittest.main()
