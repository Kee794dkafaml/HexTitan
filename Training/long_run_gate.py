"""Long-run readiness audit for HexTitan controlled training loops."""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import statistics
from pathlib import Path

from trainer_runtime import write_json_atomic


TRAINING_DIR = Path(__file__).resolve().parent
DEFAULT_ARCHIVE_DIR = TRAINING_DIR / "archive"
BOARD_SIZE = 11
OBSERVATION_WINDOW = 3
SECOND_PLAYER_AUDIT_PLY_LIMIT = 30
MIN_SECOND_PLAYER_LOSS_PLY_MEDIAN = 28
MIN_SECOND_PLAYER_EARLY_CONTACT_RATE = 0.45
MAX_SECOND_PLAYER_ISOLATED_RATE = 0.55
NEIGHBOR_OFFSETS = (
    (-1, 0),
    (-1, 1),
    (0, -1),
    (0, 1),
    (1, -1),
    (1, 0),
)


def _read_json(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _iteration_from_name(path: str | Path, prefix: str, suffix: str) -> int:
    name = Path(path).name
    return int(name.removeprefix(prefix).removesuffix(suffix))


def _add_issue(issues: list[dict], code: str, message: str, **details) -> None:
    payload = {
        "code": code,
        "message": message,
    }
    payload.update(details)
    issues.append(payload)


def _load_games(path: Path) -> list[dict]:
    games: list[dict] = []
    with open(path, "r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if line:
                games.append(json.loads(line))
    return games


def _neighbor_moves(move: int) -> list[int]:
    row, col = divmod(move, BOARD_SIZE)
    neighbors: list[int] = []
    for d_row, d_col in NEIGHBOR_OFFSETS:
        n_row = row + d_row
        n_col = col + d_col
        if 0 <= n_row < BOARD_SIZE and 0 <= n_col < BOARD_SIZE:
            neighbors.append(n_row * BOARD_SIZE + n_col)
    return neighbors


def _file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _audit_role_defense(
    *,
    archive_dir: Path,
    iterations: list[int],
    controlled_games: int,
    issues: list[dict],
) -> list[dict]:
    audits: list[dict] = []
    for iteration in iterations:
        data_path = archive_dir / f"data_iter_{iteration}.jsonl"
        if not data_path.exists():
            _add_issue(
                issues,
                "missing_selfplay_archive",
                "Self-play archive is missing.",
                iteration=iteration,
                path=str(data_path),
            )
            continue

        games = _load_games(data_path)
        total_games = len(games)
        first_player_wins = sum(1 for game in games if game.get("winner") == 1)
        second_player_loss_plies: list[int] = []
        early_second_moves = 0
        early_second_contact_moves = 0
        early_second_isolated_moves = 0

        for game in games:
            moves = list(game.get("opening_moves") or []) + list(game.get("moves") or [])
            if not moves:
                continue

            if game.get("winner") == 1:
                second_player_loss_plies.append(len(moves))

            occupied: set[int] = set()
            side_to_move = 1
            for ply_index, move in enumerate(moves):
                if side_to_move == 2 and ply_index < SECOND_PLAYER_AUDIT_PLY_LIMIT:
                    early_second_moves += 1
                    has_contact = any(
                        neighbor in occupied
                        for neighbor in _neighbor_moves(move)
                    )
                    if has_contact:
                        early_second_contact_moves += 1
                    else:
                        early_second_isolated_moves += 1

                occupied.add(move)
                side_to_move = 3 - side_to_move

        first_player_win_rate = first_player_wins / total_games if total_games else 0.0
        second_player_loss_ply_median = (
            round(statistics.median(second_player_loss_plies), 2)
            if second_player_loss_plies
            else 0.0
        )
        second_player_early_contact_rate = (
            early_second_contact_moves / early_second_moves
            if early_second_moves
            else 0.0
        )
        second_player_isolated_rate = (
            early_second_isolated_moves / early_second_moves
            if early_second_moves
            else 0.0
        )
        audit = {
            "first_player_win_rate": round(first_player_win_rate, 4),
            "iteration": iteration,
            "second_player_early_contact_rate": round(second_player_early_contact_rate, 4),
            "second_player_isolated_rate": round(second_player_isolated_rate, 4),
            "second_player_loss_ply_median": second_player_loss_ply_median,
            "total_games": total_games,
        }
        audits.append(audit)

        if total_games < controlled_games:
            _add_issue(
                issues,
                "controlled_selfplay_too_small",
                "Controlled self-play archive has fewer games than required.",
                iteration=iteration,
                actual_games=total_games,
                required_games=controlled_games,
            )
        if not second_player_loss_plies:
            _add_issue(
                issues,
                "insufficient_second_player_losses",
                "Role audit requires at least one second-player loss to measure defense depth.",
                iteration=iteration,
            )
        elif second_player_loss_ply_median < MIN_SECOND_PLAYER_LOSS_PLY_MEDIAN:
            _add_issue(
                issues,
                "second_player_loss_ply_median_too_low",
                "Second-player losses end too early for the long-run defense gate.",
                iteration=iteration,
                loss_ply_median=second_player_loss_ply_median,
                threshold=MIN_SECOND_PLAYER_LOSS_PLY_MEDIAN,
            )

        if not early_second_moves:
            _add_issue(
                issues,
                "insufficient_second_player_audit_moves",
                "Role audit requires second-player early moves to assess defense quality.",
                iteration=iteration,
                early_move_limit=SECOND_PLAYER_AUDIT_PLY_LIMIT,
            )
        elif second_player_early_contact_rate < MIN_SECOND_PLAYER_EARLY_CONTACT_RATE:
            _add_issue(
                issues,
                "second_player_early_contact_rate_too_low",
                "Second-player early moves are too disconnected for the long-run defense gate.",
                iteration=iteration,
                contact_rate=round(second_player_early_contact_rate, 4),
                threshold=MIN_SECOND_PLAYER_EARLY_CONTACT_RATE,
            )
        if early_second_moves and second_player_isolated_rate > MAX_SECOND_PLAYER_ISOLATED_RATE:
            _add_issue(
                issues,
                "second_player_isolated_rate_too_high",
                "Second-player early moves are too isolated for the long-run defense gate.",
                iteration=iteration,
                isolated_rate=round(second_player_isolated_rate, 4),
                threshold=MAX_SECOND_PLAYER_ISOLATED_RATE,
            )

    _audit_role_trend(audits, issues)
    return audits


def _strictly_degrades(values: list[float], *, higher_is_better: bool) -> bool:
    if len(values) < OBSERVATION_WINDOW:
        return False
    if higher_is_better:
        return all(left > right for left, right in zip(values, values[1:]))
    return all(left < right for left, right in zip(values, values[1:]))


def _audit_role_trend(audits: list[dict], issues: list[dict]) -> None:
    if len(audits) < OBSERVATION_WINDOW:
        return

    loss_depths = [audit["second_player_loss_ply_median"] for audit in audits[-OBSERVATION_WINDOW:]]
    contact_rates = [
        audit["second_player_early_contact_rate"]
        for audit in audits[-OBSERVATION_WINDOW:]
    ]
    isolated_rates = [
        audit["second_player_isolated_rate"]
        for audit in audits[-OBSERVATION_WINDOW:]
    ]

    if _strictly_degrades(loss_depths, higher_is_better=True):
        _add_issue(
            issues,
            "second_player_loss_depth_degraded",
            "Second-player loss depth continuously degraded across the observation window.",
            values=loss_depths,
        )
    if _strictly_degrades(contact_rates, higher_is_better=True):
        _add_issue(
            issues,
            "second_player_contact_rate_degraded",
            "Second-player early contact rate continuously degraded across the observation window.",
            values=contact_rates,
        )
    if _strictly_degrades(isolated_rates, higher_is_better=False):
        _add_issue(
            issues,
            "second_player_isolated_rate_degraded",
            "Second-player isolated move rate continuously degraded across the observation window.",
            values=isolated_rates,
        )


def _load_stage_result(archive_dir: Path, iteration: int, stage: str) -> dict | None:
    path = archive_dir / f"arena_result_iter_{iteration}_{stage}.json"
    if not path.exists():
        return None
    result = _read_json(path)
    result["_path"] = str(path)
    return result


def _stage_failed(stage: str, result: dict) -> bool:
    status = result.get("status")
    if status in {"FAILED", "LAUNCH_FAILED", "MISSING_RESULT"}:
        return True
    if stage == "trend_v2" and status != "COMPLETED":
        return True
    if stage == "smoke_10021" and status != "COMPLETED":
        return True
    if stage == "gate_10021" and status not in {"COMPLETED", "SKIPPED_BY_SMOKE"}:
        return True
    return False


def _audit_iteration_records(
    *,
    archive_dir: Path,
    iterations: list[int],
    issues: list[dict],
) -> dict:
    smoke_passes = 0
    gate_passes = 0
    arena_results: list[dict] = []

    for iteration in iterations:
        summary_path = archive_dir / f"iteration_summary_iter_{iteration}.json"
        if not summary_path.exists():
            _add_issue(
                issues,
                "missing_iteration_summary",
                "Iteration summary is missing.",
                iteration=iteration,
                path=str(summary_path),
            )
        else:
            summary = _read_json(summary_path)
            if summary.get("status") == "FAILED":
                _add_issue(
                    issues,
                    "iteration_failed",
                    "Iteration summary reports a failed run.",
                    iteration=iteration,
                    failed_step=summary.get("failed_step"),
                )
            prepare_data = summary.get("prepare_data") or {}
            if summary.get("failed_step") == "prepare_rl_data" or (
                "n_samples" in prepare_data and not prepare_data.get("n_samples")
            ):
                _add_issue(
                    issues,
                    "prepare_data_failed",
                    "prepare_rl_data did not produce usable samples.",
                    iteration=iteration,
                )

        for stage in ("smoke_10021", "gate_10021", "trend_v2"):
            result = _load_stage_result(archive_dir, iteration, stage)
            if result is None:
                _add_issue(
                    issues,
                    "missing_arena_result",
                    "Arena result is missing.",
                    iteration=iteration,
                    stage=stage,
                )
                continue
            arena_results.append(result)
            if _stage_failed(stage, result):
                _add_issue(
                    issues,
                    "arena_stage_failed",
                    "Arena stage did not complete cleanly.",
                    iteration=iteration,
                    stage=stage,
                    status=result.get("status"),
                )

            if stage == "smoke_10021" and result.get("accepted"):
                smoke_passes += 1
            if stage == "gate_10021" and result.get("status") == "COMPLETED" and result.get("accepted"):
                gate_passes += 1

    if smoke_passes < 2:
        _add_issue(
            issues,
            "insufficient_smoke_passes",
            "Long-run requires at least two smoke_10021 passes in the observation window.",
            actual=smoke_passes,
            required=2,
        )
    if gate_passes < 1:
        _add_issue(
            issues,
            "missing_gate_acceptance",
            "Long-run requires at least one accepted gate_10021 result.",
            actual=gate_passes,
            required=1,
        )

    return {
        "arena_results": arena_results,
        "gate_passes": gate_passes,
        "smoke_passes": smoke_passes,
    }


def _audit_duplicate_model_hashes(arena_results: list[dict], issues: list[dict]) -> None:
    seen: dict[str, str] = {}
    reported: set[str] = set()
    for result in arena_results:
        for key in ("best_model", "candidate_model"):
            model_path = result.get(key)
            if not model_path or not os.path.exists(model_path):
                continue

            digest = _file_sha256(model_path)
            existing = seen.get(digest)
            if existing and os.path.normcase(os.path.abspath(existing)) != os.path.normcase(
                os.path.abspath(model_path)
            ):
                if digest in reported:
                    continue
                _add_issue(
                    issues,
                    "duplicate_model_hash",
                    "Two distinct model paths have identical content.",
                    first_path=existing,
                    duplicate_path=model_path,
                )
                reported.add(digest)
            else:
                seen[digest] = model_path


def evaluate_archive(
    archive_dir: str | Path = DEFAULT_ARCHIVE_DIR,
    *,
    controlled_games: int = 150,
    observation_window: int = OBSERVATION_WINDOW,
) -> dict:
    """Evaluate whether the local archive is eligible for bounded long-run mode."""
    archive_path = Path(archive_dir)
    issues: list[dict] = []
    summary_paths = sorted(
        glob.glob(str(archive_path / "iteration_summary_iter_*.json")),
        key=lambda path: _iteration_from_name(
            path, "iteration_summary_iter_", ".json"
        ),
    )
    iterations = [
        _iteration_from_name(path, "iteration_summary_iter_", ".json")
        for path in summary_paths[-observation_window:]
    ]

    if len(iterations) < observation_window:
        _add_issue(
            issues,
            "insufficient_iteration_history",
            "Long-run requires a full controlled observation window.",
            actual=len(iterations),
            required=observation_window,
        )

    role_audits = _audit_role_defense(
        archive_dir=archive_path,
        iterations=iterations,
        controlled_games=controlled_games,
        issues=issues,
    )
    stage_audit = _audit_iteration_records(
        archive_dir=archive_path,
        iterations=iterations,
        issues=issues,
    )
    _audit_duplicate_model_hashes(stage_audit["arena_results"], issues)

    return {
        "allowed": not issues,
        "archive_dir": str(archive_path),
        "gate_passes": stage_audit["gate_passes"],
        "issues": issues,
        "iterations": iterations,
        "required_controlled_games": controlled_games,
        "role_audits": role_audits,
        "smoke_passes": stage_audit["smoke_passes"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Audit whether HexTitan bounded long-run training may be enabled."
    )
    parser.add_argument(
        "--archive-dir",
        default=str(DEFAULT_ARCHIVE_DIR),
        help="Training archive directory to audit.",
    )
    parser.add_argument(
        "--controlled-games",
        type=int,
        default=150,
        help="Required self-play games per audited iteration.",
    )
    parser.add_argument(
        "--observation-window",
        type=int,
        default=OBSERVATION_WINDOW,
        help="Number of recent controlled iterations to audit.",
    )
    parser.add_argument(
        "--output",
        help="Optional JSON path for the audit result.",
    )
    args = parser.parse_args(argv)

    result = evaluate_archive(
        args.archive_dir,
        controlled_games=args.controlled_games,
        observation_window=args.observation_window,
    )
    if args.output:
        write_json_atomic(args.output, result)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["allowed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
