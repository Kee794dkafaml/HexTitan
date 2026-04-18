"""
HexTitan - Semi-Automatic RL Training Orchestrator

Single-iteration pipeline for use with manually-provided self-play data:
    Archive & Merge -> Backup -> Train (Python) -> Evaluate -> Exit

Usage:
    1. Copy selfplay_data.jsonl to the project root directory.
    2. Run this script:  python semi_auto_trainer.py
    3. The script archives the data, trains, evaluates, and exits.
    4. Or rebuild an archived iteration:
       python semi_auto_trainer.py --archive-iteration 10022

Experience replay: maintains a sliding window of the last MAX_REPLAY_FILES
iterations to prevent catastrophic forgetting.

Arena gatekeeper: backs up the current best model before each training run
and rolls back if the candidate fails evaluation.
"""

import os
import sys
import glob
import shutil
import logging
import time
import subprocess
import argparse

from trainer_runtime import (
    PROJECT_ROOT,
    TRAINING_DIR,
    log_training_runtime,
    resolve_engine_executable,
    run_logged_arena_command,
    run_training_python,
    write_json_atomic,
)

# =============================================================================
# Configuration
# =============================================================================
SELFPLAY_OUTPUT = os.path.join(PROJECT_ROOT, "selfplay_data.jsonl")

ARCHIVE_DIR = os.path.join(TRAINING_DIR, "archive")
MODELS_DIR = os.path.join(TRAINING_DIR, "models")
BACKUP_DIR = os.path.join(MODELS_DIR, "backup")
OPPONENT_POOL_DIR = os.path.join(MODELS_DIR, "opponent_pool")

BEST_PTH = os.path.join(MODELS_DIR, "best_model_rl.pth")
BEST_ONNX = os.path.join(MODELS_DIR, "hextitan_v2_rl.onnx")

MAX_REPLAY_FILES = 20
MAX_OPPONENT_POOL_MODELS = 12
ARENA_NUM_GAMES = 100
ARENA_ACCEPT_THRESHOLD = 0.55


def parse_args():
    """Parse optional rebuild arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Run a single RL training iteration from project-root selfplay data "
            "or rebuild a specific archived iteration."
        )
    )
    parser.add_argument(
        "--archive-iteration",
        type=int,
        help=(
            "Reuse Training/archive/data_iter_<N>.jsonl as the source data and "
            "rebuild that exact iteration number locally."
        ),
    )
    return parser.parse_args()


def archive_file_path(iteration):
    """Return the archive path for a specific iteration."""
    return os.path.join(ARCHIVE_DIR, f"data_iter_{iteration}.jsonl")


def archive_iteration_from_path(path):
    """Extract the integer iteration id from an archive file path."""
    return int(
        os.path.basename(path)
        .replace("data_iter_", "")
        .replace(".jsonl", "")
    )


def list_archived_files(max_iteration=None):
    """List archived self-play files, optionally capped at an iteration."""
    all_files = sorted(
        glob.glob(os.path.join(ARCHIVE_DIR, "data_iter_*.jsonl")),
        key=archive_iteration_from_path,
    )
    if max_iteration is None:
        return all_files
    return [
        fpath
        for fpath in all_files
        if archive_iteration_from_path(fpath) <= max_iteration
    ]


def arena_result_file_path(iteration):
    """Return the persisted Arena result path for one iteration."""
    return os.path.join(ARCHIVE_DIR, f"arena_result_iter_{iteration}.json")


# =============================================================================
# Logging
# =============================================================================
def setup_logging():
    """Configure dual logging to stdout and semi_auto_trainer.log."""
    logger = logging.getLogger("SemiAutoTrainer")
    logger.setLevel(logging.DEBUG)

    formatter = logging.Formatter(
        "[%(asctime)s] [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    # File
    fh = logging.FileHandler(
        os.path.join(TRAINING_DIR, "semi_auto_trainer.log"),
        encoding="utf-8",
    )
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    return logger


# =============================================================================
# Pipeline Steps
# =============================================================================
def step_archive_and_merge(iteration, log, archive_source=None):
    """Step 1: Archive new data and build the experience-replay buffer."""
    log.info("=" * 60)
    log.info("STEP 1: Archiving data & building replay buffer...")
    log.info("=" * 60)

    os.makedirs(ARCHIVE_DIR, exist_ok=True)

    if archive_source is None:
        archive_name = f"data_iter_{iteration}.jsonl"
        archive_path = archive_file_path(iteration)
        shutil.move(SELFPLAY_OUTPUT, archive_path)
        log.info(f"Archived: {archive_name}")
    else:
        archive_path = archive_source
        archive_name = os.path.basename(archive_source)
        if not os.path.exists(archive_path):
            raise FileNotFoundError(f"Archived self-play data not found: {archive_path}")
        log.info(f"Reusing archived data: {archive_name}")

    # Gather all archived iterations, sorted by iteration number
    all_files = list_archived_files(max_iteration=iteration)
    log.info(f"Total archived iterations: {len(all_files)}")

    # Select the most recent MAX_REPLAY_FILES iterations
    replay_files = all_files[-MAX_REPLAY_FILES:]
    log.info(
        f"Merging last {len(replay_files)} iterations "
        f"(window = {MAX_REPLAY_FILES})"
    )

    # Merge into selfplay_data.jsonl at project root
    # (prepare_rl_data.py reads from this exact path)
    total_games = 0
    with open(SELFPLAY_OUTPUT, "w", encoding="utf-8") as out:
        for fpath in replay_files:
            with open(fpath, "r", encoding="utf-8") as inp:
                for line in inp:
                    out.write(line)
                    total_games += 1

    size_mb = os.path.getsize(SELFPLAY_OUTPUT) / (1024 * 1024)
    log.info(f"Replay buffer ready: {total_games} games ({size_mb:.1f} MB)")


def step_backup(log):
    """Step 2: Backup current best model before training overwrites it."""
    log.info("=" * 60)
    log.info("STEP 2: Backing up current best model...")
    log.info("=" * 60)

    os.makedirs(BACKUP_DIR, exist_ok=True)

    backed_up = False
    for src in [BEST_PTH, BEST_ONNX]:
        if os.path.exists(src):
            dst = os.path.join(BACKUP_DIR, os.path.basename(src))
            shutil.copy2(src, dst)
            log.info(f"Backup: {os.path.basename(src)} -> backup/")
            backed_up = True

    if not backed_up:
        log.warning("No existing model files to backup (first iteration?).")


def update_opponent_pool(iteration, log):
    """
    Snapshot the accepted best ONNX into a small historical opponent pool.
    """
    if not os.path.exists(BEST_ONNX):
        log.warning(f"Skip opponent-pool update: best ONNX not found at {BEST_ONNX}")
        return

    os.makedirs(OPPONENT_POOL_DIR, exist_ok=True)

    snapshot_name = f"accepted_iter_{iteration:04d}.onnx"
    snapshot_path = os.path.join(OPPONENT_POOL_DIR, snapshot_name)
    shutil.copy2(BEST_ONNX, snapshot_path)
    log.info(f"Opponent pool snapshot saved: {snapshot_name}")

    snapshots = sorted(
        glob.glob(os.path.join(OPPONENT_POOL_DIR, "accepted_iter_*.onnx")),
        key=lambda p: int(
            os.path.basename(p)
            .replace("accepted_iter_", "")
            .replace(".onnx", "")
        ),
    )

    while len(snapshots) > MAX_OPPONENT_POOL_MODELS:
        stale = snapshots.pop(0)
        os.remove(stale)
        log.info(f"Opponent pool pruned: {os.path.basename(stale)}")


def step_train(log, training_python):
    """Step 3: Run data preparation then RL training."""
    log.info("=" * 60)
    log.info("STEP 3: Preparing data & training...")
    log.info("=" * 60)

    # 3a: Convert JSONL -> memmap tensors
    log.info(f"Running prepare_rl_data.py with {training_python}...")
    run_training_python(training_python, "prepare_rl_data.py", env=os.environ.copy())
    log.info("Data preparation complete.")

    # 3b: Train the network
    log.info(f"Running train_rl.py with {training_python}...")
    run_training_python(training_python, "train_rl.py", env=os.environ.copy())
    log.info("Training complete.")


def evaluate_candidate_vs_best(iteration, log):
    """
    Call C++ Arena to evaluate Candidate (new) vs Best (old).
    Requires a win rate > 55% to accept the Candidate.
    """
    arena_exe = resolve_engine_executable("HexTitan_Arena")
    best_model = os.path.join(BACKUP_DIR, "hextitan_v2_rl.onnx")
    candidate_model = os.path.join(MODELS_DIR, "hextitan_v2_rl.onnx")
    result_path = arena_result_file_path(iteration)

    if not os.path.exists(best_model):
        log.info("No backup model found (first iteration). Auto-accepting candidate.")
        result = {
            "accepted": True,
            "accept_threshold": ARENA_ACCEPT_THRESHOLD,
            "arena_exe": arena_exe,
            "best_model": best_model,
            "candidate_model": candidate_model,
            "cwd": PROJECT_ROOT,
            "finished_at": None,
            "iteration": iteration,
            "num_games": 0,
            "result_found": False,
            "result_path": result_path,
            "started_at": None,
            "status": "AUTO_ACCEPT_NO_BACKUP",
        }
        write_json_atomic(result_path, result)
        return result

    log.info(f"Resolved Arena exe: {arena_exe}")
    log.info(f"Arena result file: {result_path}")
    log.info(f"Starting Arena: Candidate vs Best ({ARENA_NUM_GAMES} games)...")
    return run_logged_arena_command(
        [arena_exe, best_model, candidate_model, str(ARENA_NUM_GAMES)],
        log=log,
        cwd=PROJECT_ROOT,
        result_path=result_path,
        metadata={
            "arena_exe": arena_exe,
            "best_model": best_model,
            "candidate_model": candidate_model,
            "iteration": iteration,
            "num_games": ARENA_NUM_GAMES,
        },
        accept_threshold=ARENA_ACCEPT_THRESHOLD,
    )


def step_evaluate_and_update(iteration, log):
    """Step 4: Arena evaluation with accept/rollback logic."""
    log.info("=" * 60)
    log.info("STEP 4: Evaluating candidate model...")
    log.info("=" * 60)

    arena_result = evaluate_candidate_vs_best(iteration, log)
    accepted = arena_result["accepted"]
    log.info(f"Arena status : {arena_result['status']}")
    log.info(f"Arena record : {arena_result['result_path']}")
    if arena_result.get("result_found"):
        log.info(
            "Arena summary: "
            f"{arena_result['candidate_wins']}/{arena_result['total_games']} wins "
            f"(win rate {arena_result['win_rate']:.4f})"
        )

    if accepted:
        log.info("ACCEPTED: New model passed evaluation. Keeping new weights.")
        update_opponent_pool(iteration, log)
    else:
        log.warning("REJECTED: New model failed evaluation. Rolling back...")
        for filename in ["best_model_rl.pth", "hextitan_v2_rl.onnx"]:
            backup_src = os.path.join(BACKUP_DIR, filename)
            restore_dst = os.path.join(MODELS_DIR, filename)
            if os.path.exists(backup_src):
                shutil.copy2(backup_src, restore_dst)
                log.info(f"Rolled back: {filename}")
            else:
                log.error(f"Rollback FAILED: backup not found for {filename}")

    return accepted


# =============================================================================
# Main (single-iteration)
# =============================================================================
def main():
    args = parse_args()
    log = setup_logging()
    archive_iteration = args.archive_iteration

    log.info("#" * 60)
    log.info("#  HexTitan Semi-Auto RL Trainer (single iteration)")
    log.info("#  Archive -> Backup -> Train -> Evaluate -> Exit")
    log.info("#" * 60)
    log.info(f"Project root  : {PROJECT_ROOT}")
    log.info(f"Training dir  : {TRAINING_DIR}")
    try:
        log.info(f"Arena exe     : {resolve_engine_executable('HexTitan_Arena')}")
    except FileNotFoundError as exc:
        log.warning(str(exc))
    log.info(f"Replay window : last {MAX_REPLAY_FILES} iterations")
    log.info(f"Opponent pool : keep last {MAX_OPPONENT_POOL_MODELS} accepted models")
    log.info("")
    training_python, _ = log_training_runtime(log)

    os.makedirs(ARCHIVE_DIR, exist_ok=True)

    if archive_iteration is not None:
        archive_source = archive_file_path(archive_iteration)
        if not os.path.exists(archive_source):
            log.error(f"Archived self-play data not found: {archive_source}")
            sys.exit(1)

        iteration = archive_iteration
        size_mb = os.path.getsize(archive_source) / (1024 * 1024)
        log.info(f"Local rebuild mode: iteration {iteration}")
        log.info(f"Archived source : {archive_source} ({size_mb:.1f} MB)")
    else:
        archive_source = None
        if not os.path.exists(SELFPLAY_OUTPUT):
            log.error(
                f"selfplay_data.jsonl not found at: {SELFPLAY_OUTPUT}\n"
                "Please copy the self-play data file to the project root before running."
            )
            sys.exit(1)

        size_mb = os.path.getsize(SELFPLAY_OUTPUT) / (1024 * 1024)
        log.info(f"Found selfplay_data.jsonl ({size_mb:.1f} MB)")

        existing = list_archived_files()
        if existing:
            last_iter = max(archive_iteration_from_path(f) for f in existing)
            iteration = last_iter + 1
            log.info(
                f"Resuming from iteration {iteration} ({len(existing)} archives found)"
            )
        else:
            iteration = 1
            log.info("Starting fresh (no existing archives)")

    existing = list_archived_files(max_iteration=iteration)
    if archive_iteration is not None and not existing:
        log.error(
            f"No archived replay data found up to iteration {iteration}. "
            "Cannot rebuild replay buffer."
        )
        sys.exit(1)

    if archive_iteration is not None:
        log.info("Run label     : LOCAL_REBUILD")
    else:
        log.info("Run label     : STANDARD")

    iter_start = time.time()
    log.info("")
    log.info("=" * 60)
    if archive_iteration is not None:
        log.info(f"  ITERATION {iteration} [LOCAL REBUILD]")
    else:
        log.info(f"  ITERATION {iteration}")
    log.info("=" * 60)

    try:
        step_archive_and_merge(iteration, log, archive_source=archive_source)
        step_backup(log)
        step_train(log, training_python)
        accepted = step_evaluate_and_update(iteration, log)

        elapsed = time.time() - iter_start
        log.info("")
        log.info(f"Iteration {iteration} complete in {elapsed / 60:.1f} minutes")
        if archive_iteration is not None:
            log.info(f"Local rebuild iteration: {iteration}")
        log.info(
            f"Result: {'ACCEPTED - new model is now best' if accepted else 'REJECTED - rolled back to previous best'}"
        )
        log.info("#" * 60)
        if os.path.exists(SELFPLAY_OUTPUT):
            os.remove(SELFPLAY_OUTPUT)
            log.info("Safety Lock: Removed merged selfplay_data.jsonl. Waiting for new cloud data.")

        log.info("#  Done. Exiting.")
        log.info("#" * 60)
        sys.exit(0)

    except Exception as e:
        log.error(f"Iteration {iteration} FAILED: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
