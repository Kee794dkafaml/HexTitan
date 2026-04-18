"""
HexTitan - Continuous RL Training Orchestrator

AlphaZero-style pipeline that runs 24/7 unattended:
    Generate (C++) -> Archive & Merge -> Backup -> Train (Python) -> Evaluate -> Loop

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
RETRY_WAIT_SECONDS = 60
ARENA_NUM_GAMES = 100
ARENA_ACCEPT_THRESHOLD = 0.55


# =============================================================================
# Logging
# =============================================================================
def setup_logging():
    """Configure dual logging to stdout and auto_trainer.log."""
    logger = logging.getLogger("AutoTrainer")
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
        os.path.join(TRAINING_DIR, "auto_trainer.log"),
        encoding="utf-8",
    )
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    return logger


def arena_result_file_path(iteration):
    """Return the persisted Arena result path for one iteration."""
    return os.path.join(ARCHIVE_DIR, f"arena_result_iter_{iteration}.json")


# =============================================================================
# Pipeline Steps
# =============================================================================
def step_generate(log):
    """Step 1: Run the C++ self-play executable to produce new game data."""
    log.info("=" * 60)
    log.info("STEP 1: Generating self-play data...")
    log.info("=" * 60)

    selfplay_exe = resolve_engine_executable("HexTitan_SelfPlay")

    # Remove stale output so the exe creates a fresh file (it opens with ios::app)
    if os.path.exists(SELFPLAY_OUTPUT):
        os.remove(SELFPLAY_OUTPUT)
        log.info(f"Removed stale {SELFPLAY_OUTPUT}")

    log.info(f"Resolved SelfPlay exe: {selfplay_exe}")
    log.info(f"Running: {selfplay_exe}")
    subprocess.run([selfplay_exe], check=True, cwd=PROJECT_ROOT)

    if not os.path.exists(SELFPLAY_OUTPUT):
        raise FileNotFoundError(
            f"SelfPlay finished but output not found: {SELFPLAY_OUTPUT}"
        )

    size_mb = os.path.getsize(SELFPLAY_OUTPUT) / (1024 * 1024)
    log.info(f"Self-play data generated: {size_mb:.1f} MB")


def step_archive_and_merge(iteration, log):
    """Step 2: Archive new data and build the experience-replay buffer."""
    log.info("=" * 60)
    log.info("STEP 2: Archiving data & building replay buffer...")
    log.info("=" * 60)

    os.makedirs(ARCHIVE_DIR, exist_ok=True)

    # Archive the freshly generated file
    archive_name = f"data_iter_{iteration}.jsonl"
    archive_path = os.path.join(ARCHIVE_DIR, archive_name)
    shutil.move(SELFPLAY_OUTPUT, archive_path)
    log.info(f"Archived: {archive_name}")

    # Gather all archived iterations, sorted by iteration number
    all_files = sorted(
        glob.glob(os.path.join(ARCHIVE_DIR, "data_iter_*.jsonl")),
        key=lambda f: int(
            os.path.basename(f)
            .replace("data_iter_", "")
            .replace(".jsonl", "")
        ),
    )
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
    """Step 3: Backup current best model before training overwrites it."""
    log.info("=" * 60)
    log.info("STEP 3: Backing up current best model...")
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
    Snapshot the accepted best ONNX into a small historical pool.

    Self-play can sample these snapshots as slightly older opponents so the
    latest model does not only learn from mirror matches against itself.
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
    """Step 4: Run data preparation then RL training."""
    log.info("=" * 60)
    log.info("STEP 4: Preparing data & training...")
    log.info("=" * 60)

    # 4a: Convert JSONL -> memmap tensors
    log.info(f"Running prepare_rl_data.py with {training_python}...")
    run_training_python(training_python, "prepare_rl_data.py", env=os.environ.copy())
    log.info("Data preparation complete.")

    # 4b: Train the network
    log.info(f"Running train_rl.py with {training_python}...")
    run_training_python(training_python, "train_rl.py", env=os.environ.copy())
    log.info("Training complete.")


def evaluate_candidate_vs_best(iteration, log):
    """
    Step 5: Call C++ Arena to evaluate Candidate (new) vs Best (old).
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
    """Step 5: Arena evaluation with accept/rollback logic."""
    log.info("=" * 60)
    log.info("STEP 5: Evaluating candidate model...")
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
# Main Loop
# =============================================================================
def main():
    log = setup_logging()

    log.info("#" * 60)
    log.info("#  HexTitan Continuous RL Trainer")
    log.info("#  Generate -> Archive -> Backup -> Train -> Evaluate")
    log.info("#" * 60)
    log.info(f"Project root  : {PROJECT_ROOT}")
    log.info(f"Training dir  : {TRAINING_DIR}")
    try:
        log.info(
            f"SelfPlay exe  : {resolve_engine_executable('HexTitan_SelfPlay')}"
        )
    except FileNotFoundError as exc:
        log.warning(str(exc))
    log.info(f"Replay window : last {MAX_REPLAY_FILES} iterations")
    log.info(f"Opponent pool : keep last {MAX_OPPONENT_POOL_MODELS} accepted models")
    log.info("")
    training_python, _ = log_training_runtime(log)

    # Determine starting iteration from existing archives
    os.makedirs(ARCHIVE_DIR, exist_ok=True)
    existing = glob.glob(os.path.join(ARCHIVE_DIR, "data_iter_*.jsonl"))
    if existing:
        last_iter = max(
            int(
                os.path.basename(f)
                .replace("data_iter_", "")
                .replace(".jsonl", "")
            )
            for f in existing
        )
        iteration = last_iter + 1
        log.info(f"Resuming from iteration {iteration} ({len(existing)} archives found)")
    else:
        iteration = 1
        log.info("Starting fresh (no existing archives)")

    accepted_count = 0
    rejected_count = 0

    while True:
        iter_start = time.time()
        log.info("")
        log.info("=" * 60)
        log.info(f"  ITERATION {iteration}")
        log.info("=" * 60)

        try:
            step_generate(log)
            step_archive_and_merge(iteration, log)
            step_backup(log)
            step_train(log, training_python)

            accepted = step_evaluate_and_update(iteration, log)
            if accepted:
                accepted_count += 1
            else:
                rejected_count += 1

            elapsed = time.time() - iter_start
            log.info("")
            log.info(f"Iteration {iteration} complete in {elapsed / 60:.1f} minutes")
            log.info(
                f"Lifetime stats: {accepted_count} accepted, "
                f"{rejected_count} rejected"
            )

            iteration += 1

        except Exception as e:
            log.error(f"Iteration {iteration} FAILED: {e}", exc_info=True)
            log.info(f"Retrying in {RETRY_WAIT_SECONDS} seconds...")
            time.sleep(RETRY_WAIT_SECONDS)


if __name__ == "__main__":
    main()
