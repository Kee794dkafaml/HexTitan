"""
HexTitan - Continuous RL Training Orchestrator

AlphaZero-style pipeline that runs 24/7 unattended:
    Generate (C++) -> Archive & Merge -> Backup -> Train (Python) -> Evaluate -> Loop

Experience replay: maintains a sliding window of the last MAX_REPLAY_FILES
iterations to prevent catastrophic forgetting.

Arena gatekeeper: backs up the current best model before each training run
and rolls back if the candidate fails evaluation.
"""

import argparse
import glob
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import time

from trainer_runtime import (
    PROJECT_ROOT,
    TRAINING_DIR,
    TrainingScriptError,
    collect_prepare_data_summary,
    collect_selfplay_stats,
    evaluate_staged_candidate,
    log_training_runtime,
    resolve_engine_executable,
    run_training_python,
    write_iteration_summary,
)

# =============================================================================
# Configuration
# =============================================================================
SELFPLAY_OUTPUT = os.path.join(PROJECT_ROOT, "selfplay_data.jsonl")

ARCHIVE_DIR = os.path.join(TRAINING_DIR, "archive")
FAILED_ARCHIVE_DIR = os.path.join(ARCHIVE_DIR, "failed")
MODELS_DIR = os.path.join(TRAINING_DIR, "models")
BACKUP_DIR = os.path.join(MODELS_DIR, "backup")
OPPONENT_POOL_DIR = os.path.join(MODELS_DIR, "opponent_pool")
LOCK_FILE = os.path.join(TRAINING_DIR, "auto_trainer.lock")

BEST_PTH = os.path.join(MODELS_DIR, "best_model_rl.pth")
BEST_ONNX = os.path.join(MODELS_DIR, "hextitan_v2_rl.onnx")
PRIMARY_BASELINE_ONNX = os.path.join(OPPONENT_POOL_DIR, "accepted_iter_10021.onnx")
SECONDARY_BASELINE_ONNX = BEST_ONNX
SECONDARY_POOL_ANCHOR_ONNX = os.path.join(OPPONENT_POOL_DIR, "anchor_v2_rl.onnx")

MAX_REPLAY_FILES = 20
MAX_OPPONENT_POOL_MODELS = 12
SMOKE_ARENA_NUM_GAMES = 20
SMOKE_ARENA_ACCEPT_THRESHOLD = 0.65
ARENA_NUM_GAMES = 100
ARENA_ACCEPT_THRESHOLD = 0.55
TREND_ARENA_NUM_GAMES = 20
RECOVERED_10021_PTH_CANDIDATES = [
    os.path.join(OPPONENT_POOL_DIR, "accepted_iter_10021.pth"),
    os.path.join(MODELS_DIR, "accepted_iter_10021.pth"),
    os.path.join(BACKUP_DIR, "accepted_iter_10021.pth"),
    os.path.join(ARCHIVE_DIR, "best_model_rl_iter_10021.pth"),
]
RL_MEMMAP_DIR = os.path.join(TRAINING_DIR, "data", "processed", "rl_memmap")


def parse_args(argv=None):
    """Parse optional bounded-run arguments."""
    parser = argparse.ArgumentParser(
        description="Run the continuous HexTitan RL trainer."
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        help="Run exactly N iterations, then exit with the final status.",
    )
    args = parser.parse_args(argv)
    if args.max_iterations is not None and args.max_iterations <= 0:
        parser.error("--max-iterations must be a positive integer")
    return args


def archive_iteration_from_path(path):
    """Extract the integer iteration id from an archive file path."""
    return int(
        os.path.basename(path)
        .replace("data_iter_", "")
        .replace(".jsonl", "")
    )


def list_archived_files():
    """List archived self-play files sorted by iteration id."""
    return sorted(
        glob.glob(os.path.join(ARCHIVE_DIR, "data_iter_*.jsonl")),
        key=archive_iteration_from_path,
    )


# =============================================================================
# Runtime Guards
# =============================================================================
def read_lock_payload(lock_path):
    """Best-effort parse of the lock metadata."""
    try:
        with open(lock_path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (FileNotFoundError, OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def is_process_running(pid):
    """Return whether the given pid is still alive."""
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return False

    if pid <= 0:
        return False

    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


class AutoTrainerLock:
    """Minimal single-instance lock backed by a small JSON file."""

    def __init__(self, lock_path=None, *, pid_is_running_fn=is_process_running):
        self.lock_path = lock_path or LOCK_FILE
        self.pid_is_running_fn = pid_is_running_fn
        self.payload = None

    def acquire(self):
        """Claim the lock, cleaning up stale owners when needed."""
        os.makedirs(os.path.dirname(self.lock_path), exist_ok=True)

        while True:
            try:
                fd = os.open(
                    self.lock_path,
                    os.O_CREAT | os.O_EXCL | os.O_WRONLY,
                )
            except FileExistsError:
                payload = read_lock_payload(self.lock_path)
                active_pid = payload.get("pid")
                if self.pid_is_running_fn(active_pid):
                    raise RuntimeError(
                        f"auto_trainer is already running with PID {active_pid}."
                    )
                try:
                    os.remove(self.lock_path)
                except FileNotFoundError:
                    pass
                continue

            self.payload = {
                "pid": os.getpid(),
                "created_at": int(time.time()),
            }
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(self.payload, handle)
                handle.write("\n")
            return self.payload

    def release(self):
        """Release the lock if we still own it."""
        if self.payload is None:
            return

        payload = read_lock_payload(self.lock_path)
        owner_pid = payload.get("pid")
        if owner_pid not in (None, self.payload.get("pid")):
            return

        try:
            os.remove(self.lock_path)
        except FileNotFoundError:
            pass
        finally:
            self.payload = None


def ensure_writable_directory(path):
    """Fail fast if a required directory cannot be created or written."""
    os.makedirs(path, exist_ok=True)
    fd, probe_path = tempfile.mkstemp(prefix=".write_probe_", dir=path)
    os.close(fd)
    os.remove(probe_path)


def validate_startup_requirements(log):
    """Resolve required binaries and verify the local long-run prerequisites."""
    selfplay_exe = resolve_engine_executable("HexTitan_SelfPlay")
    arena_exe = resolve_engine_executable("HexTitan_Arena")

    required_files = [
        ("Primary baseline", PRIMARY_BASELINE_ONNX),
        ("Secondary anchor", SECONDARY_POOL_ANCHOR_ONNX),
    ]
    for label, path in required_files:
        if not os.path.exists(path):
            raise FileNotFoundError(f"{label} not found: {path}")

    for directory in [ARCHIVE_DIR, BACKUP_DIR, OPPONENT_POOL_DIR]:
        ensure_writable_directory(directory)

    training_python, training_info = log_training_runtime(log)
    log.info(f"SelfPlay exe  : {selfplay_exe}")
    log.info(f"Arena exe     : {arena_exe}")
    return {
        "arena_exe": arena_exe,
        "selfplay_exe": selfplay_exe,
        "training_info": training_info,
        "training_python": training_python,
    }


def quarantine_failed_archive(archive_info, log):
    """Move a failed iteration's archived data out of the replay window."""
    if not archive_info:
        return None

    archive_path = archive_info.get("archive_path")
    if not archive_path or not os.path.exists(archive_path):
        return None

    os.makedirs(FAILED_ARCHIVE_DIR, exist_ok=True)
    quarantined_path = os.path.join(
        FAILED_ARCHIVE_DIR,
        os.path.basename(archive_path),
    )
    if os.path.exists(quarantined_path):
        os.remove(quarantined_path)

    shutil.move(archive_path, quarantined_path)
    log.warning(f"Quarantined failed archive: {quarantined_path}")
    return quarantined_path


# =============================================================================
# Logging
# =============================================================================
def setup_logging():
    """Configure dual logging to stdout and auto_trainer.log."""
    logger = logging.getLogger("AutoTrainer")
    logger.setLevel(logging.DEBUG)
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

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
    all_files = list_archived_files()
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
    archive_stats = collect_selfplay_stats(archive_path)
    return {
        "archive_name": archive_name,
        "archive_path": archive_path,
        "archive_stats": archive_stats,
        "replay_buffer_size_mb": size_mb,
        "replay_files": replay_files,
        "replay_total_games": total_games,
    }


def step_backup(log):
    """Step 3: Backup current best model before training overwrites it."""
    log.info("=" * 60)
    log.info("STEP 3: Backing up current best model...")
    log.info("=" * 60)

    os.makedirs(BACKUP_DIR, exist_ok=True)
    sync_anchor_opponent_pool(log)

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

    protected_snapshot = os.path.normcase(os.path.abspath(PRIMARY_BASELINE_ONNX))
    while len(snapshots) > MAX_OPPONENT_POOL_MODELS:
        stale_index = next(
            (
                idx for idx, candidate in enumerate(snapshots)
                if os.path.normcase(os.path.abspath(candidate)) != protected_snapshot
            ),
            None,
        )
        if stale_index is None:
            log.warning(
                "Opponent pool exceeded limit, but no pruneable accepted snapshot "
                "was found outside the protected primary baseline."
            )
            break
        stale = snapshots.pop(stale_index)
        os.remove(stale)
        log.info(f"Opponent pool pruned: {os.path.basename(stale)}")


def sync_anchor_opponent_pool(log):
    """Refresh the stable v2 anchor used for future self-play and trend Arenas."""
    if os.getenv("HEXTITAN_CONTROLLED_OBSERVATION") == "1":
        if not os.path.exists(SECONDARY_POOL_ANCHOR_ONNX):
            raise FileNotFoundError(
                "Controlled observation requires a fixed secondary anchor: "
                f"{SECONDARY_POOL_ANCHOR_ONNX}"
            )
        log.info(
            "Controlled observation: preserving fixed opponent-pool anchor "
            f"{SECONDARY_POOL_ANCHOR_ONNX}"
        )
        return

    if not os.path.exists(SECONDARY_BASELINE_ONNX):
        log.warning(
            "Skip v2 anchor sync: secondary baseline not found at "
            f"{SECONDARY_BASELINE_ONNX}"
        )
        return

    if not os.path.exists(PRIMARY_BASELINE_ONNX):
        raise FileNotFoundError(
            f"Primary baseline missing for long-run gatekeeping: {PRIMARY_BASELINE_ONNX}"
        )

    os.makedirs(OPPONENT_POOL_DIR, exist_ok=True)
    shutil.copy2(SECONDARY_BASELINE_ONNX, SECONDARY_POOL_ANCHOR_ONNX)
    log.info(
        "Opponent pool anchor synced: "
        f"{os.path.basename(SECONDARY_POOL_ANCHOR_ONNX)}"
    )


def resolve_training_init_info(log):
    """Resolve the init checkpoint and keep a structured record for summaries."""
    explicit = os.getenv("HEXTITAN_TRAIN_INIT_PTH")
    if explicit:
        if os.path.exists(explicit):
            log.info(f"Training init override: {explicit}")
            return {
                "source": "explicit_override",
                "path": explicit,
                "used_env_var": "HEXTITAN_TRAIN_INIT_PTH",
            }
        log.warning(
            "Requested HEXTITAN_TRAIN_INIT_PTH not found: "
            f"{explicit}. Falling back to local lineage."
        )
        return {
            "missing_override_path": explicit,
            "source": "missing_explicit_override",
            "used_env_var": "HEXTITAN_TRAIN_INIT_PTH",
        }

    for candidate in RECOVERED_10021_PTH_CANDIDATES:
        if os.path.exists(candidate):
            log.info(f"Recovered 10021 training init checkpoint: {candidate}")
            return {
                "source": "recovered_10021_lineage",
                "path": candidate,
            }

    log.info(
        "No recovered 10021 .pth found locally. "
        "Training will continue from the current RL lineage."
    )
    return {
        "source": "current_rl_lineage",
        "path": None,
    }


def build_training_env(log):
    """Build the environment passed into prepare/train scripts."""
    env = os.environ.copy()
    init_info = resolve_training_init_info(log)
    init_pth = init_info.get("path")
    if init_pth:
        env["HEXTITAN_TRAIN_INIT_PTH"] = init_pth
    return env, init_info


def step_train(log, training_python):
    """Step 4: Run data preparation then RL training."""
    log.info("=" * 60)
    log.info("STEP 4: Preparing data & training...")
    log.info("=" * 60)
    env, init_info = build_training_env(log)

    # 4a: Convert JSONL -> memmap tensors
    log.info(f"Running prepare_rl_data.py with {training_python}...")
    run_training_python(log, training_python, "prepare_rl_data.py", env=env)
    log.info("Data preparation complete.")

    # 4b: Train the network
    log.info(f"Running train_rl.py with {training_python}...")
    run_training_python(log, training_python, "train_rl.py", env=env)
    log.info("Training complete.")
    return {
        "init_info": init_info,
        "prepare_data": collect_prepare_data_summary(RL_MEMMAP_DIR),
    }


def step_evaluate_and_update(iteration, log):
    """Step 5: Arena evaluation with accept/rollback logic."""
    log.info("=" * 60)
    log.info("STEP 5: Evaluating candidate model...")
    log.info("=" * 60)

    def log_stage_result(stage_name, result):
        log.info(f"{stage_name} status : {result['status']}")
        log.info(f"{stage_name} record : {result['result_path']}")
        if result.get("result_found"):
            log.info(
                f"{stage_name} summary: "
                f"{result['candidate_wins']}/{result['total_games']} wins "
                f"(win rate {result['win_rate']:.4f})"
            )

    stage_results = evaluate_staged_candidate(
        archive_dir=ARCHIVE_DIR,
        iteration=iteration,
        primary_baseline=PRIMARY_BASELINE_ONNX,
        secondary_anchor=SECONDARY_POOL_ANCHOR_ONNX,
        candidate_model=BEST_ONNX,
        smoke_num_games=SMOKE_ARENA_NUM_GAMES,
        smoke_accept_threshold=SMOKE_ARENA_ACCEPT_THRESHOLD,
        gate_num_games=ARENA_NUM_GAMES,
        gate_accept_threshold=ARENA_ACCEPT_THRESHOLD,
        trend_num_games=TREND_ARENA_NUM_GAMES,
        trend_accept_threshold=ARENA_ACCEPT_THRESHOLD,
        log=log,
    )
    smoke_result = stage_results["smoke_result"]
    gate_result = stage_results["gate_result"]
    trend_result = stage_results["trend_result"]
    accepted = stage_results["accepted"]
    log_stage_result("Smoke Arena", smoke_result)
    if gate_result["status"] == "SKIPPED_BY_SMOKE":
        log.warning(
            "Smoke Arena failed to clear the 10021 gate. "
            "Skipping the 100-game formal Arena."
        )
    log_stage_result("Gate Arena", gate_result)
    log_stage_result("Trend Arena", trend_result)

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

    return {
        "accepted": accepted,
        "gate_result": gate_result,
        "smoke_result": smoke_result,
        "trend_result": trend_result,
    }


def build_iteration_summary(
    *,
    iteration,
    archive_info,
    training_info,
    evaluation_info,
    accepted,
    elapsed_seconds,
):
    """Assemble the structured per-iteration summary payload."""
    return {
        "accepted": accepted,
        "archive_name": archive_info["archive_name"],
        "archive_path": archive_info["archive_path"],
        "archive_stats": archive_info["archive_stats"],
        "elapsed_minutes": round(elapsed_seconds / 60.0, 2),
        "elapsed_seconds": round(elapsed_seconds, 2),
        "evaluation": {
            "smoke_result_path": evaluation_info["smoke_result"]["result_path"],
            "gate_result_path": evaluation_info["gate_result"]["result_path"],
            "trend_result_path": evaluation_info["trend_result"]["result_path"],
            "smoke_status": evaluation_info["smoke_result"]["status"],
            "gate_status": evaluation_info["gate_result"]["status"],
            "trend_status": evaluation_info["trend_result"]["status"],
        },
        "final_model_state": {
            "action": "kept_candidate" if accepted else "rolled_back_to_backup",
            "best_onnx": BEST_ONNX,
            "best_pth": BEST_PTH,
        },
        "iteration": iteration,
        "prepare_data": training_info["prepare_data"],
        "replay_buffer_size_mb": archive_info["replay_buffer_size_mb"],
        "replay_files": archive_info["replay_files"],
        "replay_total_games": archive_info["replay_total_games"],
        "run_label": "STANDARD",
        "training_init": training_info["init_info"],
    }


# =============================================================================
# Main Loop
# =============================================================================
def main(argv=None):
    args = parse_args(argv)
    log = setup_logging()
    lock = AutoTrainerLock()

    try:
        lock.acquire()
    except RuntimeError as exc:
        log.error(str(exc))
        return 1

    try:
        log.info("#" * 60)
        log.info("#  HexTitan Continuous RL Trainer")
        log.info("#  Generate -> Archive -> Backup -> Train -> Evaluate")
        log.info("#" * 60)
        log.info(f"Project root  : {PROJECT_ROOT}")
        log.info(f"Training dir  : {TRAINING_DIR}")
        log.info(f"Replay window : last {MAX_REPLAY_FILES} iterations")
        log.info(f"Opponent pool : keep last {MAX_OPPONENT_POOL_MODELS} accepted models")
        log.info(f"Primary baseline : {PRIMARY_BASELINE_ONNX}")
        log.info(f"Secondary anchor : {SECONDARY_POOL_ANCHOR_ONNX}")
        log.info("")

        try:
            startup_info = validate_startup_requirements(log)
        except Exception as exc:
            log.error(f"Startup validation FAILED: {exc}", exc_info=True)
            return 1
        training_python = startup_info["training_python"]

        # Determine starting iteration from existing archives
        os.makedirs(ARCHIVE_DIR, exist_ok=True)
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

        accepted_count = 0
        rejected_count = 0

        completed_iterations = 0

        while True:
            iter_start = time.time()
            archive_info = None
            log.info("")
            log.info("=" * 60)
            log.info(f"  ITERATION {iteration}")
            log.info("=" * 60)

            try:
                step_generate(log)
                archive_info = step_archive_and_merge(iteration, log)
                step_backup(log)
                training_info = step_train(log, training_python)

                evaluation_info = step_evaluate_and_update(iteration, log)
                accepted = evaluation_info["accepted"]
                if accepted:
                    accepted_count += 1
                else:
                    rejected_count += 1

                elapsed = time.time() - iter_start
                summary_payload = build_iteration_summary(
                    iteration=iteration,
                    archive_info=archive_info,
                    training_info=training_info,
                    evaluation_info=evaluation_info,
                    accepted=accepted,
                    elapsed_seconds=elapsed,
                )
                summary_path = write_iteration_summary(
                    ARCHIVE_DIR,
                    iteration,
                    summary_payload,
                )
                log.info("")
                log.info(f"Iteration {iteration} complete in {elapsed / 60:.1f} minutes")
                log.info(f"Iteration summary: {summary_path}")
                log.info(
                    f"Lifetime stats: {accepted_count} accepted, "
                    f"{rejected_count} rejected"
                )

                completed_iterations += 1
                iteration += 1
                if (
                    args.max_iterations is not None
                    and completed_iterations >= args.max_iterations
                ):
                    return 0

            except Exception as e:
                log.error(f"Iteration {iteration} FAILED: {e}", exc_info=True)
                failure_summary = {
                    "accepted": False,
                    "error": str(e),
                    "final_model_state": {
                        "action": "iteration_failed",
                        "best_onnx": BEST_ONNX,
                        "best_pth": BEST_PTH,
                    },
                    "iteration": iteration,
                    "run_label": "STANDARD",
                    "status": "FAILED",
                }
                if isinstance(e, TrainingScriptError):
                    failure_summary.update(e.to_summary_dict())
                quarantined_path = quarantine_failed_archive(archive_info, log)
                if quarantined_path:
                    failure_summary["quarantined_archive_path"] = quarantined_path
                summary_path = write_iteration_summary(
                    ARCHIVE_DIR,
                    iteration,
                    failure_summary,
                )
                log.info(f"Failure summary: {summary_path}")
                return 1
    finally:
        lock.release()


if __name__ == "__main__":
    sys.exit(main())
