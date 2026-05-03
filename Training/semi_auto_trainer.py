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
    TrainingScriptError,
    build_arena_result_path,
    collect_prepare_data_summary,
    collect_selfplay_stats,
    evaluate_staged_candidate,
    log_training_runtime,
    resolve_engine_executable,
    run_logged_arena_command,
    run_training_python,
    write_iteration_summary,
    write_json_atomic,
    write_skipped_arena_result,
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

PRIMARY_BASELINE_ONNX = os.path.join(OPPONENT_POOL_DIR, "accepted_iter_10021.onnx")
SECONDARY_BASELINE_ONNX = BEST_ONNX
SECONDARY_POOL_ANCHOR_ONNX = os.path.join(OPPONENT_POOL_DIR, "anchor_v2_rl.onnx")
WEAK_BENCHMARK_ONNX = os.path.join(MODELS_DIR, "hextitan_v1.onnx")

MAX_REPLAY_FILES = 20
MAX_OPPONENT_POOL_MODELS = 12
SMOKE_ARENA_NUM_GAMES = 20
SMOKE_ARENA_ACCEPT_THRESHOLD = 0.65
ARENA_NUM_GAMES = 100
ARENA_ACCEPT_THRESHOLD = 0.55
TREND_ARENA_NUM_GAMES = 20

CONTROLLED_SELFPLAY_GAMES = 150
CONTROLLED_SELFPLAY_POOL_KEEP = 2
CONTROLLED_SELFPLAY_POOL_RATIO = 0.10

RECOVERED_10021_PTH_CANDIDATES = [
    os.path.join(OPPONENT_POOL_DIR, "accepted_iter_10021.pth"),
    os.path.join(MODELS_DIR, "accepted_iter_10021.pth"),
    os.path.join(BACKUP_DIR, "accepted_iter_10021.pth"),
    os.path.join(ARCHIVE_DIR, "best_model_rl_iter_10021.pth"),
]
RL_MEMMAP_DIR = os.path.join(TRAINING_DIR, "data", "processed", "rl_memmap")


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


def arena_result_file_path(iteration, label=None):
    """Return the persisted Arena result path for one iteration/stage."""
    return build_arena_result_path(ARCHIVE_DIR, iteration, label)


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
    """Step 2: Backup current best model before training overwrites it."""
    log.info("=" * 60)
    log.info("STEP 2: Backing up current best model...")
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
        log.warning(
            "Primary 10021 baseline not found at "
            f"{PRIMARY_BASELINE_ONNX}. Future self-play anchor pool is incomplete."
        )

    os.makedirs(OPPONENT_POOL_DIR, exist_ok=True)
    shutil.copy2(SECONDARY_BASELINE_ONNX, SECONDARY_POOL_ANCHOR_ONNX)
    log.info(
        "Opponent pool anchor synced: "
        f"{os.path.basename(SECONDARY_POOL_ANCHOR_ONNX)}"
    )


def resolve_training_init_pth(log):
    """Try to recover a 10021 lineage checkpoint before falling back to v2."""
    explicit = os.getenv("HEXTITAN_TRAIN_INIT_PTH")
    if explicit:
        if os.path.exists(explicit):
            log.info(f"Training init override: {explicit}")
            return explicit
        log.warning(
            "Requested HEXTITAN_TRAIN_INIT_PTH not found: "
            f"{explicit}. Falling back to local lineage."
        )

    for candidate in RECOVERED_10021_PTH_CANDIDATES:
        if os.path.exists(candidate):
            log.info(f"Recovered 10021 training init checkpoint: {candidate}")
            return candidate

    log.info(
        "No recovered 10021 .pth found locally. "
        "Training will continue from the current RL lineage."
    )
    return None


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
    env, _ = build_training_env_with_info(log)
    return env


def build_training_env_with_info(log):
    """Build the training env plus structured init metadata."""
    env = os.environ.copy()
    init_info = resolve_training_init_info(log)
    init_pth = init_info.get("path")
    if init_pth:
        env["HEXTITAN_TRAIN_INIT_PTH"] = init_pth
    return env, init_info


def step_train(log, training_python):
    """Step 3: Run data preparation then RL training."""
    log.info("=" * 60)
    log.info("STEP 3: Preparing data & training...")
    log.info("=" * 60)
    env, init_info = build_training_env_with_info(log)

    # 3a: Convert JSONL -> memmap tensors
    log.info(f"Running prepare_rl_data.py with {training_python}...")
    run_training_python(log, training_python, "prepare_rl_data.py", env=env)
    log.info("Data preparation complete.")

    # 3b: Train the network
    log.info(f"Running train_rl.py with {training_python}...")
    run_training_python(log, training_python, "train_rl.py", env=env)
    log.info("Training complete.")
    return {
        "init_info": init_info,
        "prepare_data": collect_prepare_data_summary(RL_MEMMAP_DIR),
    }


def run_arena_stage(
    *,
    archive_dir,
    iteration,
    label,
    best_model,
    candidate_model,
    num_games,
    accept_threshold,
    log,
):
    """Run one labeled Arena stage and persist its own result record."""
    arena_exe = resolve_engine_executable("HexTitan_Arena")
    result_path = build_arena_result_path(archive_dir, iteration, label)

    if not os.path.exists(best_model):
        raise FileNotFoundError(f"Arena best model not found for {label}: {best_model}")
    if not os.path.exists(candidate_model):
        raise FileNotFoundError(
            f"Arena candidate model not found for {label}: {candidate_model}"
        )

    log.info(f"Resolved Arena exe: {arena_exe}")
    log.info(f"Arena result file: {result_path}")
    log.info(
        f"Starting Arena [{label}]: "
        f"candidate vs baseline ({num_games} games)..."
    )
    return run_logged_arena_command(
        [arena_exe, best_model, candidate_model, str(num_games)],
        log=log,
        cwd=PROJECT_ROOT,
        result_path=result_path,
        metadata={
            "arena_exe": arena_exe,
            "best_model": best_model,
            "candidate_model": candidate_model,
            "iteration": iteration,
            "num_games": num_games,
            "stage_label": label,
        },
        accept_threshold=accept_threshold,
    )


def step_evaluate_and_update(iteration, log):
    """Step 4: Arena evaluation with accept/rollback logic."""
    log.info("=" * 60)
    log.info("STEP 4: Evaluating candidate model...")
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
        run_arena_stage_fn=run_arena_stage,
        write_skipped_result_fn=write_skipped_arena_result,
    )
    smoke_result = stage_results["smoke_result"]
    log_stage_result("Smoke Arena", smoke_result)

    gate_result = stage_results["gate_result"]
    if gate_result["status"] == "SKIPPED_BY_SMOKE":
        log.warning(
            "Smoke Arena failed to clear the 10021 gate. "
            "Skipping the 100-game formal Arena."
        )
    log_stage_result("Gate Arena", gate_result)

    trend_result = stage_results["trend_result"]
    log_stage_result("Trend Arena", trend_result)

    accepted = stage_results["accepted"]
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
    run_label,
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
        "run_label": run_label,
        "training_init": training_info["init_info"],
    }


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
    log.info(f"Primary baseline : {PRIMARY_BASELINE_ONNX}")
    log.info(f"Secondary anchor : {SECONDARY_POOL_ANCHOR_ONNX}")
    log.info(
        "Controlled self-play recommendation: "
        f"HEXTITAN_SP_GAMES={CONTROLLED_SELFPLAY_GAMES}, "
        f"HEXTITAN_SP_POOL_KEEP>={CONTROLLED_SELFPLAY_POOL_KEEP}, "
        f"HEXTITAN_SP_POOL_RATIO={CONTROLLED_SELFPLAY_POOL_RATIO:.2f}"
    )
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
        run_label = "LOCAL_REBUILD" if archive_iteration is not None else "STANDARD"
        archive_info = step_archive_and_merge(iteration, log, archive_source=archive_source)
        step_backup(log)
        training_info = step_train(log, training_python)
        evaluation_info = step_evaluate_and_update(iteration, log)
        accepted = evaluation_info["accepted"]

        elapsed = time.time() - iter_start
        summary_payload = build_iteration_summary(
            iteration=iteration,
            run_label=run_label,
            archive_info=archive_info,
            training_info=training_info,
            evaluation_info=evaluation_info,
            accepted=accepted,
            elapsed_seconds=elapsed,
        )
        summary_path = write_iteration_summary(ARCHIVE_DIR, iteration, summary_payload)
        log.info("")
        log.info(f"Iteration {iteration} complete in {elapsed / 60:.1f} minutes")
        if archive_iteration is not None:
            log.info(f"Local rebuild iteration: {iteration}")
        log.info(f"Iteration summary: {summary_path}")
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
        run_label = "LOCAL_REBUILD" if archive_iteration is not None else "STANDARD"
        failure_summary = {
            "accepted": False,
            "error": str(e),
            "final_model_state": {
                "action": "iteration_failed",
                "best_onnx": BEST_ONNX,
                "best_pth": BEST_PTH,
            },
            "iteration": iteration,
            "run_label": run_label,
            "status": "FAILED",
        }
        if isinstance(e, TrainingScriptError):
            failure_summary.update(e.to_summary_dict())
        summary_path = write_iteration_summary(ARCHIVE_DIR, iteration, failure_summary)
        log.info(f"Failure summary: {summary_path}")
        sys.exit(1)


if __name__ == "__main__":
    main()
