"""
Shared runtime helpers for HexTitan training orchestrators.
"""

import json
import os
import re
import subprocess
import textwrap
import hashlib
from collections import Counter
from collections import deque
from datetime import datetime, timezone


TRAINING_PYTHON = r"D:\Dev\Env\Miniconda3\envs\torch-gpu\python.exe"


TRAINING_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(TRAINING_DIR)
ARENA_RESULT_PATTERN = re.compile(
    r"\[ARENA_RESULT\]\s+CandidateWins:\s*(?P<candidate_wins>\d+)\s+"
    r"TotalGames:\s*(?P<total_games>\d+)\s+WinRate:\s*(?P<win_rate>\d+(?:\.\d+)?)"
)


class TrainingScriptError(RuntimeError):
    """Structured failure raised when a training subprocess exits unsuccessfully."""

    def __init__(
        self,
        *,
        script_name: str,
        exit_code: int | None,
        python_exe: str,
        cwd: str,
        last_output_lines: list[str],
        error: str | None = None,
    ) -> None:
        self.script_name = script_name
        self.exit_code = exit_code
        self.python_exe = python_exe
        self.cwd = cwd
        self.last_output_lines = list(last_output_lines)
        self.error = error

        detail = f"Training script failed: {os.path.basename(script_name)}"
        if exit_code is not None:
            detail += f" exited with code {exit_code}"
        if error:
            detail += f" ({error})"
        super().__init__(detail)

    @property
    def failed_step(self) -> str:
        """Return a stable failure step name derived from the script filename."""
        return os.path.splitext(os.path.basename(self.script_name))[0]

    def to_summary_dict(self) -> dict:
        """Convert the failure into a structured summary payload fragment."""
        return {
            "cwd": self.cwd,
            "exit_code": self.exit_code,
            "failed_step": self.failed_step,
            "last_output_lines": self.last_output_lines,
            "python_exe": self.python_exe,
            "script_name": self.script_name,
        }


def resolve_training_python() -> str:
    """Resolve the locked training interpreter for GPU-only RL runs."""
    if not os.path.exists(TRAINING_PYTHON):
        raise FileNotFoundError(
            "Locked training Python not found: "
            f"{TRAINING_PYTHON}\n"
            "HexTitan RL training is GPU-only and will not fall back to CPU."
        )
    return TRAINING_PYTHON


def probe_training_python(python_exe: str) -> dict:
    """Inspect the locked training interpreter and its torch/CUDA status."""
    script = textwrap.dedent(
        """
        import json
        import sys

        info = {"python_exe": sys.executable}
        try:
            import torch
            info["torch_version"] = torch.__version__
            info["torch_cuda_version"] = torch.version.cuda
            info["cuda_available"] = torch.cuda.is_available()
            info["device_count"] = torch.cuda.device_count()
            if info["cuda_available"] and info["device_count"] > 0:
                info["device_name"] = torch.cuda.get_device_name(0)
            else:
                info["device_name"] = None
        except Exception as exc:  # pragma: no cover - subprocess probe
            info["torch_error"] = repr(exc)

        print(json.dumps(info))
        """
    )
    result = subprocess.run(
        [python_exe, "-c", script],
        check=True,
        capture_output=True,
        text=True,
        cwd=PROJECT_ROOT,
    )
    return json.loads(result.stdout.strip())


def _format_probe_info(info: dict) -> str:
    """Format probe info for logs and failure messages."""
    lines = [
        f"Python path     : {info.get('python_exe', '<unknown>')}",
        f"PyTorch version : {info.get('torch_version', '<unknown>')}",
        f"Torch CUDA      : {info.get('torch_cuda_version', '<unknown>')}",
        f"CUDA available  : {info.get('cuda_available', False)}",
        f"GPU device      : {info.get('device_name') or '<none>'}",
    ]
    if info.get("torch_error"):
        lines.append(f"Torch error     : {info['torch_error']}")
    return "\n".join(lines)


def log_training_runtime(log) -> tuple[str, dict]:
    """
    Resolve and validate the locked GPU training interpreter, then log details.
    """
    python_exe = resolve_training_python()
    info = probe_training_python(python_exe)

    log.info(f"Training python: {python_exe}")
    log.info(f"Training torch : {info.get('torch_version', '<unknown>')}")
    log.info(f"Training CUDA  : {info.get('torch_cuda_version', '<unknown>')}")
    log.info(f"Training GPU   : {info.get('device_name') or '<none>'}")

    if info.get("torch_error"):
        raise RuntimeError(
            "Failed to import torch from the locked training interpreter.\n"
            f"{_format_probe_info(info)}"
        )

    if not info.get("cuda_available") or not info.get("device_name"):
        raise RuntimeError(
            "Locked training interpreter is not CUDA-ready.\n"
            f"{_format_probe_info(info)}"
        )

    return python_exe, info


def run_training_python(
    log,
    python_exe: str,
    script_name: str,
    *,
    env: dict | None = None,
) -> None:
    """Run a Training/*.py script with captured output and structured failures."""
    command = [python_exe, script_name]
    display_name = os.path.basename(script_name)
    last_output_lines = deque(maxlen=50)

    try:
        process = subprocess.Popen(
            command,
            cwd=TRAINING_DIR,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
    except Exception as exc:
        raise TrainingScriptError(
            script_name=script_name,
            exit_code=None,
            python_exe=python_exe,
            cwd=TRAINING_DIR,
            last_output_lines=[],
            error=repr(exc),
        ) from exc

    try:
        assert process.stdout is not None
        for raw_line in process.stdout:
            line = raw_line.rstrip()
            if not line:
                continue
            last_output_lines.append(line)
            log.info(f"[{display_name}] {line}")
        process.stdout.close()
        exit_code = process.wait()
    except Exception:
        process.kill()
        raise

    if exit_code != 0:
        raise TrainingScriptError(
            script_name=script_name,
            exit_code=exit_code,
            python_exe=python_exe,
            cwd=TRAINING_DIR,
            last_output_lines=list(last_output_lines),
        )


def utc_timestamp() -> str:
    """Return a stable UTC timestamp for persisted runtime records."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def write_json_atomic(path: str, payload: dict) -> None:
    """Write a JSON payload atomically so partial files are not left behind."""
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)

    temp_path = f"{path}.tmp"
    with open(temp_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temp_path, path)


def build_arena_result_path(
    archive_dir: str,
    iteration: int,
    label: str | None = None,
) -> str:
    """Build a stable Arena result record path, optionally tagged by stage."""
    suffix = ""
    if label:
        safe_label = re.sub(r"[^A-Za-z0-9_.-]+", "_", label.strip())
        if safe_label:
            suffix = f"_{safe_label}"
    return os.path.join(archive_dir, f"arena_result_iter_{iteration}{suffix}.json")


def build_iteration_summary_path(archive_dir: str, iteration: int) -> str:
    """Build the stable per-iteration summary record path."""
    return os.path.join(archive_dir, f"iteration_summary_iter_{iteration}.json")


def write_iteration_summary(
    archive_dir: str,
    iteration: int,
    payload: dict,
) -> str:
    """Persist one iteration summary and return its final path."""
    result_path = build_iteration_summary_path(archive_dir, iteration)
    write_json_atomic(result_path, payload)
    return result_path


def file_sha256(path: str) -> str:
    """Return a stable content hash for a model/checkpoint file."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_path(path: str) -> str:
    """Normalize paths for Windows-safe comparisons."""
    return os.path.normcase(os.path.abspath(path))


def prune_duplicate_model_files(
    model_paths: list[str],
    *,
    protected_paths: list[str] | None = None,
    log=None,
) -> list[str]:
    """
    Remove duplicate model files by content hash while preserving protected paths.

    Returns the list of removed paths. Missing files are ignored.
    """
    protected = {
        normalize_path(path)
        for path in (protected_paths or [])
    }
    seen_by_hash: dict[str, str] = {}
    removed: list[str] = []

    for path in model_paths:
        if not os.path.exists(path):
            continue

        digest = file_sha256(path)
        existing = seen_by_hash.get(digest)
        if existing is None:
            seen_by_hash[digest] = path
            continue

        normalized_path = normalize_path(path)
        normalized_existing = normalize_path(existing)

        if normalized_path in protected:
            if normalized_existing not in protected and os.path.exists(existing):
                os.remove(existing)
                removed.append(existing)
                if log:
                    log.info(
                        "Pruned duplicate model by hash: "
                        f"{os.path.basename(existing)}"
                    )
                seen_by_hash[digest] = path
            continue

        os.remove(path)
        removed.append(path)
        if log:
            log.info(
                "Pruned duplicate model by hash: "
                f"{os.path.basename(path)}"
            )

    return removed


def resolve_training_init_info(
    log,
    *,
    env: dict | None = None,
    current_checkpoint: str,
    recovered_checkpoints: list[str],
    exists_fn=os.path.exists,
) -> dict:
    """Resolve the training checkpoint lineage in one shared place."""
    source_env = os.environ if env is None else env
    explicit = source_env.get("HEXTITAN_TRAIN_INIT_PTH")
    if explicit:
        if exists_fn(explicit):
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

    if current_checkpoint and exists_fn(current_checkpoint):
        log.info(f"Current RL training init checkpoint: {current_checkpoint}")
        return {
            "source": "current_rl_lineage",
            "path": current_checkpoint,
        }

    for candidate in recovered_checkpoints:
        if exists_fn(candidate):
            log.info(f"Recovered 10021 training init checkpoint: {candidate}")
            return {
                "source": "recovered_10021_lineage",
                "path": candidate,
            }

    log.info(
        "No local RL .pth found. Training will start without an init checkpoint."
    )
    return {
        "source": "fresh_lineage",
        "path": None,
    }


def write_skipped_arena_result(
    result_path: str,
    *,
    iteration: int,
    stage_label: str,
    num_games: int,
    accept_threshold: float,
    best_model: str,
    candidate_model: str,
    skip_reason: str,
    metadata: dict | None = None,
) -> dict:
    """Persist a structured Arena skip record for stages blocked by policy."""
    timestamp = utc_timestamp()
    result = {
        "accepted": False,
        "accept_threshold": accept_threshold,
        "best_model": best_model,
        "candidate_model": candidate_model,
        "candidate_wins": None,
        "finished_at": timestamp,
        "iteration": iteration,
        "num_games": num_games,
        "result_found": False,
        "result_path": result_path,
        "skip_reason": skip_reason,
        "stage_label": stage_label,
        "started_at": timestamp,
        "status": "SKIPPED_BY_SMOKE",
        "total_games": num_games,
        "win_rate": None,
    }
    if metadata:
        result.update(metadata)

    write_json_atomic(result_path, result)
    return result


def collect_selfplay_stats(jsonl_path: str) -> dict:
    """Summarize one archived self-play JSONL for later iteration reports."""
    stats = {
        "archive_path": jsonl_path,
        "exists": os.path.exists(jsonl_path),
        "mode_counts": {},
        "pool_hit_counts": {},
        "size_mb": 0.0,
        "total_games": 0,
    }
    if not stats["exists"]:
        return stats

    stats["size_mb"] = os.path.getsize(jsonl_path) / (1024 * 1024)
    mode_counts: Counter[str] = Counter()
    pool_hit_counts: Counter[str] = Counter()

    with open(jsonl_path, "r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue

            game = json.loads(line)
            stats["total_games"] += 1
            mode = game.get("game_mode") or game.get("mode") or "unknown"
            mode_counts[mode] += 1

            for key in ("red_model", "blue_model", "opponent_model"):
                model_name = game.get(key)
                if isinstance(model_name, str) and model_name.startswith("pool_"):
                    pool_hit_counts[model_name] += 1

    stats["mode_counts"] = dict(sorted(mode_counts.items()))
    stats["pool_hit_counts"] = dict(sorted(pool_hit_counts.items()))
    return stats


def collect_prepare_data_summary(output_dir: str) -> dict:
    """Inspect prepare_rl_data output files and summarize the memmap payload."""
    summary = {
        "meta_path": os.path.join(output_dir, "meta.npz"),
        "n_samples": None,
        "output_dir": output_dir,
        "pi_path": os.path.join(output_dir, "pi.dat"),
        "v_path": os.path.join(output_dir, "v.dat"),
        "x_path": os.path.join(output_dir, "x.dat"),
    }

    meta_path = summary["meta_path"]
    if not os.path.exists(meta_path):
        return summary

    import numpy as np

    with np.load(meta_path) as meta:
        summary["n_samples"] = int(meta["n_samples"])
    return summary


def parse_arena_result_line(line: str) -> dict | None:
    """Parse the Arena summary line into structured fields."""
    match = ARENA_RESULT_PATTERN.search(line.strip())
    if not match:
        return None

    candidate_wins = int(match.group("candidate_wins"))
    total_games = int(match.group("total_games"))
    win_rate = float(match.group("win_rate"))
    return {
        "candidate_wins": candidate_wins,
        "total_games": total_games,
        "win_rate": win_rate,
    }


def run_logged_arena_command(
    command: list[str],
    *,
    log,
    cwd: str,
    result_path: str,
    metadata: dict | None = None,
    accept_threshold: float = 0.55,
) -> dict:
    """
    Run Arena, mirror its output into the trainer log, and persist a result file.

    The result JSON is written once before launch (`RUNNING`) and again after the
    process exits so interrupted runs still leave behind a concrete trail.
    """
    result = {
        "accepted": False,
        "accept_threshold": accept_threshold,
        "command": command,
        "cwd": cwd,
        "exit_code": None,
        "finished_at": None,
        "result_found": False,
        "result_path": result_path,
        "started_at": utc_timestamp(),
        "status": "RUNNING",
    }
    if metadata:
        result.update(metadata)

    write_json_atomic(result_path, result)

    try:
        process = subprocess.Popen(
            command,
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
    except Exception as exc:
        result["status"] = "LAUNCH_FAILED"
        result["error"] = repr(exc)
        result["finished_at"] = utc_timestamp()
        write_json_atomic(result_path, result)
        log.error(f"Arena launch failed: {exc}")
        return result

    try:
        assert process.stdout is not None
        for raw_line in process.stdout:
            line = raw_line.rstrip()
            if not line:
                continue

            log.info(f"[Arena] {line}")
            parsed = parse_arena_result_line(line)
            if parsed:
                result.update(parsed)
                result["raw_result_line"] = line
                result["result_found"] = True

        process.stdout.close()
        exit_code = process.wait()
    except Exception as exc:
        process.kill()
        process.wait()
        result["status"] = "INTERRUPTED"
        result["error"] = repr(exc)
        result["finished_at"] = utc_timestamp()
        write_json_atomic(result_path, result)
        raise

    result["exit_code"] = exit_code
    result["finished_at"] = utc_timestamp()

    if exit_code != 0:
        result["status"] = "FAILED"
        log.error(f"Arena exited with code {exit_code}.")
    elif not result["result_found"]:
        result["status"] = "MISSING_RESULT"
        log.error("Failed to parse [ARENA_RESULT] from Arena output!")
    else:
        result["status"] = "COMPLETED"
        result["accepted"] = result["win_rate"] >= accept_threshold

    write_json_atomic(result_path, result)
    return result


def run_arena_stage(
    *,
    archive_dir: str,
    iteration: int,
    label: str,
    best_model: str,
    candidate_model: str,
    num_games: int,
    accept_threshold: float,
    log,
    arena_exe: str | None = None,
) -> dict:
    """Run one labeled Arena stage and persist its stage-specific record."""
    if arena_exe is None:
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
        [arena_exe, best_model, candidate_model, str(num_games), "--eval-mode"],
        log=log,
        cwd=PROJECT_ROOT,
        result_path=result_path,
        metadata={
            "arena_mode": "deterministic_eval",
            "arena_exe": arena_exe,
            "best_model": best_model,
            "candidate_model": candidate_model,
            "iteration": iteration,
            "num_games": num_games,
            "stage_label": label,
        },
        accept_threshold=accept_threshold,
    )


def evaluate_staged_candidate(
    *,
    archive_dir: str,
    iteration: int,
    primary_baseline: str,
    secondary_anchor: str,
    candidate_model: str,
    smoke_num_games: int,
    smoke_accept_threshold: float,
    gate_num_games: int,
    gate_accept_threshold: float,
    trend_num_games: int,
    trend_accept_threshold: float,
    log,
    run_arena_stage_fn=run_arena_stage,
    write_skipped_result_fn=write_skipped_arena_result,
) -> dict:
    """Run the shared smoke/gate/trend Arena sequence for one candidate."""
    smoke_result = run_arena_stage_fn(
        archive_dir=archive_dir,
        iteration=iteration,
        label="smoke_10021",
        best_model=primary_baseline,
        candidate_model=candidate_model,
        num_games=smoke_num_games,
        accept_threshold=smoke_accept_threshold,
        log=log,
    )

    if smoke_result["accepted"]:
        gate_result = run_arena_stage_fn(
            archive_dir=archive_dir,
            iteration=iteration,
            label="gate_10021",
            best_model=primary_baseline,
            candidate_model=candidate_model,
            num_games=gate_num_games,
            accept_threshold=gate_accept_threshold,
            log=log,
        )
        accepted = gate_result["accepted"]
    else:
        gate_result = write_skipped_result_fn(
            build_arena_result_path(archive_dir, iteration, "gate_10021"),
            iteration=iteration,
            stage_label="gate_10021",
            num_games=gate_num_games,
            accept_threshold=gate_accept_threshold,
            best_model=primary_baseline,
            candidate_model=candidate_model,
            skip_reason="smoke_10021_below_threshold",
        )
        accepted = False

    trend_result = run_arena_stage_fn(
        archive_dir=archive_dir,
        iteration=iteration,
        label="trend_v2",
        best_model=secondary_anchor,
        candidate_model=candidate_model,
        num_games=trend_num_games,
        accept_threshold=trend_accept_threshold,
        log=log,
    )

    return {
        "accepted": accepted,
        "gate_result": gate_result,
        "smoke_result": smoke_result,
        "trend_result": trend_result,
    }


def resolve_engine_executable(executable_name: str) -> str:
    """
    Resolve a built engine executable across supported local layouts.

    On Windows prefer build-vs Release binaries, then fall back to the legacy
    build/bin layout. On non-Windows platforms prefer build-linux first.
    """
    is_windows = os.name == "nt"
    if is_windows:
        candidates = [
            os.path.join(
                PROJECT_ROOT,
                "build-vs",
                "bin",
                "Release",
                f"{executable_name}.exe",
            ),
            os.path.join(PROJECT_ROOT, "build", "bin", f"{executable_name}.exe"),
        ]
    else:
        candidates = [
            os.path.join(PROJECT_ROOT, "build-linux", "bin", executable_name),
            os.path.join(PROJECT_ROOT, "build", "bin", executable_name),
        ]

    tried = []
    for candidate in candidates:
        if candidate not in tried:
            tried.append(candidate)
        if os.path.exists(candidate):
            return candidate

    tried_lines = "\n".join(f"  - {path}" for path in tried)
    raise FileNotFoundError(
        f"{executable_name} executable not found. Tried:\n{tried_lines}"
    )
