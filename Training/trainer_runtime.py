"""
Shared runtime helpers for HexTitan training orchestrators.
"""

import json
import os
import re
import subprocess
import textwrap
from datetime import datetime, timezone


TRAINING_PYTHON = r"D:\Dev\Env\Miniconda3\envs\torch-gpu\python.exe"


TRAINING_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(TRAINING_DIR)
ARENA_RESULT_PATTERN = re.compile(
    r"\[ARENA_RESULT\]\s+CandidateWins:\s*(?P<candidate_wins>\d+)\s+"
    r"TotalGames:\s*(?P<total_games>\d+)\s+WinRate:\s*(?P<win_rate>\d+(?:\.\d+)?)"
)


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
    python_exe: str,
    script_name: str,
    *,
    env: dict | None = None,
) -> None:
    """Run a Training/*.py script with the locked GPU interpreter."""
    subprocess.run(
        [python_exe, script_name],
        check=True,
        cwd=TRAINING_DIR,
        env=env,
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
