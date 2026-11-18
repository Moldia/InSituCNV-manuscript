#!/usr/bin/env python3
"""Process execution, logging, provenance, and resource accounting helpers."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Mapping

import psutil


WARNING_RE = re.compile(r"\bwarn(?:ing|ings)?\b", re.IGNORECASE)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


class RunLogger:
    """Write orchestrator messages to both the terminal and runner.log."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = self.path.open("a", encoding="utf-8", buffering=1)
        self._lock = threading.Lock()

    def emit(self, message: str, *, stream=None, prefix_timestamp: bool = True) -> None:
        stream = stream or sys.stdout
        line = message.rstrip("\n")
        if prefix_timestamp:
            line = f"[{utc_now()}] {line}"
        with self._lock:
            stream.write(line + "\n")
            stream.flush()
            self._handle.write(line + "\n")

    def close(self) -> None:
        with self._lock:
            self._handle.close()


@dataclass
class ResourceResult:
    method_id: str
    phase: str
    command: str
    started_at: str
    finished_at: str
    wall_seconds: float
    cpu_user_seconds: float
    cpu_system_seconds: float
    peak_pss_bytes: int
    peak_rss_bytes: int
    peak_process_count: int
    pss_available: bool
    sample_interval_seconds: float
    exit_code: int
    signal: int | None
    status: str
    stdout_log: str
    stderr_log: str

    def to_dict(self) -> dict:
        return asdict(self)


def _process_tree(root: psutil.Process) -> list[psutil.Process]:
    processes = [root]
    try:
        processes.extend(root.children(recursive=True))
    except (psutil.Error, OSError):
        pass
    unique = {}
    for process in processes:
        unique[process.pid] = process
    return list(unique.values())


def _sample_tree(root: psutil.Process) -> tuple[int, int, float, float, int, bool]:
    total_pss = 0
    total_rss = 0
    cpu_user = 0.0
    cpu_system = 0.0
    count = 0
    pss_available = True
    for process in _process_tree(root):
        try:
            memory = process.memory_full_info()
            rss = int(memory.rss)
            pss = getattr(memory, "pss", None)
            if pss is None:
                pss_available = False
                pss = rss
            cpu = process.cpu_times()
        except (psutil.Error, OSError):
            continue
        total_pss += int(pss)
        total_rss += rss
        cpu_user += float(cpu.user)
        cpu_system += float(cpu.system)
        count += 1
    return total_pss, total_rss, cpu_user, cpu_system, count, pss_available


def _normalize_warning(line: str) -> str | None:
    text = " ".join(line.strip().split())
    if not text or not WARNING_RE.search(text):
        return None
    return text[:500]


def run_monitored(
    command: Iterable[str],
    *,
    cwd: Path,
    env: Mapping[str, str] | None,
    method_id: str,
    phase: str,
    log_dir: Path,
    logger: RunLogger,
    cpu_affinity: str | None = None,
    sample_interval: float = 0.5,
) -> tuple[ResourceResult, Counter]:
    """Run one command, stream logs, and monitor the aggregate process tree."""
    command = [str(value) for value in command]
    if cpu_affinity:
        command = ["taskset", "-c", str(cpu_affinity), *command]
    display = subprocess.list2cmdline(command)
    stage_dir = Path(log_dir) / method_id
    stage_dir.mkdir(parents=True, exist_ok=True)
    stdout_path = stage_dir / f"{phase}.stdout.log"
    stderr_path = stage_dir / f"{phase}.stderr.log"
    started_at = utc_now()
    start = time.monotonic()
    warnings: Counter = Counter()
    logger.emit(f"[cmd][{method_id}:{phase}] {display}")

    process = subprocess.Popen(
        command,
        cwd=str(cwd),
        env=dict(env) if env is not None else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
        errors="replace",
    )
    ps_process = psutil.Process(process.pid)
    peak_pss = peak_rss = peak_count = 0
    last_cpu_user = last_cpu_system = 0.0
    all_pss_samples_available = True
    stop_sampling = threading.Event()

    def pump(pipe, output_path: Path, terminal_stream) -> None:
        existed = output_path.exists()
        with output_path.open("a", encoding="utf-8", buffering=1) as output:
            if existed:
                output.write(f"\n===== resumed attempt {started_at} =====\n")
            for line in iter(pipe.readline, ""):
                output.write(line)
                normalized = _normalize_warning(line)
                if normalized:
                    warnings[normalized] += 1
                logger.emit(
                    f"[{method_id}:{phase}] {line.rstrip()}",
                    stream=terminal_stream,
                    prefix_timestamp=False,
                )
        pipe.close()

    def sample() -> None:
        nonlocal peak_pss, peak_rss, peak_count
        nonlocal last_cpu_user, last_cpu_system, all_pss_samples_available
        while not stop_sampling.is_set():
            try:
                pss, rss, cpu_user, cpu_system, count, pss_available = _sample_tree(ps_process)
            except (psutil.Error, OSError):
                break
            peak_pss = max(peak_pss, pss)
            peak_rss = max(peak_rss, rss)
            peak_count = max(peak_count, count)
            last_cpu_user = max(last_cpu_user, cpu_user)
            last_cpu_system = max(last_cpu_system, cpu_system)
            all_pss_samples_available = all_pss_samples_available and pss_available
            stop_sampling.wait(sample_interval)

    stdout_thread = threading.Thread(
        target=pump, args=(process.stdout, stdout_path, sys.stdout), daemon=True
    )
    stderr_thread = threading.Thread(
        target=pump, args=(process.stderr, stderr_path, sys.stderr), daemon=True
    )
    sample_thread = threading.Thread(target=sample, daemon=True)
    stdout_thread.start()
    stderr_thread.start()
    sample_thread.start()
    return_code = process.wait()
    stdout_thread.join()
    stderr_thread.join()
    stop_sampling.set()
    sample_thread.join(timeout=max(1.0, sample_interval * 2))
    wall_seconds = time.monotonic() - start
    signal = -return_code if return_code < 0 else None
    result = ResourceResult(
        method_id=method_id,
        phase=phase,
        command=display,
        started_at=started_at,
        finished_at=utc_now(),
        wall_seconds=wall_seconds,
        cpu_user_seconds=last_cpu_user,
        cpu_system_seconds=last_cpu_system,
        peak_pss_bytes=peak_pss,
        peak_rss_bytes=peak_rss,
        peak_process_count=peak_count,
        pss_available=all_pss_samples_available,
        sample_interval_seconds=sample_interval,
        exit_code=return_code,
        signal=signal,
        status="ok" if return_code == 0 else "failed",
        stdout_log=str(stdout_path),
        stderr_log=str(stderr_path),
    )
    logger.emit(
        f"[done][{method_id}:{phase}] status={result.status} "
        f"exit={return_code} wall={wall_seconds:.2f}s "
        f"peak_pss={peak_pss / 1024**3:.3f}GiB peak_rss={peak_rss / 1024**3:.3f}GiB"
    )
    return result, warnings


def write_json(path: Path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n")
