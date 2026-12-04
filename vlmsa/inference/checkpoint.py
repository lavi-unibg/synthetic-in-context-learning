"""
Checkpointing and signal handling.

Protects long-running inference jobs (e.g. on HPC clusters with a time limit) against time-outs,
SIGTERM/SIGINT signals and partially written output files: results are streamed to disk record by record
and an interrupted experiment resumes from the last completed task.
"""

import json
import os
import signal
from pathlib import Path
from typing import Any, Dict, Optional, Set

from vlmsa.json_streamer import JSONStreamWriter
from vlmsa.log import logger


class HPCGracefulShutdown:
    """Listens for SIGINT / SIGTERM (e.g. sent by a job scheduler before its time limit) so that the
    pipeline can finish writing the current batch before exiting.
    """

    def __init__(self):
        self.shutdown_requested = False
        signal.signal(signal.SIGINT, self._handle_signal)
        signal.signal(signal.SIGTERM, self._handle_signal)

    def _handle_signal(self, signum, frame):
        signal_name = signal.Signals(signum).name
        logger.warning(
            f"Received interruption signal '{signal_name}'. Initiating graceful shutdown..."
        )
        self.shutdown_requested = True


class CheckpointManager:
    """Manages incremental result streaming, resume capabilities, and summary persistence.

    Features:
    - Safe line-by-line reading that filters out partially written/corrupted JSON lines.
    - Direct disk flushing (`fsync`) after writes to prevent data loss on kill signals.
    - Automated tracking of completed task IDs.
    - Resilient summary management preserving historical metrics and elapsed time across resumes/cache hits.
    """

    def __init__(
        self,
        output_file: Optional[Path],
        summary_file: Optional[Path] = None,
        fsync_interval: int = 1,
    ):
        self.output_file = output_file
        self.summary_file = Path(summary_file) if summary_file else None
        self.fsync_interval = fsync_interval
        self.completed_ids: Set[str] = set()
        self.existing_results: list = []
        self.writer: Optional[JSONStreamWriter] = None
        self._write_counter = 0

        if self.output_file:
            self.output_file.parent.mkdir(parents=True, exist_ok=True)
            self._load_existing_checkpoint()

        # Tasks already on disk when this manager was created: > 0 means "this run RESUMES a previous one".
        self.resumed_from: int = len(self.completed_ids)

    def _load_existing_checkpoint(self) -> None:
        """Loads completed records from disk, supporting both standard JSON arrays and JSONL streaming."""
        if not self.output_file or not self.output_file.is_file():
            return

        if self.output_file.stat().st_size == 0:
            return

        items_to_process = []

        try:
            with open(self.output_file, "r", encoding="utf-8") as f:
                content = json.load(f)
                if isinstance(content, list):
                    items_to_process = content
                elif isinstance(content, dict):
                    items_to_process = [content]
        except (json.JSONDecodeError, UnicodeDecodeError):
            pass

        valid_count = 0
        corrupt_count = 0

        if items_to_process:
            for item in items_to_process:
                if isinstance(item, dict):
                    task_id = item.get("task_id")
                    if task_id:
                        self.completed_ids.add(task_id)
                    self.existing_results.append(item)
                    valid_count += 1
        else:
            with open(self.output_file, "r", encoding="utf-8") as f:
                for line_idx, line in enumerate(f, 1):
                    line_str = line.strip()
                    if not line_str or line_str in ("[", "]", ","):
                        continue
                    if line_str.endswith(","):
                        line_str = line_str[:-1]

                    try:
                        item = json.loads(line_str)
                        if not isinstance(item, dict):
                            continue

                        task_id = item.get("task_id")
                        if task_id:
                            self.completed_ids.add(task_id)
                        self.existing_results.append(item)
                        valid_count += 1

                    except json.JSONDecodeError:
                        corrupt_count += 1
                        logger.warning(
                            f"Found incomplete/corrupted record at line {line_idx} in '{self.output_file}'. "
                            f"Discarding partial line to ensure state integrity."
                        )

        logger.info(
            f"Checkpoint loaded successfully: {valid_count} valid task(s) recovered, "
            f"{corrupt_count} corrupted line(s) ignored."
        )

    def load_existing_summary(self) -> Dict[str, Any]:
        """Loads the existing summary from disk, if any (its history is preserved on resume)."""
        if not self.summary_file or not self.summary_file.is_file():
            return {}
        try:
            with open(self.summary_file, "r", encoding="utf-8") as f:
                content = json.load(f)
                return content if isinstance(content, dict) else {}
        except Exception as e:
            logger.debug(f"Could not load existing summary from {self.summary_file}: {e}")
            return {}

    def save_summary(self, stats: Dict[str, Any], current_run_elapsed: float = 0.0) -> Dict[str, Any]:
        """Atomically writes the summary, merging history and accumulating ``elapsed_time_seconds``.

        Elapsed time is accumulated ONLY when this run resumes earlier work (``resumed_from > 0``) or is a
        cache hit (``current_run_elapsed == 0``). A from-scratch rerun never inherits the elapsed time of a
        stale summary left on disk.
        """
        if not self.summary_file:
            return stats

        existing = self.load_existing_summary()
        prev_elapsed = existing.get("elapsed_time_seconds") or existing.get("elapsed") or 0.0
        keep_history = self.resumed_from > 0 or current_run_elapsed <= 0

        if current_run_elapsed > 0:
            total_elapsed = prev_elapsed + current_run_elapsed if self.resumed_from > 0 else current_run_elapsed
        else:
            total_elapsed = prev_elapsed

        final_stats = {**(existing if keep_history else {}), **stats}
        final_stats["elapsed_time_seconds"] = round(total_elapsed, 2)
        final_stats["elapsed"] = final_stats["elapsed_time_seconds"]  # short alias of the same value
        if total_elapsed > 0:
            final_stats["throughput_tasks_per_sec"] = round(len(self.completed_ids) / total_elapsed, 3)

        self.summary_file.parent.mkdir(parents=True, exist_ok=True)
        temp_path = self.summary_file.with_suffix(".tmp")
        with open(temp_path, "w", encoding="utf-8") as f:
            json.dump(final_stats, f, ensure_ascii=False, indent=2)
        temp_path.replace(self.summary_file)
        return final_stats

    def open_writer(self) -> None:
        """Opens writer in append mode for streaming predictions."""
        if self.output_file and self.writer is None:
            self.writer = JSONStreamWriter(self.output_file, mode="a")

    def save_record(self, record: Dict[str, Any]) -> None:
        """Writes a result record incrementally and forces a flush to disk."""
        if self.writer:
            self.writer.write_item(record)
            self._write_counter += 1

            if self._write_counter % self.fsync_interval == 0:
                self.flush()
        if "task_id" in record:
            self.completed_ids.add(record["task_id"])

        self.existing_results.append(record)

    def flush(self) -> None:
        """Flushes Python file buffers and forces OS-level sync."""
        if self.writer and hasattr(self.writer, "_file") and self.writer._file:
            try:
                self.writer._file.flush()
                os.fsync(self.writer._file.fileno())
            except Exception as e:
                logger.debug(f"File flush/fsync skipped: {e}")

    def close(self) -> None:
        """Safely flushes and closes the active JSONStreamWriter."""
        if self.writer:
            self.flush()
            self.writer.close()
            self.writer = None

    def is_complete(self, expected_tasks: int) -> bool:
        """True when at least ``expected_tasks`` results are already on disk."""
        return expected_tasks > 0 and len(self.completed_ids) >= expected_tasks

