"""Host-memory telemetry without extra dependencies.

Job schedulers (e.g. Slurm) kill a job when its *cgroup* exceeds the requested memory, so this reports what the cgroup sees:
anonymous memory (real allocations) vs page cache (reclaimable file pages) vs shared memory, next to the
resident size of this process and of its children (the vLLM engine, spawned workers). Enable with
``VLMSA_MEM_LOG=1``; it is cheap (a few small /proc and /sys reads).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Optional

from vlmsa.log import logger

GIB = 1024 ** 3


def enabled() -> bool:
    return os.environ.get("VLMSA_MEM_LOG", "0") == "1"


def _read_kv(path: Path) -> Dict[str, int]:
    out: Dict[str, int] = {}
    try:
        for line in path.read_text().splitlines():
            parts = line.split()
            if len(parts) in (2, 3) and parts[1].lstrip("-").isdigit():  # '/proc/*/status' lines carry a trailing 'kB'
                out[parts[0].rstrip(":")] = int(parts[1])
    except OSError:
        pass
    return out


def _cgroup_dir() -> Optional[tuple]:
    """('v2'|'v1', path) of this process's memory cgroup."""
    try:
        lines = Path("/proc/self/cgroup").read_text().splitlines()
    except OSError:
        return None
    for line in lines:
        hid, controllers, rel = (line.split(":", 2) + ["", "", ""])[:3]
        if hid == "0":
            p = Path("/sys/fs/cgroup") / rel.lstrip("/")
            if (p / "memory.current").exists():
                return "v2", p
        elif "memory" in controllers.split(","):
            p = Path("/sys/fs/cgroup/memory") / rel.lstrip("/")
            if (p / "memory.usage_in_bytes").exists():
                return "v1", p
    return None


def _rss_gib(pid: int) -> float:
    kv = _read_kv(Path(f"/proc/{pid}/status"))
    return kv.get("VmRSS", 0) * 1024 / GIB


def _process_tree_rss() -> float:
    """RSS (GiB) of this process plus all its descendants."""
    children: Dict[int, list] = {}
    for p in Path("/proc").glob("[0-9]*"):
        try:
            stat = (p / "stat").read_text()
            ppid = int(stat.rpartition(")")[2].split()[1])
            children.setdefault(ppid, []).append(int(p.name))
        except (OSError, ValueError, IndexError):
            continue
    total, stack = 0.0, [os.getpid()]
    while stack:
        pid = stack.pop()
        total += _rss_gib(pid)
        stack.extend(children.get(pid, []))
    return total


def snapshot() -> Dict[str, float]:
    """GiB values: proc_rss, tree_rss and, when readable, cgroup used/anon/file/shmem/limit."""
    out = {"proc_rss": _rss_gib(os.getpid()), "tree_rss": _process_tree_rss()}
    found = _cgroup_dir()
    if found:
        kind, path = found
        stat = _read_kv(path / "memory.stat")
        if kind == "v2":
            used, limit = path / "memory.current", path / "memory.max"
            out.update(anon=stat.get("anon", 0) / GIB, file=stat.get("file", 0) / GIB, shmem=stat.get("shmem", 0) / GIB)
        else:
            used, limit = path / "memory.usage_in_bytes", path / "memory.limit_in_bytes"
            out.update(anon=stat.get("rss", 0) / GIB, file=stat.get("cache", 0) / GIB, shmem=stat.get("shmem", 0) / GIB)
        try:
            out["cgroup_used"] = int(used.read_text()) / GIB
            raw = limit.read_text().strip()
            if raw.isdigit() and int(raw) < 1 << 60:
                out["cgroup_limit"] = int(raw) / GIB
        except (OSError, ValueError):
            pass
    return out


def log_memory(tag: str) -> None:
    if not enabled():
        return
    s = snapshot()
    parts = [f"proc rss={s['proc_rss']:.1f}G", f"tree rss={s['tree_rss']:.1f}G"]
    if "cgroup_used" in s:
        parts.append(f"cgroup used={s['cgroup_used']:.1f}G (anon={s['anon']:.1f}G file={s['file']:.1f}G shmem={s['shmem']:.1f}G)"
                     + (f" / limit {s['cgroup_limit']:.1f}G" if "cgroup_limit" in s else ""))
    logger.info(f"[MEM] {tag} | " + " | ".join(parts))


def provider_reuse_memory_gib() -> tuple[float, str]:
    """Return the memory measure used for LazyProvider reuse decisions and its source.

    Prefer cgroup usage because that is the limit enforced on the job/container; if unavailable,
    fall back to RSS summed over this process and its descendants.
    """
    values = snapshot()
    if "cgroup_used" in values:
        return values["cgroup_used"], "cgroup_used"
    return values.get("tree_rss", values.get("proc_rss", 0.0)), "tree_rss"
