#!/usr/bin/env python3
"""
Shared HTCondor schedd auto-routing, GPU requirement merging, and pilot-run
filtering utilities for nu_muAnalysis timing workflows.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

LCG_CPU_SETUP = "/eos/home-x/xcheng/FASER/nu_muAnalysis/AnalysisZipFramework/setup.sh"
LCG_CPU_VIEW_SETUP = "/cvmfs/sft.cern.ch/lcg/views/LCG_109/x86_64-el9-gcc15-opt/setup.sh"
LCG_GPU_SETUP = "/cvmfs/sft.cern.ch/lcg/views/LCG_109_cuda/x86_64-el9-gcc13-opt/setup.sh"
DEFAULT_CONDOR_ROOT = Path.home() / "condor" / "nu_muAnalysis"


def pick_best_schedd(
    requested: str = "auto",
    max_duty: float = 0.70,
    timeout_sec: int = 10,
) -> str | None:
    """Resolve an HTCondor schedd hostname.

    - Empty string or ``"default"`` -> ``None`` (use local default schedd).
    - Any explicit hostname (other than ``"auto"``) -> returned verbatim.
    - ``"auto"`` -> queries ``condor_status -schedd`` and picks the least-loaded
      healthy ``bigbird*.cern.ch`` schedd with finite
      ``RecentDaemonCoreDutyCycle < max_duty``, ranked by
      ``(TotalIdleJobs + 0.25 * TotalRunningJobs, RecentDaemonCoreDutyCycle)``.
      Falls back gracefully to ``None`` with a stderr warning on any error.
    """
    req = (requested or "").strip()
    if not req or req.lower() == "default":
        return None
    if req.lower() != "auto":
        return req

    cmd = [
        "condor_status",
        "-schedd",
        "-af",
        "Name",
        "TotalIdleJobs",
        "TotalRunningJobs",
        "RecentDaemonCoreDutyCycle",
    ]
    try:
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        print(
            f"[condor_schedd_utils] WARNING: condor_status query failed ({exc}); "
            "falling back to default schedd.",
            file=sys.stderr,
        )
        return None

    if res.returncode != 0:
        err_msg = (res.stderr or "").strip().splitlines()
        detail = err_msg[0] if err_msg else f"rc={res.returncode}"
        print(
            f"[condor_schedd_utils] WARNING: condor_status returned {detail}; "
            "falling back to default schedd.",
            file=sys.stderr,
        )
        return None

    candidates: list[tuple[float, float, str]] = []
    for raw_line in res.stdout.splitlines():
        parts = raw_line.strip().split()
        if len(parts) < 4:
            continue
        name = parts[0]
        if not re.fullmatch(r"bigbird\d+\.cern\.ch", name):
            continue
        try:
            idle = float(parts[1])
            running = float(parts[2])
            duty = float(parts[3])
        except ValueError:
            continue
        if not (math.isfinite(idle) and math.isfinite(running) and math.isfinite(duty)):
            continue
        if idle < 0.0 or running < 0.0 or duty < 0.0 or duty >= max_duty:
            continue
        score = idle + 0.25 * running
        candidates.append((score, duty, name))

    if not candidates:
        print(
            f"[condor_schedd_utils] WARNING: no healthy bigbird*.cern.ch schedd found "
            f"with RecentDaemonCoreDutyCycle < {max_duty:.2f}; falling back to default schedd.",
            file=sys.stderr,
        )
        return None

    candidates.sort()
    return candidates[0][2]


def build_condor_submit_cmd(sub_file: Path | str, schedd: str | None) -> list[str]:
    """Return the ``condor_submit`` command vector for ``sub_file`` and ``schedd``."""
    schedd_clean = (schedd or "").strip()
    if schedd_clean:
        return ["condor_submit", "-name", schedd_clean, str(sub_file)]
    return ["condor_submit", str(sub_file)]


def build_condor_submit_env(
    schedd: str | None,
    timeout_sec: int = 120,
    base_env: dict[str, str] | None = None,
) -> dict[str, str]:
    """Build subprocess env for ``condor_submit``, aligning ``SCHEDD_HOST`` and ``CREDD_HOST``."""
    env = dict(os.environ if base_env is None else base_env)
    env["_condor_TOOL_TIMEOUT"] = str(int(timeout_sec))
    schedd_clean = (schedd or "").strip()
    if schedd_clean:
        env["_condor_SCHEDD_HOST"] = schedd_clean
        env["_condor_CREDD_HOST"] = schedd_clean
    return env


def format_condor_q_hint(schedd: str | None) -> str:
    """Format a user-facing ``condor_q`` command hint for the chosen schedd."""
    schedd_clean = (schedd or "").strip()
    if schedd_clean:
        return f"condor_q -name {schedd_clean}"
    return "condor_q"


def _is_outer_parenthesized(expr: str) -> bool:
    if len(expr) < 2 or expr[0] != "(" or expr[-1] != ")":
        return False
    depth = 0
    in_quote: str | None = None
    escaped = False
    for idx, ch in enumerate(expr):
        if in_quote is not None:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == in_quote:
                in_quote = None
            continue
        if ch in ('"', "'"):
            in_quote = ch
            continue
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0 and idx != len(expr) - 1:
                return False
            if depth < 0:
                return False
    return depth == 0 and in_quote is None


def merge_requirements(base_req: str, extra_clause: str | None) -> str:
    """Combine HTCondor ClassAd requirements clauses cleanly with ``&&``."""
    base_clean = (base_req or "").strip()
    extra_clean = (extra_clause or "").strip()
    if not extra_clean:
        return base_clean
    if not base_clean:
        return extra_clean
    lhs = base_clean if _is_outer_parenthesized(base_clean) else f"({base_clean})"
    rhs = extra_clean if _is_outer_parenthesized(extra_clean) else f"({extra_clean})"
    return f"{lhs} && {rhs}"


def _jobs_plan_meta_path(jobs_file: Path) -> Path:
    return jobs_file.with_name(f"{jobs_file.stem}.meta.json")


def load_cached_jobs_plan(
    jobs_file: Path,
    pilot_runs: set[int] | None,
) -> list[dict[str, Any]] | None:
    """Load cached ``jobs_plan.json`` only if its pilot-run metadata matches.

    Reuse iff:
      (i)  ``jobs_plan.meta.json`` exists and ``meta.get("pilot_runs") == expected``, OR
      (ii) ``jobs_plan.meta.json`` does not exist (legacy Stage 212-219 cache)
           AND ``pilot_runs is None``.
    """
    if not jobs_file.is_file():
        return None
    expected = sorted(pilot_runs) if pilot_runs is not None else None
    meta_path = _jobs_plan_meta_path(jobs_file)
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text())
        except (OSError, ValueError):
            return None
        if not isinstance(meta, dict) or meta.get("pilot_runs") != expected:
            return None
    elif expected is not None:
        return None
    try:
        cached = json.loads(jobs_file.read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(cached, list):
        return None
    return cached


def save_jobs_plan(
    jobs_file: Path,
    jobs: list[dict[str, Any]],
    pilot_runs: set[int] | None,
) -> None:
    """Persist unmodified list-schema ``jobs_plan.json`` plus sidecar ``jobs_plan.meta.json``."""
    jobs_file.write_text(json.dumps(jobs, indent=2))
    meta_path = _jobs_plan_meta_path(jobs_file)
    meta = {"pilot_runs": sorted(pilot_runs) if pilot_runs is not None else None}
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")


def resolve_condor_dir(path_spec: str | Path) -> Path:
    """Resolve an HTCondor working directory, anchoring relative paths under DEFAULT_CONDOR_ROOT."""
    p = Path(path_spec).expanduser()
    if p.is_absolute():
        return p
    return DEFAULT_CONDOR_ROOT / p


def parse_pilot_runs(spec: str | None) -> set[int] | None:
    """Parse ``--pilot-runs`` from a comma/space list or a text/JSON file path.

    Returns ``None`` when ``spec`` is empty. Raises ``ValueError`` if ``spec`` is
    non-empty but yields no valid positive integer run IDs.
    """
    raw = (spec or "").strip()
    if not raw:
        return None

    runs: set[int] = set()
    p = Path(raw).expanduser()
    if p.is_file():
        text = p.read_text()
        if p.suffix.lower() == ".json":
            data = json.loads(text)
            if isinstance(data, list):
                items = data
            elif isinstance(data, dict) and "runs" in data:
                r_obj = data["runs"]
                items = list(r_obj.keys()) if isinstance(r_obj, dict) else list(r_obj)
            else:
                raise ValueError(f"Unsupported JSON pilot-runs schema in {p}")
            for item in items:
                val = int(item)
                if val <= 0:
                    raise ValueError(f"Invalid run ID {val} in {p}")
                runs.add(val)
        else:
            for line in text.splitlines():
                cleaned = line.split("#", 1)[0].strip()
                if not cleaned:
                    continue
                for tok in re.split(r"[\s,;]+", cleaned):
                    if not tok:
                        continue
                    val = int(tok)
                    if val <= 0:
                        raise ValueError(f"Invalid run ID {val} in {p}")
                    runs.add(val)
    else:
        for tok in re.split(r"[\s,;]+", raw):
            if not tok:
                continue
            val = int(tok)
            if val <= 0:
                raise ValueError(f"Invalid run ID {val} in --pilot-runs")
            runs.add(val)

    if not runs:
        raise ValueError(f"--pilot-runs specification '{raw}' yielded zero run IDs")
    return runs
