#!/usr/bin/env python3
"""
Stage 221 Read-Only Timing Post-Processing Extras (t2-extras & t4-extras).

Strictly read-only companion to `calibrate_mc_timing_t2.py` and
`estimate_timing_bkg_abcd.py` (never modifies frozen cuts, calibration tables,
or blinding guards; enforces strict zero Data SR-ZoneB leakage on every shard).

Subcommands:
  1. `t2-extras`:
     Reads `data-closure`, optional `fluka-s219`, and `fluka-final` ROOT shards
     produced by `mc_timing_scanner --mode closure-eval` and emits:
       - `emu_closure_summary.json`
       - `emu_closure_by_channel.tsv`
       - `cr_lowpz_pz_scaling.tsv`
       - `cr_lowpz_vn_joint_counts.tsv`
       - `station_status_parity.tsv`
       - `timing_pair_rescue_summary.tsv`

  2. `t4-extras`:
     Reads full-Run-3 T4 `{data, fluka, genie, cosmic}` ROOT shards produced by
     `t4_bkg_scanner` and emits:
       - `t4_extras_summary.json`
       - `t4_bug1_posttrim_recovery.tsv`
       - `t4_bug6_phasefree_cosmic.tsv`
       - `t4_cr_lowpz_scaling.tsv`
       - `t4_station_status_parity.tsv`
       - `t4_cone_vs_point_summary.tsv` (reads `t4_tail_events`, NOT `t4_events`)
       - `t4_cr_lowpz_wp_zeromuon.json` (read-only `timing_bkg_likelihood.py`)

Interactive safety: `--workers` defaults to 1 (strictly single-core on lxplus);
pass `--workers 16` via `submit_timing_postproc_condor.py` on HTCondor.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import glob
import io
import json
import math
import multiprocessing
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import uproot

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import timing_bkg_likelihood as tbl  # noqa: E402

DEFAULT_MANIFEST = REPO_DIR / "AnalysisZipFramework/config/timing_calib/run3_timing_manifest.json"

CHANNELS: tuple[str, ...] = (
    "VetoNu0",
    "VetoNu1",
    "Veto10",
    "Veto11",
    "Veto20",
    "Veto21",
    "Timing01",
    "Timing23",
    "Preshower0",
    "Preshower1",
    "Preshower2",
    "Preshower3",
    "Muon0",
    "Muon1",
)
STATIONS: tuple[str, ...] = ("VetoNu", "Veto1", "Veto2", "Timing", "Preshower", "Muon")
STATUS_BUCKETS: tuple[str, ...] = (
    "status_0",
    "status_512",
    "overflow_4",
    "gfitfail_16",
    "secondary_2",
    "other",
)
PERIODS: tuple[str, ...] = (
    "2022",
    "2023",
    "2024_preCaloNu",
    "2024_CaloNu",
    "2024_postCaloNu",
    "2025",
    "2026",
)
LOWPZ_BINS: tuple[str, ...] = ("25_45", "45_68", "68_90")
LOWPZ_BINS_WITH_ALL: tuple[str, ...] = ("25_45", "45_68", "68_90", "all")
LOWPZ_CENTERS_GEV: dict[str, float] = {"25_45": 35.0, "45_68": 56.5, "68_90": 79.0}
JOINT_COUNT_LABELS: tuple[str, ...] = (
    "n_both_valid",
    "n_vn0_gt1p5",
    "n_vn1_gt1p5",
    "n_both_gt1p5",
    "n_vn0_gt2p5",
    "n_vn1_gt2p5",
    "n_both_gt2p5",
)

# Verified 2025 runs with VetoNu HV off (matching estimate_timing_bkg_abcd.py & optimize_freeze_t5.py)
DEAD_VETONU_RUNS: frozenset[int] = frozenset({20667, 20668, 20675, 20677})

# Region enums & bitmasks matching t4_bkg_scanner.cxx
REG_KIN_SR = 1
REG_CR_GEOM_OUTER = 2
REG_CR_GEOM_HITHETA = 3
REG_CR_EDGE_VN = 4
REG_NONCOLL_B1 = 5
REG_NONCOLL_UNPAIRED = 6
REG_NONCOLL_EMPTY = 7
REG_COSMIC = 8

FLAG_HAS_REDQ = 1 << 0
FLAG_PHYS_TRIG = 1 << 1
FLAG_DOWN_OK = 1 << 2
FLAG_VN0_VALID = 1 << 7
FLAG_VN1_VALID = 1 << 8
FLAG_PROMPT_SUB = 1 << 10
FLAG_PASS_LEAD_TRK = 1 << 11

# Nominal FTFP_BERT GENIE runs (10 ab^-1 each, matching estimate_timing_bkg_abcd.py)
GENIE_NOMINAL_GEOM: dict[int, str] = {
    200082: "2022_2023",
    200083: "2022_2023",
    200089: "2022_2023",
    200093: "2024_noCaloNu",
    200094: "2024_noCaloNu",
    200100: "2024_noCaloNu",
    200139: "2024_CaloNu",
    200140: "2024_CaloNu",
    200146: "2024_CaloNu",
}

FALLBACK_PERIOD_LUMI_FB: dict[str, float] = {
    "2022": 36.346986,
    "2023": 29.698153,
    "2024_preCaloNu": 38.743464,
    "2024_CaloNu": 70.033105,
    "2024_postCaloNu": 11.353521,
    "2025": 115.324943,
    "2026": 31.898091,
}

# Fixed ratio histogram grid for O(1)-memory median(dchi2_back_cone / dchi2_back)
CONE_RATIO_NBINS = 200
CONE_RATIO_EDGES = np.linspace(0.0, 2.0, CONE_RATIO_NBINS + 1, dtype=np.float64)

T4_TAIL_BRANCHES: tuple[str, ...] = (
    "run",
    "region",
    "genie_class",
    "flags",
    "r_vn",
    "q0_raw",
    "q1_raw",
    "q0_red",
    "q1_red",
    "w0",
    "w1",
    "dt0",
    "dt1",
    "t0_down",
    "dchi2_back",
    "dchi2_back_cone",
    "z_comb_cone",
    "passes_station_guard",
    "passes_phase_free_guard",
    "unwrap_anomaly",
    "vn0_status",
    "vn1_status",
)


# ---------------------------------------------------------------------------
# Generic Safe I/O, Formatting & Parallelism Helpers
# ---------------------------------------------------------------------------

def _json_sanitize(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_sanitize(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _json_sanitize(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        fv = float(obj)
        return fv if math.isfinite(fv) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_sanitize(payload), indent=2, allow_nan=False) + "\n")


def _write_tsv(path: Path, rows: Sequence[dict[str, Any]], fieldnames: Sequence[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = list(fieldnames) if fieldnames is not None else (list(rows[0].keys()) if rows else [])
    with path.open("w", newline="") as f:
        if not cols:
            return
        w = csv.DictWriter(f, fieldnames=cols, delimiter="\t", lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _resolve_root_files(spec: str | None) -> list[str]:
    if not spec or not spec.strip():
        return []
    out: list[str] = []
    for raw_part in spec.split(","):
        part = raw_part.strip()
        if not part:
            continue
        p = Path(part)
        if any(ch in part for ch in "*?["):
            matched = sorted(glob.glob(part))
            if not matched and part.startswith("/eos/"):
                parent = str(p.parent)
                matched = _xrdfs_list_root(parent, pattern=p.name)
            out.extend(matched)
        elif p.is_dir():
            matched = sorted(glob.glob(str(p / "*.root")))
            if not matched and part.startswith("/eos/"):
                matched = _xrdfs_list_root(part)
            out.extend(matched)
        elif p.is_file() or part.startswith("root://"):
            out.append(part)
        elif part.startswith("/eos/"):
            out.extend(_xrdfs_list_root(part))
    return sorted(dict.fromkeys(out))


def _normalize_eos_xrd_path(path: str) -> str:
    """Normalize `/eos/home-<c>/...` to `/eos/user/<c>/...` for XRootD (`xrdfs`/`xrdcp`)."""
    if path.startswith("root://"):
        return re.sub(r"^(root://[^/]+)/eos/home-([a-z])/", r"\1/eos/user/\2/", path)
    return re.sub(r"^/eos/home-([a-z])/", r"/eos/user/\1/", path)


def _xrdfs_list_root(eos_dir: str, pattern: str = "*.root") -> list[str]:
    import fnmatch

    xrd_dir = _normalize_eos_xrd_path(eos_dir).rstrip("/")
    try:
        proc = subprocess.run(
            ["xrdfs", "eoshome-x.cern.ch", "ls", xrd_dir],
            capture_output=True,
            text=True,
            check=True,
        )
    except Exception:
        return []
    files: list[str] = []
    for line in proc.stdout.splitlines():
        s = line.strip()
        if not s or not s.endswith(".root"):
            continue
        if fnmatch.fnmatch(Path(s).name, pattern):
            files.append(f"root://eoshome-x.cern.ch/{_normalize_eos_xrd_path(s)}")
    return sorted(files)


def _open_root_bytes(path: str) -> io.BytesIO:
    """Read ROOT shard via EOS FUSE with reliable XRootD fallback."""
    last_err: Exception | None = None
    for attempt in range(4):
        try:
            if attempt >= 2 or path.startswith("root://"):
                xrd_url = (
                    _normalize_eos_xrd_path(path)
                    if path.startswith("root://")
                    else f"root://eoshome-x.cern.ch/{_normalize_eos_xrd_path(path)}"
                )
                raw = subprocess.check_output(["xrdcp", "-s", xrd_url, "-"])
                return io.BytesIO(raw)
            return io.BytesIO(Path(path).read_bytes())
        except Exception as exc:
            last_err = exc
            time.sleep(0.5 * (attempt + 1))
    raise RuntimeError(f"Failed reading ROOT shard {path} after 4 attempts") from last_err


def _map_parallel(fn: Callable[[Any], Any], items: list[Any], workers: int, chunksize: int = 4) -> list[Any]:
    if not items:
        return []
    if workers <= 1 or len(items) == 1:
        return [fn(item) for item in items]
    mp_ctx = multiprocessing.get_context("forkserver")
    with ProcessPoolExecutor(max_workers=min(int(workers), len(items)), mp_context=mp_ctx) as ex:
        return list(ex.map(fn, items, chunksize=max(1, min(chunksize, len(items)))))


def _hist_mean_rms(vals: np.ndarray, edges: np.ndarray) -> tuple[float, float, float]:
    n = float(np.sum(vals))
    if n <= 0.0:
        return 0.0, 0.0, 0.0
    centers = 0.5 * (edges[:-1] + edges[1:])
    mean = float(np.sum(vals * centers) / n)
    var = float(np.sum(vals * (centers - mean) ** 2) / n)
    return n, mean, math.sqrt(max(0.0, var))


def _binom_rate_se_pct(k: float, n: float) -> tuple[float, float]:
    if n <= 0.0:
        return 0.0, 0.0
    p = max(0.0, min(1.0, float(k) / float(n)))
    se = math.sqrt(p * max(0.0, 1.0 - p) / float(n))
    return 100.0 * p, 100.0 * se


def _ratio_or_none(num: float, den: float) -> float | None:
    if den <= 0.0:
        return None
    return float(num) / float(den)


def _add_hist1d(dst: dict[str, tuple[np.ndarray, np.ndarray]], name: str, vals: np.ndarray, edges: np.ndarray) -> None:
    arr = np.asarray(vals, dtype=np.float64)
    ed = np.asarray(edges, dtype=np.float64)
    if name not in dst:
        dst[name] = (arr.copy(), ed.copy())
    else:
        dst[name][0][:] += arr


def _period_for_run(run: int) -> str:
    if run < 10000:
        return "2022"
    if run < 14000:
        return "2023"
    if run < 15821:
        return "2024_preCaloNu"
    if run <= 16924:
        return "2024_CaloNu"
    if run < 18500:
        return "2024_postCaloNu"
    if run < 21500:
        return "2025"
    return "2026"


# ---------------------------------------------------------------------------
# Subcommand 1: t2-extras
# ---------------------------------------------------------------------------

_T2_SCALAR_KEYS: tuple[str, ...] = (
    "n_total",
    "n_grl_fail",
    "n_non_colliding",
    "n_blinded",
    "n_clean_1trk",
    "n_kin_sr",
    "n_kin_sr_valid_t0down",
    "n_kin_sr_pass_station_guard",
    "n_kin_sr_valid_veto2only",
    "n_kin_sr_post_trim_unwrap_anom",
    "n_kin_sr_post_trim_suspect_16ns",
    "n_timing01_valid",
    "n_timing23_valid",
    "n_timing01_rescued",
    "n_timing23_rescued",
    "n_direct_pass",
    "n_emu_pass",
    "n_emu_both_pass",
    "n_emu_compared",
)


def _read_t2_shard(task: tuple[str, bool]) -> dict[str, Any]:
    fpath, is_data = task
    buf = _open_root_bytes(fpath)
    sums: dict[str, int] = {k: 0 for k in _T2_SCALAR_KEYS}
    max_abs_emu_diff = 0.0
    n_leaked = 0
    station_mat_h2 = np.zeros((len(STATIONS), len(STATUS_BUCKETS)), dtype=np.float64)
    station_mat_tree = np.zeros((len(STATIONS), len(STATUS_BUCKETS)), dtype=np.float64)
    has_h2_status = False
    lowpz_joint = np.zeros(len(JOINT_COUNT_LABELS), dtype=np.float64)
    hists_1d: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    wanted_1d_prefixes = (
        "h_emu_minus_direct_",
        "h_emu_zoneb_res",
        "h_emu_t0_down_res",
        "h_lowpz_vn0_dt_",
        "h_lowpz_vn1_dt_",
        "h_lowpz_vn_dt10_",
    )

    with uproot.open(buf) as f:
        if "closure_summary" in f and f["closure_summary"].num_entries > 0:
            tree = f["closure_summary"]
            avail = set(tree.keys())
            read_cols = [k for k in _T2_SCALAR_KEYS if k in avail]
            if "max_abs_emu_diff_ns" in avail:
                read_cols.append("max_abs_emu_diff_ns")
            if "station_status_counts" in avail:
                read_cols.append("station_status_counts")
            arrs = tree.arrays(read_cols, library="np")
            for k in _T2_SCALAR_KEYS:
                if k in arrs:
                    sums[k] = int(np.sum(arrs[k]))
            if "max_abs_emu_diff_ns" in arrs and len(arrs["max_abs_emu_diff_ns"]) > 0:
                fin = arrs["max_abs_emu_diff_ns"][np.isfinite(arrs["max_abs_emu_diff_ns"])]
                if len(fin) > 0:
                    max_abs_emu_diff = float(np.max(fin))
            if "station_status_counts" in arrs and len(arrs["station_status_counts"]) > 0:
                sc = np.asarray(arrs["station_status_counts"], dtype=np.float64)
                if sc.ndim == 3 and sc.shape[1:] == (len(STATIONS), len(STATUS_BUCKETS)):
                    station_mat_tree += np.sum(sc, axis=0)

        # Strict Data blinding audit on dctr_tree if exported in Data shards (fail-closed)
        if is_data and "dctr_tree" in f and f["dctr_tree"].num_entries > 0:
            dt_tree = f["dctr_tree"]
            dt_avail = set(dt_tree.keys())
            req_dt_cols = ("pz", "is_blinded", "is_kin_sr")
            if not set(req_dt_cols).issubset(dt_avail):
                missing_cols = sorted(set(req_dt_cols) - dt_avail)
                raise RuntimeError(
                    f"BLINDING AUDIT ERROR in T2 Data dctr_tree of {fpath}: missing required columns {missing_cols}"
                )
            da = dt_tree.arrays(list(req_dt_cols), library="np")
            bad = (
                (~np.isfinite(da["pz"]))
                | (da["pz"] > 90.0 + 1e-5)
                | (da["is_blinded"] != 0)
                | (da["is_kin_sr"] != 0)
            )
            n_bad = int(np.count_nonzero(bad))
            if n_bad > 0:
                n_leaked += n_bad
                raise RuntimeError(f"BLINDING VIOLATION in T2 Data dctr_tree of {fpath}: {n_bad} events leaked!")

        seen_keys: set[str] = set()
        for raw_key in f.keys():
            kc = raw_key.split(";")[0]
            if kc in seen_keys:
                continue
            seen_keys.add(kc)
            if "/" not in kc:
                continue
            pdir, hname = kc.split("/", 1)
            if not pdir.startswith("period_"):
                continue

            if is_data and hname in ("h_vn0_dt_prompt", "h_vn1_dt_prompt"):
                vals, edges = f[kc].to_numpy()
                overflow_val = float(f[kc].values(flow=True)[-1])
                centers = 0.5 * (edges[:-1] + edges[1:])
                leak_h = float(np.sum(np.asarray(vals, dtype=np.float64)[centers > 1.5])) + overflow_val
                if leak_h > 0.0:
                    raise RuntimeError(f"BLINDING VIOLATION in T2 Data histogram {kc} of {fpath}: sum(>1.5ns+ovf)={leak_h}")
                continue

            if hname == "h2_station_status_breakdown":
                vals2d, _, _ = f[kc].to_numpy()
                v2 = np.asarray(vals2d, dtype=np.float64)
                if v2.shape == (len(STATIONS), len(STATUS_BUCKETS)):
                    station_mat_h2 += v2
                    has_h2_status = True
                continue

            if hname == "h_lowpz_vn_joint_counts":
                vals, _ = f[kc].to_numpy()
                v1 = np.asarray(vals, dtype=np.float64)
                if v1.shape == (len(JOINT_COUNT_LABELS),):
                    lowpz_joint += v1
                continue

            if any(hname.startswith(pfx) for pfx in wanted_1d_prefixes):
                hobj = f[kc]
                if "Profile" in str(getattr(hobj, "classname", "")):
                    continue
                np_out = hobj.to_numpy()
                if isinstance(np_out, tuple) and len(np_out) == 2:
                    vals, edges = np_out
                    v_arr = np.asarray(vals, dtype=np.float64)
                    if v_arr.ndim == 1:
                        _add_hist1d(hists_1d, hname, v_arr, np.asarray(edges, dtype=np.float64))

    return {
        "n_files": 1,
        "sums": sums,
        "max_abs_emu_diff_ns": max_abs_emu_diff,
        "n_leaked": n_leaked,
        "station_mat": station_mat_h2 if has_h2_status else station_mat_tree,
        "has_h2_status": has_h2_status,
        "lowpz_joint": lowpz_joint,
        "hists_1d": hists_1d,
    }


def _merge_t2_sample(label: str, shards: list[dict[str, Any]]) -> dict[str, Any]:
    sums: dict[str, int] = {k: 0 for k in _T2_SCALAR_KEYS}
    max_diff = 0.0
    n_leaked = 0
    station_mat = np.zeros((len(STATIONS), len(STATUS_BUCKETS)), dtype=np.float64)
    lowpz_joint = np.zeros(len(JOINT_COUNT_LABELS), dtype=np.float64)
    hists_1d: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for sh in shards:
        for k in _T2_SCALAR_KEYS:
            sums[k] += int(sh["sums"][k])
        max_diff = max(max_diff, float(sh["max_abs_emu_diff_ns"]))
        n_leaked += int(sh["n_leaked"])
        station_mat += sh["station_mat"]
        lowpz_joint += sh["lowpz_joint"]
        for hn, (v, e) in sh["hists_1d"].items():
            _add_hist1d(hists_1d, hn, v, e)
    return {
        "label": label,
        "n_files": len(shards),
        "n_leaked": n_leaked,
        "sums": sums,
        "max_abs_emu_diff_ns": max_diff,
        "station_mat": station_mat,
        "lowpz_joint": lowpz_joint,
        "hists_1d": hists_1d,
    }


def _t2_sample_summary_dict(sample: dict[str, Any]) -> dict[str, Any]:
    s = sample["sums"]
    out: dict[str, Any] = {
        "label": sample["label"],
        "n_files": sample["n_files"],
        "n_leaked": sample["n_leaked"],
    }
    for k in _T2_SCALAR_KEYS:
        out[k] = int(s[k])
    n_dir = int(s["n_direct_pass"])
    n_emu = int(s["n_emu_pass"])
    n_both = int(s["n_emu_both_pass"])
    out["emu_minus_direct_pass_frac_pct"] = (100.0 * (n_emu - n_dir) / n_dir) if n_dir > 0 else None
    out["emu_both_pass_frac_pct"] = (100.0 * n_both / n_dir) if n_dir > 0 else None
    out["max_abs_emu_diff_ns"] = float(sample["max_abs_emu_diff_ns"])
    out["cr_lowpz_vn_joint_counts"] = {
        lbl: int(round(sample["lowpz_joint"][i])) for i, lbl in enumerate(JOINT_COUNT_LABELS)
    }
    return out


def _lowpz_tail_stats(hists_1d: dict[str, tuple[np.ndarray, np.ndarray]], hname: str) -> tuple[int, float, float, float, float]:
    if hname not in hists_1d:
        return 0, 0.0, 0.0, 0.0, 0.0
    vals, edges = hists_1d[hname]
    n_tot = float(np.sum(vals))
    if n_tot <= 0.0:
        return 0, 0.0, 0.0, 0.0, 0.0
    centers = 0.5 * (edges[:-1] + edges[1:])
    k15 = float(np.sum(vals[centers > 1.5]))
    k35 = float(np.sum(vals[centers > 3.5]))
    p15, se15 = _binom_rate_se_pct(k15, n_tot)
    p35, se35 = _binom_rate_se_pct(k35, n_tot)
    return int(round(n_tot)), p15, se15, p35, se35


def run_t2_extras(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data_files = _resolve_root_files(args.data_glob)
    s219_files = _resolve_root_files(args.fluka_s219_glob)
    final_files = _resolve_root_files(args.fluka_final_glob)
    if not data_files and not final_files and not s219_files:
        raise RuntimeError("t2-extras: no input ROOT files resolved from --data-glob / --fluka-final-glob / --fluka-s219-glob")

    print(
        f"[t2-extras] Loading shards: data={len(data_files)}, fluka_s219={len(s219_files)}, "
        f"fluka_final={len(final_files)} (workers={args.workers})",
        flush=True,
    )
    data_s = _merge_t2_sample("data_stage221", _map_parallel(_read_t2_shard, [(f, True) for f in data_files], args.workers))
    s219_s = _merge_t2_sample("fluka_stage219", _map_parallel(_read_t2_shard, [(f, False) for f in s219_files], args.workers))
    final_s = _merge_t2_sample("fluka_stage221", _map_parallel(_read_t2_shard, [(f, False) for f in final_files], args.workers))

    assert data_s["n_leaked"] == 0, f"Blinding violation in T2 Data: leaked={data_s['n_leaked']}"

    # 1. emu_closure_by_channel.tsv (from fluka-final emulator histograms)
    emu_ch_rows: list[dict[str, Any]] = []
    fh = final_s["hists_1d"]
    for ch in CHANNELS:
        h_fine = fh.get(f"h_emu_minus_direct_{ch}")
        h_wide = fh.get(f"h_emu_minus_direct_wide_{ch}")
        n_f, mu_f, rms_f = _hist_mean_rms(*h_fine) if h_fine is not None else (0.0, 0.0, 0.0)
        n_w, mu_w, rms_w = _hist_mean_rms(*h_wide) if h_wide is not None else (0.0, 0.0, 0.0)
        emu_ch_rows.append({
            "channel": ch,
            "n_compared": int(round(n_f)),
            "mean_ns": f"{mu_f:.6e}",
            "rms_ns": f"{rms_f:.6e}",
            "wide_n_compared": int(round(n_w)),
            "wide_mean_ns": f"{mu_w:.6e}",
            "wide_rms_ns": f"{rms_w:.6e}",
        })
    _write_tsv(out_dir / "emu_closure_by_channel.tsv", emu_ch_rows)

    zb_n, zb_mu, zb_rms = _hist_mean_rms(*fh["h_emu_zoneb_res"]) if "h_emu_zoneb_res" in fh else (0.0, 0.0, 0.0)
    zbw_n, zbw_mu, zbw_rms = _hist_mean_rms(*fh["h_emu_zoneb_res_wide"]) if "h_emu_zoneb_res_wide" in fh else (0.0, 0.0, 0.0)
    t0_n, t0_mu, t0_rms = _hist_mean_rms(*fh["h_emu_t0_down_res"]) if "h_emu_t0_down_res" in fh else (0.0, 0.0, 0.0)

    # 2. emu_closure_summary.json
    emu_summary = {
        "blinding_leaked_data": int(data_s["n_leaked"]),
        "stage221_fluka": _t2_sample_summary_dict(final_s),
        "stage219_fluka": _t2_sample_summary_dict(s219_s),
        "data_stage221": _t2_sample_summary_dict(data_s),
        "stage221_emu_zoneb_entries": int(round(zb_n)),
        "stage221_emu_zoneb_mean_ns": zb_mu,
        "stage221_emu_zoneb_rms_ns": zb_rms,
        "stage221_emu_zoneb_wide_entries": int(round(zbw_n)),
        "stage221_emu_zoneb_wide_mean_ns": zbw_mu,
        "stage221_emu_zoneb_wide_rms_ns": zbw_rms,
        "stage221_emu_t0_down_entries": int(round(t0_n)),
        "stage221_emu_t0_down_mean_ns": t0_mu,
        "stage221_emu_t0_down_rms_ns": t0_rms,
        "wall_time_s": round(time.perf_counter() - t0, 3),
    }
    _write_json(out_dir / "emu_closure_summary.json", emu_summary)

    # 3. cr_lowpz_pz_scaling.tsv + cr_lowpz_vn_joint_counts.tsv
    lowpz_rows: list[dict[str, Any]] = []
    for pbin in LOWPZ_BINS_WITH_ALL:
        for layer, hpfx in (("vn0", "h_lowpz_vn0_dt_"), ("vn1", "h_lowpz_vn1_dt_")):
            hn = f"{hpfx}{pbin}"
            dn, dp15, dse15, dp35, dse35 = _lowpz_tail_stats(data_s["hists_1d"], hn)
            m19n, m19p15, m19se15, m19p35, m19se35 = _lowpz_tail_stats(s219_s["hists_1d"], hn)
            m21n, m21p15, m21se15, m21p35, m21se35 = _lowpz_tail_stats(final_s["hists_1d"], hn)
            lowpz_rows.append({
                "pz_bin_gev": pbin,
                "layer": layer,
                "data_n": dn,
                "data_p_gt1p5_pct": f"{dp15:.4f}",
                "data_se_gt1p5_pct": f"{dse15:.4f}",
                "data_p_gt3p5_pct": f"{dp35:.4f}",
                "data_se_gt3p5_pct": f"{dse35:.4f}",
                "mc219_n": m19n,
                "mc219_p_gt1p5_pct": f"{m19p15:.4f}",
                "mc219_se_gt1p5_pct": f"{m19se15:.4f}",
                "mc219_p_gt3p5_pct": f"{m19p35:.4f}",
                "mc219_se_gt3p5_pct": f"{m19se35:.4f}",
                "mc221_n": m21n,
                "mc221_p_gt1p5_pct": f"{m21p15:.4f}",
                "mc221_se_gt1p5_pct": f"{m21se15:.4f}",
                "mc221_p_gt3p5_pct": f"{m21p35:.4f}",
                "mc221_se_gt3p5_pct": f"{m21se35:.4f}",
            })
    _write_tsv(out_dir / "cr_lowpz_pz_scaling.tsv", lowpz_rows)

    joint_rows: list[dict[str, Any]] = []
    for samp in (data_s, s219_s, final_s):
        jc = samp["lowpz_joint"]
        nbv = float(jc[0])
        p0_15, _ = _binom_rate_se_pct(jc[1], nbv)
        p1_15, _ = _binom_rate_se_pct(jc[2], nbv)
        pb_15, _ = _binom_rate_se_pct(jc[3], nbv)
        p0_25, _ = _binom_rate_se_pct(jc[4], nbv)
        p1_25, _ = _binom_rate_se_pct(jc[5], nbv)
        pb_25, _ = _binom_rate_se_pct(jc[6], nbv)
        row = {"sample": samp["label"]}
        for i, lbl in enumerate(JOINT_COUNT_LABELS):
            row[lbl] = int(round(jc[i]))
        row.update({
            "p_vn0_gt1p5_pct": f"{p0_15:.4f}",
            "p_vn1_gt1p5_pct": f"{p1_15:.4f}",
            "p_both_gt1p5_pct": f"{pb_15:.5f}",
            "p_vn0_gt2p5_pct": f"{p0_25:.4f}",
            "p_vn1_gt2p5_pct": f"{p1_25:.4f}",
            "p_both_gt2p5_pct": f"{pb_25:.5f}",
        })
        joint_rows.append(row)
    _write_tsv(out_dir / "cr_lowpz_vn_joint_counts.tsv", joint_rows)

    # 4. station_status_parity.tsv (Data vs Stage 221 MC)
    st_rows: list[dict[str, Any]] = []
    d_mat = data_s["station_mat"]
    m_mat = final_s["station_mat"]
    for si, st_name in enumerate(STATIONS):
        dtot = float(np.sum(d_mat[si]))
        mtot = float(np.sum(m_mat[si]))
        row = {
            "station": st_name,
            "data_total": int(round(dtot)),
            "mc_total": int(round(mtot)),
        }
        for bi, bname in enumerate(STATUS_BUCKETS):
            dp = (100.0 * d_mat[si, bi] / dtot) if dtot > 0.0 else 0.0
            mp = (100.0 * m_mat[si, bi] / mtot) if mtot > 0.0 else 0.0
            row[f"data_{bname}_pct"] = f"{dp:.4f}"
            row[f"mc_{bname}_pct"] = f"{mp:.4f}"
        st_rows.append(row)
    _write_tsv(out_dir / "station_status_parity.tsv", st_rows)

    # 5. timing_pair_rescue_summary.tsv
    rescue_rows: list[dict[str, Any]] = []
    for samp in (data_s, s219_s, final_s):
        s = samp["sums"]
        t01_pct = (100.0 * s["n_timing01_rescued"] / s["n_timing01_valid"]) if s["n_timing01_valid"] > 0 else 0.0
        t23_pct = (100.0 * s["n_timing23_rescued"] / s["n_timing23_valid"]) if s["n_timing23_valid"] > 0 else 0.0
        rescue_rows.append({
            "sample": samp["label"],
            "n_timing01_valid": int(s["n_timing01_valid"]),
            "n_timing01_rescued": int(s["n_timing01_rescued"]),
            "timing01_rescue_pct": f"{t01_pct:.4f}",
            "n_timing23_valid": int(s["n_timing23_valid"]),
            "n_timing23_rescued": int(s["n_timing23_rescued"]),
            "timing23_rescue_pct": f"{t23_pct:.4f}",
            "n_direct_pass": int(s["n_direct_pass"]),
            "n_emu_pass": int(s["n_emu_pass"]),
            "n_emu_both_pass": int(s["n_emu_both_pass"]),
            "n_emu_compared": int(s["n_emu_compared"]),
            "max_abs_emu_diff_ns": f"{samp['max_abs_emu_diff_ns']:.3e}",
        })
    _write_tsv(out_dir / "timing_pair_rescue_summary.tsv", rescue_rows)

    print(
        f"[t2-extras] Completed in {time.perf_counter() - t0:.2f}s -> {out_dir} "
        f"(blinding_leaked_data={data_s['n_leaked']})",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Subcommand 2: t4-extras
# ---------------------------------------------------------------------------

_T4_RUN_SUMMARY_SCALARS: tuple[str, ...] = (
    "n_total",
    "n_colliding",
    "n_blinded",
    "n_sr_pretrim_unwrap_anom",
    "n_sr_posttrim_unwrap_anom",
    "n_sr_prompt_2hit_dt1p0",
    "n_sr_prompt_2hit_dt1p5",
    "n_geom_prompt_2hit_dt1p0",
    "n_sr_zonea_red30",
    "n_sr_zonea_raw40",
    "n_edge_vn_zonea_red30",
    "n_acc_denom_noncoll",
    "n_acc_vn0_delayed_t1",
    "n_acc_vn1_delayed_t1",
    "n_noncoll_b1_downtrk",
    "n_noncoll_b1_downok_nom",
    "n_noncoll_b1_downok_phasefree",
    "n_noncoll_unp_downtrk",
    "n_noncoll_unp_downok_nom",
    "n_noncoll_unp_downok_phasefree",
    "n_noncoll_empty_downtrk",
    "n_noncoll_empty_downok_nom",
    "n_noncoll_empty_downok_phasefree",
    "n_noncoll_empty_zoneb_delayed_nom",
    "n_noncoll_empty_zoneb_delayed_phasefree",
    "n_cosmic_long_trk",
    "n_cosmic_downscint_trk20",
    "n_cosmic_downtrk",
    "n_cosmic_downok_nom",
    "n_cosmic_downok_phasefree",
    "n_cosmic_zoneb_delayed_nom",
    "n_cosmic_zoneb_delayed_phasefree",
) + tuple(
    f"n_lowpz_{metric}_{pbin}"
    for pbin in LOWPZ_BINS
    for metric in ("all", "downok", "2hit_prompt", "tail_gt1p5", "tail_gt3p5", "tail_gt3p5_dt10cut")
)


def _layer_zone_a_mask(
    q_raw: np.ndarray,
    q_red: np.ndarray,
    use_red: np.ndarray,
    vn_status: np.ndarray | None = None,
) -> np.ndarray:
    """Unified fail-closed Zone-A mask matching estimate_timing_bkg_abcd.py & TimingBlindingGuard.h."""
    raw_fin = np.isfinite(q_raw)
    raw_za = raw_fin & (q_raw < 40.0)
    red_fin = np.isfinite(q_red)
    aux_missing = use_red & red_fin & (q_red <= -50000.0)
    zero_bug = red_fin & (q_red == 0.0) & raw_fin & (q_raw > 30.0)
    sentinel = (~red_fin) | (np.abs(q_red + 1.0) < 1e-6) | ((q_red < -5.0) & (q_red > -50000.0))
    small_neg = red_fin & (q_red >= -5.0) & (q_red < 0.0) & (np.abs(q_red + 1.0) >= 1e-6)

    red_valid = use_red & raw_fin & (~aux_missing) & (~zero_bug) & (~sentinel)
    if vn_status is not None:
        st_i = np.asarray(vn_status, dtype=np.int64)
        st_bad = (st_i < 0) | (st_i >= 1024) | ((st_i & (8 | 64 | 128 | 256)) != 0)
        st_missing = (st_i < 0) | (st_i >= 1024) | ((st_i & (128 | 256)) != 0)
        red_valid = red_valid & (~st_bad)
        zone_a = np.where(
            st_missing | aux_missing,
            False,
            np.where(red_valid, np.where(small_neg, True, q_red < 30.0), raw_za),
        )
    else:
        zone_a = np.where(
            aux_missing,
            False,
            np.where(red_valid, np.where(small_neg, True, q_red < 30.0), raw_za),
        )
    return raw_fin & zone_a


def _assert_zero_blinding_leak_t4_events(te: dict[str, np.ndarray], fpath: str) -> int:
    """Fail-closed Data SR-ZoneB blinding verification matching estimate_timing_bkg_abcd.py."""
    if not te or len(te["run"]) == 0:
        return 0
    m_sr = te["region"] == REG_KIN_SR
    if not np.any(m_sr):
        return 0
    has_red = (te["flags"] & FLAG_HAS_REDQ) != 0
    q0_raw = te["q0_raw"]
    q1_raw = te["q1_raw"]
    q0_red = te["q0_red"]
    q1_red = te["q1_red"]
    act0 = (~np.isfinite(q0_raw)) | (q0_raw >= 30.0) | (has_red & ((~np.isfinite(q0_red)) | (q0_red >= 30.0)))
    act1 = (~np.isfinite(q1_raw)) | (q1_raw >= 30.0) | (has_red & ((~np.isfinite(q1_red)) | (q1_red >= 30.0)))
    bad = m_sr & (
        (act0 & (~np.isfinite(te["dt0"]) | (te["dt0"] > 1.5)))
        | (act1 & (~np.isfinite(te["dt1"]) | (te["dt1"] > 1.5)))
    )
    n_bad = int(np.count_nonzero(bad))
    if n_bad > 0:
        raise RuntimeError(f"BLINDING VIOLATION in T4 Data shard {fpath}: {n_bad} SR-ZoneB events leaked!")
    return 0


def _empty_cone_acc() -> dict[str, Any]:
    return {
        "n_valid_both": 0,
        "n_pos_point": 0,
        "n_pos_cone": 0,
        "sum_dchi2_point": 0.0,
        "sum_dchi2_cone": 0.0,
        "sum_diff_dchi2": 0.0,
        "sum_abs_diff_dchi2": 0.0,
        "n_point_gt9": 0,
        "n_cone_gt9": 0,
        "n_point_gt16": 0,
        "n_cone_gt16": 0,
        "n_point_gt25": 0,
        "n_cone_gt25": 0,
        "n_both_gt25": 0,
        "n_z_pos_both": 0,
        "sum_z_point": 0.0,
        "sum_z_cone": 0.0,
        "sum_dz": 0.0,
        "sum_abs_dz": 0.0,
        "n_z_point_gt3": 0,
        "n_z_cone_gt3": 0,
        "n_z_point_gt5": 0,
        "n_z_cone_gt5": 0,
        "ratio_hist_gt9": np.zeros(CONE_RATIO_NBINS, dtype=np.float64),
    }


def _accum_cone_stats(
    acc: dict[str, Any],
    mask: np.ndarray,
    dchi2_pt: np.ndarray,
    dchi2_cn: np.ndarray,
    z_pt: np.ndarray,
    z_cn: np.ndarray,
) -> None:
    m = mask & np.isfinite(dchi2_pt) & np.isfinite(dchi2_cn)
    if not np.any(m):
        return
    p = dchi2_pt[m].astype(np.float64)
    c = dchi2_cn[m].astype(np.float64)
    diff = c - p
    acc["n_valid_both"] += int(len(p))
    acc["n_pos_point"] += int(np.count_nonzero(p > 0.0))
    acc["n_pos_cone"] += int(np.count_nonzero(c > 0.0))
    acc["sum_dchi2_point"] += float(np.sum(p))
    acc["sum_dchi2_cone"] += float(np.sum(c))
    acc["sum_diff_dchi2"] += float(np.sum(diff))
    acc["sum_abs_diff_dchi2"] += float(np.sum(np.abs(diff)))
    acc["n_point_gt9"] += int(np.count_nonzero(p > 9.0))
    acc["n_cone_gt9"] += int(np.count_nonzero(c > 9.0))
    acc["n_point_gt16"] += int(np.count_nonzero(p > 16.0))
    acc["n_cone_gt16"] += int(np.count_nonzero(c > 16.0))
    acc["n_point_gt25"] += int(np.count_nonzero(p > 25.0))
    acc["n_cone_gt25"] += int(np.count_nonzero(c > 25.0))
    acc["n_both_gt25"] += int(np.count_nonzero((p > 25.0) & (c > 25.0)))

    m_gt9 = p >= 9.0
    if np.any(m_gt9):
        ratios = np.clip(c[m_gt9] / p[m_gt9], 0.0, CONE_RATIO_EDGES[-1] - 1e-12)
        h_r, _ = np.histogram(ratios, bins=CONE_RATIO_EDGES)
        acc["ratio_hist_gt9"] += h_r.astype(np.float64)

    mz_pt = m & np.isfinite(z_pt)
    if np.any(mz_pt):
        zp_all = z_pt[mz_pt].astype(np.float64)
        acc["n_z_point_gt3"] += int(np.count_nonzero(zp_all > 3.0))
        acc["n_z_point_gt5"] += int(np.count_nonzero(zp_all > 5.0))

    mz_cn = m & np.isfinite(z_cn)
    if np.any(mz_cn):
        zc_all = z_cn[mz_cn].astype(np.float64)
        acc["n_z_cone_gt3"] += int(np.count_nonzero(zc_all > 3.0))
        acc["n_z_cone_gt5"] += int(np.count_nonzero(zc_all > 5.0))

    mz = m & np.isfinite(z_pt) & np.isfinite(z_cn) & (z_pt > 0.0) & (z_cn > 0.0)
    if np.any(mz):
        zp = z_pt[mz].astype(np.float64)
        zc = z_cn[mz].astype(np.float64)
        dz = zc - zp
        acc["n_z_pos_both"] += int(len(zp))
        acc["sum_z_point"] += float(np.sum(zp))
        acc["sum_z_cone"] += float(np.sum(zc))
        acc["sum_dz"] += float(np.sum(dz))
        acc["sum_abs_dz"] += float(np.sum(np.abs(dz)))


def _merge_cone_acc(dst: dict[str, Any], src: dict[str, Any]) -> None:
    for k, v in src.items():
        dst[k] += v


def _hist_median(vals: np.ndarray, edges: np.ndarray) -> float | None:
    tot = float(np.sum(vals))
    if tot <= 0.0:
        return None
    cdf = np.cumsum(vals)
    idx = int(np.searchsorted(cdf, 0.5 * tot))
    idx = min(idx, len(vals) - 1)
    prev = float(cdf[idx - 1]) if idx > 0 else 0.0
    in_bin = float(vals[idx])
    frac = (0.5 * tot - prev) / in_bin if in_bin > 0.0 else 0.5
    return float(edges[idx] + frac * (edges[idx + 1] - edges[idx]))


def _reduce_t4_shard(task: tuple[str, str, dict[int, float]]) -> dict[str, Any]:
    fpath, mode, genie_w_map = task
    is_data = mode == "data"
    is_genie = mode == "genie"
    buf = _open_root_bytes(fpath)

    per_run_sums: dict[str, dict[str, int]] = {}
    per_runs_seen: dict[str, set[int]] = {}
    tot_sums: dict[str, int] = {k: 0 for k in _T4_RUN_SUMMARY_SCALARS}
    n_runs_active = 0
    dead_runs_seen: set[int] = set()
    active_runs_seen: set[int] = set()
    station_lowpz = np.zeros((len(STATIONS), len(STATUS_BUCKETS)), dtype=np.float64)
    station_sr = np.zeros((len(STATIONS), len(STATUS_BUCKETS)), dtype=np.float64)
    lowpz_hists: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    cone_accs: dict[str, dict[str, Any]] = {}
    wp_counts: dict[str, float] = {
        "data_cr_geom_wp_2hit": 0.0,
        "data_cr_geom_wp_2hit_dt10": 0.0,
        "data_cr_geom_unfilt_gt3p5_2hit": 0.0,
        "data_edge_wp_2hit": 0.0,
        "fluka_sr_wp_2hit": 0.0,
        "fluka_cr_geom_wp_2hit": 0.0,
        "fluka_cr_geom_unfilt_gt3p5_2hit": 0.0,
        "genie_cr_geom_wp_2hit_w": 0.0,
        "genie_cr_geom_wp_2hit_w2": 0.0,
        "genie_edge_za_w": 0.0,
        "genie_edge_wp_2hit_w": 0.0,
        "genie_edge_wp_2hit_w2": 0.0,
        "genie_sr_za_w": 0.0,
        "genie_sr_za_w2": 0.0,
        "genie_sr_sig_s0_w": 0.0,
        "genie_sr_sig_wp_2hit_w": 0.0,
        "genie_sr_sig_wp_2hit_dt10_w": 0.0,
    }

    lowpz_hist_names = {
        f"h_lowpz_{kind}_{pbin}"
        for pbin in LOWPZ_BINS
        for kind in ("dt0", "dt1", "dt10", "dt0_dt10cut", "dt1_dt10cut")
    }

    with uproot.open(buf) as f:
        # 1. t4_run_summary
        if "t4_run_summary" in f and f["t4_run_summary"].num_entries > 0:
            st = f["t4_run_summary"]
            avail = set(st.keys())
            cols = [c for c in ("run", "period", *_T4_RUN_SUMMARY_SCALARS) if c in avail]
            arrs = st.arrays(cols, library="np")
            n_rows = len(arrs["run"])
            for i in range(n_rows):
                rnum = int(arrs["run"][i])
                if is_data and rnum in DEAD_VETONU_RUNS:
                    dead_runs_seen.add(rnum)
                    continue
                active_runs_seen.add(rnum)
                if "period" in arrs:
                    p_raw = arrs["period"][i]
                    per = p_raw.decode("utf-8") if isinstance(p_raw, (bytes, bytearray)) else str(p_raw)
                else:
                    per = _period_for_run(rnum) if is_data else mode
                ps = per_run_sums.setdefault(per, {k: 0 for k in _T4_RUN_SUMMARY_SCALARS})
                per_runs_seen.setdefault(per, set()).add(rnum)
                for k in _T4_RUN_SUMMARY_SCALARS:
                    if k in arrs:
                        val = int(arrs[k][i])
                        tot_sums[k] += val
                        ps[k] += val
            n_runs_active = len(active_runs_seen)

        # 2. t4_station_status (6x6 unbiased CR-LowPz vs REG_KIN_SR)
        if "t4_station_status" in f and f["t4_station_status"].num_entries > 0:
            ss = f["t4_station_status"]
            s_avail = set(ss.keys())
            s_cols = [c for c in ("run", "counts_lowpz", "counts_sr") if c in s_avail]
            sa = ss.arrays(s_cols, library="np")
            runs_ss = sa["run"]
            keep_ss = ~np.isin(runs_ss, list(DEAD_VETONU_RUNS)) if is_data else np.ones(len(runs_ss), dtype=bool)
            if np.any(keep_ss):
                if "counts_lowpz" in sa:
                    c_lp = np.asarray(sa["counts_lowpz"][keep_ss], dtype=np.float64)
                    if c_lp.ndim == 3 and c_lp.shape[1:] == (len(STATIONS), len(STATUS_BUCKETS)):
                        station_lowpz += np.sum(c_lp, axis=0)
                if "counts_sr" in sa:
                    c_sr = np.asarray(sa["counts_sr"][keep_ss], dtype=np.float64)
                    if c_sr.ndim == 3 and c_sr.shape[1:] == (len(STATIONS), len(STATUS_BUCKETS)):
                        station_sr += np.sum(c_sr, axis=0)

        # 3. period_<per>/ histograms (Data blinding audit + CR-LowPz dt spectra)
        skip_dead_only_hists = bool(is_data and dead_runs_seen and not active_runs_seen)
        seen_t4_keys: set[str] = set()
        for raw_key in f.keys():
            kc = raw_key.split(";")[0]
            if kc in seen_t4_keys:
                continue
            seen_t4_keys.add(kc)
            if "/" not in kc:
                continue
            pdir, hname = kc.split("/", 1)
            if not pdir.startswith("period_"):
                continue
            if is_data and hname in ("h_sr_dt0_prompt", "h_sr_dt1_prompt"):
                vals, edges = f[kc].to_numpy()
                overflow_val = float(f[kc].values(flow=True)[-1])
                centers = 0.5 * (edges[:-1] + edges[1:])
                leak_h = float(np.sum(np.asarray(vals, dtype=np.float64)[centers > 1.5])) + overflow_val
                if leak_h > 0.0:
                    raise RuntimeError(f"BLINDING VIOLATION in T4 Data histogram {kc} of {fpath}: sum(>1.5ns+ovf)={leak_h}")
            elif hname in lowpz_hist_names and not skip_dead_only_hists:
                vals, edges = f[kc].to_numpy()
                v_arr = np.asarray(vals, dtype=np.float64)
                if v_arr.ndim == 1:
                    _add_hist1d(lowpz_hists, hname, v_arr, np.asarray(edges, dtype=np.float64))

        # 4. t4_tail_events (strictly `t4_tail_events`, NEVER `t4_events`)
        if "t4_tail_events" in f and f["t4_tail_events"].num_entries > 0:
            te_tree = f["t4_tail_events"]
            te_avail = set(te_tree.keys())
            te_cols = [c for c in T4_TAIL_BRANCHES if c in te_avail]
            if "z_comb" in te_avail:
                te_cols.append("z_comb")
            te = te_tree.arrays(te_cols, library="np")

            if is_data:
                _assert_zero_blinding_leak_t4_events(te, fpath)
                keep_te = ~np.isin(te["run"], list(DEAD_VETONU_RUNS))
                if not np.all(keep_te):
                    te = {k: v[keep_te] for k, v in te.items()}

            n_te = len(te["run"])
            if n_te > 0:
                flags = te["flags"]
                reg = te["region"]
                dt0 = te["dt0"].astype(np.float64)
                dt1 = te["dt1"].astype(np.float64)
                w0 = te["w0"].astype(np.float64)
                w1 = te["w1"].astype(np.float64)
                q0_raw = te["q0_raw"].astype(np.float64)
                q1_raw = te["q1_raw"].astype(np.float64)
                q0_red = te["q0_red"].astype(np.float64)
                q1_red = te["q1_red"].astype(np.float64)
                r_vn = te["r_vn"].astype(np.float64)
                t0_down = te["t0_down"].astype(np.float64)

                down_ok = ((flags & FLAG_DOWN_OK) != 0) & np.isfinite(t0_down) & (np.abs(t0_down) < 2.5)
                if "passes_station_guard" in te:
                    down_ok &= te["passes_station_guard"] != 0
                if "unwrap_anomaly" in te:
                    down_ok &= te["unwrap_anomaly"] == 0

                use_red = np.zeros(n_te, dtype=bool) if mode == "fluka" else ((flags & FLAG_HAS_REDQ) != 0)
                za0 = _layer_zone_a_mask(q0_raw, q0_red, use_red, te.get("vn0_status"))
                za1 = _layer_zone_a_mask(q1_raw, q1_red, use_red, te.get("vn1_status"))
                act0 = ~za0
                act1 = ~za1
                n_act = act0.astype(np.int32) + act1.astype(np.int32)

                # Cone vs point backward hypothesis comparison
                if "dchi2_back" in te and "dchi2_back_cone" in te:
                    d_pt = te["dchi2_back"].astype(np.float64)
                    d_cn = te["dchi2_back_cone"].astype(np.float64)
                    # Exact identity from TimingCalibration.cxx:2296-2305: dchi2_back == z_comb^2 when dtComb > 0
                    if "z_comb" in te:
                        z_pt = te["z_comb"].astype(np.float64)
                    else:
                        z_pt = np.where(np.isfinite(d_pt) & (d_pt > 0.0), np.sqrt(np.maximum(d_pt, 0.0)), np.nan)
                    z_cn = te["z_comb_cone"].astype(np.float64) if "z_comb_cone" in te else np.full(n_te, np.nan)

                    is_del = (np.isfinite(dt0) & (dt0 > 1.5)) | (np.isfinite(dt1) & (dt1 > 1.5))
                    scope_masks: list[tuple[str, np.ndarray]] = []
                    if mode == "data":
                        scope_masks = [
                            ("Data_CR_Geom", (reg == REG_CR_GEOM_OUTER) | (reg == REG_CR_GEOM_HITHETA)),
                            ("Data_CR_EdgeVN", reg == REG_CR_EDGE_VN),
                            ("Data_NonColl", (reg == REG_NONCOLL_B1) | (reg == REG_NONCOLL_UNPAIRED) | (reg == REG_NONCOLL_EMPTY)),
                        ]
                    elif mode == "fluka":
                        scope_masks = [
                            ("FLUKA_KIN_SR", reg == REG_KIN_SR),
                            ("FLUKA_CR_Geom", (reg == REG_CR_GEOM_OUTER) | (reg == REG_CR_GEOM_HITHETA)),
                        ]
                    elif mode == "genie":
                        gcls = te.get("genie_class", np.zeros(n_te, dtype=np.int32))
                        scope_masks = [
                            ("GENIE_KIN_SR_Signal", (reg == REG_KIN_SR) & (gcls == 1)),
                            ("GENIE_KIN_SR_All", reg == REG_KIN_SR),
                            ("GENIE_CR_Geom", (reg == REG_CR_GEOM_OUTER) | (reg == REG_CR_GEOM_HITHETA)),
                        ]
                    else:
                        scope_masks = [("Cosmic_2024", reg == REG_COSMIC)]

                    phase_free_ok = (
                        (te["passes_phase_free_guard"] != 0)
                        if "passes_phase_free_guard" in te
                        else np.zeros(n_te, dtype=bool)
                    )
                    for sc_name, smask in scope_masks:
                        subsets: list[tuple[str, np.ndarray]] = [
                            ("clean_all", smask & down_ok),
                            ("clean_delayed_gt1p5", smask & down_ok & is_del),
                        ]
                        if sc_name in ("Cosmic_2024", "Data_NonColl"):
                            subsets.extend([
                                ("phasefree_all", smask & phase_free_ok),
                                ("phasefree_delayed_gt1p5", smask & phase_free_ok & is_del),
                            ])
                        for sub_tag, base_m in subsets:
                            key_sc = f"{sc_name}::{sub_tag}"
                            acc = cone_accs.setdefault(key_sc, _empty_cone_acc())
                            _accum_cone_stats(acc, base_m, d_pt, d_cn, z_pt, z_cn)

                # WP_ZeroMuon (2-hit only: t2=4.0, t_max=18.0, wmax=10.0, q2hit_max=150.0)
                # Note: r_vn<120 is enforced by REG_KIN_SR / REG_CR_GEOM_* / m_g_sig, NOT here,
                # so REG_CR_EDGE_VN (120 <= r_vn < 180) is preserved for B4 grazing estimation.
                vn0_w10 = ((flags & FLAG_VN0_VALID) != 0) & np.isfinite(dt0) & np.isfinite(w0) & (w0 > 1.5) & (w0 < 10.0)
                vn1_w10 = ((flags & FLAG_VN1_VALID) != 0) & np.isfinite(dt1) & np.isfinite(w1) & (w1 > 1.5) & (w1 < 10.0)
                q_lt150 = np.isfinite(q0_raw) & np.isfinite(q1_raw) & (np.maximum(q0_raw, q1_raw) < 150.0)
                r_lt120 = np.isfinite(r_vn) & (r_vn < 120.0)
                dt_wp = (dt0 > 4.0) & (dt0 < 18.0) & (dt1 > 4.0) & (dt1 < 18.0)
                dt10_ok = np.isfinite(dt0) & np.isfinite(dt1) & (np.abs(dt1 - dt0) < 2.5)
                m_wp_2hit = (n_act == 2) & down_ok & vn0_w10 & vn1_w10 & q_lt150 & dt_wp

                # Unfiltered (w<19.5, allQ, dt>3.5) matching CR-LowPz scalar definition for cut-suppression cross-check
                vn0_w19 = ((flags & FLAG_VN0_VALID) != 0) & np.isfinite(dt0) & np.isfinite(w0) & (w0 > 1.5) & (w0 < 19.5)
                vn1_w19 = ((flags & FLAG_VN1_VALID) != 0) & np.isfinite(dt1) & np.isfinite(w1) & (w1 > 1.5) & (w1 < 19.5)
                m_unfilt_3p5 = (
                    (n_act == 2) & down_ok & vn0_w19 & vn1_w19 & r_lt120
                    & np.isfinite(q0_raw) & (q0_raw >= 30.0) & np.isfinite(q1_raw) & (q1_raw >= 30.0)
                    & (dt0 > 3.5) & (dt1 > 3.5)
                )

                m_cr_geom = (reg == REG_CR_GEOM_OUTER) | (reg == REG_CR_GEOM_HITHETA)
                m_edge = reg == REG_CR_EDGE_VN

                if mode == "data":
                    wp_counts["data_cr_geom_wp_2hit"] += float(np.count_nonzero(m_cr_geom & m_wp_2hit))
                    wp_counts["data_cr_geom_wp_2hit_dt10"] += float(np.count_nonzero(m_cr_geom & m_wp_2hit & dt10_ok))
                    wp_counts["data_cr_geom_unfilt_gt3p5_2hit"] += float(np.count_nonzero(m_cr_geom & m_unfilt_3p5))
                    wp_counts["data_edge_wp_2hit"] += float(np.count_nonzero(m_edge & m_wp_2hit))
                elif mode == "fluka":
                    wp_counts["fluka_sr_wp_2hit"] += float(np.count_nonzero((reg == REG_KIN_SR) & m_wp_2hit))
                    wp_counts["fluka_cr_geom_wp_2hit"] += float(np.count_nonzero(m_cr_geom & m_wp_2hit))
                    wp_counts["fluka_cr_geom_unfilt_gt3p5_2hit"] += float(np.count_nonzero(m_cr_geom & m_unfilt_3p5))
                elif is_genie:
                    g_runs = te["run"]
                    gw = np.array([genie_w_map.get(int(r), 0.0) for r in g_runs], dtype=np.float64)
                    g_nom = gw > 0.0
                    gcls = te.get("genie_class", np.zeros(n_te, dtype=np.int32))
                    m_g_cg = g_nom & m_cr_geom & m_wp_2hit
                    m_g_eza = g_nom & m_edge & (n_act == 0)
                    m_g_ewp = g_nom & m_edge & m_wp_2hit
                    m_g_srza = g_nom & (reg == REG_KIN_SR) & (n_act == 0)
                    m_g_sig = g_nom & (reg == REG_KIN_SR) & (gcls == 1) & r_lt120
                    wp_counts["genie_cr_geom_wp_2hit_w"] += float(np.sum(gw[m_g_cg]))
                    wp_counts["genie_cr_geom_wp_2hit_w2"] += float(np.sum(gw[m_g_cg] ** 2))
                    wp_counts["genie_edge_za_w"] += float(np.sum(gw[m_g_eza]))
                    wp_counts["genie_edge_wp_2hit_w"] += float(np.sum(gw[m_g_ewp]))
                    wp_counts["genie_edge_wp_2hit_w2"] += float(np.sum(gw[m_g_ewp] ** 2))
                    wp_counts["genie_sr_za_w"] += float(np.sum(gw[m_g_srza]))
                    wp_counts["genie_sr_za_w2"] += float(np.sum(gw[m_g_srza] ** 2))
                    wp_counts["genie_sr_sig_s0_w"] += float(np.sum(gw[m_g_sig & (n_act == 0)]))
                    wp_counts["genie_sr_sig_wp_2hit_w"] += float(np.sum(gw[m_g_sig & m_wp_2hit]))
                    wp_counts["genie_sr_sig_wp_2hit_dt10_w"] += float(np.sum(gw[m_g_sig & m_wp_2hit & dt10_ok]))

    return {
        "n_files": 1,
        "n_runs_active": n_runs_active,
        "active_runs": sorted(active_runs_seen),
        "per_active_runs": {p: sorted(rs) for p, rs in per_runs_seen.items()},
        "dead_runs": sorted(dead_runs_seen),
        "tot_sums": tot_sums,
        "per_run_sums": per_run_sums,
        "station_lowpz": station_lowpz,
        "station_sr": station_sr,
        "lowpz_hists": lowpz_hists,
        "cone_accs": cone_accs,
        "wp_counts": wp_counts,
        "n_leaked": 0,
    }


def _merge_t4_mode(mode: str, shards: list[dict[str, Any]]) -> dict[str, Any]:
    tot_sums: dict[str, int] = {k: 0 for k in _T4_RUN_SUMMARY_SCALARS}
    per_sums: dict[str, dict[str, int]] = {}
    per_runs: dict[str, set[int]] = {}
    per_files: dict[str, int] = {}
    active_runs: set[int] = set()
    dead_runs: set[int] = set()
    station_lowpz = np.zeros((len(STATIONS), len(STATUS_BUCKETS)), dtype=np.float64)
    station_sr = np.zeros((len(STATIONS), len(STATUS_BUCKETS)), dtype=np.float64)
    lowpz_hists: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    cone_accs: dict[str, dict[str, Any]] = {}
    wp_counts: dict[str, float] = {}
    n_leaked = 0

    for sh in shards:
        n_leaked += int(sh["n_leaked"])
        active_runs.update(sh["active_runs"])
        dead_runs.update(sh["dead_runs"])
        for k in _T4_RUN_SUMMARY_SCALARS:
            tot_sums[k] += int(sh["tot_sums"][k])
        for per, pdict in sh["per_run_sums"].items():
            dst = per_sums.setdefault(per, {k: 0 for k in _T4_RUN_SUMMARY_SCALARS})
            for k, v in pdict.items():
                dst[k] += int(v)
            per_files[per] = per_files.get(per, 0) + 1
        for per, rlist in sh.get("per_active_runs", {}).items():
            per_runs.setdefault(per, set()).update(rlist)
        station_lowpz += sh["station_lowpz"]
        station_sr += sh["station_sr"]
        for hn, (v, e) in sh["lowpz_hists"].items():
            _add_hist1d(lowpz_hists, hn, v, e)
        for key_sc, acc in sh["cone_accs"].items():
            dst_acc = cone_accs.setdefault(key_sc, _empty_cone_acc())
            _merge_cone_acc(dst_acc, acc)
        for wk, wv in sh["wp_counts"].items():
            wp_counts[wk] = wp_counts.get(wk, 0.0) + float(wv)

    return {
        "mode": mode,
        "n_files": len(shards),
        "n_active_runs": len(active_runs),
        "per_n_active_runs": {p: len(rs) for p, rs in per_runs.items()},
        "per_n_files": per_files,
        "dead_runs_excluded": sorted(dead_runs),
        "n_leaked": n_leaked,
        "tot_sums": tot_sums,
        "per_sums": per_sums,
        "station_lowpz": station_lowpz,
        "station_sr": station_sr,
        "lowpz_hists": lowpz_hists,
        "cone_accs": cone_accs,
        "wp_counts": wp_counts,
    }


def _load_genie_weight_map(manifest_path: Path) -> tuple[dict[int, float], dict[str, float]]:
    lumi_by_period = dict(FALLBACK_PERIOD_LUMI_FB)
    if manifest_path.is_file():
        try:
            man = json.loads(manifest_path.read_text())
            per_lumi = {str(p["period"]): float(p["lumi_fb_inverse"]) for p in man.get("periods", []) if "period" in p}
            if per_lumi:
                lumi_by_period.update(per_lumi)
        except Exception:
            pass
    lumi_geom = {
        "2022_2023": lumi_by_period["2022"] + lumi_by_period["2023"],
        "2024_noCaloNu": (
            lumi_by_period["2024_preCaloNu"]
            + lumi_by_period["2024_postCaloNu"]
            + lumi_by_period["2025"]
            + lumi_by_period["2026"]
        ),
        "2024_CaloNu": lumi_by_period["2024_CaloNu"],
    }
    w_map = {r: lumi_geom[g] / 10000.0 for r, g in GENIE_NOMINAL_GEOM.items()}
    return w_map, lumi_geom


def _quantify_pz_scaling_systematic(
    bin_counts: dict[str, tuple[float, float]],
    sr_ref_pz_gev: float = 250.0,
) -> dict[str, Any]:
    """
    Quantify CR-LowPz momentum-scaling flatness and extrapolation uncertainty
    across [25,45), [45,68), [68,90) GeV -> SR (pz_ref = 250 GeV).

    Returns chi2/ndof against flat rate, weighted log-linear slope d(ln r)/d(ln pz),
    bin-to-bin max spread, and conservative sigma_ln_pz_scaling.
    """
    xs: list[float] = []
    ys: list[float] = []
    vars_y: list[float] = []
    rates: list[float] = []
    rate_vars: list[float] = []
    per_bin_out: dict[str, Any] = {}

    for pbin in LOWPZ_BINS:
        k, n = bin_counts.get(pbin, (0.0, 0.0))
        r = (k / n) if n > 0.0 else 0.0
        var_r = (r * max(0.0, 1.0 - r) / n) if (n > 0.0 and k > 0.0) else ((1.0 / (n * n)) if n > 0.0 else 0.0)
        per_bin_out[pbin] = {
            "pz_center_gev": LOWPZ_CENTERS_GEV[pbin],
            "k": int(round(k)),
            "n": int(round(n)),
            "rate": r,
            "rate_se": math.sqrt(var_r) if var_r > 0.0 else 0.0,
        }
        if n > 0.0 and k > 0.0:
            xs.append(math.log(LOWPZ_CENTERS_GEV[pbin]))
            ys.append(math.log(r))
            vars_y.append(1.0 / k + 1.0 / n)
            rates.append(r)
            rate_vars.append(var_r)

    if len(rates) < 2:
        return {
            "n_populated_bins": len(rates),
            "per_bin": per_bin_out,
            "flat_chi2": None,
            "flat_ndof": 0,
            "log_linear_slope": None,
            "log_linear_slope_err": None,
            "max_rel_bin_spread": None,
            "sr_ref_pz_gev": sr_ref_pz_gev,
            "sigma_ln_pz_scaling": 0.25,
            "note": "Fewer than 2 populated CR-LowPz bins; using conservative 25% fallback.",
        }

    w_r = np.array([1.0 / max(v, 1e-30) for v in rate_vars], dtype=np.float64)
    r_arr = np.array(rates, dtype=np.float64)
    r_mean = float(np.sum(w_r * r_arr) / np.sum(w_r))
    chi2_flat = float(np.sum(w_r * (r_arr - r_mean) ** 2))
    ndof_flat = len(rates) - 1
    max_rel_spread = float(np.max(np.abs(r_arr - r_mean)) / max(r_mean, 1e-30))

    x_arr = np.array(xs, dtype=np.float64)
    y_arr = np.array(ys, dtype=np.float64)
    w_y = np.array([1.0 / max(v, 1e-12) for v in vars_y], dtype=np.float64)
    sw = float(np.sum(w_y))
    x_bar = float(np.sum(w_y * x_arr) / sw)
    y_bar = float(np.sum(w_y * y_arr) / sw)
    sxx = float(np.sum(w_y * (x_arr - x_bar) ** 2))
    sxy = float(np.sum(w_y * (x_arr - x_bar) * (y_arr - y_bar)))
    slope = (sxy / sxx) if sxx > 0.0 else 0.0
    slope_err = (1.0 / math.sqrt(sxx)) if sxx > 0.0 else 0.0

    # Extrapolation lever arm from weighted mean ln(pz) in CR-LowPz to SR reference pz
    delta_ln_p = max(0.0, math.log(sr_ref_pz_gev) - x_bar)
    # Quadrature of central trend shift + 1-sigma slope uncertainty across lever arm, floored by max_rel_spread
    sigma_ln_extrap = math.hypot(abs(slope) * delta_ln_p, slope_err * delta_ln_p)
    sigma_ln_pz = max(sigma_ln_extrap, max_rel_spread)

    return {
        "n_populated_bins": len(rates),
        "per_bin": per_bin_out,
        "weighted_mean_rate": r_mean,
        "flat_chi2": round(chi2_flat, 4),
        "flat_ndof": ndof_flat,
        "flat_chi2_ndof": round(chi2_flat / max(ndof_flat, 1), 4),
        "log_linear_slope": round(slope, 5),
        "log_linear_slope_err": round(slope_err, 5),
        "delta_ln_pz_to_sr": round(delta_ln_p, 4),
        "max_rel_bin_spread": round(max_rel_spread, 5),
        "sr_ref_pz_gev": sr_ref_pz_gev,
        "sigma_ln_pz_scaling": round(sigma_ln_pz, 5),
    }


def _evaluate_cr_lowpz_wp_zeromuon(
    data_m: dict[str, Any],
    fluka_m: dict[str, Any],
    genie_m: dict[str, Any],
) -> dict[str, Any]:
    """
    Read-only CR-LowPz-constrained pure-muon positive-tail B1 & WP_ZeroMuon evaluation
    using frozen `timing_bkg_likelihood.py` (never modifies cuts or unblinds Data).
    """
    ds = data_m["tot_sums"]
    d_per = data_m["per_sums"]
    dh = data_m["lowpz_hists"]
    dw = data_m["wp_counts"]
    gw = genie_m["wp_counts"]
    fw = fluka_m["wp_counts"]

    n_sr_prompt = float(ds["n_sr_prompt_2hit_dt1p0"])
    n_gm_prompt = float(ds["n_geom_prompt_2hit_dt1p0"])
    n_lp_prompt_all = float(sum(ds[f"n_lowpz_2hit_prompt_{b}"] for b in LOWPZ_BINS))
    n_lp_downok_all = float(sum(ds[f"n_lowpz_downok_{b}"] for b in LOWPZ_BINS))

    # Active-VetoNu SR Zone-A count (era-consistent: red30 for 2022-2024, raw40 for 2025-2026)
    sr_za_active = 0.0
    for per in PERIODS:
        pd = d_per.get(per)
        if pd is None:
            continue
        sr_za_active += float(pd["n_sr_zonea_raw40"] if per in ("2025", "2026") else pd["n_sr_zonea_red30"])
    if sr_za_active <= 0.0:
        sr_za_active = float(ds["n_sr_zonea_red30"])

    # Exact bin-aligned single-layer tail integrals on h_lowpz_dt{0,1}_{b} in [t_lo, 18.0) ns
    def _single_layer_counts(t_lo: float, dt10_cut: bool = False) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        sfx = "_dt10cut" if dt10_cut else ""
        for pbin in LOWPZ_BINS:
            k0 = f"h_lowpz_dt0{sfx}_{pbin}"
            k1 = f"h_lowpz_dt1{sfx}_{pbin}"
            c0 = float(tbl.integrate_hist_exact(dh[k0][0], dh[k0][1], t_lo, 18.0)) if k0 in dh else 0.0
            c1 = float(tbl.integrate_hist_exact(dh[k1][0], dh[k1][1], t_lo, 18.0)) if k1 in dh else 0.0
            n0_tot = float(np.sum(dh[k0][0])) if k0 in dh else 0.0
            n1_tot = float(np.sum(dh[k1][0])) if k1 in dh else 0.0
            out[pbin] = {"n_tail0": c0, "n_tail1": c1, "n_tot0": n0_tot, "n_tot1": n1_tot}
        return out

    # Quantify momentum-scaling systematic across the 3 CR-LowPz bins
    pz_syst_gt1p5 = _quantify_pz_scaling_systematic({
        b: (float(ds[f"n_lowpz_tail_gt1p5_{b}"]), float(ds[f"n_lowpz_downok_{b}"])) for b in LOWPZ_BINS
    })
    pz_syst_gt3p5 = _quantify_pz_scaling_systematic({
        b: (float(ds[f"n_lowpz_tail_gt3p5_{b}"]), float(ds[f"n_lowpz_downok_{b}"])) for b in LOWPZ_BINS
    })
    pz_syst_gt3p5_dt10 = _quantify_pz_scaling_systematic({
        b: (float(ds[f"n_lowpz_tail_gt3p5_dt10cut_{b}"]), float(ds[f"n_lowpz_downok_{b}"])) for b in LOWPZ_BINS
    })

    sl_4p0 = _single_layer_counts(4.0, dt10_cut=False)
    sl_4p0_dt10 = _single_layer_counts(4.0, dt10_cut=True)
    sl_3p5 = _single_layer_counts(3.5, dt10_cut=False)
    pz_syst_single_4p0 = _quantify_pz_scaling_systematic({
        b: (sl_4p0[b]["n_tail0"] + sl_4p0[b]["n_tail1"], sl_4p0[b]["n_tot0"] + sl_4p0[b]["n_tot1"])
        for b in LOWPZ_BINS
    })

    # Conservative momentum-scaling systematic on 2-hit rate:
    # For stochastic product p0*p1, a single-layer fractional shift delta maps to 2*delta on p0*p1;
    # we take the envelope of direct 2-hit (>3.5 ns) scaling and 2 * single-layer ([4,18) ns) scaling.
    sig_ln_pz_2hit = max(
        float(pz_syst_gt3p5["sigma_ln_pz_scaling"]),
        2.0 * float(pz_syst_single_4p0["sigma_ln_pz_scaling"]),
    )

    # Shared B4 (CR-EdgeVN grazing) & B5 (NonColl accidental) inputs for WP_ZeroMuon (t2=4.0, tmax=18.0, 2-hit only)
    edge_za_mu = max(0.0, float(ds["n_edge_vn_zonea_red30"]) - float(gw.get("genie_edge_za_w", 0.0)))
    b4_in = tbl.B4Input(
        n_edge_obs=float(dw.get("data_edge_wp_2hit", 0.0)),
        mu_edge_genie=float(gw.get("genie_edge_wp_2hit_w", 0.0)),
        mu_edge_genie_sumw2=float(gw.get("genie_edge_wp_2hit_w2", 0.0)),
        genie_rel_syst=0.15,
        grazing_sr_za_bound=25.0,
        n_edge_denom=max(edge_za_mu, 1.0),
        sigma_ln_transfer=0.35,
        enabled=True,
    )
    t_win_scale = (18.0 - 4.0) / 19.8
    b5_in = tbl.B5Input(
        n_sr_za_obs=sr_za_active,
        mu_sr_za_genie=float(gw.get("genie_sr_za_w", 0.0)),
        mu_sr_za_genie_sumw2=float(gw.get("genie_sr_za_w2", 0.0)),
        mu_sr_za_genie_rel_syst=0.06,
        n_acc_hits_beam1=float(ds["n_acc_vn0_delayed_t1"] + ds["n_acc_vn1_delayed_t1"]),
        n_acc_denom_beam1=max(float(ds["n_acc_denom_noncoll"]), 1.0),
        n_nc_direct_sr_zb=0.0,
        nc_direct_transfer=0.0,
        kappa_acc=t_win_scale,
        sigma_ln_kappa_acc=0.30,
        rate_mode="beam1_conservative",
        enabled=True,
    )

    # Exact 2D stochastic |dt1 - dt0| < 2.5 ns overlap fraction from UNCUT single-layer histograms on [4.0, 18.0) ns
    def _compute_stoch_dt10_overlap(t_lo: float, t_hi: float, dt10_max: float = 2.5) -> float:
        h0_sum: np.ndarray | None = None
        h1_sum: np.ndarray | None = None
        edges_ref: np.ndarray | None = None
        for pbin in LOWPZ_BINS:
            k0 = f"h_lowpz_dt0_{pbin}"
            k1 = f"h_lowpz_dt1_{pbin}"
            if k0 not in dh or k1 not in dh:
                continue
            v0, e0 = dh[k0]
            v1, e1 = dh[k1]
            if len(e0) != len(e1) or not np.allclose(e0, e1, atol=1e-6):
                continue
            if edges_ref is None:
                edges_ref = np.asarray(e0, dtype=np.float64)
                h0_sum = np.asarray(v0, dtype=np.float64).copy()
                h1_sum = np.asarray(v1, dtype=np.float64).copy()
            elif len(e0) == len(edges_ref) and np.allclose(e0, edges_ref, atol=1e-6):
                h0_sum = h0_sum + np.asarray(v0, dtype=np.float64)
                h1_sum = h1_sum + np.asarray(v1, dtype=np.float64)
        if edges_ref is None or h0_sum is None or h1_sum is None:
            return 1.0
        i_lo, i_hi = tbl.slice_histogram_exact(edges_ref, t_lo, t_hi)
        h0 = h0_sum[i_lo:i_hi]
        h1 = h1_sum[i_lo:i_hi]
        denom = float(np.sum(h0)) * float(np.sum(h1))
        if denom <= 0.0:
            return 1.0
        centers = 0.5 * (edges_ref[i_lo:i_hi] + edges_ref[i_lo + 1 : i_hi + 1])
        overlap_mask = np.abs(centers[:, None] - centers[None, :]) < dt10_max
        num = float(np.sum(np.outer(h0, h1)[overlap_mask]))
        return max(0.0, min(1.0, num / denom)) if num > 0.0 else 1.0

    # Build CR-LowPz stochastic B1 inputs (nominal vs with momentum-scaling systematic).
    # Uses c_t0_nom = 1.25 (matching estimate_timing_bkg_abcd.py:1422 for shared-t0_down (dt0, dt1)),
    # and ALWAYS uses UNCUT single-layer sl_4p0 (scaling c_t0 by f_dt10_stoch for |dt10|<2.5 ns).
    c_t0_nom = 1.25
    f_dt10_stoch = _compute_stoch_dt10_overlap(4.0, 18.0, dt10_max=2.5)

    def _make_b1_lowpz(sig_ln_pz: float, c_t0_val: float) -> tbl.B1Input:
        n0_tot = sum(sl_4p0[b]["n_tail0"] for b in LOWPZ_BINS)
        n1_tot = sum(sl_4p0[b]["n_tail1"] for b in LOWPZ_BINS)
        strata: list[tbl.B1StratumInput] = []
        if n_sr_prompt > 0.0 and n_lp_prompt_all > 0.0:
            strata.append(
                tbl.B1StratumInput(
                    label="CR_LowPz_25_90GeV_all",
                    n_sr_prompt=n_sr_prompt,
                    n_cr_prompt=n_lp_prompt_all,
                    n_cr_tail0=n0_tot,
                    n_cr_tail1=n1_tot,
                    genie_cr_tail0=0.0,
                    genie_cr_tail1=0.0,
                )
            )
        return tbl.B1Input(
            strata=strata,
            kappa=1.0,
            sigma_ln_kappa=0.25,
            c_t0=float(c_t0_val),
            sigma_ln_c_t0=math.hypot(0.15, sig_ln_pz),
            genie_rel_syst=0.15,
            enabled=len(strata) > 0,
        )

    b1_lowpz_4p0_nom = _make_b1_lowpz(0.0, c_t0_nom)
    b1_lowpz_4p0_syst = _make_b1_lowpz(sig_ln_pz_2hit, c_t0_nom)
    b1_lowpz_4p0_dt10_nom = _make_b1_lowpz(0.0, c_t0_nom * f_dt10_stoch)
    b1_lowpz_4p0_dt10_syst = _make_b1_lowpz(sig_ln_pz_2hit, c_t0_nom * f_dt10_stoch)

    # Baseline CR-Geom B3_2hit for WP_ZeroMuon (standard estimate_timing_bkg_abcd.py method)
    sr_over_gm = (n_sr_prompt / n_gm_prompt) if n_gm_prompt > 0.0 else 0.0
    b3_crgeom_wp = tbl.B3ChannelInput(
        n_cr_obs=float(dw.get("data_cr_geom_wp_2hit", 0.0)),
        mu_cr_genie=float(gw.get("genie_cr_geom_wp_2hit_w", 0.0)),
        mu_cr_genie_sumw2=float(gw.get("genie_cr_geom_wp_2hit_w2", 0.0)),
        genie_rel_syst=0.15,
        transfer=sr_over_gm,
        sigma_ln_transfer=0.15,
        enabled=(n_gm_prompt > 0.0),
    )

    # Direct CR-LowPz 2-hit >3.5 ns B3_2hit inputs (unfiltered w<19.5, all Q>=30 -> strictly conservative upper envelope)
    sr_over_lp = (n_sr_prompt / n_lp_prompt_all) if n_lp_prompt_all > 0.0 else 0.0
    n_lp_gt3p5_all = float(sum(ds[f"n_lowpz_tail_gt3p5_{b}"] for b in LOWPZ_BINS))
    n_lp_gt3p5_dt10_all = float(sum(ds[f"n_lowpz_tail_gt3p5_dt10cut_{b}"] for b in LOWPZ_BINS))
    b3_lowpz_gt3p5_nom = tbl.B3ChannelInput(
        n_cr_obs=n_lp_gt3p5_all,
        mu_cr_genie=0.0,
        mu_cr_genie_sumw2=0.0,
        genie_rel_syst=0.15,
        transfer=sr_over_lp,
        sigma_ln_transfer=0.15,
        enabled=(n_lp_prompt_all > 0.0),
    )
    b3_lowpz_gt3p5_syst = tbl.B3ChannelInput(
        n_cr_obs=n_lp_gt3p5_all,
        mu_cr_genie=0.0,
        mu_cr_genie_sumw2=0.0,
        genie_rel_syst=0.15,
        transfer=sr_over_lp,
        sigma_ln_transfer=math.hypot(0.15, sig_ln_pz_2hit),
        enabled=(n_lp_prompt_all > 0.0),
    )
    b3_lowpz_gt3p5_dt10_syst = tbl.B3ChannelInput(
        n_cr_obs=n_lp_gt3p5_dt10_all,
        mu_cr_genie=0.0,
        mu_cr_genie_sumw2=0.0,
        genie_rel_syst=0.15,
        transfer=sr_over_lp,
        sigma_ln_transfer=math.hypot(0.15, float(pz_syst_gt3p5_dt10["sigma_ln_pz_scaling"])),
        enabled=(n_lp_prompt_all > 0.0),
    )

    # Evaluate frozen timing_bkg_likelihood.py across all statistically valid combinations (read-only!)
    def _eval_joint(b1_in: tbl.B1Input, b3_in: tbl.B3ChannelInput) -> dict[str, Any]:
        return tbl.evaluate_joint_background(
            tbl.JointBkgInput(
                b1=b1_in,
                b2=tbl.B2Input(enabled=False),
                b3_2hit=b3_in,
                b3_1hit=tbl.B3ChannelInput(enabled=False),
                b4=b4_in,
                b5=b5_in,
            ),
            run_zero_genie=True,
        )

    # (1) Pure-muon CR-LowPz stochastic uncorrelated floor only (B1 + B4 + B5, excluding correlated B3_2hit)
    res_lowpz_b1_nom = _eval_joint(b1_lowpz_4p0_nom, tbl.B3ChannelInput(enabled=False))
    res_lowpz_b1_syst = _eval_joint(b1_lowpz_4p0_syst, tbl.B3ChannelInput(enabled=False))
    res_lowpz_b1_dt10_nom = _eval_joint(b1_lowpz_4p0_dt10_nom, tbl.B3ChannelInput(enabled=False))
    res_lowpz_b1_dt10_syst = _eval_joint(b1_lowpz_4p0_dt10_syst, tbl.B3ChannelInput(enabled=False))

    # (2) Conservative zero-B1-subtraction WP_ZeroMuon joint bound in CR-Geom (B3_2hit[CR-Geom] + B4 + B5;
    #     b1 disabled so CR-LowPz B1 is NEVER illegally subtracted from CR-Geom n_cr_obs)
    res_crgeom_b3_only = _eval_joint(tbl.B1Input(enabled=False), b3_crgeom_wp)

    # (3) Joint CR-LowPz direct 2-hit (>3.5 ns, unfiltered w<19.5 all Q) + B4 + B5 conservative upper envelope
    res_lowpz_direct_2hit_nom = _eval_joint(tbl.B1Input(enabled=False), b3_lowpz_gt3p5_nom)
    res_lowpz_direct_2hit_syst = _eval_joint(tbl.B1Input(enabled=False), b3_lowpz_gt3p5_syst)
    res_lowpz_direct_2hit_dt10_syst = _eval_joint(tbl.B1Input(enabled=False), b3_lowpz_gt3p5_dt10_syst)

    # (4) Standalone direct CR-LowPz 2-hit >3.5 ns profile-Poisson upper envelope (B1+B3 only, without B4/B5)
    direct_lp_gt3p5_nom = tbl.profile_poisson_excess_limit(
        n_obs=n_lp_gt3p5_all,
        mu_bg=0.0,
        transfer=sr_over_lp,
        sigma_ln_transfer=0.15,
        cl=0.90,
    )
    direct_lp_gt3p5_syst = tbl.profile_poisson_excess_limit(
        n_obs=n_lp_gt3p5_all,
        mu_bg=0.0,
        transfer=sr_over_lp,
        sigma_ln_transfer=math.hypot(0.15, sig_ln_pz_2hit),
        cl=0.90,
    )
    direct_lp_gt3p5_dt10_syst = tbl.profile_poisson_excess_limit(
        n_obs=n_lp_gt3p5_dt10_all,
        mu_bg=0.0,
        transfer=sr_over_lp,
        sigma_ln_transfer=math.hypot(0.15, float(pz_syst_gt3p5_dt10["sigma_ln_pz_scaling"])),
        cl=0.90,
    )

    # Measured Q<150 + w<10 + t in (4,18) cut-suppression diagnostics in CR-Geom & GENIE signal
    d_cg_unfilt = float(dw.get("data_cr_geom_unfilt_gt3p5_2hit", 0.0))
    d_cg_wp = float(dw.get("data_cr_geom_wp_2hit", 0.0))
    d_cg_wp_dt10 = float(dw.get("data_cr_geom_wp_2hit_dt10", 0.0))
    g_sig_wp = float(gw.get("genie_sr_sig_wp_2hit_w", 0.0))
    g_sig_wp_dt10 = float(gw.get("genie_sr_sig_wp_2hit_dt10_w", 0.0))

    return {
        "blinding_policy": "v2.0-stage219-strict (read-only CR-LowPz & CR-Geom/EdgeVN; zero Data SR-ZoneB access)",
        "wp_definition": {
            "name": "WP_ZeroMuon",
            "strategy": "S1_2hit_only",
            "allow_2hit": True,
            "allow_1hit": False,
            "t2_ns": 4.0,
            "t_max_ns": 18.0,
            "wmax_ns": 10.0,
            "q2hit_max_pC": 150.0,
            "rvn_max_mm": 120.0,
            "abs_t0_down_max_ns": 2.5,
        },
        "exposure_and_normalization": {
            "n_sr_prompt_2hit_dt1p0": int(round(n_sr_prompt)),
            "n_geom_prompt_2hit_dt1p0": int(round(n_gm_prompt)),
            "n_lowpz_2hit_prompt_all": int(round(n_lp_prompt_all)),
            "n_lowpz_downok_all": int(round(n_lp_downok_all)),
            "transfer_sr_over_crgeom": sr_over_gm,
            "transfer_sr_over_lowpz": sr_over_lp,
            "c_t0_nom": c_t0_nom,
            "stochastic_dt10_overlap_frac_4p0_18p0": f_dt10_stoch,
            "sr_zonea_active_data": int(round(sr_za_active)),
            "genie_sr_zonea": float(gw.get("genie_sr_za_w", 0.0)),
            "genie_sr_signal_s0": float(gw.get("genie_sr_sig_s0_w", 0.0)),
            "genie_sr_signal_wp_zeromuon": g_sig_wp,
            "genie_sr_signal_wp_zeromuon_dt10cut": g_sig_wp_dt10,
            "genie_sr_signal_dt10_survival_frac": _ratio_or_none(g_sig_wp_dt10, g_sig_wp),
        },
        "cr_lowpz_single_layer_hist_counts": {
            "window_4p0_18p0_no_dt10cut": sl_4p0,
            "window_3p5_18p0_no_dt10cut": sl_3p5,
        },
        "cr_lowpz_dt10cut_simultaneous_hist_counts_4p0_18p0": {
            "note": "Diagnostic only: h_lowpz_dt{0,1}_dt10cut already requires |dt1-dt0|<2.5 ns (2-hit simultaneous tail); NEVER passed to B1Input.",
            "counts": sl_4p0_dt10,
        },
        "momentum_scaling_systematic": {
            "two_hit_gt1p5": pz_syst_gt1p5,
            "two_hit_gt3p5": pz_syst_gt3p5,
            "two_hit_gt3p5_dt10cut": pz_syst_gt3p5_dt10,
            "single_layer_4p0_18p0": pz_syst_single_4p0,
            "adopted_sigma_ln_pz_2hit": round(sig_ln_pz_2hit, 5),
        },
        "evaluation_scope_notes": {
            "cr_lowpz_b1_plus_b4_b5_*": (
                "Unfiltered (w<19.5 ns, all Q>=30 pC) stochastic uncorrelated floor only "
                "(B1 + B4 + B5, excluding correlated B3_2hit); uses c_t0_nom=1.25 and uncut sl_4p0 "
                "(scaled by exact 2D overlap f_dt10_stoch for dt10cut)."
            ),
            "wp_zeromuon_crgeom_b3_plus_b4_b5": (
                "Conservative zero-B1-subtraction joint (B1+B3)[CR-Geom WP_ZeroMuon] + B4 + B5 "
                "(b1 disabled; zero cross-CR subtraction and zero double-counting)."
            ),
            "cr_lowpz_direct_2hit_gt3p5_plus_b4_b5_*": (
                "Strictly conservative unfiltered (w<19.5 ns, all Q>=30 pC) CR-LowPz direct 2-hit "
                "upper envelope (B3_2hit[CR-LowPz] + B4 + B5, b1 disabled)."
            ),
        },
        "evaluations": {
            "cr_lowpz_b1_plus_b4_b5_nominal": res_lowpz_b1_nom,
            "cr_lowpz_b1_plus_b4_b5_with_pz_syst": res_lowpz_b1_syst,
            "cr_lowpz_b1_dt10cut_plus_b4_b5_nominal": res_lowpz_b1_dt10_nom,
            "cr_lowpz_b1_dt10cut_plus_b4_b5_with_pz_syst": res_lowpz_b1_dt10_syst,
            "wp_zeromuon_crgeom_b3_plus_b4_b5": res_crgeom_b3_only,
            "cr_lowpz_direct_2hit_gt3p5_plus_b4_b5_nominal": res_lowpz_direct_2hit_nom,
            "cr_lowpz_direct_2hit_gt3p5_plus_b4_b5_with_pz_syst": res_lowpz_direct_2hit_syst,
            "cr_lowpz_direct_2hit_gt3p5_dt10cut_plus_b4_b5_with_pz_syst": res_lowpz_direct_2hit_dt10_syst,
        },
        "direct_cr_lowpz_unfiltered_gt3p5_upper_envelope": {
            "note": "Raw CR-LowPz 2-hit >3.5 ns uses w<19.5 ns & all Q>=30 pC (no Q<150/w<10/t<18 cuts); strictly conservative envelope.",
            "n_lowpz_gt3p5_all": int(round(n_lp_gt3p5_all)),
            "n_lowpz_gt3p5_dt10cut_all": int(round(n_lp_gt3p5_dt10_all)),
            "nominal_90cl": direct_lp_gt3p5_nom,
            "with_pz_syst_90cl": direct_lp_gt3p5_syst,
            "with_dt10cut_and_pz_syst_90cl": direct_lp_gt3p5_dt10_syst,
        },
        "auxiliary_cut_suppression_diagnostics": {
            "data_cr_geom_unfilt_gt3p5_2hit": int(round(d_cg_unfilt)),
            "data_cr_geom_wp_zeromuon_2hit": int(round(d_cg_wp)),
            "data_cr_geom_wp_zeromuon_2hit_dt10cut": int(round(d_cg_wp_dt10)),
            "data_cr_geom_wp_over_unfilt_ratio": _ratio_or_none(d_cg_wp, d_cg_unfilt),
            "fluka_sr_wp_zeromuon_2hit_raw_entries": int(round(fw.get("fluka_sr_wp_2hit", 0.0))),
            "fluka_cr_geom_wp_zeromuon_2hit_raw_entries": int(round(fw.get("fluka_cr_geom_wp_2hit", 0.0))),
            "fluka_cr_geom_unfilt_gt3p5_2hit_raw_entries": int(round(fw.get("fluka_cr_geom_unfilt_gt3p5_2hit", 0.0))),
        },
    }


def _discover_t4_mode_files(eos_base: str | None, override_glob: str | None, mode: str) -> list[str]:
    if override_glob:
        return _resolve_root_files(override_glob)
    if not eos_base:
        return []
    sub = Path(eos_base) / mode
    files = _resolve_root_files(str(sub / f"{mode}_*.root"))
    if not files:
        files = _resolve_root_files(str(sub))
    return files


def run_t4_extras(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = Path(args.manifest)
    genie_w_map, lumi_geom = _load_genie_weight_map(manifest_path)

    data_files = _discover_t4_mode_files(args.eos_base, args.data_glob, "data")
    fluka_files = _discover_t4_mode_files(args.eos_base, args.fluka_glob, "fluka")
    genie_files = _discover_t4_mode_files(args.eos_base, args.genie_glob, "genie")
    cosmic_files = _discover_t4_mode_files(args.eos_base, args.cosmic_glob, "cosmic")

    if not any((data_files, fluka_files, genie_files, cosmic_files)):
        raise RuntimeError("t4-extras: no input T4 ROOT shards found via --eos-base or --*-glob")

    print(
        f"[t4-extras] Loading T4 shards: data={len(data_files)}, fluka={len(fluka_files)}, "
        f"genie={len(genie_files)}, cosmic={len(cosmic_files)} (workers={args.workers})",
        flush=True,
    )

    data_m = _merge_t4_mode("data", _map_parallel(_reduce_t4_shard, [(f, "data", genie_w_map) for f in data_files], args.workers, chunksize=8))
    fluka_m = _merge_t4_mode("fluka", _map_parallel(_reduce_t4_shard, [(f, "fluka", genie_w_map) for f in fluka_files], args.workers, chunksize=4))
    genie_m = _merge_t4_mode("genie", _map_parallel(_reduce_t4_shard, [(f, "genie", genie_w_map) for f in genie_files], args.workers, chunksize=2))
    cosmic_m = _merge_t4_mode("cosmic", _map_parallel(_reduce_t4_shard, [(f, "cosmic", genie_w_map) for f in cosmic_files], args.workers, chunksize=1))

    assert data_m["n_leaked"] == 0, f"BLINDING VIOLATION in T4 Data: leaked={data_m['n_leaked']}"

    # 1. t4_bug1_posttrim_recovery.tsv (overall per sample + per Data period)
    bug1_rows: list[dict[str, Any]] = []

    def _pack_bug1_row(sample: str, period: str, n_files: int, n_runs: int, n_leaked: int, sdict: dict[str, int]) -> dict[str, Any]:
        pre = int(sdict["n_sr_pretrim_unwrap_anom"])
        post = int(sdict["n_sr_posttrim_unwrap_anom"])
        rec = pre - post
        frac = (100.0 * rec / pre) if pre > 0 else 0.0
        return {
            "sample": sample,
            "period": period,
            "n_files": n_files,
            "n_active_runs": n_runs,
            "n_leaked": n_leaked,
            "n_sr_pretrim_unwrap_anom": pre,
            "n_sr_posttrim_unwrap_anom": post,
            "n_bug1_recovered": rec,
            "recovery_frac_of_pretrim_pct": f"{frac:.2f}",
            "n_sr_prompt_2hit_dt1p5": int(sdict["n_sr_prompt_2hit_dt1p5"]),
            "n_blinded_redacted": int(sdict["n_blinded"]),
        }

    if data_m["n_files"] > 0:
        bug1_rows.append(_pack_bug1_row("data_all", "Run3_All", data_m["n_files"], data_m["n_active_runs"], data_m["n_leaked"], data_m["tot_sums"]))
        for per in PERIODS:
            if per in data_m["per_sums"]:
                bug1_rows.append(
                    _pack_bug1_row(
                        "data_period",
                        per,
                        data_m["per_n_files"].get(per, 0),
                        data_m["per_n_active_runs"].get(per, 0),
                        0,
                        data_m["per_sums"][per],
                    )
                )
    for sm, sname in ((fluka_m, "fluka"), (genie_m, "genie"), (cosmic_m, "cosmic")):
        if sm["n_files"] > 0:
            bug1_rows.append(_pack_bug1_row(sname, "all", sm["n_files"], sm["n_active_runs"], sm["n_leaked"], sm["tot_sums"]))
    _write_tsv(out_dir / "t4_bug1_posttrim_recovery.tsv", bug1_rows)

    # 2. t4_bug6_phasefree_cosmic.tsv
    ds = data_m["tot_sums"]
    cs = cosmic_m["tot_sums"]

    def _fmt_gain(num: int, den: int) -> str:
        if den > 0:
            return f"{num / den:.4f}"
        return "inf" if num > 0 else "0.0000"

    bug6_rows: list[dict[str, Any]] = [
        {
            "sample": "Data_NonColl_B1",
            "n_downtrk": int(ds["n_noncoll_b1_downtrk"]),
            "n_downok_nom": int(ds["n_noncoll_b1_downok_nom"]),
            "n_downok_phasefree": int(ds["n_noncoll_b1_downok_phasefree"]),
            "downok_gain_ratio": _fmt_gain(ds["n_noncoll_b1_downok_phasefree"], ds["n_noncoll_b1_downok_nom"]),
            "n_zoneb_delayed_nom": -1,
            "n_zoneb_delayed_phasefree": -1,
            "zoneb_gain_ratio": "",
        },
        {
            "sample": "Data_NonColl_Unpaired",
            "n_downtrk": int(ds["n_noncoll_unp_downtrk"]),
            "n_downok_nom": int(ds["n_noncoll_unp_downok_nom"]),
            "n_downok_phasefree": int(ds["n_noncoll_unp_downok_phasefree"]),
            "downok_gain_ratio": _fmt_gain(ds["n_noncoll_unp_downok_phasefree"], ds["n_noncoll_unp_downok_nom"]),
            "n_zoneb_delayed_nom": -1,
            "n_zoneb_delayed_phasefree": -1,
            "zoneb_gain_ratio": "",
        },
        {
            "sample": "Data_NonColl_Empty",
            "n_downtrk": int(ds["n_noncoll_empty_downtrk"]),
            "n_downok_nom": int(ds["n_noncoll_empty_downok_nom"]),
            "n_downok_phasefree": int(ds["n_noncoll_empty_downok_phasefree"]),
            "downok_gain_ratio": _fmt_gain(ds["n_noncoll_empty_downok_phasefree"], ds["n_noncoll_empty_downok_nom"]),
            "n_zoneb_delayed_nom": int(ds["n_noncoll_empty_zoneb_delayed_nom"]),
            "n_zoneb_delayed_phasefree": int(ds["n_noncoll_empty_zoneb_delayed_phasefree"]),
            "zoneb_gain_ratio": _fmt_gain(ds["n_noncoll_empty_zoneb_delayed_phasefree"], ds["n_noncoll_empty_zoneb_delayed_nom"]),
        },
        {
            "sample": "Cosmic_2024_cos",
            "n_downtrk": int(cs["n_cosmic_downtrk"]),
            "n_downok_nom": int(cs["n_cosmic_downok_nom"]),
            "n_downok_phasefree": int(cs["n_cosmic_downok_phasefree"]),
            "downok_gain_ratio": _fmt_gain(cs["n_cosmic_downok_phasefree"], cs["n_cosmic_downok_nom"]),
            "n_zoneb_delayed_nom": int(cs["n_cosmic_zoneb_delayed_nom"]),
            "n_zoneb_delayed_phasefree": int(cs["n_cosmic_zoneb_delayed_phasefree"]),
            "zoneb_gain_ratio": _fmt_gain(cs["n_cosmic_zoneb_delayed_phasefree"], cs["n_cosmic_zoneb_delayed_nom"]),
        },
    ]
    _write_tsv(out_dir / "t4_bug6_phasefree_cosmic.tsv", bug6_rows)

    # 3. t4_cr_lowpz_scaling.tsv (3 pz bins + all, Data vs FLUKA, survival & rejection of |dt10|<2.5 ns)
    lowpz_rows: list[dict[str, Any]] = []
    for pbin in LOWPZ_BINS_WITH_ALL:
        for sm, sname in ((data_m, "data"), (fluka_m, "fluka")):
            if sm["n_files"] == 0:
                continue
            ts = sm["tot_sums"]
            if pbin == "all":
                n_all = sum(ts[f"n_lowpz_all_{b}"] for b in LOWPZ_BINS)
                n_dok = sum(ts[f"n_lowpz_downok_{b}"] for b in LOWPZ_BINS)
                n_2hp = sum(ts[f"n_lowpz_2hit_prompt_{b}"] for b in LOWPZ_BINS)
                n_15 = sum(ts[f"n_lowpz_tail_gt1p5_{b}"] for b in LOWPZ_BINS)
                n_35 = sum(ts[f"n_lowpz_tail_gt3p5_{b}"] for b in LOWPZ_BINS)
                n_35_dt = sum(ts[f"n_lowpz_tail_gt3p5_dt10cut_{b}"] for b in LOWPZ_BINS)
            else:
                n_all = ts[f"n_lowpz_all_{pbin}"]
                n_dok = ts[f"n_lowpz_downok_{pbin}"]
                n_2hp = ts[f"n_lowpz_2hit_prompt_{pbin}"]
                n_15 = ts[f"n_lowpz_tail_gt1p5_{pbin}"]
                n_35 = ts[f"n_lowpz_tail_gt3p5_{pbin}"]
                n_35_dt = ts[f"n_lowpz_tail_gt3p5_dt10cut_{pbin}"]
            r15, se15 = _binom_rate_se_pct(n_15, n_dok)
            r35, se35 = _binom_rate_se_pct(n_35, n_dok)
            r35_dt, se35_dt = _binom_rate_se_pct(n_35_dt, n_dok)
            surv_pct = (100.0 * n_35_dt / n_35) if n_35 > 0 else 0.0
            rej_pct = (100.0 - surv_pct) if n_35 > 0 else 0.0
            cp_lo90, cp_hi90 = tbl.clopper_pearson_interval(int(n_35_dt), int(n_35), cl=0.90) if n_35 > 0 else (0.0, 1.0)
            lowpz_rows.append({
                "pz_bin_gev": pbin,
                "sample": sname,
                "n_all": int(n_all),
                "n_downok": int(n_dok),
                "n_2hit_prompt": int(n_2hp),
                "n_tail_gt1p5": int(n_15),
                "rate_gt1p5_pct": f"{r15:.5f}",
                "se_gt1p5_pct": f"{se15:.5f}",
                "n_tail_gt3p5": int(n_35),
                "rate_gt3p5_pct": f"{r35:.5f}",
                "se_gt3p5_pct": f"{se35:.5f}",
                "n_tail_gt3p5_dt10cut": int(n_35_dt),
                "rate_gt3p5_dt10cut_pct": f"{r35_dt:.5f}",
                "se_gt3p5_dt10cut_pct": f"{se35_dt:.5f}",
                "dt10_survival_frac_pct": f"{surv_pct:.2f}",
                "dt10_rejection_frac_pct": f"{rej_pct:.2f}",
                "dt10_survival_cp90_lo_pct": f"{100.0 * cp_lo90:.2f}",
                "dt10_survival_cp90_hi_pct": f"{100.0 * cp_hi90:.2f}",
            })
    _write_tsv(out_dir / "t4_cr_lowpz_scaling.tsv", lowpz_rows)

    # 4. t4_station_status_parity.tsv (unbiased counts_lowpz vs counts_sr across Data & FLUKA)
    st_parity_rows: list[dict[str, Any]] = []
    for region_tag, d_mat, f_mat, g_mat in (
        ("lowpz_unbiased", data_m["station_lowpz"], fluka_m["station_lowpz"], genie_m["station_lowpz"]),
        ("kin_sr", data_m["station_sr"], fluka_m["station_sr"], genie_m["station_sr"]),
    ):
        for si, st_name in enumerate(STATIONS):
            dtot = float(np.sum(d_mat[si]))
            ftot = float(np.sum(f_mat[si]))
            gtot = float(np.sum(g_mat[si]))
            row: dict[str, Any] = {
                "region_scope": region_tag,
                "station": st_name,
                "data_total": int(round(dtot)),
                "fluka_total": int(round(ftot)),
                "genie_total": int(round(gtot)),
            }
            for bi, bname in enumerate(STATUS_BUCKETS):
                row[f"data_{bname}_pct"] = f"{(100.0 * d_mat[si, bi] / dtot) if dtot > 0 else 0.0:.4f}"
                row[f"fluka_{bname}_pct"] = f"{(100.0 * f_mat[si, bi] / ftot) if ftot > 0 else 0.0:.4f}"
                row[f"genie_{bname}_pct"] = f"{(100.0 * g_mat[si, bi] / gtot) if gtot > 0 else 0.0:.4f}"
            st_parity_rows.append(row)
    _write_tsv(out_dir / "t4_station_status_parity.tsv", st_parity_rows)

    # 5. t4_cone_vs_point_summary.tsv (from t4_tail_events across Data CRs, FLUKA, GENIE, Cosmic)
    cone_rows: list[dict[str, Any]] = []
    all_cone_accs: dict[str, dict[str, Any]] = {}
    for sm in (data_m, fluka_m, genie_m, cosmic_m):
        for k_sc, acc in sm["cone_accs"].items():
            dst_acc = all_cone_accs.setdefault(k_sc, _empty_cone_acc())
            _merge_cone_acc(dst_acc, acc)

    for key_sc in sorted(all_cone_accs.keys()):
        acc = all_cone_accs[key_sc]
        scope_lbl, subset_lbl = key_sc.split("::", 1)
        nv = int(acc["n_valid_both"])
        nz = int(acc["n_z_pos_both"])
        med_ratio = _hist_median(acc["ratio_hist_gt9"], CONE_RATIO_EDGES)
        cone_rows.append({
            "scope": scope_lbl,
            "subset": subset_lbl,
            "n_valid_both": nv,
            "n_pos_point": int(acc["n_pos_point"]),
            "n_pos_cone": int(acc["n_pos_cone"]),
            "mean_dchi2_point": f"{(acc['sum_dchi2_point'] / nv) if nv > 0 else 0.0:.4f}",
            "mean_dchi2_cone": f"{(acc['sum_dchi2_cone'] / nv) if nv > 0 else 0.0:.4f}",
            "mean_diff_cone_minus_point": f"{(acc['sum_diff_dchi2'] / nv) if nv > 0 else 0.0:.4f}",
            "mean_abs_diff_dchi2": f"{(acc['sum_abs_diff_dchi2'] / nv) if nv > 0 else 0.0:.4f}",
            "median_ratio_cone_over_point_gt9": f"{med_ratio:.4f}" if med_ratio is not None else "",
            "n_point_gt9": int(acc["n_point_gt9"]),
            "n_cone_gt9": int(acc["n_cone_gt9"]),
            "n_point_gt16": int(acc["n_point_gt16"]),
            "n_cone_gt16": int(acc["n_cone_gt16"]),
            "n_point_gt25": int(acc["n_point_gt25"]),
            "n_cone_gt25": int(acc["n_cone_gt25"]),
            "frac_cone_gt25_given_point_gt25_pct": (
                f"{100.0 * acc['n_both_gt25'] / acc['n_point_gt25']:.2f}" if acc["n_point_gt25"] > 0 else "0.00"
            ),
            "n_z_pos_both": nz,
            "mean_z_point_pos": f"{(acc['sum_z_point'] / nz) if nz > 0 else 0.0:.4f}",
            "mean_z_cone_pos": f"{(acc['sum_z_cone'] / nz) if nz > 0 else 0.0:.4f}",
            "mean_dz_cone_minus_point": f"{(acc['sum_dz'] / nz) if nz > 0 else 0.0:.4f}",
            "mean_abs_dz": f"{(acc['sum_abs_dz'] / nz) if nz > 0 else 0.0:.4f}",
            "n_z_point_gt3": int(acc["n_z_point_gt3"]),
            "n_z_cone_gt3": int(acc["n_z_cone_gt3"]),
            "n_z_point_gt5": int(acc["n_z_point_gt5"]),
            "n_z_cone_gt5": int(acc["n_z_cone_gt5"]),
        })
    _write_tsv(out_dir / "t4_cone_vs_point_summary.tsv", cone_rows)

    # 6. t4_cr_lowpz_wp_zeromuon.json (read-only frozen timing_bkg_likelihood.py)
    wp_zm_json = _evaluate_cr_lowpz_wp_zeromuon(data_m, fluka_m, genie_m)
    _write_json(out_dir / "t4_cr_lowpz_wp_zeromuon.json", wp_zm_json)

    # 7. t4_extras_summary.json
    summary = {
        "blinding_leaked_data": int(data_m["n_leaked"]),
        "n_files": {
            "data": data_m["n_files"],
            "fluka": fluka_m["n_files"],
            "genie": genie_m["n_files"],
            "cosmic": cosmic_m["n_files"],
        },
        "n_active_runs": {
            "data": data_m["n_active_runs"],
            "fluka": fluka_m["n_active_runs"],
            "genie": genie_m["n_active_runs"],
            "cosmic": cosmic_m["n_active_runs"],
        },
        "dead_vetonu_runs_excluded": data_m["dead_runs_excluded"],
        "lumi_geom_fb": lumi_geom,
        "bug1_posttrim_recovery": bug1_rows,
        "bug6_phasefree_cosmic": bug6_rows,
        "cosmic_extra_counts": {
            "n_cosmic_long_trk": int(cs["n_cosmic_long_trk"]),
            "n_cosmic_downscint_trk20": int(cs["n_cosmic_downscint_trk20"]),
            "n_cosmic_downtrk": int(cs["n_cosmic_downtrk"]),
        },
        "cr_lowpz_scaling": lowpz_rows,
        "cone_vs_point_summary": cone_rows,
        "wp_zeromuon_headline": {
            "cr_lowpz_b1_floor_b4_b5_nom_UL90": wp_zm_json["evaluations"]["cr_lowpz_b1_plus_b4_b5_nominal"]["B_tot_UL90"],
            "cr_lowpz_b1_floor_b4_b5_syst_UL90": wp_zm_json["evaluations"]["cr_lowpz_b1_plus_b4_b5_with_pz_syst"]["B_tot_UL90"],
            "cr_lowpz_b1_floor_dt10_b4_b5_syst_UL90": wp_zm_json["evaluations"]["cr_lowpz_b1_dt10cut_plus_b4_b5_with_pz_syst"]["B_tot_UL90"],
            "wp_zeromuon_crgeom_b3_b4_b5_UL90": wp_zm_json["evaluations"]["wp_zeromuon_crgeom_b3_plus_b4_b5"]["B_tot_UL90"],
            "cr_lowpz_direct_2hit_gt3p5_b4_b5_nom_UL90": wp_zm_json["evaluations"]["cr_lowpz_direct_2hit_gt3p5_plus_b4_b5_nominal"]["B_tot_UL90"],
            "cr_lowpz_direct_2hit_gt3p5_b4_b5_syst_UL90": wp_zm_json["evaluations"]["cr_lowpz_direct_2hit_gt3p5_plus_b4_b5_with_pz_syst"]["B_tot_UL90"],
            "cr_lowpz_direct_2hit_gt3p5_dt10_b4_b5_syst_UL90": wp_zm_json["evaluations"]["cr_lowpz_direct_2hit_gt3p5_dt10cut_plus_b4_b5_with_pz_syst"]["B_tot_UL90"],
            "stochastic_dt10_overlap_frac_4p0_18p0": wp_zm_json["exposure_and_normalization"]["stochastic_dt10_overlap_frac_4p0_18p0"],
            "adopted_sigma_ln_pz_2hit": wp_zm_json["momentum_scaling_systematic"]["adopted_sigma_ln_pz_2hit"],
        },
        "wall_time_s": round(time.perf_counter() - t0, 3),
    }
    _write_json(out_dir / "t4_extras_summary.json", summary)

    print(
        f"[t4-extras] Completed in {time.perf_counter() - t0:.2f}s -> {out_dir} "
        f"(active_data_runs={data_m['n_active_runs']}, blinding_leaked_data={data_m['n_leaked']})",
        flush=True,
    )


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stage 221 read-only timing extras post-processor (t2-extras & t4-extras)"
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_t2 = sub.add_parser("t2-extras", help="Aggregate T2 emulator, CR-LowPz, status parity, and Timing rescue diagnostics")
    p_t2.add_argument("--data-glob", "--data-dir", dest="data_glob", default="", help="Data closure ROOT shard dir or glob")
    p_t2.add_argument("--fluka-s219-glob", "--fluka-s219-dir", dest="fluka_s219_glob", default="", help="Stage 219 FLUKA closure dir or glob")
    p_t2.add_argument("--fluka-final-glob", "--fluka-final-dir", dest="fluka_final_glob", default="", help="Stage 221 FLUKA closure dir or glob")
    p_t2.add_argument("--out-dir", required=True, help="Output directory for TSV/JSON summaries")
    p_t2.add_argument("--workers", type=int, default=1, help="Parallel worker count (default: 1 for interactive lxplus safety)")

    p_t4 = sub.add_parser("t4-extras", help="Aggregate T4 BUG-1, BUG-6, CR-LowPz, station status, cone-vs-point, and WP_ZeroMuon")
    p_t4.add_argument("--eos-base", default="", help="Base directory containing data/, fluka/, genie/, cosmic/ T4 shards")
    p_t4.add_argument("--data-glob", default="", help="Optional explicit Data T4 shard dir or glob override")
    p_t4.add_argument("--fluka-glob", default="", help="Optional explicit FLUKA T4 shard dir or glob override")
    p_t4.add_argument("--genie-glob", default="", help="Optional explicit GENIE T4 shard dir or glob override")
    p_t4.add_argument("--cosmic-glob", default="", help="Optional explicit Cosmic T4 shard dir or glob override")
    p_t4.add_argument("--manifest", default=str(DEFAULT_MANIFEST), help="Run 3 timing manifest JSON path")
    p_t4.add_argument("--out-dir", required=True, help="Output directory for TSV/JSON summaries")
    p_t4.add_argument("--workers", type=int, default=1, help="Parallel worker count (default: 1 for interactive lxplus safety)")

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be >= 1")
    if args.subcommand == "t2-extras":
        run_t2_extras(args)
    elif args.subcommand == "t4-extras":
        run_t4_extras(args)
    else:
        parser.error(f"Unknown subcommand: {args.subcommand}")


if __name__ == "__main__":
    main()
