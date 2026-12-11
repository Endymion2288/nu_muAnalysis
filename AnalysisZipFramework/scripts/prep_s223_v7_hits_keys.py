#!/usr/bin/env python3
"""
Stage 223 WP-BS Part 1 — V7 GENIE Kin-SR Key Extractor & 55-Run HITS Manifest Builder.

Reads ONLY the required scalar/array branches of the Run-3 Physics Vault V7 GENIE files
(`ntuples/run3_physics_vault_v1/genie/genie_0000..0009_vault_genie.root`, tree `vault_v7_genie_mc`),
verifies HITS-present GENIE runs on EOS by mapping each run's manifest `/bck/<tag>` directly to
`/sim/<tag>/*-HITS.root`, applies exact `genie_class == 1` + exact
`TimingBlinding::isKinematicSignalRegion` (matching `TimingBlindingGuard.h` and
`t3_genie_hits_scanner.cxx`), and writes:
  1. Compact sorted per-run `keys_<run>.root` (TTree `keys`, ZLIB-4 compressed for universal
     ROOT 6.28 / 6.38 / 6.40 compatibility), sorted by `(subfile, hits_entry, eventID)` so
     `bs_hits_xy_extractor` opens each EOS HITS file strictly once.
  2. `manifest_55runs.json` listing exact HITS file paths per `(run, subfile)` and per-run
     Kin-SR event / subfile counts for HTCondor packing.

Strictly single-core (`OMP_NUM_THREADS=1`), read-only on EOS inputs, zero Data touched.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import glob
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import uproot

REPO_DIR = Path("/eos/home-x/xcheng/FASER/nu_muAnalysis")
DEFAULT_V7_DIR = REPO_DIR / "ntuples/run3_physics_vault_v1/genie"
DEFAULT_MANIFEST = REPO_DIR / "AnalysisZipFramework/config/timing_calib/run3_timing_manifest.json"
DEFAULT_OUT_DIR = Path.home() / "condor/nu_muAnalysis/stage223_study/bs_hits/run_keys"
EOS_GENIE_SIM_ROOT = Path("/eos/experiment/fasernu-data0/faser/sim/mc24/genie")

# Branches read from vault_v7_genie_mc (explicit minimal subset; avoids reading x_ml[62] etc.)
V7_READ_BRANCHES = [
    "run",
    "eventID",
    "long_tracks",
    "vault_flags",
    "lead_pz0_gev",
    "lead_charge",
    "lead_n_layers",
    "lead_ndof",
    "lead_chi2_ndf",
    "lead_r_max",
    "lead_theta_mrad",
    "valid_pos_mask",
    "trk_x",
    "trk_y",
    "v20_charge",
    "v21_charge",
    "tim_bot_charge",
    "tim_top_charge",
    "ps0_charge",
    "ps1_charge",
    "vn0_red_q_in",
    "vn1_red_q_in",
    "pmt_status",
    "pmt_loc",
    "pmt_q_raw",
    "pmt_width",
    "genie_class",
    "in_lead_block",
    "truth_E_gev",
    "truth_y_inel",
    "truth_x_mm",
    "truth_y_mm",
    "truth_z_mm",
]


def parse_bck_tag_from_glob(glob_pattern: str, run: int) -> str:
    """Extract exact <bck_tag> immediately following '/bck/' in manifest glob."""
    marker = "/bck/"
    idx = glob_pattern.find(marker)
    if idx < 0:
        raise ValueError(f"GENIE run {run}: cannot find '/bck/' token in manifest glob '{glob_pattern}'")
    tail = glob_pattern[idx + len(marker) :]
    tag = tail.split("/", 1)[0].strip()
    if not tag:
        raise ValueError(f"GENIE run {run}: empty tag after '/bck/' in manifest glob '{glob_pattern}'")
    return tag


def parse_hits_subfile_id(filename: str, run_str: str) -> int | None:
    """Parse 5-digit subfile index from `...-<run>-<subfile>-<tag>-HITS.root`."""
    if not filename.endswith("-HITS.root"):
        return None
    toks = filename.split("-")
    for i in range(len(toks) - 2):
        if toks[i] == run_str and toks[i + 1].isdigit():
            return int(toks[i + 1])
    return None


def discover_hits_runs(
    manifest_path: Path,
    pilot_runs: set[int] | None = None,
) -> tuple[dict[int, dict[str, Any]], list[int], int]:
    """Scan EOS `/sim/<bck_tag>/*-HITS.root` for every manifest GENIE run.

    Returns:
      - hits_runs: dict[run -> metadata + subfile_map] for runs with >= 1 HITS file on disk
      - missing_runs: sorted list of manifest runs with 0 HITS files
      - n_manifest_runs: total GENIE runs in manifest (filtered by pilot_runs if set)
    """
    manifest = json.loads(manifest_path.read_text())
    genie_runs = manifest.get("genie_mc_runs", {})
    if not genie_runs:
        raise RuntimeError(f"No 'genie_mc_runs' section found in {manifest_path}")

    hits_runs: dict[int, dict[str, Any]] = {}
    missing_runs: list[int] = []
    n_manifest_runs = 0

    for run_str, robj in sorted(genie_runs.items(), key=lambda kv: int(kv[0])):
        run = int(run_str)
        if pilot_runs is not None and run not in pilot_runs:
            continue
        n_manifest_runs += 1

        glob_str = str(robj["glob"])
        sim_tag = parse_bck_tag_from_glob(glob_str, run)
        hits_dir = EOS_GENIE_SIM_ROOT / run_str / "sim" / sim_tag
        subfile_map: dict[int, str] = {}
        if hits_dir.is_dir():
            for entry in os.scandir(hits_dir):
                if not entry.is_file():
                    continue
                sub_id = parse_hits_subfile_id(entry.name, run_str)
                if sub_id is None:
                    continue
                if sub_id in subfile_map:
                    raise RuntimeError(
                        f"Duplicate HITS subfile {sub_id} for run {run} in {hits_dir}: "
                        f"{subfile_map[sub_id]} vs {entry.path}"
                    )
                subfile_map[sub_id] = entry.path

        if not subfile_map:
            missing_runs.append(run)
            continue

        is_calonu = bool(robj.get("is_calonu", (200137 <= run <= 200147) or (200172 <= run <= 200183)))
        hits_runs[run] = {
            "run": run,
            "sim_tag": sim_tag,
            "is_calonu": is_calonu,
            "hits_dir": str(hits_dir),
            "subfiles": {sub: subfile_map[sub] for sub in sorted(subfile_map)},
        }

    return hits_runs, sorted(missing_runs), n_manifest_runs


def evaluate_kinematic_sr_mask(arrays: dict[str, np.ndarray], calonu_runs: set[int]) -> np.ndarray:
    """Exact vectorized equivalent of `genie_class == 1` + `TimingBlinding::isKinematicSignalRegion`.

    Matches `TimingBlindingGuard.h:55-89` and `t3_genie_hits_scanner.cxx:1667-1761` verbatim:
      - CaloNu PMT z-veto guard: `!(is_calonu && -2928 <= truth_z_mm <= -2812)`
      - `genie_class == 1` (fiducial nu_mu CC: |nu_pdg|==14, CC, Box|Lead, r<100 mm, pz>100 GeV)
      - `eventID >= 0`
      - `long_tracks > 0`
      - `v20_charge > 40 && v21_charge > 40` (finite)
      - `hitsTiming` using `trk_y[:, 3]` (`valid_pos_mask & (1<<3)`) and `tim_top_charge`/`tim_bot_charge`
      - `ps0_charge > 2.5 && ps1_charge > 2.5` (finite)
      - `lead_pz0_gev > 100.0`, `lead_n_layers >= 7`, `lead_ndof >= 9.0`, `lead_chi2_ndf < 15.0`
      - `lead_r_max < 95.0`, `lead_r_ift < 95.0` (`trk_x/y[:, 2]`, `valid_pos_mask & (1<<2)`)
      - `lead_r_vn < 120.0` (`trk_x/y[:, 0]`, `valid_pos_mask & (1<<0)`)
      - `lead_theta_mrad < 25.0`
    """
    run = arrays["run"]
    event_id = arrays["eventID"]
    genie_class = arrays["genie_class"]
    truth_z = arrays["truth_z_mm"]

    if calonu_runs:
        is_calonu = np.isin(run, list(calonu_runs))
        not_calonu_pmt = ~(is_calonu & (truth_z >= -2928.0) & (truth_z <= -2812.0))
    else:
        not_calonu_pmt = np.ones(len(run), dtype=bool)

    long_tracks = arrays["long_tracks"]
    v20 = arrays["v20_charge"]
    v21 = arrays["v21_charge"]
    tim_top = arrays["tim_top_charge"]
    tim_bot = arrays["tim_bot_charge"]
    ps0 = arrays["ps0_charge"]
    ps1 = arrays["ps1_charge"]
    pz0 = arrays["lead_pz0_gev"]
    nlayers = arrays["lead_n_layers"]
    ndof = arrays["lead_ndof"]
    chi2_ndf = arrays["lead_chi2_ndf"]
    r_max = arrays["lead_r_max"]
    theta_mrad = arrays["lead_theta_mrad"]
    vpm = arrays["valid_pos_mask"]
    trk_x = arrays["trk_x"]
    trk_y = arrays["trk_y"]

    valid_vn = (vpm & np.uint8(1 << 0)) != 0
    valid_v2 = (vpm & np.uint8(1 << 2)) != 0
    valid_tr = (vpm & np.uint8(1 << 3)) != 0

    y_trig = trk_y[:, 3]
    r_ift = np.hypot(trk_x[:, 2].astype(np.float64), trk_y[:, 2].astype(np.float64))
    r_vn = np.hypot(trk_x[:, 0].astype(np.float64), trk_y[:, 0].astype(np.float64))

    hits_timing = (
        valid_tr
        & np.isfinite(y_trig)
        & (
            ((y_trig > 20.0) & np.isfinite(tim_top) & (tim_top > 20.0))
            | ((y_trig < -20.0) & np.isfinite(tim_bot) & (tim_bot > 20.0))
            | (
                (np.abs(y_trig) <= 20.0)
                & np.isfinite(tim_top)
                & np.isfinite(tim_bot)
                & ((tim_top + tim_bot) > 20.0)
            )
        )
    )

    mask = (
        not_calonu_pmt
        & (genie_class == 1)
        & (event_id >= 0)
        & (long_tracks > 0)
        & np.isfinite(v20)
        & np.isfinite(v21)
        & (v20 > 40.0)
        & (v21 > 40.0)
        & hits_timing
        & np.isfinite(ps0)
        & (ps0 > 2.5)
        & np.isfinite(ps1)
        & (ps1 > 2.5)
        & np.isfinite(pz0)
        & (pz0 > 100.0)
        & (nlayers >= 7)
        & np.isfinite(ndof)
        & (ndof >= 9.0)
        & np.isfinite(chi2_ndf)
        & (chi2_ndf < 15.0)
        & np.isfinite(r_max)
        & (r_max < 95.0)
        & valid_v2
        & np.isfinite(r_ift)
        & (r_ift < 95.0)
        & valid_vn
        & np.isfinite(r_vn)
        & (r_vn < 120.0)
        & np.isfinite(theta_mrad)
        & (theta_mrad < 25.0)
    )
    return mask


def pack_selected_chunk(arrays: dict[str, np.ndarray], idx: np.ndarray) -> dict[str, np.ndarray]:
    """Slice and cast selected rows into the compact keys_<run>.root schema."""
    ev_id = arrays["eventID"][idx].astype(np.int64, copy=False)
    trk_x = np.ascontiguousarray(arrays["trk_x"][idx], dtype=np.float32)
    trk_y = np.ascontiguousarray(arrays["trk_y"][idx], dtype=np.float32)
    pmt_status = np.ascontiguousarray(arrays["pmt_status"][idx], dtype=np.int32)
    pmt_loc = np.ascontiguousarray(arrays["pmt_loc"][idx], dtype=np.float32)
    pmt_q_raw = np.ascontiguousarray(arrays["pmt_q_raw"][idx], dtype=np.float32)
    pmt_width = np.ascontiguousarray(arrays["pmt_width"][idx], dtype=np.float32)

    lead_r_vn = np.hypot(trk_x[:, 0].astype(np.float64), trk_y[:, 0].astype(np.float64)).astype(np.float32)

    return {
        "run": arrays["run"][idx].astype(np.int32, copy=False),
        "eventID": ev_id,
        "subfile": (ev_id // 1000).astype(np.int32),
        "hits_entry": (ev_id % 1000).astype(np.int32),
        "valid_pos_mask": arrays["valid_pos_mask"][idx].astype(np.uint8, copy=False),
        "vault_flags": arrays["vault_flags"][idx].astype(np.uint16, copy=False),
        "trk_x": trk_x,
        "trk_y": trk_y,
        "trk_x0": trk_x[:, 0].copy(),
        "trk_y0": trk_y[:, 0].copy(),
        "trk_x1": trk_x[:, 1].copy(),
        "trk_y1": trk_y[:, 1].copy(),
        "trk_y3": trk_y[:, 3].copy(),
        "lead_pz0_gev": arrays["lead_pz0_gev"][idx].astype(np.float32, copy=False),
        "lead_q": arrays["lead_charge"][idx].astype(np.float32, copy=False),
        "lead_theta_mrad": arrays["lead_theta_mrad"][idx].astype(np.float32, copy=False),
        "lead_r_vn": lead_r_vn,
        "truth_x_mm": arrays["truth_x_mm"][idx].astype(np.float32, copy=False),
        "truth_y_mm": arrays["truth_y_mm"][idx].astype(np.float32, copy=False),
        "truth_z_mm": arrays["truth_z_mm"][idx].astype(np.float32, copy=False),
        "truth_E_gev": arrays["truth_E_gev"][idx].astype(np.float32, copy=False),
        "truth_y_inel": arrays["truth_y_inel"][idx].astype(np.float32, copy=False),
        "in_lead_block": arrays["in_lead_block"][idx].astype(np.uint8, copy=False),
        "vn0_q_raw": pmt_q_raw[:, 0].copy(),
        "vn1_q_raw": pmt_q_raw[:, 1].copy(),
        "vn0_q_red": arrays["vn0_red_q_in"][idx].astype(np.float32, copy=False),
        "vn1_q_red": arrays["vn1_red_q_in"][idx].astype(np.float32, copy=False),
        "vn0_width": pmt_width[:, 0].copy(),
        "vn1_width": pmt_width[:, 1].copy(),
        "vn0_status": pmt_status[:, 0].copy(),
        "vn1_status": pmt_status[:, 1].copy(),
        "vn0_loc": pmt_loc[:, 0].copy(),
        "vn1_loc": pmt_loc[:, 1].copy(),
        "pmt_status": pmt_status,
        "pmt_loc": pmt_loc,
        "pmt_q_raw": pmt_q_raw,
        "pmt_width": pmt_width,
    }


def parse_run_list_arg(spec: str) -> set[int] | None:
    raw = (spec or "").strip()
    if not raw:
        return None
    runs = {int(tok) for tok in raw.replace(",", " ").split() if tok}
    if not runs:
        raise ValueError(f"Empty --pilot-runs specification: '{spec}'")
    return runs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract sorted per-run V7 GENIE Kin-SR keys and 55-run EOS HITS manifest."
    )
    parser.add_argument(
        "--v7-dir",
        default=str(DEFAULT_V7_DIR),
        help="Directory containing genie_0000..0009_vault_genie.root shards",
    )
    parser.add_argument(
        "--manifest",
        default=str(DEFAULT_MANIFEST),
        help="Path to run3_timing_manifest.json",
    )
    parser.add_argument(
        "--out-dir",
        default=str(DEFAULT_OUT_DIR),
        help="Output directory for keys_<run>.root and manifest_55runs.json",
    )
    parser.add_argument(
        "--manifest-out",
        default="",
        help="Optional explicit path for manifest_55runs.json (default: <out-dir>/manifest_55runs.json)",
    )
    parser.add_argument(
        "--pilot-runs",
        default="",
        help="Optional comma-separated GENIE run IDs for smoke testing",
    )
    parser.add_argument(
        "--step-size",
        default="500000",
        help="uproot iterate entry step size per chunk (default: 500000)",
    )
    args = parser.parse_args()

    t0 = time.monotonic()
    pilot_runs = parse_run_list_arg(args.pilot_runs)
    v7_dir = Path(args.v7_dir).expanduser()
    manifest_path = Path(args.manifest).expanduser()
    out_dir = Path(args.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_out = Path(args.manifest_out).expanduser() if args.manifest_out else (out_dir / "manifest_55runs.json")
    manifest_out.parent.mkdir(parents=True, exist_ok=True)

    v7_files = sorted(glob.glob(str(v7_dir / "genie_*_vault_genie.root")))
    if not v7_files:
        raise FileNotFoundError(f"No genie_*_vault_genie.root files found in {v7_dir}")

    print(f"[prep_v7_keys] Scanning EOS HITS directories via {manifest_path} ...")
    hits_runs, missing_runs, n_manifest_runs = discover_hits_runs(manifest_path, pilot_runs=pilot_runs)
    if not hits_runs:
        raise RuntimeError("Zero HITS-present GENIE runs discovered on EOS.")

    total_hits_files = sum(len(info["subfiles"]) for info in hits_runs.values())
    print(
        f"[prep_v7_keys] Discovered {len(hits_runs)}/{n_manifest_runs} HITS-present GENIE runs "
        f"({total_hits_files} HITS files on disk; {len(missing_runs)} missing-HITS runs: {missing_runs})"
    )
    if pilot_runs is None and len(hits_runs) != 55:
        print(
            f"[prep_v7_keys] WARNING: expected 55 HITS-present runs across full 69-run manifest, "
            f"found {len(hits_runs)}!",
            file=sys.stderr,
        )

    hits_run_ids = np.array(sorted(hits_runs.keys()), dtype=np.int32)
    calonu_runs = {r for r, info in hits_runs.items() if info["is_calonu"]}

    per_run_chunks: dict[int, list[dict[str, np.ndarray]]] = {r: [] for r in hits_runs}
    n_v7_scanned = 0
    n_selected_total = 0

    for vf in v7_files:
        with uproot.open(vf) as tf:
            if "vault_v7_genie_mc" not in tf:
                raise RuntimeError(f"Missing 'vault_v7_genie_mc' tree in {vf}")
            tree = tf["vault_v7_genie_mc"]
            for batch in tree.iterate(
                V7_READ_BRANCHES,
                step_size=int(args.step_size),
                library="np",
            ):
                n_batch = len(batch["run"])
                n_v7_scanned += n_batch
                if n_batch == 0:
                    continue
                in_target = np.isin(batch["run"], hits_run_ids)
                if not np.any(in_target):
                    continue
                kin_mask = in_target & evaluate_kinematic_sr_mask(batch, calonu_runs)
                if not np.any(kin_mask):
                    continue
                sel_indices = np.flatnonzero(kin_mask)
                sel_runs = batch["run"][sel_indices]
                for r in np.unique(sel_runs):
                    r_int = int(r)
                    r_idx = sel_indices[sel_runs == r]
                    per_run_chunks[r_int].append(pack_selected_chunk(batch, r_idx))
                    n_selected_total += len(r_idx)

    print(
        f"[prep_v7_keys] Scanned {n_v7_scanned:,} V7 entries across {len(v7_files)} shards -> "
        f"{n_selected_total:,} Kin-SR nu_mu CC events in {len(hits_runs)} HITS-present runs."
    )

    manifest_runs_out: dict[str, Any] = {}
    total_subfiles_in_keys = 0
    total_subfiles_matched = 0
    total_subfiles_missing_hits = 0
    total_keys_bytes = 0

    for run in sorted(hits_runs.keys()):
        info = hits_runs[run]
        chunks = per_run_chunks[run]
        if not chunks:
            raise RuntimeError(f"Run {run} is HITS-present but yielded 0 Kin-SR events in V7!")

        merged: dict[str, np.ndarray] = {}
        for col in chunks[0]:
            merged[col] = np.concatenate([c[col] for c in chunks], axis=0)

        # Sort strictly by (subfile, hits_entry, eventID) so HITS files are opened once sequentially
        order = np.lexsort((merged["eventID"], merged["hits_entry"], merged["subfile"]))
        for col in merged:
            merged[col] = np.ascontiguousarray(merged[col][order])

        # Verify no duplicate eventIDs within a run
        ev_ids = merged["eventID"]
        if len(ev_ids) > 1 and np.any(ev_ids[1:] == ev_ids[:-1]):
            n_dup = int(np.sum(ev_ids[1:] == ev_ids[:-1]))
            raise RuntimeError(f"Run {run}: detected {n_dup} duplicate eventID rows in V7!")

        keys_path = out_dir / f"keys_{run}.root"
        tmp_path = out_dir / f".keys_{run}.root.tmp"
        branch_types = {k: np.dtype((v.dtype, v.shape[1:])) for k, v in merged.items()}
        with uproot.recreate(tmp_path, compression=uproot.ZLIB(4)) as out_f:
            out_tree = out_f.mktree("keys", branch_types)
            out_tree.extend(merged)
        os.replace(tmp_path, keys_path)
        total_keys_bytes += keys_path.stat().st_size

        unique_subs = [int(s) for s in np.unique(merged["subfile"])]
        disk_subs: dict[int, str] = info["subfiles"]
        matched_subs = [s for s in unique_subs if s in disk_subs]
        missing_subs = [s for s in unique_subs if s not in disk_subs]

        total_subfiles_in_keys += len(unique_subs)
        total_subfiles_matched += len(matched_subs)
        total_subfiles_missing_hits += len(missing_subs)

        manifest_runs_out[str(run)] = {
            "run": run,
            "sim_tag": info["sim_tag"],
            "is_calonu": info["is_calonu"],
            "hits_dir": info["hits_dir"],
            "keys_root": str(keys_path),
            "n_kin_sr": int(len(ev_ids)),
            "n_hits_files_on_disk": len(disk_subs),
            "n_subfiles_in_keys": len(unique_subs),
            "n_subfiles_matched": len(matched_subs),
            "n_subfiles_missing_hits": len(missing_subs),
            "subfiles_in_keys": unique_subs,
            "missing_hits_subfiles": missing_subs,
            "subfiles": {str(sub): disk_subs[sub] for sub in sorted(disk_subs)},
        }

    manifest_payload = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "v7_files": v7_files,
        "source_manifest": str(manifest_path),
        "n_manifest_genie_runs": n_manifest_runs,
        "n_hits_present_runs": len(hits_runs),
        "n_missing_hits_runs": len(missing_runs),
        "missing_hits_runs": missing_runs,
        "total_hits_files_on_disk": total_hits_files,
        "total_kin_sr_events": int(n_selected_total),
        "total_subfiles_in_keys": total_subfiles_in_keys,
        "total_subfiles_matched": total_subfiles_matched,
        "total_subfiles_missing_hits": total_subfiles_missing_hits,
        "total_keys_bytes": total_keys_bytes,
        "runs": manifest_runs_out,
    }
    tmp_manifest = manifest_out.with_suffix(".json.tmp")
    tmp_manifest.write_text(json.dumps(manifest_payload, indent=2) + "\n")
    os.replace(tmp_manifest, manifest_out)

    elapsed = time.monotonic() - t0
    print(
        f"[prep_v7_keys] DONE in {elapsed:.1f} s: {len(hits_runs)} keys_<run>.root files "
        f"({total_keys_bytes / (1024.0 * 1024.0):.2f} MB), {n_selected_total:,} Kin-SR events, "
        f"{total_subfiles_matched:,}/{total_subfiles_in_keys:,} key subfiles matched on disk "
        f"({total_subfiles_missing_hits} missing) -> {manifest_out}"
    )


if __name__ == "__main__":
    main()
