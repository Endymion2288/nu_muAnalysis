#!/usr/bin/env python3
"""
Stage 223 WP-BS Part 1 — HTCondor Packager, Submitter & Completeness-Gated Merger
for 55-Run GENIE Geant4 HITS VetoNu (x, y) Backscatter Extraction.

Workflow:
  1. Run `AnalysisZipFramework/scripts/prep_s223_v7_hits_keys.py` first to generate
     `~/condor/nu_muAnalysis/stage223_study/bs_hits/run_keys/{keys_<run>.root,manifest_55runs.json}`.
  2. Submit ~147 single-CPU jobs (~180 HITS subfiles/job) to HTCondor (`--schedd auto`)
     with minimal Calypso shared libs (<30 MB bundle), `MY.SendCredential = True`, `AlmaLinux9`,
     XRootD deadlock-safe env vars (`XRD_PARALLELEVTLOOP=1`, `XRD_SUBSTREAMSPERCHANNEL=1`,
     `XRD_STREAMTIMEOUT=600`, `XRD_READAHEAD` unset), and atomic `xrdcp` output to
     `ntuples/stage223_bs_hits_tmp/`.
  3. After all jobs complete, run `--merge` to enforce 100% shard completeness & >=99.9%
     HITS primary-vertex match rate and merge into `/tmp/xcheng_s223_cache/bs_hits_xy_55runs.root`
     (configurable via `--cache-dir` / `--merge-out`).
"""

from __future__ import annotations

import argparse
import concurrent.futures
from datetime import datetime, timezone
import io
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from condor_schedd_utils import (  # noqa: E402
    DEFAULT_CONDOR_ROOT,
    build_condor_submit_cmd,
    build_condor_submit_env,
    format_condor_q_hint,
    load_cached_jobs_plan,
    parse_pilot_runs,
    pick_best_schedd,
    resolve_condor_dir,
    save_jobs_plan,
)

REPO_DIR = Path("/eos/home-x/xcheng/FASER/nu_muAnalysis")
DEFAULT_STAGE_DIR = DEFAULT_CONDOR_ROOT / "stage223_study" / "bs_hits"
DEFAULT_EOS_SUBDIR = "ntuples/stage223_bs_hits_tmp"
DEFAULT_CACHE_DIR = Path("/tmp/xcheng_s223_cache")
DEFAULT_MERGED_FILENAME = "bs_hits_xy_55runs.root"
EOS_HOME_XRD_PREFIX = "root://eoshome-x.cern.ch//eos/user/x/xcheng/FASER/nu_muAnalysis"
MAX_BUNDLE_MB = 30.0


def _balanced_chunks(items: list[Any], target_size: int) -> list[list[Any]]:
    """Split `items` into balanced contiguous chunks averaging ~`target_size`."""
    n = len(items)
    if n == 0:
        return []
    if target_size <= 0 or n <= target_size:
        return [items]
    # Pick number of parts closest to n / target_size while capping max chunk at ~1.35 * target_size
    n_parts = max(1, (n + target_size // 2) // target_size)
    max_allowed = max(target_size, int(math.ceil(target_size * 1.35)))
    if math.ceil(n / n_parts) > max_allowed:
        n_parts = int(math.ceil(n / target_size))
    chunks: list[list[Any]] = []
    base, rem = divmod(n, n_parts)
    start = 0
    for i in range(n_parts):
        sz = base + (1 if i < rem else 0)
        chunks.append(items[start : start + sz])
        start += sz
    return chunks


def build_bs_hits_jobs(
    manifest_55_path: Path,
    keys_dir: Path,
    subfiles_per_job: int = 180,
    pilot_runs: set[int] | None = None,
) -> list[dict[str, Any]]:
    """Build per-run balanced subfile jobs from `manifest_55runs.json`."""
    if not manifest_55_path.is_file():
        raise FileNotFoundError(
            f"Missing {manifest_55_path}. Run AnalysisZipFramework/scripts/prep_s223_v7_hits_keys.py first."
        )
    m = json.loads(manifest_55_path.read_text())
    runs_obj = m.get("runs", {})
    if not runs_obj:
        raise RuntimeError(f"Empty 'runs' section in {manifest_55_path}")

    jobs: list[dict[str, Any]] = []
    for run_str, robj in sorted(runs_obj.items(), key=lambda kv: int(kv[0])):
        run = int(run_str)
        if pilot_runs is not None and run not in pilot_runs:
            continue
        keys_root = Path(robj.get("keys_root", str(keys_dir / f"keys_{run}.root")))
        if not keys_root.is_file():
            # Allow relocation of keys_dir while keeping same filename
            alt = keys_dir / f"keys_{run}.root"
            if alt.is_file():
                keys_root = alt
            else:
                raise FileNotFoundError(f"Missing keys ROOT file for run {run}: {keys_root}")

        disk_subs: dict[str, str] = robj.get("subfiles", {})
        subs_in_keys: list[int] = [int(s) for s in robj.get("subfiles_in_keys", sorted(int(k) for k in disk_subs))]
        subs_in_keys = sorted(set(subs_in_keys))
        if not subs_in_keys:
            continue

        # Include missing-HITS subfiles explicitly with path="" so n_kin_sr denominator is 100% exact
        sub_records = [(sub, disk_subs.get(str(sub), "")) for sub in subs_in_keys]
        chunks = _balanced_chunks(sub_records, subfiles_per_job)
        for ci, chunk in enumerate(chunks):
            jid = f"run_{run}" if len(chunks) == 1 else f"run_{run}_p{ci:02d}"
            n_missing = sum(1 for _, p in chunk if not p)
            jobs.append(
                {
                    "job_id": jid,
                    "run": run,
                    "part": ci,
                    "keys_root": str(keys_root),
                    "keys_file": keys_root.name,
                    "n_subfiles": len(chunk),
                    "n_missing_hits": n_missing,
                    "sub_min": chunk[0][0],
                    "sub_max": chunk[-1][0],
                    "subfiles": [[sub, path] for sub, path in chunk],
                }
            )

    if pilot_runs is not None and not jobs:
        raise RuntimeError("No HITS-present GENIE runs matched --pilot-runs")
    if not jobs:
        raise RuntimeError(f"Zero jobs generated from {manifest_55_path}")
    return jobs


def check_valid_shard(args_tuple: tuple[str, str, str, bool, int]) -> tuple[str, bool]:
    """Validate shard ROOT file: clean open, non-empty `run_summary`, `n_kin_sr > 0`,
    `n_hits_files_open_failed == 0`, and `n_hits_files_missing <= expected_missing`."""
    job_id, fpath, xrd_url, use_xrd, max_expected_missing = args_tuple
    p = Path(fpath)
    target = fpath
    if not (p.exists() and p.stat().st_size >= 1024):
        if not use_xrd:
            return job_id, False
        target = xrd_url
    for attempt in range(3):
        try:
            import uproot

            with uproot.open(target) as f:
                if "run_summary" not in f or "bs_hits_xy" not in f:
                    return job_id, False
                rs_tree = f["run_summary"]
                if rs_tree.num_entries <= 0:
                    return job_id, False
                req_cols = ["n_kin_sr", "n_hits_files_missing"]
                has_open_failed = "n_hits_files_open_failed" in rs_tree
                if has_open_failed:
                    req_cols.append("n_hits_files_open_failed")
                rs = rs_tree.arrays(req_cols, library="np")
                n_ksr = int(rs["n_kin_sr"].sum())
                n_mis = int(rs["n_hits_files_missing"].sum())
                n_fail = int(rs["n_hits_files_open_failed"].sum()) if has_open_failed else 0
                if n_ksr > 0 and n_fail == 0 and n_mis <= max_expected_missing:
                    return job_id, True
            return job_id, False
        except Exception:
            if attempt < 2:
                time.sleep(0.5 * (attempt + 1))
    return job_id, False


def resolve_calypso_lib_dir(explicit: str) -> Path:
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit).expanduser())
    if os.environ.get("FASER_CALYPSO_RUN"):
        candidates.append(Path(os.environ["FASER_CALYPSO_RUN"]) / "lib")
    tmpdir = os.environ.get("TMPDIR", "").strip()
    if tmpdir:
        candidates.append(Path(tmpdir) / f"nu_mu_calypso_master_d32b0ff3_{os.getuid()}" / "lib")
    tmp_fallback = Path(f"/tmp/nu_mu_calypso_master_d32b0ff3_{os.getuid()}") / "lib"
    if tmp_fallback not in candidates:
        candidates.append(tmp_fallback)
    for c in candidates:
        if c.is_dir() and (c / "libScintSimEventTPCnv.so").is_file():
            return c
    raise RuntimeError(
        "Cannot locate Calypso lib dir containing libScintSimEventTPCnv.so; "
        f"checked {[str(c) for c in candidates]}. Pass --calypso-lib-dir or source setup_env.sh --official."
    )


def filter_calypso_rootmap(rootmap_path: Path, bundled_files: set[str]) -> bytes:
    """Keep only `[ lib... ]` blocks in `Calypso.rootmap` whose `.so` is present in `bundled_files`.

    Prevents TCling::AutoLoad errors for ~25 unbundled `*Dict.so` libs on every HITS.root open.
    """
    out_lines: list[str] = []
    keep_section = False
    kept_libs: set[str] = set()
    for raw_line in rootmap_path.read_text().splitlines(keepends=True):
        stripped = raw_line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            lib_name = stripped[1:-1].strip()
            keep_section = lib_name in bundled_files
            if keep_section:
                kept_libs.add(lib_name)
                out_lines.append(raw_line)
        elif keep_section:
            out_lines.append(raw_line)
    if "libScintSimEventTPCnvDict.so" not in kept_libs:
        raise RuntimeError(
            f"Filtered Calypso.rootmap is missing libScintSimEventTPCnvDict.so (kept={sorted(kept_libs)})"
        )
    return "".join(out_lines).encode("utf-8")


def write_worker_bundle(
    stage_dir: Path,
    jobs: list[dict[str, Any]],
    calypso_lib_dir: Path,
    binary_path: Path,
    calib_dir: Path,
) -> Path:
    spec_dir = stage_dir / "job_specs"
    shutil.rmtree(spec_dir, ignore_errors=True)
    spec_dir.mkdir(parents=True, exist_ok=True)

    for j in jobs:
        lines = ["run\tsubfile\tpath"]
        run = int(j["run"])
        for sub, hpath in j["subfiles"]:
            path_tok = hpath if hpath else "MISSING"
            lines.append(f"{run}\t{int(sub)}\t{path_tok}")
        (spec_dir / f"{j['job_id']}.tsv").write_text("\n".join(lines) + "\n")

    if not binary_path.is_file():
        raise FileNotFoundError(f"Missing bs_hits_xy_extractor binary: {binary_path}")
    if not calib_dir.is_dir():
        raise FileNotFoundError(f"Missing --calib-dir directory: {calib_dir}")

    bundle_path = stage_dir / "bundle.tar.gz"
    tmp_bundle = stage_dir / ".bundle.tar.gz.tmp"
    with tarfile.open(tmp_bundle, "w:gz") as tar:
        tar.add(binary_path, arcname="bs_hits_xy_extractor")
        tar.add(REPO_DIR / "setup_env.sh", arcname="setup_env.sh")
        tar.add(spec_dir, arcname="job_specs")

        # Minimal Scint/DetDescr runtime shared libs & dictionaries (~2 MB)
        lib_patterns = (
            "libScintSimEventTPCnv*.so*",
            "libScintSimEventTPCnv*.pcm",
            "libScintSimEvent*.so*",
            "libScintSimEvent*.pcm",
            "libScintIdentifier*.so*",
            "libScintIdentifier*.pcm",
            "libFaserDetDescr*.so*",
            "libFaserDetDescr*.pcm",
        )
        added: set[str] = set()
        for pat in lib_patterns:
            for fp in sorted(calypso_lib_dir.glob(pat)):
                if fp.name in added or not fp.is_file():
                    continue
                if any(
                    tok in fp.name
                    for tok in ("Digi", "Readout", "GeoModel", "IdCnv", "AthenaPool")
                ):
                    continue
                tar.add(fp, arcname=f"lib/{fp.name}")
                added.add(fp.name)

        if "libScintSimEventTPCnv.so" not in added or "libScintSimEventTPCnvDict.so" not in added:
            raise RuntimeError(
                f"Required libScintSimEventTPCnv(.so/Dict.so) not found in {calypso_lib_dir}"
            )

        # Bundle filtered Calypso.rootmap containing ONLY bundled *Dict.so sections
        rootmap_src = calypso_lib_dir / "Calypso.rootmap"
        if not rootmap_src.is_file():
            raise FileNotFoundError(f"Missing Calypso.rootmap in {calypso_lib_dir}")
        filtered_rootmap = filter_calypso_rootmap(rootmap_src, added)
        rm_info = tarfile.TarInfo(name="lib/Calypso.rootmap")
        rm_info.size = len(filtered_rootmap)
        rm_info.mtime = int(time.time())
        rm_info.mode = 0o644
        tar.addfile(rm_info, io.BytesIO(filtered_rootmap))

        for fn in ("ref_offsets_run3.json", "tof_maps_run3.json", "mc_timing_calib.json"):
            fpath = calib_dir / fn
            if not fpath.is_file():
                raise FileNotFoundError(f"Missing timing calibration file: {fpath}")
            tar.add(fpath, arcname=f"timing_calib/{fn}")

    os.replace(tmp_bundle, bundle_path)
    bundle_mb = bundle_path.stat().st_size / (1024.0 * 1024.0)
    if bundle_mb >= MAX_BUNDLE_MB:
        raise RuntimeError(
            f"Worker bundle {bundle_path} is {bundle_mb:.2f} MB (>= {MAX_BUNDLE_MB:.1f} MB hard cap)!"
        )
    return bundle_path


def write_runner_script(stage_dir: Path, eos_subdir: str) -> Path:
    out_url_dir = f"{EOS_HOME_XRD_PREFIX}/{eos_subdir}"
    script = f"""#!/usr/bin/env bash
set -eo pipefail
job_id="$1"
keys_file="$2"
keys_path="${{3:-}}"
work_dir="$(pwd)"

# Single-core & XRootD 5.9.1 deadlock-safe settings (leave XRD_READAHEAD unset!)
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export XrdSecPROTOCOL=krb5,unix
export XRD_PARALLELEVTLOOP=1
export XRD_SUBSTREAMSPERCHANNEL=1
export XRD_STREAMTIMEOUT=600
unset XRD_READAHEAD

scratch=$(mktemp -d "${{_CONDOR_SCRATCH_DIR:-/tmp}}/bs_hits_xy.XXXXXX")
trap 'rm -rf "$scratch"' EXIT
tar -xzf "${{work_dir}}/bundle.tar.gz" -C "$scratch"
if [[ -f "${{work_dir}}/${{keys_file}}" ]]; then
    cp "${{work_dir}}/${{keys_file}}" "${{scratch}}/${{keys_file}}"
elif [[ -n "${{keys_path}}" && -f "${{keys_path}}" ]]; then
    cp "${{keys_path}}" "${{scratch}}/${{keys_file}}"
else
    echo "ERROR: missing keys file '${{keys_file}}' (work_dir=${{work_dir}}, keys_path=${{keys_path}})" >&2
    exit 2
fi
cd "$scratch"

# Source Athena 24.0.41 + GCC 13 directly from CVMFS using bundled minimal Calypso libs
export NU_MU_SKIP_LCG=1
export FASER_CALYPSO_RUN="$scratch"
set +u
source ./setup_env.sh >/dev/null
nu_mu_calypso_setup >/dev/null
set -u
export LD_LIBRARY_PATH="${{scratch}}/lib:${{LD_LIBRARY_PATH:-}}"
export ROOT_INCLUDE_PATH="${{scratch}}/lib:${{ROOT_INCLUDE_PATH:-}}"

/usr/bin/time -v ./bs_hits_xy_extractor \\
    --mode extract \\
    --timing-calib timing_calib \\
    --keys-root "${{keys_file}}" \\
    --hits-map "job_specs/${{job_id}}.tsv" \\
    --output out.root

dest_url="{out_url_dir}/${{job_id}}.root"
xrdcp --retry 3 --silent --force --posc out.root "$dest_url"
echo "[DONE] ${{job_id}} -> ${{dest_url}}"
"""
    runner = stage_dir / "run_bs_hits.sh"
    runner.write_text(script)
    os.chmod(runner, 0o755)
    return runner


def run_merge_mode(
    jobs: list[dict[str, Any]],
    eos_out_dir: Path,
    eos_subdir: str,
    cache_dir: Path,
    merge_out_override: str,
    min_match_rate: float,
    workers: int,
) -> None:
    """Verify 100% shard completeness & >=99.9% HITS vertex match rate, then merge via hadd."""
    import uproot

    xrd_present: set[str] = set()
    res_ls = subprocess.run(
        ["xrdfs", "eoshome-x.cern.ch", "ls", f"/eos/user/x/xcheng/FASER/nu_muAnalysis/{eos_subdir}"],
        capture_output=True,
        text=True,
    )
    if res_ls.returncode == 0:
        xrd_present = {
            Path(line.strip()).stem
            for line in res_ls.stdout.splitlines()
            if line.strip().endswith(".root")
        }

    check_items = [
        (
            j["job_id"],
            str(eos_out_dir / f"{j['job_id']}.root"),
            f"{EOS_HOME_XRD_PREFIX}/{eos_subdir}/{j['job_id']}.root",
            j["job_id"] in xrd_present,
            int(j.get("n_missing_hits", 0)),
        )
        for j in jobs
    ]

    valid_map: dict[str, bool] = {}
    if workers <= 1:
        for item in check_items:
            jid, ok = check_valid_shard(item)
            valid_map[jid] = ok
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
            for jid, ok in ex.map(check_valid_shard, check_items, chunksize=4):
                valid_map[jid] = ok

    missing_jobs = [j["job_id"] for j in jobs if not valid_map.get(j["job_id"], False)]
    if missing_jobs:
        print(
            f"[BS-1 merge] FAIL: incomplete shards ({len(jobs) - len(missing_jobs)}/{len(jobs)} valid); "
            f"missing {len(missing_jobs)} shards: {missing_jobs[:15]}",
            file=sys.stderr,
        )
        raise SystemExit(1)

    print(f"[BS-1 merge] Shard completeness gate PASS: {len(jobs)}/{len(jobs)} (100.00%) valid shards.")

    # Aggregate run_summary across all shards before merging
    per_run: dict[int, dict[str, int]] = {}
    shard_inputs: list[str] = []
    tot_kin_sr = 0
    tot_matched = 0
    tot_saved = 0
    tot_opened = 0
    tot_missing_files = 0
    tot_open_failed = 0

    for j in jobs:
        fpath = eos_out_dir / f"{j['job_id']}.root"
        target = str(fpath) if (fpath.is_file() and fpath.stat().st_size >= 1024) else (
            f"{EOS_HOME_XRD_PREFIX}/{eos_subdir}/{j['job_id']}.root"
        )
        shard_inputs.append(target)
        with uproot.open(target) as tf:
            rs_tree = tf["run_summary"]
            cols = ["run", "n_kin_sr", "n_hits_matched", "n_saved_rows", "n_hits_files_opened", "n_hits_files_missing"]
            has_open_failed = "n_hits_files_open_failed" in rs_tree
            if has_open_failed:
                cols.append("n_hits_files_open_failed")
            rs = rs_tree.arrays(cols, library="np")
            for i in range(len(rs["run"])):
                r = int(rs["run"][i])
                ksr = int(rs["n_kin_sr"][i])
                mat = int(rs["n_hits_matched"][i])
                sav = int(rs["n_saved_rows"][i])
                opn = int(rs["n_hits_files_opened"][i])
                mis = int(rs["n_hits_files_missing"][i])
                fail = int(rs["n_hits_files_open_failed"][i]) if has_open_failed else 0
                slot = per_run.setdefault(
                    r,
                    {
                        "n_kin_sr": 0,
                        "n_hits_matched": 0,
                        "n_saved_rows": 0,
                        "n_hits_files_opened": 0,
                        "n_hits_files_missing": 0,
                        "n_hits_files_open_failed": 0,
                    },
                )
                slot["n_kin_sr"] += ksr
                slot["n_hits_matched"] += mat
                slot["n_saved_rows"] += sav
                slot["n_hits_files_opened"] += opn
                slot["n_hits_files_missing"] += mis
                slot["n_hits_files_open_failed"] += fail
                tot_kin_sr += ksr
                tot_matched += mat
                tot_saved += sav
                tot_opened += opn
                tot_missing_files += mis
                tot_open_failed += fail

    if tot_kin_sr <= 0:
        raise RuntimeError("[BS-1 merge] FAIL: total n_kin_sr == 0 across all shards!")
    if tot_open_failed > 0:
        raise RuntimeError(f"[BS-1 merge] FAIL: {tot_open_failed} unexpected EOS HITS open failures across shards!")

    match_rate = tot_matched / tot_kin_sr
    print(
        f"[BS-1 merge] Aggregate Kin-SR: {tot_kin_sr:,}, HITS vtx-matched: {tot_matched:,} "
        f"({100.0 * match_rate:.4f}%), saved rows: {tot_saved:,}, "
        f"HITS files opened: {tot_opened:,} (missing: {tot_missing_files})"
    )
    if match_rate < min_match_rate:
        print(
            f"[BS-1 merge] FAIL: aggregate HITS vertex match rate {100.0 * match_rate:.4f}% "
            f"< required {100.0 * min_match_rate:.3f}%!",
            file=sys.stderr,
        )
        raise SystemExit(2)
    print(
        f"[BS-1 merge] Vertex-match gate PASS: {100.0 * match_rate:.4f}% >= {100.0 * min_match_rate:.3f}%."
    )

    out_path = Path(merge_out_override).expanduser() if merge_out_override else (cache_dir / DEFAULT_MERGED_FILENAME)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_path.with_suffix(".root.tmp")

    # Single-core hadd (no -j flag!)
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    env["XRD_PARALLELEVTLOOP"] = "1"
    env["XRD_SUBSTREAMSPERCHANNEL"] = "1"
    env["XRD_STREAMTIMEOUT"] = "600"
    env.pop("XRD_READAHEAD", None)

    hadd_bin = shutil.which("hadd")
    if not hadd_bin:
        raise RuntimeError("`hadd` not found in PATH; source setup_env.sh or LCG view before running --merge.")

    hadd_cmd = [hadd_bin, "-f", str(tmp_out), *shard_inputs]
    print(f"[BS-1 merge] Running single-core hadd over {len(shard_inputs)} shards -> {out_path} ...")
    res = subprocess.run(hadd_cmd, env=env, capture_output=True, text=True)
    if res.returncode != 0:
        print(res.stdout, file=sys.stderr)
        print(res.stderr, file=sys.stderr)
        raise SystemExit(res.returncode)

    # Verify merged ROOT integrity before atomic rename
    with uproot.open(tmp_out) as mf:
        if "bs_hits_xy" not in mf or "run_summary" not in mf:
            raise RuntimeError(f"Merged output {tmp_out} missing required trees!")
        n_merged_rows = int(mf["bs_hits_xy"].num_entries)
        rs_m = mf["run_summary"].arrays(["n_kin_sr", "n_hits_matched", "n_saved_rows"], library="np")
        m_ksr = int(rs_m["n_kin_sr"].sum())
        m_mat = int(rs_m["n_hits_matched"].sum())
        m_sav = int(rs_m["n_saved_rows"].sum())
        if n_merged_rows != tot_saved or m_ksr != tot_kin_sr or m_mat != tot_matched or m_sav != tot_saved:
            raise RuntimeError(
                f"Merged count mismatch: bs_hits_xy={n_merged_rows} (expected {tot_saved}), "
                f"run_summary ksr={m_ksr}/{tot_kin_sr}, mat={m_mat}/{tot_matched}"
            )

    os.replace(tmp_out, out_path)
    out_mb = out_path.stat().st_size / (1024.0 * 1024.0)

    summary_json = out_path.with_name(f"{out_path.stem}_merge_summary.json")
    summary_payload = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "merged_root": str(out_path),
        "merged_bytes": out_path.stat().st_size,
        "n_shards_expected": len(jobs),
        "n_shards_valid": len(jobs),
        "n_runs": len(per_run),
        "total_kin_sr": tot_kin_sr,
        "total_hits_matched": tot_matched,
        "match_rate": match_rate,
        "min_match_rate_gate": min_match_rate,
        "total_saved_rows": tot_saved,
        "total_hits_files_opened": tot_opened,
        "total_hits_files_missing": tot_missing_files,
        "total_hits_files_open_failed": tot_open_failed,
        "per_run": {
            str(r): {
                **per_run[r],
                "match_rate": (per_run[r]["n_hits_matched"] / per_run[r]["n_kin_sr"])
                if per_run[r]["n_kin_sr"] > 0
                else 0.0,
            }
            for r in sorted(per_run)
        },
    }
    summary_json.write_text(json.dumps(summary_payload, indent=2) + "\n")
    print(
        f"[BS-1 merge] SUCCESS: {out_path} ({out_mb:.2f} MB, {tot_saved:,} saved rows, "
        f"{len(per_run)} runs, match={100.0 * match_rate:.4f}%) | summary: {summary_json}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Submit or merge Stage 223 WP-BS 55-run Geant4 HITS VetoNu (x, y) extraction on HTCondor."
    )
    parser.add_argument(
        "--condor-base",
        "--work-dir",
        "--condor-dir",
        dest="condor_base",
        default=str(DEFAULT_STAGE_DIR),
        help="HTCondor staging directory under ~/condor/nu_muAnalysis/...",
    )
    parser.add_argument(
        "--keys-dir",
        default="",
        help="Directory containing keys_<run>.root & manifest_55runs.json (default: <condor-base>/run_keys)",
    )
    parser.add_argument(
        "--manifest-55",
        default="",
        help="Explicit path to manifest_55runs.json (default: <keys-dir>/manifest_55runs.json)",
    )
    parser.add_argument(
        "--eos-subdir",
        default=DEFAULT_EOS_SUBDIR,
        help=f"Temporary EOS output subdir under repo root (default: {DEFAULT_EOS_SUBDIR})",
    )
    parser.add_argument(
        "--cache-dir",
        default=str(DEFAULT_CACHE_DIR),
        help=f"Local cache directory for merged ROOT output (default: {DEFAULT_CACHE_DIR})",
    )
    parser.add_argument(
        "--merge-out",
        default="",
        help=f"Optional explicit merged output ROOT path (default: <cache-dir>/{DEFAULT_MERGED_FILENAME})",
    )
    parser.add_argument(
        "--binary",
        default=str(REPO_DIR / "build_s223/bs_hits_xy_extractor"),
        help="Path to compiled bs_hits_xy_extractor binary",
    )
    parser.add_argument(
        "--calypso-lib-dir",
        default="",
        help="Path to Calypso lib dir containing libScintSimEventTPCnv.so",
    )
    parser.add_argument(
        "--calib-dir",
        default=str(REPO_DIR / "AnalysisZipFramework/config/timing_calib"),
        help="Directory containing ref_offsets_run3.json, tof_maps_run3.json, mc_timing_calib.json",
    )
    parser.add_argument("--subfiles-per-job", type=int, default=180)
    parser.add_argument("--pilot-runs", default="", help="Optional comma-separated GENIE run IDs or file path")
    parser.add_argument("--memory-mb", type=int, default=2500)
    parser.add_argument("--disk-mb", type=int, default=2000)
    parser.add_argument("--flavour", default="microcentury")
    parser.add_argument("--workers", type=int, default=1, help="Output-check workers (default: 1 for lxplus safety)")
    parser.add_argument("--limit", type=int, default=0, help="Limit number of submitted jobs (0 = all remaining)")
    parser.add_argument(
        "--schedd",
        default="auto",
        help="HTCondor schedd routing: 'auto' (least-loaded healthy bigbird), '<hostname>', or 'default'",
    )
    parser.add_argument("--rebuild-plan", action="store_true", help="Force rebuilding jobs_plan.json")
    parser.add_argument("--run-local", action="store_true", help="Execute remaining jobs sequentially locally")
    parser.add_argument("--dry-run", action="store_true", help="Plan and check status without submitting")
    parser.add_argument("--merge", action="store_true", help="Verify 100%% shards & >=99.9%% match rate, then hadd")
    parser.add_argument(
        "--min-match-rate",
        type=float,
        default=0.999,
        help="Minimum aggregate HITS primary-vertex match rate gate for --merge (default: 0.999)",
    )
    args = parser.parse_args()

    pilot_runs = parse_pilot_runs(args.pilot_runs)
    eos_subdir = args.eos_subdir.strip("/")
    stage_dir = resolve_condor_dir(args.condor_base)
    keys_dir = Path(args.keys_dir).expanduser() if args.keys_dir else (stage_dir / "run_keys")
    manifest_55_path = Path(args.manifest_55).expanduser() if args.manifest_55 else (keys_dir / "manifest_55runs.json")
    logs_dir = stage_dir / "logs"
    eos_out_dir = REPO_DIR / eos_subdir
    cache_dir = Path(args.cache_dir).expanduser()

    logs_dir.mkdir(parents=True, exist_ok=True)
    eos_out_dir.mkdir(parents=True, exist_ok=True)

    jobs_file = stage_dir / "jobs_plan.json"
    cached_jobs = None if args.rebuild_plan else load_cached_jobs_plan(jobs_file, pilot_runs)
    if cached_jobs is not None:
        jobs = cached_jobs
        print(
            f"[BS-1 submit] Reusing {jobs_file} ({len(jobs)} jobs, "
            f"{sum(j['n_subfiles'] for j in jobs):,} subfiles)"
        )
    else:
        if jobs_file.exists():
            print(f"[BS-1 submit] Rebuilding {jobs_file} ...")
        jobs = build_bs_hits_jobs(
            manifest_55_path,
            keys_dir,
            subfiles_per_job=args.subfiles_per_job,
            pilot_runs=pilot_runs,
        )
        save_jobs_plan(jobs_file, jobs, pilot_runs)
        print(
            f"[BS-1 submit] Planned {len(jobs)} jobs covering "
            f"{sum(j['n_subfiles'] for j in jobs):,} subfiles across "
            f"{len({j['run'] for j in jobs})} runs."
        )

    if args.merge:
        run_merge_mode(
            jobs=jobs,
            eos_out_dir=eos_out_dir,
            eos_subdir=eos_subdir,
            cache_dir=cache_dir,
            merge_out_override=args.merge_out,
            min_match_rate=args.min_match_rate,
            workers=args.workers,
        )
        return

    xrd_present: set[str] = set()
    res_ls = subprocess.run(
        ["xrdfs", "eoshome-x.cern.ch", "ls", f"/eos/user/x/xcheng/FASER/nu_muAnalysis/{eos_subdir}"],
        capture_output=True,
        text=True,
    )
    if res_ls.returncode == 0:
        xrd_present = {
            Path(line.strip()).stem
            for line in res_ls.stdout.splitlines()
            if line.strip().endswith(".root")
        }

    check_items = [
        (
            j["job_id"],
            str(eos_out_dir / f"{j['job_id']}.root"),
            f"{EOS_HOME_XRD_PREFIX}/{eos_subdir}/{j['job_id']}.root",
            j["job_id"] in xrd_present,
            int(j.get("n_missing_hits", 0)),
        )
        for j in jobs
    ]

    valid_map: dict[str, bool] = {}
    if args.workers <= 1:
        for item in check_items:
            jid, ok = check_valid_shard(item)
            valid_map[jid] = ok
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
            for jid, ok in ex.map(check_valid_shard, check_items, chunksize=4):
                valid_map[jid] = ok

    remaining = [j for j in jobs if not valid_map.get(j["job_id"], False)]
    print(
        f"[BS-1 submit] Status: {len(jobs) - len(remaining)}/{len(jobs)} completed cleanly, "
        f"{len(remaining)} remaining."
    )
    if not remaining:
        print("[BS-1 submit] All shards complete! Run with --merge to verify >=99.9% match rate & merge.")
        return

    if args.limit > 0:
        remaining = remaining[: args.limit]

    chosen_schedd = None if args.run_local else pick_best_schedd(args.schedd)
    schedd_label = chosen_schedd if chosen_schedd else "default"
    if args.dry_run:
        print(
            f"[BS-1 submit] Dry-run only: would submit {len(remaining)} jobs to schedd={schedd_label} "
            f"(first 5: {[j['job_id'] for j in remaining[:5]]})"
        )
        return

    calypso_lib_dir = resolve_calypso_lib_dir(args.calypso_lib_dir)
    binary_path = Path(args.binary).expanduser()
    calib_dir = Path(args.calib_dir).expanduser()

    # Always bundle ALL planned job_specs (never only `remaining`), so prior-wave/retrying jobs stay intact
    bundle_path = write_worker_bundle(stage_dir, jobs, calypso_lib_dir, binary_path, calib_dir)
    runner_path = write_runner_script(stage_dir, eos_subdir)
    bundle_mb = bundle_path.stat().st_size / (1024.0 * 1024.0)
    print(f"[BS-1 submit] Bundle: {bundle_path} ({bundle_mb:.2f} MB < {MAX_BUNDLE_MB:.0f} MB cap)")

    if args.run_local:
        for j in remaining:
            subprocess.run(
                ["bash", str(runner_path), j["job_id"], j["keys_file"], j["keys_root"]],
                cwd=str(stage_dir),
                check=True,
            )
        return

    args_file = stage_dir / "pending_jobs.args"
    args_lines = [f"{j['job_id']} {j['keys_file']} {j['keys_root']}" for j in remaining]
    args_file.write_text("\n".join(args_lines) + "\n")

    sub_text = f"""universe = vanilla
initialdir = {stage_dir}
executable = /bin/bash
transfer_executable = False
arguments = {runner_path.name} $(job_id) $(keys_file)
should_transfer_files = YES
when_to_transfer_output = ON_EXIT
transfer_input_files = {runner_path},{bundle_path},$(keys_path)
transfer_output_files = ""
MY.SendCredential = True
requirements = (OpSysAndVer =?= "AlmaLinux9")
request_cpus = 1
request_memory = {args.memory_mb}M
request_disk = {args.disk_mb}M
max_retries = 2
+JobFlavour = "{args.flavour}"
output = logs/bs_hits_$(ClusterId)_$(Process).out
error = logs/bs_hits_$(ClusterId)_$(Process).err
log = logs/condor_bs_hits.log
queue job_id,keys_file,keys_path from {args_file}
"""
    sub_file = stage_dir / "submit_bs_hits.sub"
    sub_file.write_text(sub_text)

    print(f"[BS-1 submit] Schedd: {schedd_label} (monitor: {format_condor_q_hint(chosen_schedd)})")
    sub_env = build_condor_submit_env(chosen_schedd, timeout_sec=120)
    submit_cmd = build_condor_submit_cmd(sub_file, chosen_schedd)
    res = subprocess.run(submit_cmd, cwd=str(stage_dir), env=sub_env, capture_output=True, text=True)
    print(res.stdout.strip())
    if res.returncode != 0:
        print(res.stderr, file=sys.stderr)
        raise SystemExit(res.returncode)
    print(
        f"[BS-1 submit] Submitted {len(remaining)} jobs to {schedd_label}. "
        f"Query status with: {format_condor_q_hint(chosen_schedd)}"
    )


if __name__ == "__main__":
    main()
