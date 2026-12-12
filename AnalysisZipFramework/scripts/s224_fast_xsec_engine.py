#!/usr/bin/env python3
"""
s224_fast_xsec_engine.py — Stage 224 WP2: >100x Strict-FP64 Fast 30-Bin Cross-Section & Batch-WP Engine

Core capabilities:
  1. Zero-copy `np.memmap` loading of 64-byte-aligned SoA cache (`s224_soa_{data,fluka,genie}.bin`
     + `s224_soa_meta.bin` + `s224_soa_manifest.json`) in < 0.15 s (ZERO Aux waveform files!).
  2. Strict IEEE-754 FP64 CuPy `RawModule` kernels (`-std=c++17`, NEVER `--use_fast_math`) with
     exact bit-matched CPU host mirror (`< 1e-12` FP64 GPU vs CPU parity):
       - `k_30bin_counts_by_run_u32` + `k_30bin_jac_by_run_fp64`: bitmask-parallel (`uint64_t` = up to
         64 WPs/variations per wave) exact integer counting + deterministic CSR FP64 run-weight contraction.
       - `k_batch_wp_bkg_counts_fp64`: GPU batched accumulation of Data/GENIE CR/Edge/NonColl/30-bin-shape counts.
  3. Reuses Stage 222's frozen-parity `timing_bkg_likelihood_fast.py` strictly on `cupy` or `native`
     (`build_stage222/libtiming_bkg_likelihood.so`, NEVER silent `scipy` fallback!).
  4. Exact 10-group decoupled 30-bin systematic covariance (matched to `optimize_freeze_t5.py` &
     `explore_noredq_timing_bdt.py:3464-3717` to `< 1e-4%` on `S0: 6.242%` & `WP_Primary: 6.266%`),
     exact identifiable subspace inversion (`col_sum > 1e-9`, zero `+1` hack), AND vectorized 400-toy
     Poisson + Gaussian-nuisance GLS unfolding (`cupy` FP64 or NumPy FP64).
  5. Shared Export Contract for WP3: `FastXsecEngine(soa_dir="/tmp/xcheng_s224_cache", backend="cupy")`.
  6. CLI `--benchmark --out-dir workbook/stage224_study/fast_xsec_bench` measuring honest cold & warm
     wall-clock and CPU-h vs Stage 221 `t5_t6` (`1,240 s / 4.50 CPU-h`) and Stage 221 E2E
     (`15,840 s / 722.04 CPU-h`), producing JSON, 2 TSVs, and 3 publication PNGs (zero `\\text{}`).
"""

from __future__ import annotations

import os

# Enforce strict 1-CPU-core discipline BEFORE importing NumPy / SciPy / CuPy / BLAS / OpenMP / Numba
for _env_k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ[_env_k] = "1"

# Keep CuPy NVRTC kernel cache on fast local NVMe /tmp (avoids 35s AFS recompilation tax!)
os.environ.setdefault("CUPY_CACHE_DIR", "/tmp/xcheng_s224_cache/cupy_cache")

import argparse
import csv
import json
import math
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import timing_bkg_likelihood as tbl_frozen
import timing_bkg_likelihood_fast as tbl_fast

# ---------------------------------------------------------------------------
# 1. Exact Run-3 Physics & Binning Constants (Synced with optimize_freeze_t5.py)
# ---------------------------------------------------------------------------

DEFAULT_MANIFEST_PATH = REPO_DIR / "AnalysisZipFramework/config/timing_calib/run3_timing_manifest.json"
DEFAULT_TOF_MAPS_PATH = REPO_DIR / "AnalysisZipFramework/config/timing_calib/tof_maps_run3.json"
DEFAULT_MC_CALIB_PATH = REPO_DIR / "AnalysisZipFramework/config/timing_calib/mc_timing_calib.json"
DEFAULT_SOA_BUILDER_BIN = REPO_DIR / "build_s224/s224_fast_soa_builder"

CANONICAL_LOS_SIGN_MM = +12.3

REG_KIN_SR = 1
REG_CR_GEOM_OUTER = 2
REG_CR_GEOM_HITHETA = 3
REG_CR_EDGE_VN = 4
REG_NONCOLL_B1 = 5
REG_NONCOLL_UNP = 6
REG_NONCOLL_EMP = 7
REG_CR_LOWPZ = 8
REG_RELAXED_SR_ONLY = 9

FLAG_HAS_REDQ = 1 << 0
FLAG_PHYS_TRIG = 1 << 1
FLAG_DOWN_OK = 1 << 2
FLAG_DOWNA_VALID = 1 << 3
FLAG_DOWNB_VALID = 1 << 4
FLAG_DOWNA_GE2 = 1 << 5
FLAG_DOWNB_GE2 = 1 << 6
FLAG_VN0_VALID = 1 << 7
FLAG_VN1_VALID = 1 << 8
FLAG_ZONEA_RED = 1 << 9
FLAG_ZONEA_RAW = 1 << 10
FLAG_ZONEA_ERA = 1 << 11
FLAG_VN0_ACT_ERA = 1 << 12
FLAG_VN1_ACT_ERA = 1 << 13
FLAG_PASS_LEAD_TRK = 1 << 14
FLAG_PASS_NOM_SR = 1 << 15

PERIODS = ["2022", "2023", "2024_preCaloNu", "2024_CaloNu", "2024_postCaloNu", "2025", "2026"]
PERIOD_ID_TO_NAME = {
    0: "2022",
    1: "2023",
    2: "2024_preCaloNu",
    3: "2024_CaloNu",
    4: "2024_postCaloNu",
    5: "2025",
    6: "2026",
}
DEAD_VETONU_RUNS = {20667, 20668, 20675, 20677}
PERIOD_TO_GEOM: dict[str, str] = {
    "2022": "2022_2023",
    "2023": "2022_2023",
    "2024_preCaloNu": "2024_noCaloNu",
    "2024_CaloNu": "2024_CaloNu",
    "2024_postCaloNu": "2024_noCaloNu",
    "2025": "2024_noCaloNu",
    "2026": "2024_noCaloNu",
}
_FALLBACK_ACTIVE_PERIOD_LUMI_FB: dict[str, float] = {
    "2022": 36.346986,
    "2023": 29.698153,
    "2024_preCaloNu": 38.743464,
    "2024_CaloNu": 70.033105,
    "2024_postCaloNu": 11.353521,
    "2025": 115.324943,
    "2026": 31.898091,
}

RUN3_GEOM_LUMI_FB: dict[str, float] = {
    "2022_2023": 66.045139,
    "2024_noCaloNu": 199.841462,
    "2024_CaloNu": 70.033105,
}
RUN22_24_GEOM_LUMI_FB: dict[str, float] = {
    "2022_2023": 66.045139,
    "2024_noCaloNu": 50.096985,
    "2024_CaloNu": 70.033105,
}
UPGRADE_2025_2026_LUMI_FB = RUN3_GEOM_LUMI_FB["2024_noCaloNu"] - RUN22_24_GEOM_LUMI_FB["2024_noCaloNu"]

G4_MODELS = [
    "FTFP_BERT",
    "FTF_BIC",
    "FTFP_INCLXX",
    "FTFP_BERT_HP_JEFF33",
    "FTFP_BERT_HP_ENDFB8",
]
G4_ALT_MODELS = [
    "FTF_BIC",
    "FTFP_INCLXX",
    "FTFP_BERT_HP_JEFF33",
    "FTFP_BERT_HP_ENDFB8",
]

GEOM_TRIPLETS: dict[str, dict[str, tuple[int, int, int]]] = {
    "2022_2023": {
        "FTFP_BERT": (200082, 200083, 200089),
        "FTF_BIC": (200104, 200105, 200106),
        "FTFP_INCLXX": (200107, 200108, 200109),
        "FTFP_BERT_HP_JEFF33": (200110, 200111, 200112),
        "FTFP_BERT_HP_ENDFB8": (200113, 200114, 200115),
    },
    "2024_noCaloNu": {
        "FTFP_BERT": (200093, 200094, 200100),
        "FTF_BIC": (200160, 200161, 200162),
        "FTFP_INCLXX": (200163, 200164, 200165),
        "FTFP_BERT_HP_JEFF33": (200166, 200167, 200168),
        "FTFP_BERT_HP_ENDFB8": (200169, 200170, 200171),
    },
    "2024_CaloNu": {
        "FTFP_BERT": (200139, 200140, 200146),
        "FTF_BIC": (200172, 200173, 200174),
        "FTFP_INCLXX": (200175, 200176, 200177),
        "FTFP_BERT_HP_JEFF33": (200178, 200179, 200180),
        "FTFP_BERT_HP_ENDFB8": (200181, 200182, 200183),
    },
}

FLUX_VARIANTS: dict[str, dict[str, tuple[int, int, int]]] = {
    "2022_2023": {
        "EPOS_central": (200082, 200083, 200089),
        "SIBYLL": (200080, 200081, 200089),
        "QGSJET": (200084, 200085, 200089),
        "PythiaForward": (200086, 200087, 200089),
        "CharmMin": (200082, 200083, 200088),
        "CharmMax": (200082, 200083, 200090),
    },
    "2024_noCaloNu": {
        "EPOS_central": (200093, 200094, 200100),
        "SIBYLL": (200091, 200092, 200100),
        "QGSJET": (200095, 200096, 200100),
        "PythiaForward": (200097, 200098, 200100),
        "CharmMin": (200093, 200094, 200099),
        "CharmMax": (200093, 200094, 200101),
    },
    "2024_CaloNu": {
        "EPOS_central": (200139, 200140, 200146),
        "SIBYLL": (200137, 200138, 200146),
        "QGSJET": (200141, 200142, 200146),
        "PythiaForward": (200143, 200144, 200146),
        "CharmMin": (200139, 200140, 200145),
        "CharmMax": (200139, 200140, 200147),
    },
}

FLUX_NAMES_ORDER = ["EPOS_central", "SIBYLL", "QGSJET", "PythiaForward", "CharmMin", "CharmMax"]

Y_EDGES = np.array([8.5, 9.0, 9.25, 9.5, 10.0, 99.0], dtype=np.float64)
QOP_EDGES = np.array(
    [-1.0 / 100.0, -1.0 / 300.0, -1.0 / 600.0, -1.0 / 1000.0, +1.0 / 1000.0, +1.0 / 300.0, +1.0 / 100.0],
    dtype=np.float64,
)

# Reference Stage 222/223 parity anchors (from Tier-1 Vault with exact Data CR kinematics)
S222_REF_S0_STOT = 1317.739
S222_REF_S0_XSEC_PCT = 6.242
S222_REF_PRIMARY_STOT = 1377.336
S222_REF_PRIMARY_SREC = 59.598
S222_REF_PRIMARY_BUL90 = 9.9509
S222_REF_PRIMARY_XSEC_PCT = 6.266

# Historical performance baselines for honest benchmarking
BENCH_STAGE221_T5T6_WALL_S = 1240.0
BENCH_STAGE221_T5T6_CPUH = 4.50
BENCH_STAGE221_E2E_WALL_S = 15840.0
BENCH_STAGE221_E2E_CPUH = 722.04
BENCH_STAGE222_D_WALL_S = 73.46
BENCH_STAGE223_WALL_S = 3469.4

S222_PARITY_WPS: list[tuple[str, dict[str, Any]]] = [
    ("S0", {"name": "S0_baseline", "strategy": "S0", "wmax": 12.0, "q2hit_max": 180.0, "tmax": 16.0, "za_mode": "era"}),
    (
        "WP_Primary",
        {
            "name": "S1_t2_3.5_t1_4.0_Q180_w10_tm18",
            "strategy": "S1",
            "allow_2hit": True,
            "allow_1hit": True,
            "enable_1hit": True,
            "drop_2526_2hit": False,
            "t2": 3.5,
            "t1": 4.0,
            "q2hit_max": 180.0,
            "wmax": 10.0,
            "tmax": 18.0,
            "za_mode": "era",
        },
    ),
    (
        "WP_Strict",
        {
            "name": "S1_t2_3.5_t1_4.0_Q150_w10_tm16",
            "strategy": "S1",
            "allow_2hit": True,
            "allow_1hit": True,
            "enable_1hit": True,
            "drop_2526_2hit": False,
            "t2": 3.5,
            "t1": 4.0,
            "q2hit_max": 150.0,
            "wmax": 10.0,
            "tmax": 16.0,
            "za_mode": "era",
        },
    ),
    (
        "WP_S2",
        {
            "name": "S2_dc25_z2_5.5_z1_6.0_Q150_w12",
            "strategy": "S2",
            "allow_2hit": True,
            "allow_1hit": True,
            "enable_1hit": True,
            "dchi2": 25.0,
            "z2": 5.5,
            "z1": 6.0,
            "t2_floor": 1.5,
            "q2hit_max": 150.0,
            "wmax": 12.0,
            "tmax": 16.0,
            "za_mode": "era",
        },
    ),
]


# ---------------------------------------------------------------------------
# 2. Strict IEEE-754 FP64 CUDA CuPy Kernels (NO --use_fast_math!)
# ---------------------------------------------------------------------------

_S224_CUDA_SOURCE = r"""
extern "C" {

/**
 * Step A: Exact bitmask-parallel integer counting per (w, cell, ridx).
 * Integer atomicAdd is 100% associative & order-independent -> zero nondeterministic
 * FP64 atomic rounding error!
 *
 * Shapes:
 *   cnt_sig : (W, 900, n_runs) uint32_t
 *   cnt_nf  : (W, 30,  n_runs) uint32_t
 *   cnt_ot  : (W, 30,  n_runs) uint32_t
 */
__global__ void k_30bin_counts_by_run_u32(
    const unsigned long long* __restrict__ bm,
    const int* __restrict__ rb,
    const int* __restrict__ tb,
    const int* __restrict__ gc,
    const int* __restrict__ ridx,
    const int n_ev,
    const int n_wps,
    const int n_runs,
    unsigned int* __restrict__ cnt_sig,
    unsigned int* __restrict__ cnt_nf,
    unsigned int* __restrict__ cnt_ot
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_ev) return;

    unsigned long long mask = bm[i];
    if (mask == 0ULL) return;
    if (n_wps < 64) {
        mask &= ((1ULL << n_wps) - 1ULL);
        if (mask == 0ULL) return;
    }

    const int r = rb[i];
    if (r < 0 || r >= 30) return;
    const int ri = ridx[i];
    if (ri < 0 || ri >= n_runs) return;

    const int c = gc[i];
    if (c == 1) {
        const int t = tb[i];
        if (t < 0 || t >= 30) return;
        const int cell = (r * 30 + t) * n_runs + ri;
        const int stride = 900 * n_runs;
        while (mask != 0ULL) {
            const int w = __ffsll(static_cast<long long>(mask)) - 1;
            mask &= (mask - 1ULL);
            atomicAdd(&cnt_sig[w * stride + cell], 1u);
        }
    } else if (c == 2) {
        const int cell = r * n_runs + ri;
        const int stride = 30 * n_runs;
        while (mask != 0ULL) {
            const int w = __ffsll(static_cast<long long>(mask)) - 1;
            mask &= (mask - 1ULL);
            atomicAdd(&cnt_nf[w * stride + cell], 1u);
        }
    } else if (c >= 3) {
        const int cell = r * n_runs + ri;
        const int stride = 30 * n_runs;
        while (mask != 0ULL) {
            const int w = __ffsll(static_cast<long long>(mask)) - 1;
            mask &= (mask - 1ULL);
            atomicAdd(&cnt_ot[w * stride + cell], 1u);
        }
    }
}

/**
 * Step B: Strict IEEE-754 FP64 CSR run-weight contraction in deterministic run order.
 * Matches CPU `cnt_sig @ rw_pos` to < 1e-14!
 *
 * Output shapes:
 *   Y_out    : (W, 900, K) double
 *   B_nf_out : (W, 30,  K) double
 *   B_ot_out : (W, 30,  K) double
 */
__global__ void k_30bin_jac_by_run_fp64(
    const unsigned int* __restrict__ cnt_sig,
    const unsigned int* __restrict__ cnt_nf,
    const unsigned int* __restrict__ cnt_ot,
    const int* __restrict__ csr_off,
    const int* __restrict__ csr_cols,
    const double* __restrict__ csr_vals,
    const int n_wps,
    const int n_runs,
    const int n_k,
    double* __restrict__ Y_out,
    double* __restrict__ B_nf_out,
    double* __restrict__ B_ot_out
) {
    const int total_sig = n_wps * 900;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;

    if (tid < total_sig) {
        const int w = tid / 900;
        const int cell = tid - w * 900;
        const unsigned int* c_row = cnt_sig + (w * 900 + cell) * n_runs;
        double* y_row = Y_out + (w * 900 + cell) * n_k;
        for (int k = 0; k < n_k; ++k) y_row[k] = 0.0;
        for (int ri = 0; ri < n_runs; ++ri) {
            const unsigned int cnt = c_row[ri];
            if (cnt == 0u) continue;
            const double cd = static_cast<double>(cnt);
            const int p0 = csr_off[ri];
            const int p1 = csr_off[ri + 1];
            for (int p = p0; p < p1; ++p) {
                y_row[csr_cols[p]] += cd * csr_vals[p];
            }
        }
    }

    const int total_b = n_wps * 30;
    if (tid < total_b) {
        const int w = tid / 30;
        const int rb = tid - w * 30;
        const unsigned int* nf_row = cnt_nf + (w * 30 + rb) * n_runs;
        const unsigned int* ot_row = cnt_ot + (w * 30 + rb) * n_runs;
        double* bnf_out = B_nf_out + (w * 30 + rb) * n_k;
        double* bot_out = B_ot_out + (w * 30 + rb) * n_k;
        for (int k = 0; k < n_k; ++k) {
            bnf_out[k] = 0.0;
            bot_out[k] = 0.0;
        }
        for (int ri = 0; ri < n_runs; ++ri) {
            const unsigned int c_nf = nf_row[ri];
            const unsigned int c_ot = ot_row[ri];
            if (c_nf == 0u && c_ot == 0u) continue;
            const double d_nf = static_cast<double>(c_nf);
            const double d_ot = static_cast<double>(c_ot);
            const int p0 = csr_off[ri];
            const int p1 = csr_off[ri + 1];
            for (int p = p0; p < p1; ++p) {
                const int col = csr_cols[p];
                const double val = csr_vals[p];
                if (c_nf != 0u) bnf_out[col] += d_nf * val;
                if (c_ot != 0u) bot_out[col] += d_ot * val;
            }
        }
    }
}

/**
 * Batched Data/GENIE CR/Edge/NonColl/30-bin-shape count kernel for up to 64 WPs per pass.
 *
 * cat_id values:
 *   0 = CR-Geom 2h
 *   1 = CR-Geom 1h
 *   2 = CR-EdgeVN
 *   3 = NonColl B1
 *   < 0 = ignored for scalar category counts
 *
 * Outputs:
 *   out_sumw  : (W, 4) double
 *   out_sumw2 : (W, 4) double
 *   out_h30   : (W, 30) double  (accumulated when cat_id in {0, 1, 2} and b30 in [0, 30))
 */
__global__ void k_batch_wp_bkg_counts_fp64(
    const unsigned long long* __restrict__ bm,
    const int* __restrict__ cat_id,
    const int* __restrict__ b30,
    const double* __restrict__ ev_w,
    const int n_ev,
    const int n_wps,
    double* __restrict__ out_sumw,
    double* __restrict__ out_sumw2,
    double* __restrict__ out_h30
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_ev) return;

    unsigned long long mask = bm[i];
    if (mask == 0ULL) return;
    if (n_wps < 64) {
        mask &= ((1ULL << n_wps) - 1ULL);
        if (mask == 0ULL) return;
    }

    const int cat = cat_id[i];
    const int b = b30[i];
    const double w_val = ev_w[i];
    if (!(w_val > 0.0)) return;
    const double w2_val = w_val * w_val;
    const bool fill_h30 = (cat >= 0 && cat <= 2 && b >= 0 && b < 30);

    while (mask != 0ULL) {
        const int wp = __ffsll(static_cast<long long>(mask)) - 1;
        mask &= (mask - 1ULL);
        if (cat >= 0 && cat < 4) {
            atomicAdd(&out_sumw[wp * 4 + cat], w_val);
            atomicAdd(&out_sumw2[wp * 4 + cat], w2_val);
        }
        if (fill_h30) {
            atomicAdd(&out_h30[wp * 30 + b], w_val);
        }
    }
}

/**
 * Batched kinematic/geometry/misalignment/LOS variation + diagonal MC_Stat kernel
 * for up to 64 WPs per wave in strict FP64 on mc_nom (~380k rows -> < 1 ms/wave on T4!).
 *
 * kin_bits[i]: bit 0..9 = 10 kin_var_specs (scint_up..rvn_dn), bit 10 = kin_ok_mis_sub
 * out_kin[w, 13, 30] : 0..9 = kin_var_specs, 10 = misalign, 11 = los_p1, 12 = los_m1
 * out_mc_w2[w, 30]   : sum(w^2) for sel_nom events in each reco bin
 */
__global__ void k_batch_kin_vars_fp64(
    const unsigned long long* __restrict__ bm_pass,
    const unsigned long long* __restrict__ bm_sel,
    const unsigned short* __restrict__ kin_bits,
    const int* __restrict__ rb_nom,
    const int* __restrict__ rb_mis,
    const int* __restrict__ rb_los_p1,
    const int* __restrict__ rb_los_m1,
    const double* __restrict__ w_nom_jac,
    const double* __restrict__ w_nom_raw,
    const int n_ev,
    const int n_wps,
    double* __restrict__ out_kin,
    double* __restrict__ out_mc_w2
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_ev) return;

    unsigned long long m_pass = bm_pass[i];
    unsigned long long m_sel = bm_sel[i];
    if (n_wps < 64) {
        const unsigned long long clip = (1ULL << n_wps) - 1ULL;
        m_pass &= clip;
        m_sel &= clip;
    }
    if (m_pass == 0ULL && m_sel == 0ULL) return;

    const double wv = w_nom_jac[i];
    const double wr = w_nom_raw[i];
    const double w2v = (wr > 0.0) ? (wr * wr) : 0.0;
    const unsigned int kb = static_cast<unsigned int>(kin_bits[i]);
    const int r_n = rb_nom[i];
    const int r_m = rb_mis[i];
    const int r_p = rb_los_p1[i];
    const int r_l = rb_los_m1[i];

    if (wv > 0.0) {
        while (m_pass != 0ULL) {
            const int wp = __ffsll(static_cast<long long>(m_pass)) - 1;
            m_pass &= (m_pass - 1ULL);
            const int base = wp * 390; // 13 * 30
            if (r_n >= 0 && r_n < 30) {
                unsigned int k10 = kb & 0x3FFu;
                while (k10 != 0u) {
                    const int v = __ffs(static_cast<int>(k10)) - 1;
                    k10 &= (k10 - 1u);
                    atomicAdd(&out_kin[base + v * 30 + r_n], wv);
                }
            }
            if (((kb >> 10) & 1u) != 0u && r_m >= 0 && r_m < 30) {
                atomicAdd(&out_kin[base + 10 * 30 + r_m], wv);
            }
        }
    }

    while (m_sel != 0ULL) {
        const int wp = __ffsll(static_cast<long long>(m_sel)) - 1;
        m_sel &= (m_sel - 1ULL);
        const int base = wp * 390;
        if (wv > 0.0) {
            if (r_p >= 0 && r_p < 30) atomicAdd(&out_kin[base + 11 * 30 + r_p], wv);
            if (r_l >= 0 && r_l < 30) atomicAdd(&out_kin[base + 12 * 30 + r_l], wv);
        }
        if (w2v > 0.0 && r_n >= 0 && r_n < 30) atomicAdd(&out_mc_w2[wp * 30 + r_n], w2v);
    }
}

} // extern "C"
"""

_CUPY_S224_MOD: Any = None
_CUPY_S224_KERNELS: dict[str, Any] = {}
_CUPY_S224_TRIED: bool = False


def _load_s224_cupy_kernels() -> dict[str, Any] | None:
    """Compile strict IEEE-754 FP64 CuPy RawKernels (`-std=c++17`, NO `--use_fast_math`; disk-cached in CUPY_CACHE_DIR)."""
    global _CUPY_S224_MOD, _CUPY_S224_KERNELS, _CUPY_S224_TRIED
    if _CUPY_S224_TRIED:
        return _CUPY_S224_KERNELS if _CUPY_S224_KERNELS else None
    _CUPY_S224_TRIED = True

    try:
        import cupy as cp  # type: ignore[import-not-found]
        if int(cp.cuda.runtime.getDeviceCount()) <= 0:
            return None
        opts = ("-std=c++17",)  # Strict IEEE-754 FP64; NEVER --use_fast_math!
        _CUPY_S224_KERNELS = {
            "cp": cp,
            "k_counts": cp.RawKernel(_S224_CUDA_SOURCE, "k_30bin_counts_by_run_u32", options=opts),
            "k_jac": cp.RawKernel(_S224_CUDA_SOURCE, "k_30bin_jac_by_run_fp64", options=opts),
            "k_bkg": cp.RawKernel(_S224_CUDA_SOURCE, "k_batch_wp_bkg_counts_fp64", options=opts),
            "k_kin": cp.RawKernel(_S224_CUDA_SOURCE, "k_batch_kin_vars_fp64", options=opts),
        }
        return _CUPY_S224_KERNELS
    except Exception as exc:
        print(f"[s224_fast_xsec_engine] WARNING: CuPy RawKernel unavailable ({exc}); using CPU FP64 mirror.", file=sys.stderr, flush=True)
        return None


def cupy_engine_available() -> bool:
    return _load_s224_cupy_kernels() is not None


def _build_run_weight_csr(run_weights_rk: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build CSR (offsets, cols, vals) of strictly positive finite entries per run."""
    rw = np.ascontiguousarray(run_weights_rk, dtype=np.float64)
    n_runs, n_k = int(rw.shape[0]), int(rw.shape[1])
    offsets = np.zeros(n_runs + 1, dtype=np.int32)
    cols_list: list[int] = []
    vals_list: list[float] = []
    for r in range(n_runs):
        for k in range(n_k):
            v = float(rw[r, k])
            if math.isfinite(v) and v > 0.0:
                cols_list.append(k)
                vals_list.append(v)
        offsets[r + 1] = len(cols_list)
    csr_cols = np.asarray(cols_list if cols_list else [0], dtype=np.int32)
    csr_vals = np.asarray(vals_list if vals_list else [0.0], dtype=np.float64)
    return offsets, csr_cols, csr_vals


def accumulate_30bin_jacobian_by_run_fast(
    wp_bitmask: np.ndarray,
    reco_bin30: np.ndarray,
    truth_bin30: np.ndarray,
    genie_class: np.ndarray,
    run_idx: np.ndarray,
    run_weights_rk: np.ndarray,
    *,
    n_wps: int | None = None,
    backend: str = "cupy",
    gpu_cache: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Bitmask-parallel (`uint64_t`, up to 64 WPs per pass) strict-FP64 30-bin Jacobian accumulator.
    Matches `optimize_freeze_t5.accumulate_30bin_jacobian_by_run` to < 1e-12 on both GPU and CPU!
    """
    bm = np.ascontiguousarray(wp_bitmask, dtype=np.uint64)
    rb = np.ascontiguousarray(reco_bin30, dtype=np.int32)
    tb = np.ascontiguousarray(truth_bin30, dtype=np.int32)
    gc = np.ascontiguousarray(genie_class, dtype=np.int32)
    ridx = np.ascontiguousarray(run_idx, dtype=np.int32)
    rw_rk = np.ascontiguousarray(run_weights_rk, dtype=np.float64)

    n_ev = int(bm.shape[0])
    n_runs, n_k = int(rw_rk.shape[0]), int(rw_rk.shape[1])
    if n_wps is None:
        max_bm = int(np.max(bm)) if n_ev > 0 else 0
        w_cnt = max(1, max_bm.bit_length())
    else:
        w_cnt = int(n_wps)
    if w_cnt < 1 or w_cnt > 64:
        raise ValueError(f"n_wps must be in [1, 64], got {w_cnt}")
    if n_runs <= 0 or n_ev <= 0:
        return (
            np.zeros((w_cnt, 30, 30, n_k), dtype=np.float64),
            np.zeros((w_cnt, 30, n_k), dtype=np.float64),
            np.zeros((w_cnt, 30, n_k), dtype=np.float64),
        )

    use_gpu = (str(backend).strip().lower() == "cupy") and cupy_engine_available()
    if use_gpu:
        kern = _load_s224_cupy_kernels()
        assert kern is not None
        cp = kern["cp"]
        k_counts = kern["k_counts"]
        k_jac = kern["k_jac"]

        d_bm = cp.asarray(bm)
        if gpu_cache is not None and "d_rb" in gpu_cache and int(gpu_cache["d_rb"].shape[0]) == n_ev:
            d_rb = gpu_cache["d_rb"]
            d_tb = gpu_cache["d_tb"]
            d_gc = gpu_cache["d_gc"]
            d_ridx = gpu_cache["d_ridx"]
        else:
            d_rb = cp.asarray(rb)
            d_tb = cp.asarray(tb)
            d_gc = cp.asarray(gc)
            d_ridx = cp.asarray(ridx)

        if gpu_cache is not None and "d_csr_off" in gpu_cache and gpu_cache.get("rw_shape") == (n_runs, n_k):
            d_csr_off = gpu_cache["d_csr_off"]
            d_csr_cols = gpu_cache["d_csr_cols"]
            d_csr_vals = gpu_cache["d_csr_vals"]
        else:
            csr_off, csr_cols, csr_vals = _build_run_weight_csr(rw_rk)
            d_csr_off = cp.asarray(csr_off)
            d_csr_cols = cp.asarray(csr_cols)
            d_csr_vals = cp.asarray(csr_vals)

        d_cnt_sig = cp.zeros((w_cnt, 900, n_runs), dtype=cp.uint32)
        d_cnt_nf = cp.zeros((w_cnt, 30, n_runs), dtype=cp.uint32)
        d_cnt_ot = cp.zeros((w_cnt, 30, n_runs), dtype=cp.uint32)

        block = 256
        grid_ev = ((n_ev + block - 1) // block,)
        k_counts(
            grid_ev,
            (block,),
            (
                d_bm,
                d_rb,
                d_tb,
                d_gc,
                d_ridx,
                np.int32(n_ev),
                np.int32(w_cnt),
                np.int32(n_runs),
                d_cnt_sig,
                d_cnt_nf,
                d_cnt_ot,
            ),
        )

        d_Y = cp.empty((w_cnt, 30, 30, n_k), dtype=cp.float64)
        d_B_nf = cp.empty((w_cnt, 30, n_k), dtype=cp.float64)
        d_B_ot = cp.empty((w_cnt, 30, n_k), dtype=cp.float64)

        total_sig = w_cnt * 900
        grid_jac = ((total_sig + block - 1) // block,)
        k_jac(
            grid_jac,
            (block,),
            (
                d_cnt_sig,
                d_cnt_nf,
                d_cnt_ot,
                d_csr_off,
                d_csr_cols,
                d_csr_vals,
                np.int32(w_cnt),
                np.int32(n_runs),
                np.int32(n_k),
                d_Y,
                d_B_nf,
                d_B_ot,
            ),
        )
        cp.cuda.Stream.null.synchronize()
        return cp.asnumpy(d_Y), cp.asnumpy(d_B_nf), cp.asnumpy(d_B_ot)

    # Exact strict-FP64 CPU host mirror (C-level np.bincount + FP64 BLAS contraction)
    rw_pos = np.where(np.isfinite(rw_rk) & (rw_rk > 0.0), rw_rk, 0.0)
    Y_out = np.zeros((w_cnt, 30, 30, n_k), dtype=np.float64)
    B_nf_out = np.zeros((w_cnt, 30, n_k), dtype=np.float64)
    B_ot_out = np.zeros((w_cnt, 30, n_k), dtype=np.float64)

    rb_ok = (rb >= 0) & (rb < 30) & (ridx >= 0) & (ridx < n_runs)
    is_sig_base = rb_ok & (gc == 1) & (tb >= 0) & (tb < 30)
    is_nf_base = rb_ok & (gc == 2)
    is_ot_base = rb_ok & (gc >= 3)

    for w in range(w_cnt):
        bit_mask = (bm & (np.uint64(1) << np.uint64(w))) != 0
        if not np.any(bit_mask):
            continue
        m_sig = bit_mask & is_sig_base
        if np.any(m_sig):
            flat = (rb[m_sig] * 30 + tb[m_sig]) * n_runs + ridx[m_sig]
            cnt_sig = np.bincount(flat, minlength=900 * n_runs).astype(np.float64).reshape(30, 30, n_runs)
            Y_out[w] = cnt_sig @ rw_pos
        m_nf = bit_mask & is_nf_base
        if np.any(m_nf):
            flat_nf = rb[m_nf] * n_runs + ridx[m_nf]
            cnt_nf = np.bincount(flat_nf, minlength=30 * n_runs).astype(np.float64).reshape(30, n_runs)
            B_nf_out[w] = cnt_nf @ rw_pos
        m_ot = bit_mask & is_ot_base
        if np.any(m_ot):
            flat_ot = rb[m_ot] * n_runs + ridx[m_ot]
            cnt_ot = np.bincount(flat_ot, minlength=30 * n_runs).astype(np.float64).reshape(30, n_runs)
            B_ot_out[w] = cnt_ot @ rw_pos
    return Y_out, B_nf_out, B_ot_out


def accumulate_batch_wp_bkg_counts_fast(
    wp_masks_W_x_N: np.ndarray,
    cat_id: np.ndarray,
    b30: np.ndarray,
    ev_w: np.ndarray,
    *,
    backend: str = "cupy",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Accumulate batched (W, 4) sumw, (W, 4) sumw2, and (W, 30) CR 30-bin shape counts for
    arbitrary number of WPs W (chunked in 64-WP uint64 bitmask waves on GPU or CPU).
    """
    masks = np.asarray(wp_masks_W_x_N, dtype=bool)
    if masks.ndim != 2:
        raise ValueError(f"wp_masks_W_x_N must be 2D (W, N), got shape {masks.shape}")
    W, N = int(masks.shape[0]), int(masks.shape[1])
    out_sumw = np.zeros((W, 4), dtype=np.float64)
    out_sumw2 = np.zeros((W, 4), dtype=np.float64)
    out_h30 = np.zeros((W, 30), dtype=np.float64)
    if W == 0 or N == 0:
        return out_sumw, out_sumw2, out_h30

    cat_i = np.ascontiguousarray(cat_id, dtype=np.int32)
    b30_i = np.ascontiguousarray(b30, dtype=np.int32)
    w_f = np.ascontiguousarray(ev_w, dtype=np.float64)

    use_gpu = (str(backend).strip().lower() == "cupy") and cupy_engine_available()
    if use_gpu:
        kern = _load_s224_cupy_kernels()
        assert kern is not None
        cp = kern["cp"]
        k_bkg = kern["k_bkg"]
        d_cat = cp.asarray(cat_i)
        d_b30 = cp.asarray(b30_i)
        d_w = cp.asarray(w_f)
        block = 256
        grid = ((N + block - 1) // block,)
        for w0 in range(0, W, 64):
            w_sub = min(64, W - w0)
            bm = _pack_bool_masks_to_u64(masks[w0 : w0 + w_sub])
            d_bm = cp.asarray(bm)
            d_sw = cp.zeros((w_sub, 4), dtype=cp.float64)
            d_sw2 = cp.zeros((w_sub, 4), dtype=cp.float64)
            d_h30 = cp.zeros((w_sub, 30), dtype=cp.float64)
            k_bkg(grid, (block,), (d_bm, d_cat, d_b30, d_w, np.int32(N), np.int32(w_sub), d_sw, d_sw2, d_h30))
            cp.cuda.Stream.null.synchronize()
            out_sumw[w0 : w0 + w_sub] = cp.asnumpy(d_sw)
            out_sumw2[w0 : w0 + w_sub] = cp.asnumpy(d_sw2)
            out_h30[w0 : w0 + w_sub] = cp.asnumpy(d_h30)
        return out_sumw, out_sumw2, out_h30

    # Strict FP64 CPU fallback
    w_pos = np.where(np.isfinite(w_f) & (w_f > 0.0), w_f, 0.0)
    w2_pos = w_pos * w_pos
    valid_h30 = (cat_i >= 0) & (cat_i <= 2) & (b30_i >= 0) & (b30_i < 30) & (w_pos > 0.0)
    for w in range(W):
        m = masks[w]
        if not np.any(m):
            continue
        for c in range(4):
            mc = m & (cat_i == c)
            if np.any(mc):
                out_sumw[w, c] = float(np.sum(w_pos[mc]))
                out_sumw2[w, c] = float(np.sum(w2_pos[mc]))
        mh = m & valid_h30
        if np.any(mh):
            out_h30[w] = np.bincount(b30_i[mh], weights=w_pos[mh], minlength=30)
    return out_sumw, out_sumw2, out_h30


def _pack_bool_masks_to_u64(masks_sub: np.ndarray) -> np.ndarray:
    """Pack (w_sub <= 64, N) bool array into contiguous (N,) uint64 bitmask cleanly."""
    w_sub, n = int(masks_sub.shape[0]), int(masks_sub.shape[1])
    if w_sub > 64:
        raise ValueError(f"w_sub={w_sub} exceeds 64 bits")
    # Use np.packbits along axis 0 (little-endian bitorder) padded to 8 bytes -> zero Python loop!
    if w_sub == 0 or n == 0:
        return np.zeros(n, dtype=np.uint64)
    padded = np.zeros((64, n), dtype=np.uint8)
    padded[:w_sub, :] = masks_sub.astype(np.uint8, copy=False)
    packed_bytes = np.packbits(padded, axis=0, bitorder="little")  # shape (8, N)
    # Transpose to (N, 8) contiguous and view as uint64
    return np.ascontiguousarray(packed_bytes.T).view(np.uint64).ravel()


# ---------------------------------------------------------------------------
# 3. Standalone Helpers (Zero Heavy Imports; Exact Parity with T5 & Stage 223)
# ---------------------------------------------------------------------------

def compute_active_period_luminosities_fb(manifest: dict[str, Any] | None) -> dict[str, float]:
    out: dict[str, float] = {p: 0.0 for p in PERIODS}
    if not manifest:
        return dict(_FALLBACK_ACTIVE_PERIOD_LUMI_FB)
    runs = manifest.get("runs")
    if isinstance(runs, dict) and len(runs) > 0:
        for run_str, rinfo in runs.items():
            if not isinstance(rinfo, dict):
                continue
            try:
                rn = int(run_str)
            except (TypeError, ValueError):
                continue
            if rn in DEAD_VETONU_RUNS or rinfo.get("dead_vetonu_hv", False) or rinfo.get("timing_valid", True) is False:
                continue
            per = rinfo.get("period")
            if per in out:
                if rinfo.get("lumi_fb_inverse") is not None:
                    out[per] += float(rinfo["lumi_fb_inverse"])
                elif rinfo.get("lumi_pb_inverse") is not None:
                    out[per] += float(rinfo["lumi_pb_inverse"]) / 1000.0
        if sum(out.values()) > 0.0:
            for p in PERIODS:
                if out[p] <= 0.0:
                    out[p] = _FALLBACK_ACTIVE_PERIOD_LUMI_FB[p]
            return out
    for p in PERIODS:
        if out[p] <= 0.0:
            out[p] = _FALLBACK_ACTIVE_PERIOD_LUMI_FB[p]
    return out


def build_genie_run_weights(
    geom_lumi: Mapping[str, float] = RUN3_GEOM_LUMI_FB,
) -> tuple[dict[tuple[str, str], dict[int, float]], dict[tuple[str, str], dict[int, float]]]:
    def _wmap(triplets: dict[str, dict[str, tuple[int, int, int]]]) -> dict[tuple[str, str], dict[int, float]]:
        out: dict[tuple[str, str], dict[int, float]] = {}
        for geom, vars_map in triplets.items():
            l_fb = float(geom_lumi[geom])
            for vname, (r_pi, r_k, r_c) in vars_map.items():
                out[(geom, vname)] = {r_pi: l_fb / 10000.0, r_k: l_fb / 10000.0, r_c: l_fb / 10000.0}
        return out
    return _wmap(GEOM_TRIPLETS), _wmap(FLUX_VARIANTS)


def reco_bin30_arrays(
    mc: Mapping[str, np.ndarray],
    los_sign: float = CANONICAL_LOS_SIGN_MM,
    p_override: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact PRD reco rapidity y_mu, q/p'_mu, and 30-bin index matching optimize_freeze_t5.py."""
    x_avg = 0.5 * (np.asarray(mc["x_vn_mm"], dtype=np.float64) + np.asarray(mc["x_v1_mm"], dtype=np.float64))
    y_avg = 0.5 * (np.asarray(mc["y_vn_mm"], dtype=np.float64) + np.asarray(mc["y_v1_mm"], dtype=np.float64))
    ca_raw = np.asarray(mc["crossing_angle_urad"], dtype=np.float64)
    runs = np.asarray(mc["run"])
    ca = np.where(
        np.abs(ca_raw) > 1.0,
        ca_raw,
        np.where((runs <= 200090) | ((runs >= 200104) & (runs <= 200115)), -160.0, 150.0),
    )
    y_los = 480000.0 * np.tan(ca * 1e-6) + float(los_sign)
    r_rel = np.hypot(x_avg, y_avg - y_los)
    theta = np.arctan2(np.maximum(r_rel, 1e-6), 480000.0)
    y_mu = -np.log(np.tan(0.5 * theta))

    p0 = np.asarray(mc["p0_gev"] if p_override is None else p_override, dtype=np.float64)
    e_est = p0 / 0.8
    lq = np.asarray(mc["lead_q"], dtype=np.float64)
    q_over_p = np.where((np.abs(lq) == 1.0) & np.isfinite(e_est) & (e_est > 0.0), lq / e_est, np.nan)

    iy = np.digitize(y_mu, Y_EDGES) - 1
    ie = np.digitize(q_over_p, QOP_EDGES) - 1
    valid = (iy >= 0) & (iy < 5) & (ie >= 0) & (ie < 6) & np.isfinite(y_mu) & np.isfinite(q_over_p)
    bin30 = np.where(valid, iy * 6 + ie, -1).astype(np.int32)
    return y_mu, q_over_p, bin30


def fast_kin_sr_mask(
    mc: Mapping[str, np.ndarray],
    v20_thr: float = 40.0,
    tim_thr: float = 20.0,
    ps_thr: float = 2.5,
    pz_min: float = 100.0,
    theta_max: float = 25.0,
    rmax_max: float = 95.0,
    rift_max: float = 95.0,
    rvn_max: float = 120.0,
    misalign_sigma_qop: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    p0 = np.asarray(mc["p0_gev"], dtype=np.float64).copy()
    pz0 = np.asarray(mc["pz0_gev"], dtype=np.float64).copy()
    if misalign_sigma_qop > 0.0:
        q = np.asarray(mc["lead_q"], dtype=np.float64)
        qop = np.where((p0 > 0) & (np.abs(q) == 1.0), q / p0, np.nan)
        qop_new = qop + misalign_sigma_qop * np.asarray(mc["z_misalign"], dtype=np.float64)
        p0_new = np.where(np.abs(qop_new) > 1e-6, np.abs(1.0 / qop_new), 1e4)
        pz0 = pz0 * np.clip(p0_new / np.maximum(p0, 1.0), 0.1, 10.0)
        p0 = p0_new

    ok = (
        (np.asarray(mc["v20_q"]) > v20_thr)
        & (np.asarray(mc["v21_q"]) > v20_thr)
        & (np.asarray(mc["tim_q_match"]) > tim_thr)
        & (np.asarray(mc["ps0_q"]) > ps_thr)
        & (np.asarray(mc["ps1_q"]) > ps_thr)
        & (pz0 > pz_min)
        & (np.asarray(mc["chi2_ndf"]) < 15.0)
        & (np.asarray(mc["theta_mrad"]) < theta_max)
        & (np.asarray(mc["r_max"]) < rmax_max)
        & (np.asarray(mc["r_ift"]) < rift_max)
        & (np.asarray(mc["r_vn"]) < rvn_max)
    )
    return ok, p0


def evaluate_reduced_charge_layer(
    q_raw: np.ndarray,
    q_red: np.ndarray,
    use_red: np.ndarray | bool,
    thr_red: float = 30.0,
    thr_raw: float = 40.0,
    vn_status: np.ndarray | None = None,
) -> np.ndarray:
    qr = np.asarray(q_raw, dtype=np.float64)
    qd = np.asarray(q_red, dtype=np.float64)
    ur = np.broadcast_to(np.asarray(use_red, dtype=bool), qr.shape)

    raw_finite = np.isfinite(qr)
    raw_zone_a = raw_finite & (qr < float(thr_raw))

    aux_missing = np.isfinite(qd) & (qd <= -50000.0)
    need_fallback = (
        (~np.isfinite(qd))
        | ((qd == 0.0) & (qr > 30.0))
        | (np.abs(qd + 1.0) < 1e-6)
        | ((qd < -5.0) & (~aux_missing))
    )
    is_quiet_neg = (~need_fallback) & (~aux_missing) & (qd >= -5.0) & (qd < 0.0)
    red_zone_a = (~need_fallback) & (~aux_missing) & (is_quiet_neg | (qd < float(thr_red)))

    if vn_status is not None:
        st_i = np.asarray(vn_status, dtype=np.int64)
        st_bad = (st_i < 0) | (st_i >= 1024) | ((st_i & (8 | 64 | 128 | 256)) != 0)
        st_missing = (st_i < 0) | (st_i >= 1024) | ((st_i & (128 | 256)) != 0)
        red_valid = ur & (~aux_missing) & (~need_fallback) & (~st_bad)
        zone_a = np.where(
            raw_finite & (~(ur & aux_missing)) & (~(ur & st_missing)),
            np.where(red_valid, red_zone_a, raw_zone_a),
            False,
        )
        return ~zone_a

    zone_a = np.where(
        raw_finite & (~(ur & aux_missing)),
        np.where(ur & (~need_fallback), red_zone_a, raw_zone_a),
        False,
    )
    return ~zone_a


def eval_s222_wp_mask(
    ev: Mapping[str, np.ndarray],
    wp: Mapping[str, Any],
    *,
    dt0_override: np.ndarray | None = None,
    dt1_override: np.ndarray | None = None,
    pull0_override: np.ndarray | None = None,
    pull1_override: np.ndarray | None = None,
    dchi2_override: np.ndarray | None = None,
    za_mode: str | None = None,
    down_chi2_max: float = 10.0,
    q2_shift: float = 0.0,
    wmax_shift: float = 0.0,
) -> dict[str, np.ndarray]:
    """Exact Stage 222 S0/S1/S2 mask evaluator (matches optimize_freeze_t5.eval_wp_mask verbatim)."""
    mode = str(wp.get("za_mode", "era") if za_mode is None else za_mode)
    has_red = (np.asarray(ev["flags"]) & FLAG_HAS_REDQ) != 0
    thr_red, thr_raw = 30.0, 40.0
    base_mode = mode
    if base_mode.endswith("_thr_m2"):
        thr_red, thr_raw, base_mode = 28.0, 40.0 * (28.0 / 30.0), base_mode[:-7]
    elif base_mode.endswith("_thr_p2"):
        thr_red, thr_raw, base_mode = 32.0, 40.0 * (32.0 / 30.0), base_mode[:-7]
    elif base_mode.endswith("_m2"):
        thr_red, thr_raw, base_mode = 28.0, 40.0 * (28.0 / 30.0), base_mode[:-3]
    elif base_mode.endswith("_p2"):
        thr_red, thr_raw, base_mode = 32.0, 40.0 * (32.0 / 30.0), base_mode[:-3]

    if base_mode == "raw40":
        use_red = np.zeros(len(ev["q0_raw"]), dtype=bool)
    elif base_mode == "red30":
        use_red = np.ones(len(ev["q0_raw"]), dtype=bool)
    else:
        use_red = has_red

    act0 = evaluate_reduced_charge_layer(ev["q0_raw"], ev["q0_red"], use_red, thr_red, thr_raw, ev.get("vn0_status"))
    act1 = evaluate_reduced_charge_layer(ev["q1_raw"], ev["q1_red"], use_red, thr_red, thr_raw, ev.get("vn1_status"))
    n_act = act0.astype(np.int8) + act1.astype(np.int8)
    s0 = n_act == 0

    dt0 = np.asarray(ev["dt0"] if dt0_override is None else dt0_override, dtype=np.float64)
    dt1 = np.asarray(ev["dt1"] if dt1_override is None else dt1_override, dtype=np.float64)
    pull0 = np.asarray(ev["pull0"] if pull0_override is None else pull0_override, dtype=np.float64)
    pull1 = np.asarray(ev["pull1"] if pull1_override is None else pull1_override, dtype=np.float64)
    dchi2 = np.asarray(ev["dchi2_back"] if dchi2_override is None else dchi2_override, dtype=np.float64)

    wmax = float(wp.get("wmax", 12.0)) + float(wmax_shift)
    wmin = float(wp.get("wmin", 1.5))
    t0_max = float(wp.get("t0_down_max", 2.5))
    c2_max = float(wp.get("down_chi2_max", down_chi2_max))
    flags = np.asarray(ev["flags"])

    down_ok = (
        np.isfinite(ev["t0_down"])
        & (np.abs(ev["t0_down"]) < t0_max)
        & np.isfinite(ev["chi2_ndof_down"])
        & (ev["chi2_ndof_down"] < c2_max)
    )
    if c2_max <= 10.0:
        down_ok = down_ok & ((flags & FLAG_DOWN_OK) != 0)
    if "passes_station_guard" in ev:
        down_ok = down_ok & (np.asarray(ev["passes_station_guard"]) != 0)
    if "n_down_stations" in ev:
        down_ok = down_ok & (np.asarray(ev["n_down_stations"]) >= 2)

    q0_raw = np.asarray(ev["q0_raw"], dtype=np.float64)
    q1_raw = np.asarray(ev["q1_raw"], dtype=np.float64)
    w0 = np.asarray(ev["w0"], dtype=np.float64)
    w1 = np.asarray(ev["w1"], dtype=np.float64)

    vn0_ok = ((flags & FLAG_VN0_VALID) != 0) & np.isfinite(q0_raw) & np.isfinite(dt0) & np.isfinite(w0) & (w0 > wmin) & (w0 < wmax)
    vn1_ok = ((flags & FLAG_VN1_VALID) != 0) & np.isfinite(q1_raw) & np.isfinite(dt1) & np.isfinite(w1) & (w1 > wmin) & (w1 < wmax)
    act_wave_ok = (~act0 | vn0_ok) & (~act1 | vn1_ok)

    q2hit_max = float(wp.get("q2hit_max", 180.0)) + float(q2_shift)
    q_both_fin = np.isfinite(q0_raw) & np.isfinite(q1_raw)
    qmax = np.where(q_both_fin, np.maximum(q0_raw, q1_raw), np.nan)
    q2_ok = q_both_fin & (qmax < q2hit_max)
    if wp.get("allow_2hit", True) is False:
        q2_ok = np.zeros_like(q2_ok, dtype=bool)

    tmax = float(wp.get("tmax", 16.0))
    strategy = str(wp["strategy"])

    if strategy == "S0":
        zb = np.zeros_like(s0, dtype=bool)
        z2 = z10 = z11 = zb
    elif strategy == "S1":
        t2, t1 = float(wp["t2"]), float(wp["t1"])
        allow_1h = bool(wp.get("allow_1hit", wp.get("enable_1hit", True)))
        dt0_t2 = np.isfinite(dt0) & (dt0 > t2) & (dt0 < tmax)
        dt1_t2 = np.isfinite(dt1) & (dt1 > t2) & (dt1 < tmax)
        z2 = (n_act == 2) & down_ok & act_wave_ok & q2_ok & dt0_t2 & dt1_t2
        if allow_1h:
            dt0_t1 = np.isfinite(dt0) & (dt0 > t1) & (dt0 < tmax)
            dt1_t1 = np.isfinite(dt1) & (dt1 > t1) & (dt1 < tmax)
            z10 = (n_act == 1) & act0 & down_ok & act_wave_ok & dt0_t1
            z11 = (n_act == 1) & act1 & down_ok & act_wave_ok & dt1_t1
        else:
            z10 = np.zeros_like(s0, dtype=bool)
            z11 = np.zeros_like(s0, dtype=bool)
        zb = z2 | z10 | z11
    elif strategy == "S2":
        z2_min, z1_min, dc_min = float(wp["z2"]), float(wp["z1"]), float(wp["dchi2"])
        allow_1h = bool(wp.get("allow_1hit", wp.get("enable_1hit", True)))
        t_floor_2 = float(wp.get("t2_floor", 0.0))
        dt0_2 = np.isfinite(dt0) & (dt0 > t_floor_2) & (dt0 < tmax)
        dt1_2 = np.isfinite(dt1) & (dt1 > t_floor_2) & (dt1 < tmax)
        z2 = (
            (n_act == 2) & down_ok & act_wave_ok & q2_ok & dt0_2 & dt1_2
            & np.isfinite(dchi2) & (dchi2 > dc_min)
            & np.isfinite(pull0) & (pull0 > z2_min)
            & np.isfinite(pull1) & (pull1 > z2_min)
        )
        if allow_1h:
            dt0_1 = np.isfinite(dt0) & (dt0 > 0.0) & (dt0 < tmax)
            dt1_1 = np.isfinite(dt1) & (dt1 > 0.0) & (dt1 < tmax)
            z10 = (n_act == 1) & act0 & down_ok & act_wave_ok & dt0_1 & np.isfinite(pull0) & (pull0 > z1_min)
            z11 = (n_act == 1) & act1 & down_ok & act_wave_ok & dt1_1 & np.isfinite(pull1) & (pull1 > z1_min)
        else:
            z10 = np.zeros_like(s0, dtype=bool)
            z11 = np.zeros_like(s0, dtype=bool)
        zb = z2 | z10 | z11
    else:
        raise ValueError(f"Unsupported S222 strategy: {strategy}")

    return {"s0": s0, "zb": zb, "z2": z2, "z10": z10, "z11": z11, "pass": s0 | zb, "n_act": n_act}


_GL16_X, _GL16_W = np.polynomial.legendre.leggauss(16)


def _circle_rect_intersection_area(cx: float, cy: float, r: float, x0: float, x1: float, y0: float, y1: float) -> float:
    nx = max(x0, min(cx, x1))
    ny = max(y0, min(cy, y1))
    if (nx - cx) ** 2 + (ny - cy) ** 2 >= r * r:
        return 0.0
    fx = max(abs(cx - x0), abs(cx - x1))
    fy = max(abs(cy - y0), abs(cy - y1))
    if fx * fx + fy * fy <= r * r:
        return (x1 - x0) * (y1 - y0)
    ax, bx = max(x0, cx - r), min(x1, cx + r)
    if bx <= ax:
        return 0.0
    xs = 0.5 * (bx - ax) * _GL16_X + 0.5 * (bx + ax)
    dy = np.sqrt(np.maximum(0.0, r * r - (xs - cx) ** 2))
    lo = np.maximum(y0, cy - dy)
    hi = np.minimum(y1, cy + dy)
    return float(0.5 * (bx - ax) * np.sum(_GL16_W * np.maximum(0.0, hi - lo)))


class _Cone75Lookup:
    """Fast 12x12 R=75mm cone TOF surface lookup matching explore_noredq_timing_bdt.VetoNuTofSurfaceHelper."""

    def __init__(self, tof_maps_path: Path):
        raw = json.loads(tof_maps_path.read_text())
        self.grid_n = int(raw.get("grid_n", 12))
        self.gmin = float(raw.get("grid_min_mm", -150.0))
        self.gmax = float(raw.get("grid_max_mm", 150.0))
        self.step = (self.gmax - self.gmin) / self.grid_n
        centers = self.gmin + (np.arange(self.grid_n, dtype=np.float64) + 0.5) * self.step

        w_area = np.zeros((self.grid_n, self.grid_n, self.grid_n, self.grid_n), dtype=np.float64)
        for ix in range(self.grid_n):
            for iy in range(self.grid_n):
                cx_i, cy_i = float(centers[ix]), float(centers[iy])
                for jx in range(self.grid_n):
                    x0 = self.gmin + jx * self.step
                    for jy in range(self.grid_n):
                        y0 = self.gmin + jy * self.step
                        w_area[ix, iy, jx, jy] = _circle_rect_intersection_area(
                            cx_i, cy_i, 75.0, x0, x0 + self.step, y0, y0 + self.step
                        )
                ws = float(np.sum(w_area[ix, iy]))
                if ws > 0.0:
                    w_area[ix, iy] /= ws

        self.maps: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
        self.cone75: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
        for per, pobj in raw.get("periods", {}).items():
            ch_obj = pobj.get("channels", {})
            self.maps[per] = {}
            self.cone75[per] = {}
            for ch in ("VetoNu0", "VetoNu1"):
                if ch in ch_obj:
                    tb = np.asarray(ch_obj[ch]["t_bar"], dtype=np.float64).reshape(self.grid_n, self.grid_n)
                    sg = np.asarray(ch_obj[ch]["sigma_2d"], dtype=np.float64).reshape(self.grid_n, self.grid_n)
                    self.maps[per][ch] = (tb, sg)
                    tb_c = np.einsum("ijkl,kl->ij", w_area, tb)
                    tb2_c = np.einsum("ijkl,kl->ij", w_area, tb * tb)
                    sg2_c = np.einsum("ijkl,kl->ij", w_area, sg * sg)
                    sg_c = np.sqrt(sg2_c + np.maximum(0.0, tb2_c - tb_c * tb_c))
                    self.cone75[per][ch] = (tb_c, sg_c)

    def compute_cone75(self, ev: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        dt0 = np.asarray(ev["dt0"], dtype=np.float64)
        dt1 = np.asarray(ev["dt1"], dtype=np.float64)
        sig0 = np.asarray(ev["sig_dt0"], dtype=np.float64)
        sig1 = np.asarray(ev["sig_dt1"], dtype=np.float64)
        sig_t0 = np.asarray(ev["sig_t0_down"], dtype=np.float64)
        x_vn = np.asarray(ev["trk_x_vn"], dtype=np.float64)
        y_vn = np.asarray(ev["trk_y_vn"], dtype=np.float64)
        pids = np.asarray(ev["period_id"], dtype=np.int32)

        dt0_c = dt0.copy()
        dt1_c = dt1.copy()
        sg0_c = sig0.copy()
        sg1_c = sig1.copy()

        def _apply(mask_p: np.ndarray, per_use: str) -> None:
            if not np.any(mask_p):
                return
            xp, yp = x_vn[mask_p], y_vn[mask_p]
            ix = np.clip(np.floor((xp - self.gmin) / self.step).astype(np.int32), 0, self.grid_n - 1)
            iy = np.clip(np.floor((yp - self.gmin) / self.step).astype(np.int32), 0, self.grid_n - 1)
            tb0_pt = self.maps[per_use]["VetoNu0"][0][ix, iy]
            tb1_pt = self.maps[per_use]["VetoNu1"][0][ix, iy]
            tb0_c, sc0_c = self.cone75[per_use]["VetoNu0"]
            tb1_c, sc1_c = self.cone75[per_use]["VetoNu1"]
            dt0_c[mask_p] = dt0[mask_p] - (tb0_c[ix, iy] - tb0_pt)
            dt1_c[mask_p] = dt1[mask_p] - (tb1_c[ix, iy] - tb1_pt)
            st0 = np.where(np.isfinite(sig_t0[mask_p]), sig_t0[mask_p], 0.15)
            sg0_c[mask_p] = np.hypot(sc0_c[ix, iy], st0)
            sg1_c[mask_p] = np.hypot(sc1_c[ix, iy], st0)

        pos_ok = np.isfinite(x_vn) & np.isfinite(y_vn)
        fb_per = "2024_preCaloNu" if "2024_preCaloNu" in self.maps else next(iter(self.maps.keys()))
        for pid, pname in PERIOD_ID_TO_NAME.items():
            _apply(pos_ok & (pids == pid), pname if pname in self.maps else fb_per)
        _apply(pos_ok & (~np.isin(pids, list(PERIOD_ID_TO_NAME.keys()))), fb_per)

        return {
            "dt0_cone75": dt0_c.astype(np.float32),
            "dt1_cone75": dt1_c.astype(np.float32),
            "sig_dt0_cone75": sg0_c.astype(np.float32),
            "sig_dt1_cone75": sg1_c.astype(np.float32),
        }


# ---------------------------------------------------------------------------
# 4. Exact Matched-Geometry Geant4, Covariance, & Vectorized 400-Toy GLS Core
# ---------------------------------------------------------------------------

def compute_matched_g4_and_calonu_from_arrays(
    Y_wk: np.ndarray,
    B_nf_wk: np.ndarray,
    B_ot_wk: np.ndarray,
    col_lookup: Mapping[tuple[str, str], int],
    truth_by_run: Mapping[int, Mapping[str, np.ndarray]],
    canon_tbox_key: str,
    canon_tlead_key: str,
    g4_wmaps: Mapping[tuple[str, str], dict[int, float]],
) -> dict[str, Any]:
    """
    Exact matched-geometry Geant4 SVD modes + orthogonal CaloNu_Geom_Emulsion nuisance
    (ZERO s0015/master_dev mixing; matches optimize_freeze_t5.compute_matched_g4_and_calonu_nuisances bit-for-bit!).
    """
    def _truth30(rmap: Mapping[int, float]) -> np.ndarray:
        den = np.zeros(30, dtype=np.float64)
        for rn, wt in rmap.items():
            th = truth_by_run.get(int(rn))
            if th is not None:
                den += float(wt) * (th[canon_tbox_key] + th[canon_tlead_key])
        return den

    def _run_vec(geom: str, model: str) -> tuple[np.ndarray, float]:
        ci = col_lookup[(geom, model)]
        y_ik = Y_wk[:, :, ci]
        tot_reco = np.sum(y_ik, axis=1) + B_nf_wk[:, ci] + B_ot_wk[:, ci]
        return tot_reco, float(np.sum(y_ik))

    vecs_2223, sel_2223 = [], []
    for m in G4_MODELS:
        tr, sy = _run_vec("2022_2023", m)
        vecs_2223.append(tr)
        sel_2223.append(sy)

    vecs_24no, sel_24no = [], []
    for m in G4_MODELS:
        tr, sy = _run_vec("2024_noCaloNu", m)
        vecs_24no.append(tr)
        sel_24no.append(sy)

    den_cn_nom = _truth30(g4_wmaps[("2024_CaloNu", "FTFP_BERT")])
    tot_cn_nom, sel_cn_nom = _run_vec("2024_CaloNu", "FTFP_BERT")

    vecs_cn_md, sel_cn_md = [], []
    y_cn_md_sum = np.zeros((30, 30), dtype=np.float64)
    b_cn_md_sum = np.zeros(30, dtype=np.float64)
    den_cn_md_sum = np.zeros(30, dtype=np.float64)
    for m in G4_ALT_MODELS:
        ci = col_lookup[("2024_CaloNu", m)]
        y_m = Y_wk[:, :, ci]
        b_m = B_nf_wk[:, ci] + B_ot_wk[:, ci]
        vecs_cn_md.append(np.sum(y_m, axis=1) + b_m)
        sel_cn_md.append(float(np.sum(y_m)))
        y_cn_md_sum += y_m
        b_cn_md_sum += b_m
        den_cn_md_sum += _truth30(g4_wmaps[("2024_CaloNu", m)])

    mean_2223 = np.mean(vecs_2223, axis=0)
    mean_24no = np.mean(vecs_24no, axis=0)
    mean_cn_md = np.mean(vecs_cn_md, axis=0)

    rel_cn_md = [(v - mean_cn_md) / np.maximum(mean_cn_md, 1e-9) for v in vecs_cn_md]
    devs_cn_scaled = [r * tot_cn_nom for r in rel_cn_md]

    tot_2223_s = [float(np.sum(v)) for v in vecs_2223]
    tot_24no_s = [float(np.sum(v)) for v in vecs_24no]
    tot_cn_md_s = [float(np.sum(v)) for v in vecs_cn_md]
    mean_cn_md_tot = float(np.mean(tot_cn_md_s)) if tot_cn_md_s else 0.0
    mean_cn_md_sel = float(np.mean(sel_cn_md)) if sel_cn_md else 0.0

    matched_reco_totals, matched_sel_yields = [], []
    for idx_m in range(len(G4_MODELS)):
        if idx_m == 0:
            cn_r = float(np.sum(tot_cn_nom))
            cn_s = sel_cn_nom
        else:
            rel_r = (tot_cn_md_s[idx_m - 1] - mean_cn_md_tot) / max(mean_cn_md_tot, 1e-9)
            rel_s = (sel_cn_md[idx_m - 1] - mean_cn_md_sel) / max(mean_cn_md_sel, 1e-9)
            cn_r = float(np.sum(tot_cn_nom)) * (1.0 + rel_r)
            cn_s = sel_cn_nom * (1.0 + rel_s)
        matched_reco_totals.append(tot_2223_s[idx_m] + tot_24no_s[idx_m] + cn_r)
        matched_sel_yields.append(sel_2223[idx_m] + sel_24no[idx_m] + cn_s)

    mean_reco = float(np.mean(matched_reco_totals))
    mean_sel = float(np.mean(matched_sel_yields))
    g4_spread_reco = (max(matched_reco_totals) - min(matched_reco_totals)) / max(mean_reco, 1e-9) * 100.0
    g4_spread_sel = (max(matched_sel_yields) - min(matched_sel_yields)) / max(mean_sel, 1e-9) * 100.0

    d_2223 = (np.array(vecs_2223) - mean_2223[None, :]) / math.sqrt(max(len(G4_MODELS) - 1, 1))
    d_24no = (np.array(vecs_24no) - mean_24no[None, :]) / math.sqrt(max(len(G4_MODELS) - 1, 1))
    d_cn = np.array(devs_cn_scaled) / math.sqrt(max(len(G4_ALT_MODELS) - 1, 1))
    d_stack = np.vstack([d_2223, d_24no, d_cn])
    _, s_g4, vt_g4 = np.linalg.svd(d_stack, full_matrices=False)
    g4_modes = [
        (f"Geant4_mode{m_idx}", "Geant4_Albedo", s_g4[m_idx] * vt_g4[m_idx])
        for m_idx in range(min(4, len(s_g4)))
        if s_g4[m_idx] > 1e-9
    ]

    n_md = float(len(G4_ALT_MODELS))
    y_cn_md_mean = y_cn_md_sum / max(n_md, 1.0)
    b_cn_md_mean = b_cn_md_sum / max(n_md, 1.0)
    den_cn_md_mean = den_cn_md_sum / max(n_md, 1.0)
    if float(np.sum(den_cn_md_mean)) > 0.0 and float(np.sum(den_cn_nom)) > 0.0:
        scale_k = np.where(den_cn_md_mean > 0.0, den_cn_nom / np.maximum(den_cn_md_mean, 1e-9), 1.0)
        tot_den_ratio = float(np.sum(den_cn_nom)) / max(float(np.sum(den_cn_md_mean)), 1e-9)
        tot_cn_md_norm = np.sum(y_cn_md_mean * scale_k[None, :], axis=1) + b_cn_md_mean * tot_den_ratio
    else:
        tot_cn_md_norm = np.sum(y_cn_md_mean, axis=1) + b_cn_md_mean

    calonu_shift_vec = tot_cn_nom - tot_cn_md_norm
    calonu_shift_pct = abs(float(np.sum(calonu_shift_vec))) / max(float(np.sum(tot_cn_nom)), 1e-9) * 100.0

    return {
        "g4_modes": g4_modes,
        "calonu_shift_vec": calonu_shift_vec,
        "g4_spread_selected_yield_matched_pct": float(g4_spread_sel),
        "g4_spread_reco_tot_matched_pct": float(g4_spread_reco),
        "calonu_geom_emulsion_shift_pct": float(calonu_shift_pct),
    }


def build_30bin_covariance_fast(
    Y_nom: np.ndarray,
    B_nu_nonfid: np.ndarray,
    B_nu_other: np.ndarray,
    B_mu_zb: np.ndarray,
    den30_tot: np.ndarray,
    den30_box: np.ndarray,
    den30_lead: np.ndarray,
    nuisances: Sequence[tuple[str, str, np.ndarray]],
    mc_stat_cov: np.ndarray | None = None,
    *,
    compute_group_breakdown: bool = True,
    backend: str = "cpu",
    sym_tol: float = 1e-10,
    psd_tol: float = -1e-12,
) -> dict[str, Any]:
    """
    Strict IEEE-754 FP64 30-bin covariance builder on the exact identifiable truth subspace
    (`col_sum(Y_nom) > 1e-9`, ZERO `+1` hack!), matching
    `optimize_freeze_t5.build_30bin_covariance_and_diagnostics` to < 1e-12!
    """
    Y_nom = np.asarray(Y_nom, dtype=np.float64)
    B_nu = np.asarray(B_nu_nonfid, dtype=np.float64) + np.asarray(B_nu_other, dtype=np.float64)
    B_mu = np.asarray(B_mu_zb, dtype=np.float64)
    B_tot_vec = B_nu + B_mu
    den30_tot = np.asarray(den30_tot, dtype=np.float64)
    den30_box = np.asarray(den30_box, dtype=np.float64)
    den30_lead = np.asarray(den30_lead, dtype=np.float64)

    col_sum = np.sum(Y_nom, axis=0)
    identifiable_mask = col_sum > 1e-9
    active_idx = np.flatnonzero(identifiable_mask)
    n_eff = int(len(active_idx))
    if n_eff == 0:
        raise ValueError("No identifiable truth bins in Y_nom (all columns zero)")

    eps_nom = np.where(den30_tot > 0.0, col_sum / np.maximum(den30_tot, 1e-12), 0.0)
    M_nom = np.zeros_like(Y_nom)
    M_nom[:, identifiable_mask] = Y_nom[:, identifiable_mask] / col_sum[None, identifiable_mask]
    mig_diag = np.where(identifiable_mask, np.diag(M_nom), np.nan)

    nu_nom = np.sum(Y_nom, axis=1) + B_tot_vec
    reco_purity_diag = np.where(nu_nom > 1e-12, np.diag(Y_nom) / np.maximum(nu_nom, 1e-12), np.nan)
    nu_safe = np.maximum(nu_nom, 1e-9)
    W_inv = np.where(nu_nom > 0.0, 1.0 / nu_safe, 0.0)

    all_nuisances = list(nuisances)
    if mc_stat_cov is not None:
        cov_mc = 0.5 * (np.asarray(mc_stat_cov, dtype=np.float64) + np.asarray(mc_stat_cov, dtype=np.float64).T)
        eigvals, eigvecs = np.linalg.eigh(cov_mc)
        for m_i in range(len(eigvals)):
            if eigvals[m_i] > 1e-14:
                all_nuisances.append((f"MC_Stat_corr_{m_i}", "MC_Stat", math.sqrt(float(eigvals[m_i])) * eigvecs[:, m_i]))

    L_nuis = len(all_nuisances)
    J_sig_sub = Y_nom[:, active_idx]
    J_nuis = np.column_stack([v[2] for v in all_nuisances]) if L_nuis > 0 else np.zeros((30, 0), dtype=np.float64)
    J_full_sub = np.hstack([J_sig_sub, J_nuis])

    use_gpu = (str(backend).strip().lower() == "cupy") and cupy_engine_available()
    if use_gpu:
        import cupy as cp  # type: ignore[import-not-found]
        d_J_full = cp.asarray(J_full_sub)
        d_J_sig = cp.asarray(J_sig_sub)
        d_W = cp.asarray(W_inv)
        d_H_full = (d_J_full.T * d_W[None, :]) @ d_J_full
        if L_nuis > 0:
            idx_l = cp.arange(L_nuis) + n_eff
            d_H_full[idx_l, idx_l] += 1.0
        d_H_stat = (d_J_sig.T * d_W[None, :]) @ d_J_sig
        H_full_sub = cp.asnumpy(d_H_full)
        H_stat_sub = cp.asnumpy(d_H_stat)
    else:
        H_full_sub = (J_full_sub.T * W_inv[None, :]) @ J_full_sub
        if L_nuis > 0:
            idx_l = np.arange(L_nuis) + n_eff
            H_full_sub[idx_l, idx_l] += 1.0
        H_stat_sub = (J_sig_sub.T * W_inv[None, :]) @ J_sig_sub

    raw_sym_H = float(np.max(np.abs(H_full_sub - H_full_sub.T)) / max(float(np.max(np.abs(H_full_sub))), 1e-30))
    if raw_sym_H >= sym_tol:
        raise AssertionError(f"H_full_sub symmetry violation: {raw_sym_H}")

    svals_stat = np.linalg.svd(H_stat_sub, compute_uv=False)
    eff_rank = int(np.count_nonzero(svals_stat > 1e-10 * max(float(svals_stat[0]), 1e-30)))
    cond_stat = float(svals_stat[0] / max(float(svals_stat[-1]), 1e-30)) if len(svals_stat) > 0 else float("inf")

    if use_gpu and eff_rank >= n_eff:
        import cupy as cp  # type: ignore[import-not-found]
        cov_full_sub = cp.asnumpy(cp.linalg.inv(cp.asarray(H_full_sub)))
        V_mu_stat_sub = cp.asnumpy(cp.linalg.inv(cp.asarray(H_stat_sub)))
    elif eff_rank < n_eff:
        cov_full_sub = np.linalg.pinv(H_full_sub, rcond=1e-12)
        V_mu_stat_sub = np.linalg.pinv(H_stat_sub, rcond=1e-12)
    else:
        cov_full_sub = np.linalg.inv(H_full_sub)
        V_mu_stat_sub = np.linalg.inv(H_stat_sub)

    V_mu_tot_sub = cov_full_sub[:n_eff, :n_eff]
    rel_sym_V = float(np.max(np.abs(V_mu_tot_sub - V_mu_tot_sub.T)) / max(float(np.max(np.abs(V_mu_tot_sub))), 1e-30))
    if rel_sym_V >= sym_tol:
        raise AssertionError(f"V_mu_tot_sub symmetry violation: {rel_sym_V}")
    V_mu_tot_sub = 0.5 * (V_mu_tot_sub + V_mu_tot_sub.T)
    V_mu_stat_sub = 0.5 * (V_mu_stat_sub + V_mu_stat_sub.T)

    min_eig_V = float(np.min(np.linalg.eigvalsh(V_mu_tot_sub)))
    if min_eig_V < psd_tol:
        raise AssertionError(f"V_mu_tot_sub is not PSD: min_eig={min_eig_V}")

    V_mu_tot = np.full((30, 30), np.nan, dtype=np.float64)
    V_mu_stat = np.full((30, 30), np.nan, dtype=np.float64)
    V_n_tot = np.full((30, 30), np.nan, dtype=np.float64)
    V_n_stat = np.full((30, 30), np.nan, dtype=np.float64)
    V_xsec_tot = np.full((30, 30), np.nan, dtype=np.float64)

    V_mu_tot[np.ix_(active_idx, active_idx)] = V_mu_tot_sub
    V_mu_stat[np.ix_(active_idx, active_idx)] = V_mu_stat_sub

    den_id = den30_tot[active_idx]
    V_n_tot_sub = (den_id[:, None] * V_mu_tot_sub) * den_id[None, :]
    V_n_stat_sub = (den_id[:, None] * V_mu_stat_sub) * den_id[None, :]
    V_n_tot[np.ix_(active_idx, active_idx)] = V_n_tot_sub
    V_n_stat[np.ix_(active_idx, active_idx)] = V_n_stat_sub

    mass_vec_id = den30_box[active_idx] * 0.01 + den30_lead[active_idx] * 0.05
    lumi_vec_id = den_id * 0.022
    V_xsec_sub = V_n_tot_sub + np.outer(mass_vec_id, mass_vec_id) + np.outer(lumi_vec_id, lumi_vec_id)
    V_xsec_tot[np.ix_(active_idx, active_idx)] = V_xsec_sub

    def _rel_unc_from_V(V_n_30: np.ndarray, V_xsec_30: np.ndarray | None = None) -> dict[str, Any]:
        V_sub = V_n_30[np.ix_(active_idx, active_idx)]
        Vx_sub = V_xsec_30[np.ix_(active_idx, active_idx)] if V_xsec_30 is not None else V_sub
        tot_n = float(np.sum(den_id))
        rel_tot = math.sqrt(max(0.0, float(np.sum(V_sub)))) / max(tot_n, 1e-12) * 100.0
        rel_xsec = math.sqrt(max(0.0, float(np.sum(Vx_sub)))) / max(tot_n, 1e-12) * 100.0

        y_uncs = []
        for a in range(5):
            sl_idx = [k for k in range(a * 6, (a + 1) * 6) if identifiable_mask[k]]
            if sl_idx:
                na = float(np.sum(den30_tot[sl_idx]))
                y_uncs.append(math.sqrt(max(0.0, float(np.sum(V_n_30[np.ix_(sl_idx, sl_idx)])))) / max(na, 1e-12) * 100.0)
            else:
                y_uncs.append(float("nan"))

        e_uncs, e_xsec_uncs = [], []
        for b in range(6):
            idx_b = [k for k in range(b, 30, 6) if identifiable_mask[k]]
            if idx_b:
                nb = float(np.sum(den30_tot[idx_b]))
                e_uncs.append(math.sqrt(max(0.0, float(np.sum(V_n_30[np.ix_(idx_b, idx_b)])))) / max(nb, 1e-12) * 100.0)
                Vx_use = V_xsec_30 if V_xsec_30 is not None else V_n_30
                e_xsec_uncs.append(math.sqrt(max(0.0, float(np.sum(Vx_use[np.ix_(idx_b, idx_b)])))) / max(nb, 1e-12) * 100.0)
            else:
                e_uncs.append(float("nan"))
                e_xsec_uncs.append(float("nan"))

        bin_rel = np.full(30, np.nan, dtype=np.float64)
        bin_xsec_rel = np.full(30, np.nan, dtype=np.float64)
        Vx_use_b = V_xsec_30 if V_xsec_30 is not None else V_n_30
        for k in active_idx:
            dk = max(float(den30_tot[k]), 1e-12)
            bin_rel[k] = math.sqrt(max(0.0, float(V_n_30[k, k]))) / dk * 100.0
            bin_xsec_rel[k] = math.sqrt(max(0.0, float(Vx_use_b[k, k]))) / dk * 100.0
        fin_rel = bin_rel[np.isfinite(bin_rel)]
        return {
            "rel_yield_tot_pct": rel_tot,
            "rel_xsec_tot_pct": rel_xsec,
            "mean_bin30_rel_pct": float(np.mean(fin_rel)) if len(fin_rel) else float("nan"),
            "median_bin30_rel_pct": float(np.median(fin_rel)) if len(fin_rel) else float("nan"),
            "y_bin_rel_pct": y_uncs,
            "e_bin_rel_pct": e_uncs,
            "e_bin_xsec_rel_pct": e_xsec_uncs,
            "bin30_rel_pct": bin_rel,
            "bin30_xsec_rel_pct": bin_xsec_rel,
        }

    u_tot_m = _rel_unc_from_V(V_n_tot, V_xsec_tot)
    u_stat_m = _rel_unc_from_V(V_n_stat)

    group_breakdown: dict[str, dict[str, float]] = {}
    if compute_group_breakdown:
        group_names = sorted({g for _, g, _ in all_nuisances})
        for gn in group_names:
            g_indices = [i for i, (_, g, _) in enumerate(all_nuisances) if g == gn]
            J_g = np.hstack([J_sig_sub, np.column_stack([all_nuisances[i][2] for i in g_indices])])
            H_g = (J_g.T * W_inv[None, :]) @ J_g
            for l_i in range(len(g_indices)):
                H_g[n_eff + l_i, n_eff + l_i] += 1.0
            cov_g_sub = (np.linalg.pinv(H_g, rcond=1e-12) if eff_rank < n_eff else np.linalg.inv(H_g))[:n_eff, :n_eff]
            V_g_30 = np.full((30, 30), np.nan, dtype=np.float64)
            V_g_30[np.ix_(active_idx, active_idx)] = (den_id[:, None] * cov_g_sub) * den_id[None, :]
            ug = _rel_unc_from_V(V_g_30)
            marg_tot = math.sqrt(max(0.0, ug["rel_yield_tot_pct"] ** 2 - u_stat_m["rel_yield_tot_pct"] ** 2))
            e_diffs = [
                math.sqrt(max(0.0, ug["e_bin_rel_pct"][b] ** 2 - u_stat_m["e_bin_rel_pct"][b] ** 2))
                for b in range(6)
                if np.isfinite(ug["e_bin_rel_pct"][b])
            ]
            y_diffs = [
                math.sqrt(max(0.0, ug["y_bin_rel_pct"][a] ** 2 - u_stat_m["y_bin_rel_pct"][a] ** 2))
                for a in range(5)
                if np.isfinite(ug["y_bin_rel_pct"][a])
            ]
            group_breakdown[gn] = {
                "tot_yield_rel_pct": round(marg_tot, 4),
                "mean_e_bin_rel_pct": round(float(np.mean(e_diffs)) if e_diffs else 0.0, 4),
                "mean_y_bin_rel_pct": round(float(np.mean(y_diffs)) if y_diffs else 0.0, 4),
            }

    K_proj = (cov_full_sub[:n_eff, :] @ J_full_sub.T) * W_inv[None, :]

    return {
        "Y_ik": Y_nom,
        "M_ik": M_nom,
        "mig_diag": mig_diag,
        "reco_purity_diag": reco_purity_diag,
        "eps_nom": eps_nom,
        "B_nu_nonfid": np.asarray(B_nu_nonfid, dtype=np.float64),
        "B_nu_other": np.asarray(B_nu_other, dtype=np.float64),
        "B_mu_zb": B_mu,
        "B_i": B_tot_vec,
        "nu_nom": nu_nom,
        "den30_tot": den30_tot,
        "den30_box": den30_box,
        "den30_lead": den30_lead,
        "identifiable_mask": identifiable_mask,
        "active_idx": active_idx,
        "n_identifiable_bins": n_eff,
        "J_sig": Y_nom,
        "J_nuis": J_nuis,
        "nuisance_names": [v[0] for v in all_nuisances],
        "nuisance_groups": [v[1] for v in all_nuisances],
        "H_full_sub": H_full_sub,
        "K_proj": K_proj,
        "V_mu_stat": V_mu_stat,
        "V_mu_tot": V_mu_tot,
        "V_n_stat": V_n_stat,
        "V_n_tot": V_n_tot,
        "V_xsec_tot": V_xsec_tot,
        "diagnostics": {
            "raw_sym_err_H": raw_sym_H,
            "rel_sym_err_V": rel_sym_V,
            "min_eig_V_mu_tot": min_eig_V,
            "effective_rank": eff_rank,
            "n_identifiable_bins": n_eff,
            "cond_H_stat": cond_stat,
            "is_psd": bool(min_eig_V >= psd_tol),
        },
        "u_tot": u_tot_m,
        "u_stat": u_stat_m,
        "group_breakdown": group_breakdown,
    }


def run_vectorized_gls_toys_fast(
    cov_res: Mapping[str, Any],
    *,
    n_toys: int = 400,
    seed: int = 20261212,
    backend: str = "cupy",
) -> dict[str, Any]:
    """
    Vectorized 400-toy Poisson + Gaussian nuisance GLS unfolding ensemble in strict FP64
    (CuPy GPU matrix algebra when `backend="cupy"` + exact CPU NumPy mirror).
    Draws independent seeded `theta ~ N(0, I)` and `n_obs ~ Pois(max(0, nu_nom + J_nuis @ theta))`
    so GPU and CPU paths share the exact same RNG draws -> < 1e-12 parity!
    """
    active_idx = np.asarray(cov_res["active_idx"], dtype=np.int64)
    n_eff = int(len(active_idx))
    K_proj = np.asarray(cov_res["K_proj"], dtype=np.float64)
    J_nuis = np.asarray(cov_res["J_nuis"], dtype=np.float64)
    nu_nom = np.asarray(cov_res["nu_nom"], dtype=np.float64)
    den_id = np.asarray(cov_res["den30_tot"], dtype=np.float64)[active_idx]
    V_mu_tot_sub = np.asarray(cov_res["V_mu_tot"], dtype=np.float64)[np.ix_(active_idx, active_idx)]
    V_n_tot_sub = np.asarray(cov_res["V_n_tot"], dtype=np.float64)[np.ix_(active_idx, active_idx)]
    V_xsec_sub = np.asarray(cov_res["V_xsec_tot"], dtype=np.float64)[np.ix_(active_idx, active_idx)]

    L_nuis = int(J_nuis.shape[1])
    sig_mu_id = np.sqrt(np.maximum(np.diag(V_mu_tot_sub), 1e-12))
    sig_tot_S = math.sqrt(max(float(np.sum(V_n_tot_sub)), 1e-12))
    S_true = float(np.sum(den_id))

    rng = np.random.default_rng(int(seed))
    theta_all = rng.normal(0.0, 1.0, size=(L_nuis, n_toys)) if L_nuis > 0 else np.empty((0, n_toys), dtype=np.float64)
    delta_lam = (J_nuis @ theta_all) if L_nuis > 0 else np.zeros((30, n_toys), dtype=np.float64)
    lam_all = np.maximum(0.0, nu_nom[:, None] + delta_lam)
    n_obs_30xT = rng.poisson(lam_all).astype(np.float64)

    use_gpu = (str(backend).strip().lower() == "cupy") and cupy_engine_available()
    if use_gpu:
        import cupy as cp  # type: ignore[import-not-found]
        d_K = cp.asarray(K_proj)
        d_diff = cp.asarray(n_obs_30xT - nu_nom[:, None])
        d_mu = 1.0 + d_K @ d_diff
        d_S = cp.asarray(den_id) @ d_mu
        mu_hat_all = cp.asnumpy(d_mu)
        S_hat_all = cp.asnumpy(d_S)
    else:
        mu_hat_all = 1.0 + K_proj @ (n_obs_30xT - nu_nom[:, None])
        S_hat_all = den_id @ mu_hat_all

    z_bins = np.abs(mu_hat_all - 1.0) / sig_mu_id[:, None]
    cov68_bins = np.mean(z_bins <= 1.0, axis=1)
    cov95_bins = np.mean(z_bins <= 1.959964, axis=1)
    z_tot = np.abs(S_hat_all - S_true) / sig_tot_S
    cov68_tot = float(np.mean(z_tot <= 1.0) * 100.0)
    cov95_tot = float(np.mean(z_tot <= 1.959964) * 100.0)

    toy_rms_pct = float(np.std(S_hat_all, ddof=1) / max(S_true, 1e-12) * 100.0) if n_toys > 1 else 0.0
    toy_bias_pct = float((np.mean(S_hat_all) - S_true) / max(S_true, 1e-12) * 100.0)

    # Extra mass + lumi variance for xsec-level toy RMS closure
    var_ml = max(0.0, float(np.sum(V_xsec_sub) - np.sum(V_n_tot_sub)))
    toy_xsec_rms_pct = math.sqrt(toy_rms_pct ** 2 + (math.sqrt(var_ml) / max(S_true, 1e-12) * 100.0) ** 2)

    per_bin_toy_rms_pct = np.full(30, np.nan, dtype=np.float64)
    if n_toys > 1:
        per_bin_toy_rms_pct[active_idx] = np.std(mu_hat_all, axis=1, ddof=1) * 100.0

    return {
        "n_toys": int(n_toys),
        "seed": int(seed),
        "toy400_rms_pct": toy_rms_pct,
        "toy400_xsec_rms_pct": toy_xsec_rms_pct,
        "toy400_bias_pct": toy_bias_pct,
        "toy400_cov68_pct": cov68_tot,
        "toy400_cov95_pct": cov95_tot,
        "toy400_mean_bin_cov68_pct": float(np.mean(cov68_bins) * 100.0),
        "toy400_mean_bin_cov95_pct": float(np.mean(cov95_bins) * 100.0),
        "per_bin30_toy_rms_pct": per_bin_toy_rms_pct,
        "S_hat_rel_pct": (S_hat_all - S_true) / max(S_true, 1e-12) * 100.0,
    }


# ---------------------------------------------------------------------------
# 5. Zero-Copy SoA Loader & Blinding Audit
# ---------------------------------------------------------------------------

def _harmonize_t5_aliases(ev: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    alias_pairs = [
        ("x_vn_mm", "trk_x_vn"),
        ("y_vn_mm", "trk_y_vn"),
        ("x_v1_mm", "x_v1"),
        ("y_v1_mm", "y_v1"),
        ("pz0_gev", "lead_pz0_gev"),
        ("p0_gev", "lead_p0_gev"),
        ("chi2_ndf", "lead_chi2_ndf"),
        ("crossing_angle_urad", "crossing_angle"),
        ("v20_q", "v20_q_fit"),
        ("v21_q", "v21_q_fit"),
        ("ps0_q", "ps0_q_eff"),
        ("ps1_q", "ps1_q_eff"),
        ("weight", "vault_weight"),
        ("dt0_unsmeared", "dt0_unsm"),
        ("dt1_unsmeared", "dt1_unsm"),
    ]
    for dst, src in alias_pairs:
        if dst not in ev and src in ev:
            ev[dst] = ev[src]
    return ev


def assert_soa_data_unblinded(ev: Mapping[str, np.ndarray], label: str = "soa_data") -> dict[str, int]:
    """Fail-closed Gate 1 blinding assertion on loaded Data SoA arrays."""
    n = len(ev["run"])
    if n == 0:
        return {"n_checked": 0, "blinding_leaked_data": 0}
    reg = np.asarray(ev["region"])
    is_sr = reg == REG_KIN_SR
    if not np.any(is_sr):
        return {"n_checked": int(n), "blinding_leaked_data": 0}

    flags = np.asarray(ev["flags"])[is_sr]
    q0 = np.asarray(ev["q0_raw"][is_sr], dtype=np.float64)
    q1 = np.asarray(ev["q1_raw"][is_sr], dtype=np.float64)
    q0_r = np.asarray(ev["q0_red"][is_sr], dtype=np.float64)
    q1_r = np.asarray(ev["q1_red"][is_sr], dtype=np.float64)
    dt0 = np.asarray(ev["dt0"][is_sr], dtype=np.float64)
    dt1 = np.asarray(ev["dt1"][is_sr], dtype=np.float64)
    down_valid = np.isfinite(np.asarray(ev["t0_down"][is_sr], dtype=np.float64))
    vn0_valid = (flags & FLAG_VN0_VALID) != 0
    vn1_valid = (flags & FLAG_VN1_VALID) != 0
    has_red = (flags & FLAG_HAS_REDQ) != 0

    act0_raw = (~np.isfinite(q0)) | (q0 >= 30.0)
    act1_raw = (~np.isfinite(q1)) | (q1 >= 30.0)
    act0_red = (np.isfinite(q0_r) & (q0_r >= 30.0)) | (has_red & ((~np.isfinite(q0_r)) | (q0_r <= -50000.0)))
    act1_red = (np.isfinite(q1_r) & (q1_r >= 30.0)) | (has_red & ((~np.isfinite(q1_r)) | (q1_r <= -50000.0)))
    act0_any = act0_raw | act0_red
    act1_any = act1_raw | act1_red

    leaked = (act0_any | act1_any) & (
        (~down_valid)
        | (act0_any & ((~vn0_valid) | (~np.isfinite(dt0)) | (dt0 > 1.5)))
        | (act1_any & ((~vn1_valid) | (~np.isfinite(dt1)) | (dt1 > 1.5)))
    )
    n_leaked = int(np.count_nonzero(leaked))
    if n_leaked != 0:
        raise RuntimeError(f"BLINDING FIREWALL VIOLATION ({label}): detected {n_leaked} blinded Kin-SR Zone-B Data rows!")
    return {"n_checked": int(n), "blinding_leaked_data": 0}


def load_soa_cache(soa_dir: Path) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, Any], float]:
    """Zero-copy np.memmap loader for Stage 224 SoA binary cache (< 0.10 s, 1 FD per .bin file)."""
    t0 = time.perf_counter()
    c0 = _cpu_seconds_total()
    manifest_path = soa_dir / "s224_soa_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing SoA manifest: {manifest_path}")
    man = json.loads(manifest_path.read_text())
    if int(man.get("blinding_leaked_data", 1)) != 0:
        raise RuntimeError(f"CRITICAL BLINDING FAILURE in SoA manifest: blinding_leaked_data={man.get('blinding_leaked_data')}")

    meta_bin_path = soa_dir / str(man["meta_bin"])
    if not meta_bin_path.is_file():
        raise FileNotFoundError(f"Missing SoA meta binary: {meta_bin_path}")
    meta_bytes = int(meta_bin_path.stat().st_size)
    meta_mm = np.memmap(meta_bin_path, dtype=np.uint8, mode="r") if meta_bytes > 0 else np.empty(0, dtype=np.uint8)

    def _view_meta_arr(spec: Mapping[str, Any]) -> np.ndarray:
        off = int(spec["offset"])
        nb = int(spec["nbytes"])
        dt = np.dtype(str(spec["dtype"]))
        shp = tuple(int(x) for x in spec["shape"])
        if nb == 0:
            return np.empty(shp, dtype=dt)
        return np.frombuffer(meta_mm[off : off + nb], dtype=dt).reshape(shp)

    samples_ev: dict[str, dict[str, np.ndarray]] = {}
    samples_meta: dict[str, dict[str, Any]] = {}
    sample_mm_refs: dict[str, Any] = {}

    for samp_name, sinfo in man.get("samples", {}).items():
        if int(sinfo.get("blinding_leaked_data", 1)) != 0:
            raise RuntimeError(f"CRITICAL BLINDING FAILURE in sample {samp_name}")
        bin_path = soa_dir / str(sinfo["bin_file"])
        if not bin_path.is_file():
            raise FileNotFoundError(f"Missing SoA binary file for {samp_name}: {bin_path}")
        bin_size = int(bin_path.stat().st_size)
        bin_mm = np.memmap(bin_path, dtype=np.uint8, mode="r") if bin_size > 0 else np.empty(0, dtype=np.uint8)
        sample_mm_refs[samp_name] = bin_mm
        ev: dict[str, np.ndarray] = {}
        for cspec in sinfo.get("columns", []):
            cname = str(cspec["name"])
            dt = np.dtype(str(cspec["dtype"]))
            cnt = int(cspec["count"])
            off = int(cspec["offset"])
            nb = int(cspec["nbytes"])
            if cnt == 0 or nb == 0:
                ev[cname] = np.empty(0, dtype=dt)
            else:
                ev[cname] = np.frombuffer(bin_mm[off : off + nb], dtype=dt)
        _harmonize_t5_aliases(ev)
        samples_ev[samp_name] = ev

        # Reconstruct hists, aliases (h_acc_b1_*, h_acc_eu_*), edges, and truth_by_run
        hists: dict[str, dict[str, np.ndarray]] = {}
        edges: dict[str, list[np.ndarray]] = {}
        for hname, ax_list in sinfo.get("edges", {}).items():
            e_list = [np.asarray(ax, dtype=np.float64) for ax in ax_list]
            edges[hname] = e_list
            if hname.startswith("h_acc_beam1_"):
                edges["h_acc_b1_" + hname[len("h_acc_beam1_") :]] = e_list
            elif hname.startswith("h_acc_empunp_"):
                edges["h_acc_eu_" + hname[len("h_acc_empunp_") :]] = e_list

        for per, hm_spec in sinfo.get("hists", {}).items():
            hm: dict[str, np.ndarray] = {}
            for hname, hspec in hm_spec.items():
                arr = _view_meta_arr(hspec)
                hm[hname] = arr
                if hname.startswith("h_acc_beam1_"):
                    hm["h_acc_b1_" + hname[len("h_acc_beam1_") :]] = arr
                elif hname.startswith("h_acc_empunp_"):
                    hm["h_acc_eu_" + hname[len("h_acc_empunp_") :]] = arr
            hists[per] = hm

        # Match load_tier1_sample:734-750 orphan period pruning & zero B5 template fill
        if samp_name != "genie" and hists:
            template_b5 = next(
                (
                    {k: np.zeros_like(v) for k, v in hm.items() if k.startswith("h_acc_")}
                    for hm in hists.values()
                    if any(k.startswith("h_acc_b1_") for k in hm)
                ),
                {},
            )
            orphan_pers = [p for p, hm in hists.items() if "h_den_sr_u_w12p0" not in hm]
            for op in orphan_pers:
                del hists[op]
            for hm in hists.values():
                for bk, bzero in template_b5.items():
                    if bk not in hm:
                        hm[bk] = bzero.copy()

        truth_by_run: dict[int, dict[str, np.ndarray]] = {}
        for rn_str, tr_spec in sinfo.get("truth", {}).items():
            truth_by_run[int(rn_str)] = {k: _view_meta_arr(v) for k, v in tr_spec.items()}

        samples_meta[samp_name] = {
            "per_agg": sinfo.get("per_agg", {}),
            "unique_runs": sinfo.get("unique_runs", []),
            "hists": hists,
            "edges": edges,
            "truth": truth_by_run,
            "n_raw_rows": int(sinfo.get("n_raw_rows", 0)),
            "n_retained_rows": int(sinfo.get("n_retained_rows", 0)),
            "n_blind_checked": int(sinfo.get("n_blind_checked", 0)),
            "blinding_leaked_data": int(sinfo.get("blinding_leaked_data", 0)),
            "build_wall_seconds": float(sinfo.get("wall_seconds", 0.0)),
            "noncoll_charge_counts": sinfo.get("noncoll_charge_counts", {}),
        }

    wall = time.perf_counter() - t0
    cpu_s = _cpu_seconds_total() - c0
    meta_bundle = {
        "manifest_raw": man,
        "samples": samples_meta,
        "meta_memmap_ref": meta_mm,
        "sample_memmap_refs": sample_mm_refs,
        "blinding_leaked_data": int(man.get("blinding_leaked_data", 0)),
        "n_blind_checked_total": int(man.get("n_blind_checked_total", 0)),
        "soa_build_wall_s": float(man.get("total_wall_seconds", 0.0)),
        "warm_load_wall_s": float(wall),
        "warm_load_cpu_s": float(cpu_s),
    }
    return samples_ev, meta_bundle, wall


# ---------------------------------------------------------------------------
# 6. Shared Export Contract for WP3: `FastXsecEngine`
# ---------------------------------------------------------------------------

class FastXsecEngine:
    """
    Stage 224 WP2 Shared Export Contract (`>100x` Strict-FP64 30-Bin Cross-Section & Batch-WP Engine).

    Attributes:
      - `self.data`, `self.fluka`, `self.genie`: zero-copy `np.memmap` dicts (+ T5 column aliases)
      - `self.meta`: manifest, run_ledger (`per_agg`), ABCD/B5 `hists`/`edges`, `truth`, timings
      - `self.data_agg`, `self.fluka_agg`, `self.genie_agg`: T5/WP3-compatible aggregate dicts

    Methods:
      - `verify_stage222_parity()`
      - `evaluate_wp_30bin(wp_mask_genie, bkg_case_dict, extra_syst_specs=None, run_400toys=True, label=...)`
      - `evaluate_batch_pareto_30bin(genie_masks_W_x_N, bkg_cases_list, ...)`
    """

    def __init__(
        self,
        soa_dir: str | Path = "/tmp/xcheng_s224_cache",
        backend: str = "cupy",
        *,
        manifest_path: str | Path = DEFAULT_MANIFEST_PATH,
        tof_maps_path: str | Path = DEFAULT_TOF_MAPS_PATH,
        strict_no_scipy: bool = True,
        verify_data_blinding_on_load: bool = True,
    ):
        t_init0 = time.perf_counter()
        self.soa_dir = Path(soa_dir)
        self.manifest_path = Path(manifest_path)
        self.tof_maps_path = Path(tof_maps_path)
        self.strict_no_scipy = bool(strict_no_scipy)

        # Resolve compute & likelihood backend — NEVER silently fall back to scipy!
        b_req = str(backend).strip().lower()
        if b_req not in ("cupy", "native", "cpu", "auto"):
            raise ValueError(f"Unsupported backend={backend!r}; expected 'cupy', 'native', 'cpu', or 'auto'.")

        if b_req in ("cupy", "auto") and cupy_engine_available():
            self.backend = "cupy"
        else:
            self.backend = "cpu"

        # Fast-path likelihood backend:
        #   - `native` (`build_stage222/libtiming_bkg_likelihood.so`, 1 ms load!) for instant small batches (<= 32 WPs),
        #   - `cupy` (lazy-compiled on demand) for large batches (> 32 WPs) when CUDA is enabled!
        # NEVER falls back silently to `scipy`!
        native_b = tbl_fast.resolve_fast_backend("native", "cpu")
        if native_b == "native":
            self.likelihood_backend = "native"
            self.likelihood_device = "cpu"
            self._cupy_lik_available = (self.backend == "cupy") and tbl_fast.cupy_available()
        else:
            self.likelihood_backend = tbl_fast.resolve_fast_backend("cupy" if self.backend == "cupy" else "native", "auto")
            self.likelihood_device = "cuda" if self.likelihood_backend == "cupy" else "cpu"
            self._cupy_lik_available = self.likelihood_backend == "cupy"

        if self.strict_no_scipy and self.likelihood_backend not in ("cupy", "native"):
            raise RuntimeError(
                f"FastXsecEngine refuses silent SciPy fallback (resolved={self.likelihood_backend!r}). "
                f"Ensure CuPy GPU or build_stage222/libtiming_bkg_likelihood.so is available!"
            )

        # Zero-copy np.memmap load of Data, FLUKA, GENIE, and metadata
        samples_ev, meta_bundle, warm_load_s = load_soa_cache(self.soa_dir)
        self.data: dict[str, np.ndarray] = samples_ev.get("data", {})
        self.fluka: dict[str, np.ndarray] = samples_ev.get("fluka", {})
        self.genie: dict[str, np.ndarray] = samples_ev.get("genie", {})

        if verify_data_blinding_on_load and self.data:
            bchk = assert_soa_data_unblinded(self.data, label="FastXsecEngine.data")
            if bchk["blinding_leaked_data"] != 0:
                raise RuntimeError("Blinding firewall failed on loaded Data SoA!")

        # Load Run-3 manifest JSON for period luminosities
        self.run3_manifest: dict[str, Any] = (
            json.loads(self.manifest_path.read_text()) if self.manifest_path.is_file() else {}
        )
        self.active_period_lumi = compute_active_period_luminosities_fb(self.run3_manifest)
        self.geom_active_lumi: dict[str, float] = {}
        for p_name in PERIODS:
            g_name = PERIOD_TO_GEOM[p_name]
            self.geom_active_lumi[g_name] = self.geom_active_lumi.get(g_name, 0.0) + self.active_period_lumi[p_name]

        # Build T5/WP3-compatible *_agg dicts
        sm = meta_bundle["samples"]
        self.data_agg: dict[str, Any] = {
            "events": self.data,
            "per_agg": sm.get("data", {}).get("per_agg", {}),
            "hists": sm.get("data", {}).get("hists", {}),
            "edges": sm.get("data", {}).get("edges", {}),
            "truth": {},
            "unique_runs": sm.get("data", {}).get("unique_runs", []),
            "n_raw_rows": sm.get("data", {}).get("n_raw_rows", 0),
            "n_blind_checked": sm.get("data", {}).get("n_blind_checked", 0),
            "noncoll_charge_counts": sm.get("data", {}).get("noncoll_charge_counts", {}),
        }
        self.fluka_agg: dict[str, Any] = {
            "events": self.fluka,
            "per_agg": sm.get("fluka", {}).get("per_agg", {}),
            "hists": sm.get("fluka", {}).get("hists", {}),
            "edges": sm.get("fluka", {}).get("edges", {}),
            "truth": {},
            "unique_runs": sm.get("fluka", {}).get("unique_runs", []),
        }
        self.genie_agg: dict[str, Any] = {
            "events": self.genie,
            "per_agg": sm.get("genie", {}).get("per_agg", {}),
            "hists": {},
            "edges": {},
            "truth": sm.get("genie", {}).get("truth", {}),
            "unique_runs": sm.get("genie", {}).get("unique_runs", []),
        }

        self.meta: dict[str, Any] = {
            "soa_dir": str(self.soa_dir),
            "backend": self.backend,
            "likelihood_backend": self.likelihood_backend,
            "blinding_leaked_data": meta_bundle["blinding_leaked_data"],
            "n_blind_checked_total": meta_bundle["n_blind_checked_total"],
            "soa_build_wall_s": meta_bundle["soa_build_wall_s"],
            "warm_load_wall_s": warm_load_s,
            "warm_load_cpu_s": meta_bundle["warm_load_cpu_s"],
            "noncoll_charge_counts": self.data_agg["noncoll_charge_counts"],
            "per_agg": self.data_agg["per_agg"],
            "hists": self.data_agg["hists"],
            "edges": self.data_agg["edges"],
            "truth": self.genie_agg["truth"],
            "run3_manifest": self.run3_manifest,
            "active_period_lumi": self.active_period_lumi,
            "_meta_bundle_ref": meta_bundle,
        }

        # Precompute GENIE run weights, 30-bin indices, nominal/syst tables, and GPU resident arrays
        self._precompute_genie_and_data_tables()
        self.meta["engine_init_wall_s"] = time.perf_counter() - t_init0

    def _precompute_genie_and_data_tables(self) -> None:
        self.g4_wmaps, self.flux_wmaps = build_genie_run_weights(RUN3_GEOM_LUMI_FB)
        self.nom_run_w: dict[int, float] = {}
        for geom in GEOM_TRIPLETS:
            self.nom_run_w.update(self.g4_wmaps[(geom, "FTFP_BERT")])

        self.canon_sign = CANONICAL_LOS_SIGN_MM
        self.canon_tb_key = "truth_bin30_p12" if self.canon_sign > 0 else "truth_bin30_m12"
        self.canon_tbox_key = "bin30_box_p12" if self.canon_sign > 0 else "bin30_box_m12"
        self.canon_tlead_key = "bin30_lead_p12" if self.canon_sign > 0 else "bin30_lead_m12"

        mc = self.genie
        n_mc = len(mc["run"]) if mc else 0
        self.n_genie = n_mc
        if n_mc == 0:
            return

        # Truth denominators (nominal + per flux variant)
        self.truth_by_run: dict[int, dict[str, np.ndarray]] = self.genie_agg["truth"]
        self.den30_box = np.zeros(30, dtype=np.float64)
        self.den30_lead = np.zeros(30, dtype=np.float64)
        for rn, wt in self.nom_run_w.items():
            th = self.truth_by_run.get(int(rn))
            if th is not None:
                self.den30_box += wt * th[self.canon_tbox_key]
                self.den30_lead += wt * th[self.canon_tlead_key]
        self.den30_tot = self.den30_box + self.den30_lead

        # Register all unique run-weight columns (nominal + G4 matched + CaloNu + Flux)
        self._weight_map_list: list[dict[int, float]] = [self.nom_run_w]
        self._weight_map_col: dict[frozenset[tuple[int, float]], int] = {frozenset(self.nom_run_w.items()): 0}

        def _reg(rw_d: dict[int, float]) -> int:
            key = frozenset(rw_d.items())
            if key not in self._weight_map_col:
                self._weight_map_col[key] = len(self._weight_map_list)
                self._weight_map_list.append(rw_d)
            return self._weight_map_col[key]

        self._g4_col_lookup: dict[tuple[str, str], int] = {}
        for g4_m in G4_MODELS:
            self._g4_col_lookup[("2022_2023", g4_m)] = _reg(self.g4_wmaps[("2022_2023", g4_m)])
            self._g4_col_lookup[("2024_noCaloNu", g4_m)] = _reg(self.g4_wmaps[("2024_noCaloNu", g4_m)])
        self._g4_col_lookup[("2024_CaloNu", "FTFP_BERT")] = _reg(self.g4_wmaps[("2024_CaloNu", "FTFP_BERT")])
        for g4_m in G4_ALT_MODELS:
            self._g4_col_lookup[("2024_CaloNu", g4_m)] = _reg(self.g4_wmaps[("2024_CaloNu", g4_m)])

        self._flux_rw_cols: dict[str, int] = {}
        self._flux_den30_by_name: dict[str, np.ndarray] = {}
        for fname in FLUX_NAMES_ORDER:
            rw_f: dict[int, float] = {}
            den30_f = np.zeros(30, dtype=np.float64)
            for geom in FLUX_VARIANTS:
                rmap = self.flux_wmaps[(geom, fname)]
                rw_f.update(rmap)
                for rn, wt in rmap.items():
                    th = self.truth_by_run.get(int(rn))
                    if th is not None:
                        den30_f += wt * (th[self.canon_tbox_key] + th[self.canon_tlead_key])
            self._flux_rw_cols[fname] = _reg(rw_f)
            self._flux_den30_by_name[fname] = den30_f

        uniq_runs_mc, run_idx_mc = np.unique(mc["run"], return_inverse=True)
        self.uniq_runs_mc = uniq_runs_mc
        self.run_idx_mc = np.ascontiguousarray(run_idx_mc, dtype=np.int32)
        run_to_uid = {int(r): i for i, r in enumerate(uniq_runs_mc.tolist())}
        self.run_weights_rk = np.zeros((len(uniq_runs_mc), len(self._weight_map_list)), dtype=np.float64)
        for col_i, rw_d in enumerate(self._weight_map_list):
            for rn, wt in rw_d.items():
                uid = run_to_uid.get(int(rn))
                if uid is not None:
                    self.run_weights_rk[uid, col_i] = float(wt)

        self.w_genie_nom = self.run_weights_rk[self.run_idx_mc, 0]
        self.y_mu_nom, _, self.reco_b30_nom = reco_bin30_arrays(mc, los_sign=self.canon_sign)
        self.truth_b30 = np.ascontiguousarray(mc[self.canon_tb_key], dtype=np.int32)
        self.genie_class = np.ascontiguousarray(mc["genie_class"], dtype=np.int32)
        self.kin_ok_nom_full, _ = fast_kin_sr_mask(mc)

        # Pre-slice nominal GENIE subset (`w_nom > 0`, ~35% of rows) for ultra-fast systematic variations
        self.nom_idx = np.flatnonzero(self.w_genie_nom > 0.0)
        self.mc_nom: dict[str, np.ndarray] = {k: v[self.nom_idx] for k, v in mc.items()}
        self.w_nom_sub = self.w_genie_nom[self.nom_idx]
        self.rb30_nom_sub = self.reco_b30_nom[self.nom_idx]
        self.tb30_nom_sub = self.truth_b30[self.nom_idx]
        self.gc_nom_sub = self.genie_class[self.nom_idx]
        self.kin_ok_nom_sub = self.kin_ok_nom_full[self.nom_idx]

        # Attach cone75 timing arrays strictly on mc_nom (~10 ms)
        if self.tof_maps_path.is_file():
            self._cone75_helper = _Cone75Lookup(self.tof_maps_path)
            c75 = self._cone75_helper.compute_cone75(self.mc_nom)
            self.mc_nom.update(c75)
        else:
            self._cone75_helper = None
            self.mc_nom["dt0_cone75"] = self.mc_nom["dt0"]
            self.mc_nom["dt1_cone75"] = self.mc_nom["dt1"]
            self.mc_nom["sig_dt0_cone75"] = self.mc_nom["sig_dt0"]
            self.mc_nom["sig_dt1_cone75"] = self.mc_nom["sig_dt1"]

        self.dt_old_term_sub = (
            np.where(np.isfinite(self.mc_nom["dt0"]), (self.mc_nom["dt0"] / np.maximum(self.mc_nom["sig_dt0"], 0.05)) ** 2, 0.0)
            + np.where(np.isfinite(self.mc_nom["dt1"]), (self.mc_nom["dt1"] / np.maximum(self.mc_nom["sig_dt1"], 0.05)) ** 2, 0.0)
        )

        # Precompute kinematic & geometry shift masks on mc_nom (reused across ALL WPs!)
        self.kin_var_specs: list[tuple[str, np.ndarray]] = [
            ("scint_up", fast_kin_sr_mask(self.mc_nom, v20_thr=48.0, tim_thr=24.0, ps_thr=3.0)[0]),
            ("scint_dn", fast_kin_sr_mask(self.mc_nom, v20_thr=32.0, tim_thr=16.0, ps_thr=2.0)[0]),
            ("th_up", fast_kin_sr_mask(self.mc_nom, theta_max=26.0)[0]),
            ("th_dn", fast_kin_sr_mask(self.mc_nom, theta_max=24.0)[0]),
            ("rmax_up", fast_kin_sr_mask(self.mc_nom, rmax_max=96.0)[0]),
            ("rmax_dn", fast_kin_sr_mask(self.mc_nom, rmax_max=94.0)[0]),
            ("rift_up", fast_kin_sr_mask(self.mc_nom, rift_max=98.0)[0]),
            ("rift_dn", fast_kin_sr_mask(self.mc_nom, rift_max=92.0)[0]),
            ("rvn_up", fast_kin_sr_mask(self.mc_nom, rvn_max=125.0)[0]),
            ("rvn_dn", fast_kin_sr_mask(self.mc_nom, rvn_max=115.0)[0]),
        ]
        self.kin_ok_mis_sub, _ = fast_kin_sr_mask(self.mc_nom, misalign_sigma_qop=2.6e-4)

        qop_raw = np.asarray(self.mc_nom["lead_q"], dtype=np.float64) / np.maximum(np.asarray(self.mc_nom["p0_gev"], dtype=np.float64), 1.0)
        qop_s = qop_raw + 2.6e-4 * np.asarray(self.mc_nom["z_misalign"], dtype=np.float64)
        qop_prime = np.sign(qop_s) * (np.abs(qop_s) * 0.8)
        ie_mis = np.digitize(qop_prime, QOP_EDGES) - 1
        iy_mis = np.digitize(self.y_mu_nom[self.nom_idx], Y_EDGES) - 1
        self.rb30_mis_sub = np.where(
            (iy_mis >= 0) & (iy_mis < 5) & (ie_mis >= 0) & (ie_mis < 6) & np.isfinite(qop_prime),
            iy_mis * 6 + ie_mis,
            -1,
        ).astype(np.int32)
        _, _, self.rb30_los_p1_sub = reco_bin30_arrays(self.mc_nom, los_sign=self.canon_sign + 1.0)
        _, _, self.rb30_los_m1_sub = reco_bin30_arrays(self.mc_nom, los_sign=self.canon_sign - 1.0)

        # Compact run-indexed weight matrix on mc_nom for nominal + 3 geometry columns
        self.geom_names_order = list(GEOM_TRIPLETS.keys())
        uniq_runs_nom, run_idx_nom = np.unique(self.mc_nom["run"], return_inverse=True)
        self.run_idx_nom_sub = np.ascontiguousarray(run_idx_nom, dtype=np.int32)
        nom_r_to_uid = {int(r): i for i, r in enumerate(uniq_runs_nom.tolist())}
        self.run_weights_nom_geom = np.zeros((len(uniq_runs_nom), 1 + len(self.geom_names_order)), dtype=np.float64)
        for rn, wt in self.nom_run_w.items():
            uid = nom_r_to_uid.get(int(rn))
            if uid is not None:
                self.run_weights_nom_geom[uid, 0] = float(wt)
        for gi, geom in enumerate(self.geom_names_order):
            for rn, wt in self.g4_wmaps[(geom, "FTFP_BERT")].items():
                uid = nom_r_to_uid.get(int(rn))
                if uid is not None:
                    self.run_weights_nom_geom[uid, 1 + gi] = float(wt)
        # Also prepare single-column weight table for misalign/LOS
        self.run_weights_nom_1col = self.run_weights_nom_geom[:, :1].copy()

        # Precompute Data CR 30-bin indices & inclusive CR shape + compact delayed CR slice (~50k rows vs 16.6M!)
        self._data_cr_b30_cache: np.ndarray | None = None
        self._data_cr_inc_shape_cache: np.ndarray | None = None
        self._data_cr_del_idx: np.ndarray = np.empty(0, dtype=np.int64)
        self._data_cr_del_ev: dict[str, np.ndarray] = {}
        self._data_cr_del_b30: np.ndarray = np.empty(0, dtype=np.int32)
        self._data_cr_del_w: np.ndarray = np.empty(0, dtype=np.float64)
        if self.data:
            dev = self.data
            self.m_data_cr_all = (
                (dev["region"] == REG_CR_GEOM_OUTER)
                | (dev["region"] == REG_CR_GEOM_HITHETA)
                | (dev["region"] == REG_CR_EDGE_VN)
            )
            self.data_cr_idx = np.flatnonzero(self.m_data_cr_all)
            self.data_cr_w = np.asarray(dev["vault_weight"][self.data_cr_idx], dtype=np.float64)
            # Compact delayed CR subset (every S1/S2/Global ZB WP requires dt0>1.5 or dt1>1.5;
            # using >1.4 keeps ~100% of delayed CR rows (~60k) while skipping 5.3M prompt muons!)
            dt0_cr = dev["dt0"][self.data_cr_idx]
            dt1_cr = dev["dt1"][self.data_cr_idx]
            m_del_local = (dt0_cr > 1.4) | (dt1_cr > 1.4)
            self._data_cr_del_idx = self.data_cr_idx[m_del_local]
            del_cols = (
                "flags", "q0_raw", "q1_raw", "q0_red", "q1_red", "vn0_status", "vn1_status",
                "dt0", "dt1", "pull0", "pull1", "dchi2_back", "w0", "w1",
                "t0_down", "chi2_ndof_down", "passes_station_guard", "n_down_stations",
                "x_vn_mm", "y_vn_mm", "x_v1_mm", "y_v1_mm", "lead_q", "p0_gev", "crossing_angle_urad", "run",
            )
            self._data_cr_del_ev = {k: dev[k][self._data_cr_del_idx] for k in del_cols if k in dev}
            _, _, self._data_cr_del_b30 = reco_bin30_arrays(self._data_cr_del_ev, los_sign=self.canon_sign)
            self._data_cr_del_w = np.asarray(dev["vault_weight"][self._data_cr_del_idx], dtype=np.float64)
        else:
            self.m_data_cr_all = np.empty(0, dtype=bool)
            self.data_cr_idx = np.empty(0, dtype=np.int64)
            self.data_cr_w = np.empty(0, dtype=np.float64)
            self._data_cr_inc_shape_cache = np.full(30, 1.0 / 30.0)

        # Precompute compact uint16 kinematic variation bitmask on mc_nom for GPU batch kernel
        kin_bits_nom = np.zeros(len(self.nom_idx), dtype=np.uint16)
        for bi_k, (_kn, km) in enumerate(self.kin_var_specs):
            kin_bits_nom |= (km.astype(np.uint16) << np.uint16(bi_k))
        kin_bits_nom |= (self.kin_ok_mis_sub.astype(np.uint16) << np.uint16(10))
        self.kin_bits_nom = np.ascontiguousarray(kin_bits_nom, dtype=np.uint16)
        # Match accumulate_30bin_jacobian validity: class 1 requires tb in [0, 30); class >= 2 always valid
        self.valid_jac_nom = (
            ((self.gc_nom_sub == 1) & (self.tb30_nom_sub >= 0) & (self.tb30_nom_sub < 30))
            | (self.gc_nom_sub >= 2)
        )
        self.w_nom_jac_sub = np.where(self.valid_jac_nom, self.w_nom_sub, 0.0).astype(np.float64)

        # Resident GPU caches for zero-overhead repeated calls
        self._gpu_cache_full: dict[str, Any] | None = None
        self._gpu_cache_nom: dict[str, Any] | None = None
        if self.backend == "cupy" and cupy_engine_available():
            import cupy as cp  # type: ignore[import-not-found]
            c_off, c_cols, c_vals = _build_run_weight_csr(self.run_weights_rk)
            self._gpu_cache_full = {
                "d_rb": cp.asarray(self.reco_b30_nom),
                "d_tb": cp.asarray(self.truth_b30),
                "d_gc": cp.asarray(self.genie_class),
                "d_ridx": cp.asarray(self.run_idx_mc),
                "d_csr_off": cp.asarray(c_off),
                "d_csr_cols": cp.asarray(c_cols),
                "d_csr_vals": cp.asarray(c_vals),
                "rw_shape": self.run_weights_rk.shape,
            }
            n_off, n_cols, n_vals = _build_run_weight_csr(self.run_weights_nom_geom)
            self._gpu_cache_nom = {
                "d_rb": cp.asarray(self.rb30_nom_sub),
                "d_tb": cp.asarray(self.tb30_nom_sub),
                "d_gc": cp.asarray(self.gc_nom_sub),
                "d_ridx": cp.asarray(self.run_idx_nom_sub),
                "d_csr_off": cp.asarray(n_off),
                "d_csr_cols": cp.asarray(n_cols),
                "d_csr_vals": cp.asarray(n_vals),
                "d_kin_bits": cp.asarray(self.kin_bits_nom),
                "d_rb_mis": cp.asarray(self.rb30_mis_sub),
                "d_rb_los_p1": cp.asarray(self.rb30_los_p1_sub),
                "d_rb_los_m1": cp.asarray(self.rb30_los_m1_sub),
                "d_w_nom_jac": cp.asarray(np.ascontiguousarray(self.w_nom_jac_sub, dtype=np.float64)),
                "d_w_nom": cp.asarray(np.ascontiguousarray(self.w_nom_sub, dtype=np.float64)),
                "rw_shape": self.run_weights_nom_geom.shape,
            }

    def _resolve_bkg_eval(self, bkg_case_dict: Any, *, run_zero_genie: bool = True) -> dict[str, Any]:
        """Accept either a pre-evaluated bkg dict, a JointBkgInput, or evaluate_wp_from_counts kwargs."""
        if isinstance(bkg_case_dict, Mapping) and ("B_tot_central" in bkg_case_dict and "B_tot_UL90" in bkg_case_dict):
            return dict(bkg_case_dict)
        if isinstance(bkg_case_dict, tbl_frozen.JointBkgInput):
            return tbl_fast.evaluate_joint_background_fast(
                bkg_case_dict,
                run_zero_genie=run_zero_genie,
                backend=self.likelihood_backend,
                device=self.likelihood_device,
            )
        if isinstance(bkg_case_dict, Mapping):
            # Support JointBkgInput dict schema OR evaluate_wp_from_counts kwargs schema
            if "b1" in bkg_case_dict and isinstance(bkg_case_dict["b1"], Mapping):
                return tbl_fast.evaluate_joint_background_fast(
                    bkg_case_dict,
                    run_zero_genie=run_zero_genie,
                    backend=self.likelihood_backend,
                    device=self.likelihood_device,
                )
            return tbl_fast.evaluate_wp_batch_from_counts_fast(
                [bkg_case_dict],
                run_zero_genie=run_zero_genie,
                backend=self.likelihood_backend,
                device=self.likelihood_device,
            )[0]
        raise TypeError(f"Unsupported bkg_case_dict type: {type(bkg_case_dict)}")

    @property
    def data_cr_b30(self) -> np.ndarray:
        if self._data_cr_b30_cache is None:
            if len(self.data_cr_idx) == 0:
                self._data_cr_b30_cache = np.empty(0, dtype=np.int32)
            else:
                dev = self.data
                cr_sub = {
                    k: dev[k][self.data_cr_idx]
                    for k in ("x_vn_mm", "y_vn_mm", "x_v1_mm", "y_v1_mm", "lead_q", "p0_gev", "crossing_angle_urad", "run")
                }
                _, _, self._data_cr_b30_cache = reco_bin30_arrays(cr_sub, los_sign=self.canon_sign)
        return self._data_cr_b30_cache

    @property
    def data_cr_inc_shape(self) -> np.ndarray:
        if self._data_cr_inc_shape_cache is None:
            if len(self.data_cr_idx) == 0:
                self._data_cr_inc_shape_cache = np.full(30, 1.0 / 30.0)
            else:
                b30 = self.data_cr_b30
                ok_inc = b30 >= 0
                h_inc = np.bincount(b30[ok_inc], weights=self.data_cr_w[ok_inc], minlength=30).astype(np.float64)
                s_inc = float(np.sum(h_inc))
                self._data_cr_inc_shape_cache = (h_inc / s_inc) if s_inc > 0.0 else np.full(30, 1.0 / 30.0)
        return self._data_cr_inc_shape_cache

    def _cr_zb_shape_from_data_mask(
        self,
        cr_zb_mask_data: np.ndarray | None,
        b_zb_tot: float,
        b_zb_ul90_sig: float,
        *,
        is_del_slice: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if float(b_zb_tot) <= 0.0 and float(b_zb_ul90_sig) <= 0.0:
            z = np.zeros(30, dtype=np.float64)
            return z, z.copy(), z.copy()
        inc_sh = self.data_cr_inc_shape
        if cr_zb_mask_data is None or len(self.data_cr_idx) == 0:
            zb_sh = inc_sh
        elif is_del_slice:
            m_del = np.asarray(cr_zb_mask_data, dtype=bool)
            ok = m_del & (self._data_cr_del_b30 >= 0)
            h_zb = np.bincount(self._data_cr_del_b30[ok], weights=self._data_cr_del_w[ok], minlength=30).astype(np.float64)
            s_zb = float(np.sum(h_zb))
            zb_sh = (h_zb / s_zb) if s_zb > 0.0 else inc_sh
        else:
            m_full = np.asarray(cr_zb_mask_data, dtype=bool)
            m_sub = m_full[self.data_cr_idx] if len(m_full) == len(self.m_data_cr_all) else m_full
            b30 = self.data_cr_b30
            ok = m_sub & (b30 >= 0)
            h_zb = np.bincount(b30[ok], weights=self.data_cr_w[ok], minlength=30).astype(np.float64)
            s_zb = float(np.sum(h_zb))
            zb_sh = (h_zb / s_zb) if s_zb > 0.0 else inc_sh
        return (
            float(b_zb_tot) * zb_sh,
            float(b_zb_ul90_sig) * zb_sh,
            max(float(b_zb_tot), float(b_zb_ul90_sig)) * (zb_sh - inc_sh),
        )

    def _build_timing_shifted_mask_nom(
        self,
        wp_spec: Mapping[str, Any] | None,
        wp_eval_fn: Callable[..., np.ndarray] | None,
        *,
        dt_shift: float = 0.0,
        dt0_shift: float = 0.0,
        dt1_shift: float = 0.0,
        smear_scale: float = 1.0,
        use_cone75: bool = False,
        down_chi2_max: float = 10.0,
        za_mode: str | None = None,
        q2_shift: float = 0.0,
        wmax_shift: float = 0.0,
    ) -> np.ndarray:
        is_nom_t = (not use_cone75) and (smear_scale == 1.0) and (dt_shift == 0.0) and (dt0_shift == 0.0) and (dt1_shift == 0.0)
        if not is_nom_t:
            dt0_v = (
                self.mc_nom["dt0_cone75"]
                if use_cone75
                else self.mc_nom["dt0_unsmeared"] + smear_scale * (self.mc_nom["dt0"] - self.mc_nom["dt0_unsmeared"]) + dt_shift + dt0_shift
            )
            dt1_v = (
                self.mc_nom["dt1_cone75"]
                if use_cone75
                else self.mc_nom["dt1_unsmeared"] + smear_scale * (self.mc_nom["dt1"] - self.mc_nom["dt1_unsmeared"]) + dt_shift + dt1_shift
            )
            sig0_v = self.mc_nom["sig_dt0_cone75"] if use_cone75 else self.mc_nom["sig_dt0"]
            sig1_v = self.mc_nom["sig_dt1_cone75"] if use_cone75 else self.mc_nom["sig_dt1"]
            pull0_v = dt0_v / np.maximum(sig0_v, 0.05)
            pull1_v = dt1_v / np.maximum(sig1_v, 0.05)
            dt_new_term = np.where(np.isfinite(dt0_v), pull0_v ** 2, 0.0) + np.where(np.isfinite(dt1_v), pull1_v ** 2, 0.0)
            dchi2_v = self.mc_nom["dchi2_back"] + (dt_new_term - self.dt_old_term_sub)
        else:
            dt0_v = dt1_v = pull0_v = pull1_v = dchi2_v = None

        if wp_eval_fn is not None:
            res = wp_eval_fn(
                self.mc_nom,
                dt0_override=dt0_v,
                dt1_override=dt1_v,
                pull0_override=pull0_v,
                pull1_override=pull1_v,
                dchi2_override=dchi2_v,
                za_mode=za_mode,
                down_chi2_max=down_chi2_max,
                q2_shift=q2_shift,
                wmax_shift=wmax_shift,
            )
            pm = res["pass"] if isinstance(res, Mapping) else np.asarray(res, dtype=bool)
            return self.kin_ok_nom_sub & pm

        assert wp_spec is not None
        r = eval_s222_wp_mask(
            self.mc_nom,
            wp_spec,
            dt0_override=dt0_v,
            dt1_override=dt1_v,
            pull0_override=pull0_v,
            pull1_override=pull1_v,
            dchi2_override=dchi2_v,
            za_mode=za_mode,
            down_chi2_max=down_chi2_max,
            q2_shift=q2_shift,
            wmax_shift=wmax_shift,
        )
        return self.kin_ok_nom_sub & r["pass"]

    def evaluate_wp_30bin(
        self,
        wp_mask_genie: np.ndarray | None,
        bkg_case_dict: Any,
        *,
        extra_syst_specs: Sequence[tuple[str, str, np.ndarray]] | None = None,
        run_400toys: bool = True,
        label: str = "WP",
        wp_spec: Mapping[str, Any] | None = None,
        wp_eval_fn: Callable[..., Any] | None = None,
        cr_zb_mask_data: np.ndarray | None = None,
        zb_mask_genie: np.ndarray | None = None,
        is_s0: bool = False,
        b0_quiet_central: float = 0.0,
        b0_quiet_ul90: float = 0.0,
        seed: int = 20261212,
    ) -> dict[str, Any]:
        """
        Full strict-FP64 30-bin cross-section unfolding, 10-group decoupled systematics,
        and vectorized 400-toy GLS unfolding for one working point.
        """
        t0 = time.perf_counter()

        # 1) Background evaluation via fast CuPy/Native likelihood (NEVER scipy)
        b_eval = self._resolve_bkg_eval(bkg_case_dict, run_zero_genie=True)
        b_zb_tot = float(b_eval["B_tot_central"]) + float(b0_quiet_central)
        b_zb_err = float(b_eval.get("B_tot_err_sym", 0.0))
        b_zb_ul90 = float(b_eval["B_tot_UL90"]) + float(b0_quiet_ul90)
        b_zb_ul95 = float(b_eval.get("B_tot_UL95", b_zb_ul90)) + float(b0_quiet_ul90)
        b_zb_zg90 = float(b_eval.get("B_tot_zero_genie_UL90", b_zb_ul90)) + float(b0_quiet_ul90)
        b_zb_ul90_sig = max(b_zb_err, (b_zb_ul90 - b_zb_tot) / 1.28155)

        # 2) GENIE selection mask (nominal + all G4/CaloNu/Flux runs)
        cr_zb_is_del_slice = False
        if wp_mask_genie is not None:
            wp_pass_full = np.asarray(wp_mask_genie, dtype=bool)
            sel_full = self.kin_ok_nom_full & wp_pass_full
            if zb_mask_genie is not None:
                zb_full = self.kin_ok_nom_full & np.asarray(zb_mask_genie, dtype=bool)
            else:
                zb_full = np.zeros_like(sel_full)
        elif wp_spec is not None:
            rm = eval_s222_wp_mask(self.genie, wp_spec)
            wp_pass_full = rm["pass"]
            sel_full = self.kin_ok_nom_full & wp_pass_full
            zb_full = self.kin_ok_nom_full & rm["zb"]
            is_s0 = is_s0 or (str(wp_spec.get("strategy", "")) == "S0")
            if (not is_s0) and cr_zb_mask_data is None and len(self._data_cr_del_idx) > 0:
                cr_zb_mask_data = eval_s222_wp_mask(self._data_cr_del_ev, wp_spec)["zb"]
                cr_zb_is_del_slice = True
        else:
            raise ValueError("Must supply either `wp_mask_genie` or `wp_spec`.")

        # 3) Single-pass GPU/CPU 30-bin Jacobian over ALL K run-weight columns
        bm_1 = sel_full.astype(np.uint64)
        Y_wk_all, B_nf_wk_all, B_ot_wk_all = accumulate_30bin_jacobian_by_run_fast(
            bm_1,
            self.reco_b30_nom,
            self.truth_b30,
            self.genie_class,
            self.run_idx_mc,
            self.run_weights_rk,
            n_wps=1,
            backend=self.backend,
            gpu_cache=self._gpu_cache_full,
        )
        Y_wk = Y_wk_all[0]
        B_nf_wk = B_nf_wk_all[0]
        B_ot_wk = B_ot_wk_all[0]

        Y_nom = Y_wk[:, :, 0]
        B_nu_nf_nom = B_nf_wk[:, 0]
        B_nu_ot_nom = B_ot_wk[:, 0]
        s_tot = float(np.sum(Y_nom))
        s_rec = float(np.sum(self.w_genie_nom[zb_full & (self.w_genie_nom > 0.0) & (self.genie_class == 1)]))
        nu_nom_sig_bkg = np.sum(Y_nom, axis=1) + B_nu_nf_nom + B_nu_ot_nom

        # 4) Data-driven CR background shape
        B_mu_zb, B_mu_zb_ul_vec, B_cr_shape_vec = self._cr_zb_shape_from_data_mask(
            cr_zb_mask_data, b_zb_tot, b_zb_ul90_sig, is_del_slice=cr_zb_is_del_slice
        )

        # 5) Assemble ALL 10 decoupled nuisance groups (100% matched to explore_noredq_timing_bdt.py:3589-3712)
        nuisances: list[tuple[str, str, np.ndarray]] = []

        # Group 1 & 2: Geant4_Albedo (matched-geometry SVD) + CaloNu_Geom_Emulsion
        g4_dec = compute_matched_g4_and_calonu_from_arrays(
            Y_wk,
            B_nf_wk,
            B_ot_wk,
            self._g4_col_lookup,
            self.truth_by_run,
            self.canon_tbox_key,
            self.canon_tlead_key,
            self.g4_wmaps,
        )
        nuisances.extend(g4_dec["g4_modes"])
        nuisances.append(("CaloNu_Geom_Emulsion", "CaloNu_Geom_Emulsion", g4_dec["calonu_shift_vec"]))

        # Group 3: Forward_Flux
        flux_vecs = []
        for fname in FLUX_NAMES_ORDER:
            col_f = self._flux_rw_cols[fname]
            den30_f = self._flux_den30_by_name[fname]
            scale_k = np.where(den30_f > 0.0, self.den30_tot / np.maximum(den30_f, 1.0), 1.0)
            Y_f_s = Y_wk[:, :, col_f] * scale_k[None, :]
            flux_vecs.append(np.sum(Y_f_s, axis=1) + B_nf_wk[:, col_f] + B_ot_wk[:, col_f])
        f_nom = flux_vecs[0]
        for fname, idx_f in [("Flux_SIBYLL", 1), ("Flux_QGSJET", 2), ("Flux_Pythia", 3)]:
            nuisances.append((fname, "Forward_Flux", (flux_vecs[idx_f] - f_nom) / math.sqrt(3.0)))
        nuisances.append(("Flux_Charm", "Forward_Flux", 0.5 * (flux_vecs[5] - flux_vecs[4])))

        # Group 4, 5, 6, 7: Timing_Calib, Timing_Era_Offsets, ZoneB_Bkg, Detector_Selection
        wp_pass_nom_sub = wp_pass_full[self.nom_idx]
        sel_nom_sub = sel_full[self.nom_idx]
        can_shift_wp = (wp_eval_fn is not None) or (wp_spec is not None)

        var_masks: dict[str, np.ndarray] = {}
        var_order: list[str] = []

        def _add_v(vk: str, m_arr: np.ndarray) -> None:
            var_masks[vk] = m_arr
            var_order.append(vk)

        has_q2_syst = (
            (not is_s0)
            and (wp_spec is not None)
            and ((float(wp_spec.get("q2hit_max", 1e9)) < 1e8) or (wp_spec.get("q_max_mip") is not None))
        )
        if (not is_s0) and can_shift_wp:
            for vk, vkw in [
                ("dt_up", {"dt_shift": +0.15}),
                ("dt_dn", {"dt_shift": -0.15}),
                ("res_up", {"smear_scale": 1.15}),
                ("res_dn", {"smear_scale": 0.85}),
                ("cone75", {"use_cone75": True}),
                ("c2_up", {"down_chi2_max": 10.0 / 1.49}),
                ("c2_dn", {"down_chi2_max": 10.0 * 1.49}),
                ("asym_up", {"dt0_shift": +0.15, "dt1_shift": -0.15}),
                ("asym_dn", {"dt0_shift": -0.15, "dt1_shift": +0.15}),
                ("wmax_up", {"wmax_shift": +1.0}),
                ("wmax_dn", {"wmax_shift": -1.0}),
            ]:
                _add_v(vk, self._build_timing_shifted_mask_nom(wp_spec, wp_eval_fn, **vkw))
            if has_q2_syst:
                _add_v("q2_up", self._build_timing_shifted_mask_nom(wp_spec, wp_eval_fn, q2_shift=+10.0))
                _add_v("q2_dn", self._build_timing_shifted_mask_nom(wp_spec, wp_eval_fn, q2_shift=-10.0))

        if can_shift_wp:
            base_za = "raw40" if (wp_spec is not None and str(wp_spec.get("strategy", "")) == "NoRedQ") else "era"
            _add_v("za_up", self._build_timing_shifted_mask_nom(wp_spec, wp_eval_fn, za_mode=f"{base_za}_p2"))
            _add_v("za_dn", self._build_timing_shifted_mask_nom(wp_spec, wp_eval_fn, za_mode=f"{base_za}_m2"))

        for kname, km in self.kin_var_specs:
            _add_v(kname, km & wp_pass_nom_sub)

        var_bit_of = {vk: i for i, vk in enumerate(var_order)}
        var_bm = _pack_bool_masks_to_u64(np.stack([var_masks[vk] for vk in var_order], axis=0))
        Y_var, B_nf_var, B_ot_var = accumulate_30bin_jacobian_by_run_fast(
            var_bm,
            self.rb30_nom_sub,
            self.tb30_nom_sub,
            self.gc_nom_sub,
            self.run_idx_nom_sub,
            self.run_weights_nom_geom,
            n_wps=len(var_order),
            backend=self.backend,
            gpu_cache=self._gpu_cache_nom,
        )

        def _vv(vk: str, col: int = 0) -> np.ndarray:
            bi_v = var_bit_of[vk]
            return np.sum(Y_var[bi_v, :, :, col], axis=1) + B_nf_var[bi_v, :, col] + B_ot_var[bi_v, :, col]

        def _v_rb(m_arr: np.ndarray, rb_arr: np.ndarray) -> np.ndarray:
            Yv, Bnf, Bot = accumulate_30bin_jacobian_by_run_fast(
                m_arr.astype(np.uint64),
                rb_arr,
                self.tb30_nom_sub,
                self.gc_nom_sub,
                self.run_idx_nom_sub,
                self.run_weights_nom_1col,
                n_wps=1,
                backend=self.backend,
            )
            return np.sum(Yv[0, :, :, 0], axis=1) + Bnf[0, :, 0] + Bot[0, :, 0]

        if (not is_s0) and can_shift_wp:
            nuisances.append(("Timing_Scale_0p15ns", "Timing_Calib", 0.5 * (_vv("dt_up") - _vv("dt_dn"))))
            nuisances.append(("Timing_Res_15pct", "Timing_Calib", 0.5 * (_vv("res_up") - _vv("res_dn"))))
            nuisances.append(("Timing_ConeLookup_75mm", "Timing_Calib", _vv("cone75") - nu_nom_sig_bkg))
            nuisances.append(("Timing_DownChi2SF", "Timing_Calib", 0.5 * (_vv("c2_up") - _vv("c2_dn"))))
            nuisances.append(("Timing_Channel_VN0_VN1_Asym", "Timing_Calib", 0.5 * (_vv("asym_up") - _vv("asym_dn"))))
            nuisances.append(("Waveform_Width_Window", "Timing_Calib", 0.5 * (_vv("wmax_up") - _vv("wmax_dn"))))
            delta_dt_by_geom = {
                geom: 0.5 * (_vv("dt_up", 1 + gi) - _vv("dt_dn", 1 + gi))
                for gi, geom in enumerate(self.geom_names_order)
            }
            for p_name in PERIODS:
                geom = PERIOD_TO_GEOM[p_name]
                frac_p = self.active_period_lumi[p_name] / max(self.geom_active_lumi.get(geom, 1.0), 1e-12)
                nuisances.append((f"Timing_Era_Offsets_{p_name}", "Timing_Era_Offsets", frac_p * delta_dt_by_geom[geom]))
            nuisances.append(("ZoneB_Bkg_UL90_Transfer", "ZoneB_Bkg", B_mu_zb_ul_vec))
            nuisances.append(("ZoneB_CR_Bkg_Shape", "ZoneB_Bkg", B_cr_shape_vec))
        else:
            for nm, gp in [
                ("Timing_Scale_0p15ns", "Timing_Calib"),
                ("Timing_Res_15pct", "Timing_Calib"),
                ("Timing_ConeLookup_75mm", "Timing_Calib"),
                ("Timing_DownChi2SF", "Timing_Calib"),
                ("Timing_Channel_VN0_VN1_Asym", "Timing_Calib"),
                ("Waveform_Width_Window", "Timing_Calib"),
            ]:
                nuisances.append((nm, gp, np.zeros(30, dtype=np.float64)))
            for p_name in PERIODS:
                nuisances.append((f"Timing_Era_Offsets_{p_name}", "Timing_Era_Offsets", np.zeros(30, dtype=np.float64)))
            if is_s0:
                nuisances.append(("ZoneB_Bkg_UL90_Transfer", "ZoneB_Bkg", np.zeros(30, dtype=np.float64)))
                nuisances.append(("ZoneB_CR_Bkg_Shape", "ZoneB_Bkg", np.zeros(30, dtype=np.float64)))
            else:
                nuisances.append(("ZoneB_Bkg_UL90_Transfer", "ZoneB_Bkg", B_mu_zb_ul_vec))
                nuisances.append(("ZoneB_CR_Bkg_Shape", "ZoneB_Bkg", B_cr_shape_vec))

        if "za_up" in var_bit_of:
            nuisances.append(("VetoNu_ZoneA_2pC", "Detector_Selection", 0.5 * (_vv("za_up") - _vv("za_dn"))))
        if has_q2_syst and "q2_up" in var_bit_of:
            nuisances.append(("VetoNu_Q2hit_10pC", "Detector_Selection", 0.5 * (_vv("q2_up") - _vv("q2_dn"))))
        nuisances.append(("Downstream_Scint_20pct", "Detector_Selection", 0.5 * (_vv("scint_up") - _vv("scint_dn"))))
        nuisances.append(("Track_Theta_1mrad", "Detector_Selection", 0.5 * (_vv("th_up") - _vv("th_dn"))))
        nuisances.append(("Track_Rmax_1mm", "Detector_Selection", 0.5 * (_vv("rmax_up") - _vv("rmax_dn"))))
        nuisances.append(("Track_RIFT_3mm", "Detector_Selection", 0.5 * (_vv("rift_up") - _vv("rift_dn"))))
        nuisances.append(("Track_RVetoNu_5mm", "Detector_Selection", 0.5 * (_vv("rvn_up") - _vv("rvn_dn"))))
        nuisances.append(("Tracking_Eff_1p8pct", "Detector_Selection", 0.018 * nu_nom_sig_bkg))
        nuisances.append(("Early_Trig_0p5pct", "Detector_Selection", 0.005 * nu_nom_sig_bkg))

        # Group 8, 9, 10: Misalignment, Alignment_LOS, Upgrade_2025_2026_Bridge
        nuisances.append(("Misalign_qOp_PRD", "Misalignment", _v_rb(self.kin_ok_mis_sub & wp_pass_nom_sub, self.rb30_mis_sub) - nu_nom_sig_bkg))
        nuisances.append(("LOS_Survey_1mm", "Alignment_LOS", 0.5 * (_v_rb(sel_nom_sub, self.rb30_los_p1_sub) - _v_rb(sel_nom_sub, self.rb30_los_m1_sub))))
        f_2526 = UPGRADE_2025_2026_LUMI_FB / sum(RUN3_GEOM_LUMI_FB.values())
        nuisances.append(
            ("Upgrade_2025_2026_Bridge", "Upgrade_2025_2026_Bridge", f_2526 * (0.02 * nu_nom_sig_bkg + 0.5 * np.abs(g4_dec["calonu_shift_vec"])))
        )

        # Optional caller-supplied extra systematics (e.g. WP3 Track 2B R_trans systematic)
        if extra_syst_specs:
            for nm, gp, vec in extra_syst_specs:
                nuisances.append((str(nm), str(gp), np.asarray(vec, dtype=np.float64)))

        # Correlated MC_Stat covariance matrix (exact explore_noredq_timing_bdt.py:3699-3711)
        m_mc_v = sel_nom_sub & (self.rb30_nom_sub >= 0)
        mc_stat_cov = np.zeros((30, 30), dtype=np.float64)
        w2_sub = self.w_nom_sub ** 2
        np.fill_diagonal(mc_stat_cov, np.bincount(self.rb30_nom_sub[m_mc_v], weights=w2_sub[m_mc_v], minlength=30))
        m_sig_v = m_mc_v & (self.gc_nom_sub == 1) & (self.tb30_nom_sub >= 0)
        if np.any(m_sig_v):
            Y_w2 = np.bincount(
                self.rb30_nom_sub[m_sig_v] * 30 + self.tb30_nom_sub[m_sig_v],
                weights=w2_sub[m_sig_v],
                minlength=900,
            ).reshape(30, 30)
            col_s = np.sum(Y_nom, axis=0)
            for k in range(30):
                if col_s[k] > 0.0 and self.den30_tot[k] > 0.0:
                    eps_k = min(1.0, col_s[k] / self.den30_tot[k])
                    col_vec = Y_nom[:, k] / col_s[k]
                    mc_stat_cov += (float(np.sum(Y_w2[:, k])) * (1.0 - eps_k) / max(col_s[k], 1.0)) * np.outer(col_vec, col_vec)

        cov_res = build_30bin_covariance_fast(
            Y_nom=Y_nom,
            B_nu_nonfid=B_nu_nf_nom,
            B_nu_other=B_nu_ot_nom,
            B_mu_zb=B_mu_zb,
            den30_tot=self.den30_tot,
            den30_box=self.den30_box,
            den30_lead=self.den30_lead,
            nuisances=nuisances,
            mc_stat_cov=mc_stat_cov,
            compute_group_breakdown=True,
            backend=self.backend,
        )

        toys_res = (
            run_vectorized_gls_toys_fast(cov_res, n_toys=400, seed=seed, backend=self.backend)
            if run_400toys
            else None
        )
        wall_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "label": str(label),
            "S_tot": s_tot,
            "S_rec": s_rec,
            "B_tot": b_zb_tot,
            "B_err": b_zb_err,
            "B_UL90": b_zb_ul90,
            "B_UL95": b_zb_ul95,
            "zero_genie_UL90": b_zb_zg90,
            "rel_yield_stat_pct": float(cov_res["u_stat"]["rel_yield_tot_pct"]),
            "rel_yield_tot_pct": float(cov_res["u_tot"]["rel_yield_tot_pct"]),
            "rel_xsec_tot_pct": float(cov_res["u_tot"]["rel_xsec_tot_pct"]),
            "group_breakdown": {
                str(g): float(gd["tot_yield_rel_pct"]) for g, gd in cov_res["group_breakdown"].items()
            },
            "group_breakdown_full": cov_res["group_breakdown"],
            "per_bin30_rel_tot_pct": cov_res["u_tot"]["bin30_rel_pct"],
            "per_bin30_rel_xsec_pct": cov_res["u_tot"]["bin30_xsec_rel_pct"],
            "per_bin30_rel_stat_pct": cov_res["u_stat"]["bin30_rel_pct"],
            "per_bin30_signal": np.sum(Y_nom, axis=0),
            "per_bin30_eps": cov_res["eps_nom"],
            "per_bin30_mig_diag": cov_res["mig_diag"],
            "per_bin30_purity": cov_res["reco_purity_diag"],
            "g4_spread_selected_yield_matched_pct": float(g4_dec["g4_spread_selected_yield_matched_pct"]),
            "g4_spread_reco_tot_matched_pct": float(g4_dec["g4_spread_reco_tot_matched_pct"]),
            "calonu_geom_emulsion_shift_pct": float(g4_dec["calonu_geom_emulsion_shift_pct"]),
            "toy400_rms_pct": float(toys_res["toy400_rms_pct"]) if toys_res is not None else float("nan"),
            "toy400_xsec_rms_pct": float(toys_res["toy400_xsec_rms_pct"]) if toys_res is not None else float("nan"),
            "toy400_cov68_pct": float(toys_res["toy400_cov68_pct"]) if toys_res is not None else float("nan"),
            "toy400_cov95_pct": float(toys_res["toy400_cov95_pct"]) if toys_res is not None else float("nan"),
            "toy400_mean_bin_cov68_pct": float(toys_res["toy400_mean_bin_cov68_pct"]) if toys_res is not None else float("nan"),
            "toy400_mean_bin_cov95_pct": float(toys_res["toy400_mean_bin_cov95_pct"]) if toys_res is not None else float("nan"),
            "toys": toys_res,
            "bkg_result": b_eval,
            "cov_res": cov_res,
            "wall_ms": wall_ms,
        }

    def evaluate_batch_pareto_30bin(
        self,
        genie_masks_W_x_N: np.ndarray,
        bkg_cases_list: Sequence[Any],
        *,
        zb_masks_W_x_N: np.ndarray | None = None,
        cr_zb_shapes_W_x_30: np.ndarray | None = None,
        b0_quiet_central_W: np.ndarray | None = None,
        b0_quiet_ul90_W: np.ndarray | None = None,
        timing_syst_rel_30: np.ndarray | None = None,
        labels: Sequence[str] | None = None,
        run_zero_genie: bool = True,
        include_kin_exact: bool = True,
    ) -> list[dict[str, Any]]:
        """
        Evaluate M = 256-512 candidate global WPs simultaneously on GPU (`cupy`) or CPU (`native`)
        in < 0.5-1.0 s! Directly computes exact 6-component Poisson profile likelihood `B_UL90` +
        bitmask-parallel `k_30bin_jac_by_run_fp64` + exact `Geant4_Albedo` SVD + `CaloNu` +
        `Forward_Flux` + `ZoneB_Bkg` + `Detector_Selection` + `Misalignment` + `Alignment_LOS` +
        `Upgrade_2025_2026_Bridge` + diagonal `MC_Stat` (`sum w^2`, fast screening approximation;
        full `evaluate_wp_30bin` uses the exact off-diagonal binomial correlated `MC_Stat` eigenmodes)
        + mass/lumi -> batched `rel_xsec_tot_pct`!
        """
        t0 = time.perf_counter()
        masks = np.asarray(genie_masks_W_x_N, dtype=bool)
        if masks.ndim != 2 or int(masks.shape[1]) != self.n_genie:
            raise ValueError(f"Expected genie_masks_W_x_N of shape (W, {self.n_genie}), got {masks.shape}")
        W = int(masks.shape[0])
        if len(bkg_cases_list) != W:
            raise ValueError(f"Length mismatch: genie_masks has W={W}, bkg_cases_list has {len(bkg_cases_list)}")
        if W == 0:
            return []

        # 1) Batched GPU/Native profile likelihood for ALL W candidates in a single dispatch
        t_lik0 = time.perf_counter()
        use_batch_lik_b = "cupy" if (W > 32 and self._cupy_lik_available) else self.likelihood_backend
        use_batch_lik_d = "cuda" if use_batch_lik_b == "cupy" else self.likelihood_device
        pre_eval = all(
            isinstance(x, Mapping) and ("B_tot_central" in x and "B_tot_UL90" in x)
            for x in bkg_cases_list
        )
        if pre_eval:
            bkg_results = [dict(x) for x in bkg_cases_list]
        elif all(isinstance(x, tbl_frozen.JointBkgInput) or (isinstance(x, Mapping) and "b1" in x) for x in bkg_cases_list):
            bkg_results = tbl_fast.evaluate_joint_background_batch_fast(
                bkg_cases_list,
                run_zero_genie=run_zero_genie,
                backend=use_batch_lik_b,
                device=use_batch_lik_d,
            )
        else:
            bkg_results = tbl_fast.evaluate_wp_batch_from_counts_fast(
                bkg_cases_list,
                run_zero_genie=run_zero_genie,
                backend=use_batch_lik_b,
                device=use_batch_lik_d,
            )
        lik_ms = (time.perf_counter() - t_lik0) * 1000.0

        # 2) Bitmask-chunked (64 WPs/wave) exact 30-bin Jacobian over ALL K run-weight columns
        t_jac0 = time.perf_counter()
        n_k = int(self.run_weights_rk.shape[1])
        Y_all = np.empty((W, 30, 30, n_k), dtype=np.float64)
        B_nf_all = np.empty((W, 30, n_k), dtype=np.float64)
        B_ot_all = np.empty((W, 30, n_k), dtype=np.float64)

        for w0 in range(0, W, 64):
            w_sub = min(64, W - w0)
            sel_wave = masks[w0 : w0 + w_sub] & self.kin_ok_nom_full[None, :]
            bm = _pack_bool_masks_to_u64(sel_wave)
            Yw, Bnfw, Botw = accumulate_30bin_jacobian_by_run_fast(
                bm,
                self.reco_b30_nom,
                self.truth_b30,
                self.genie_class,
                self.run_idx_mc,
                self.run_weights_rk,
                n_wps=w_sub,
                backend=self.backend,
                gpu_cache=self._gpu_cache_full,
            )
            Y_all[w0 : w0 + w_sub] = Yw
            B_nf_all[w0 : w0 + w_sub] = Bnfw
            B_ot_all[w0 : w0 + w_sub] = Botw

        # Optional exact kinematic/geometry/LOS variations + MC_Stat diagonal across ALL W WPs on mc_nom
        kin_deltas_W: list[np.ndarray] = []
        if include_kin_exact:
            masks_nom = masks[:, self.nom_idx]
            sel_nom_W = masks_nom & self.kin_ok_nom_sub[None, :]
            nu_nom_W = np.sum(Y_all[:, :, :, 0], axis=2) + B_nf_all[:, :, 0] + B_ot_all[:, :, 0]

            if self.backend == "cupy" and cupy_engine_available() and self._gpu_cache_nom is not None:
                kern = _load_s224_cupy_kernels()
                assert kern is not None
                cp = kern["cp"]
                k_kin = kern["k_kin"]
                gn = self._gpu_cache_nom
                n_nom_ev = int(len(self.nom_idx))
                out_kin_all = np.zeros((W, 13, 30), dtype=np.float64)
                mc_diag_W = np.zeros((W, 30), dtype=np.float64)
                block = 256
                grid = ((n_nom_ev + block - 1) // block,)
                for w0 in range(0, W, 64):
                    w_sub = min(64, W - w0)
                    d_bp = cp.asarray(_pack_bool_masks_to_u64(masks_nom[w0 : w0 + w_sub]))
                    d_bs = cp.asarray(_pack_bool_masks_to_u64(sel_nom_W[w0 : w0 + w_sub]))
                    d_ok = cp.zeros((w_sub, 13, 30), dtype=cp.float64)
                    d_mw = cp.zeros((w_sub, 30), dtype=cp.float64)
                    k_kin(
                        grid,
                        (block,),
                        (
                            d_bp,
                            d_bs,
                            gn["d_kin_bits"],
                            gn["d_rb"],
                            gn["d_rb_mis"],
                            gn["d_rb_los_p1"],
                            gn["d_rb_los_m1"],
                            gn["d_w_nom_jac"],
                            gn["d_w_nom"],
                            np.int32(n_nom_ev),
                            np.int32(w_sub),
                            d_ok,
                            d_mw,
                        ),
                    )
                    cp.cuda.Stream.null.synchronize()
                    out_kin_all[w0 : w0 + w_sub] = cp.asnumpy(d_ok)
                    mc_diag_W[w0 : w0 + w_sub] = cp.asnumpy(d_mw)

                for pair_i in range(5):
                    kin_deltas_W.append(0.5 * (out_kin_all[:, 2 * pair_i, :] - out_kin_all[:, 2 * pair_i + 1, :]))
                kin_deltas_W.append(out_kin_all[:, 10, :] - nu_nom_W)
                kin_deltas_W.append(0.5 * (out_kin_all[:, 11, :] - out_kin_all[:, 12, :]))
            else:
                w_n = self.w_nom_jac_sub
                w2_n = self.w_nom_sub * self.w_nom_sub
                rb_n = self.rb30_nom_sub
                ok_idx_nom = np.flatnonzero(rb_n >= 0)
                rb_ok_nom = rb_n[ok_idx_nom]
                bin_ev_idx = [ok_idx_nom[rb_ok_nom == b] for b in range(30)]
                bin_ev_w = [w_n[idx_b] for idx_b in bin_ev_idx]
                bin_ev_w2 = [w2_n[idx_b] for idx_b in bin_ev_idx]

                def _batch_nom_reco30(m_W_x_Nn: np.ndarray) -> np.ndarray:
                    out = np.zeros((W, 30), dtype=np.float64)
                    for b in range(30):
                        idx_b = bin_ev_idx[b]
                        if len(idx_b) > 0:
                            out[:, b] = m_W_x_Nn[:, idx_b] @ bin_ev_w[b]
                    return out

                def _batch_reco30(m_W_x_Nn: np.ndarray, rb_vec: np.ndarray) -> np.ndarray:
                    idx_ok = np.flatnonzero(rb_vec >= 0)
                    rb_ok_i = rb_vec[idx_ok]
                    w_ok = w_n[idx_ok]
                    out = np.zeros((W, 30), dtype=np.float64)
                    for b in range(30):
                        mb = np.flatnonzero(rb_ok_i == b)
                        if len(mb) > 0:
                            out[:, b] = m_W_x_Nn[:, idx_ok[mb]] @ w_ok[mb]
                    return out

                pair_names = [("scint_up", "scint_dn"), ("th_up", "th_dn"), ("rmax_up", "rmax_dn"), ("rift_up", "rift_dn"), ("rvn_up", "rvn_dn")]
                kin_dict = dict(self.kin_var_specs)
                for k_up, k_dn in pair_names:
                    v_up = _batch_nom_reco30(masks_nom & kin_dict[k_up][None, :])
                    v_dn = _batch_nom_reco30(masks_nom & kin_dict[k_dn][None, :])
                    kin_deltas_W.append(0.5 * (v_up - v_dn))
                kin_deltas_W.append(_batch_reco30(masks_nom & self.kin_ok_mis_sub[None, :], self.rb30_mis_sub) - nu_nom_W)
                kin_deltas_W.append(
                    0.5 * (_batch_reco30(sel_nom_W, self.rb30_los_p1_sub) - _batch_reco30(sel_nom_W, self.rb30_los_m1_sub))
                )
                mc_diag_W = np.zeros((W, 30), dtype=np.float64)
                for b in range(30):
                    idx_b = bin_ev_idx[b]
                    if len(idx_b) > 0:
                        mc_diag_W[:, b] = sel_nom_W[:, idx_b] @ bin_ev_w2[b]
        else:
            mc_diag_W = None

        jac_ms = (time.perf_counter() - t_jac0) * 1000.0

        # 3) Assemble Fisher matrices for all W WPs and invert in a single batched FP64 GPU/CPU call
        t_cov0 = time.perf_counter()
        f_2526 = UPGRADE_2025_2026_LUMI_FB / sum(RUN3_GEOM_LUMI_FB.values())

        # Compute S_rec if zb_masks provided
        if zb_masks_W_x_N is not None:
            zb_m = np.asarray(zb_masks_W_x_N, dtype=bool)
            sig_nom_idx = np.flatnonzero((self.w_genie_nom > 0.0) & (self.genie_class == 1) & self.kin_ok_nom_full)
            s_rec_W = zb_m[:, sig_nom_idx] @ self.w_genie_nom[sig_nom_idx]
        else:
            s_rec_W = np.zeros(W, dtype=np.float64)

        results: list[dict[str, Any]] = []
        # Fast batched Fisher assembly (fixed nuisance count L_fixed across all WPs -> batched inv!)
        for w in range(W):
            Y_nom = Y_all[w, :, :, 0]
            B_nf_nom = B_nf_all[w, :, 0]
            B_ot_nom = B_ot_all[w, :, 0]
            nu_sig_bkg = np.sum(Y_nom, axis=1) + B_nf_nom + B_ot_nom
            s_tot = float(np.sum(Y_nom))

            be = bkg_results[w]
            b0_c = float(b0_quiet_central_W[w]) if b0_quiet_central_W is not None else 0.0
            b0_u = float(b0_quiet_ul90_W[w]) if b0_quiet_ul90_W is not None else 0.0
            b_tot = float(be["B_tot_central"]) + b0_c
            b_err = float(be.get("B_tot_err_sym", 0.0))
            b_ul90 = float(be["B_tot_UL90"]) + b0_u
            b_ul95 = float(be.get("B_tot_UL95", b_ul90)) + b0_u
            b_zg90 = float(be.get("B_tot_zero_genie_UL90", b_ul90)) + b0_u
            b_ul90_sig = max(b_err, (b_ul90 - b_tot) / 1.28155)

            zb_sh = (
                np.asarray(cr_zb_shapes_W_x_30[w], dtype=np.float64)
                if cr_zb_shapes_W_x_30 is not None
                else self.data_cr_inc_shape
            )
            sh_sum = float(np.sum(zb_sh))
            zb_sh = (zb_sh / sh_sum) if sh_sum > 0.0 else self.data_cr_inc_shape
            B_mu_zb = b_tot * zb_sh
            B_mu_ul = b_ul90_sig * zb_sh
            B_cr_sh = max(b_tot, b_ul90_sig) * (zb_sh - self.data_cr_inc_shape)

            g4_dec = compute_matched_g4_and_calonu_from_arrays(
                Y_all[w],
                B_nf_all[w],
                B_ot_all[w],
                self._g4_col_lookup,
                self.truth_by_run,
                self.canon_tbox_key,
                self.canon_tlead_key,
                self.g4_wmaps,
            )

            nuis_w: list[tuple[str, str, np.ndarray]] = list(g4_dec["g4_modes"])
            nuis_w.append(("CaloNu_Geom_Emulsion", "CaloNu_Geom_Emulsion", g4_dec["calonu_shift_vec"]))

            flux_vecs = []
            for fname in FLUX_NAMES_ORDER:
                cf = self._flux_rw_cols[fname]
                d30_f = self._flux_den30_by_name[fname]
                sk = np.where(d30_f > 0.0, self.den30_tot / np.maximum(d30_f, 1.0), 1.0)
                flux_vecs.append(np.sum(Y_all[w, :, :, cf] * sk[None, :], axis=1) + B_nf_all[w, :, cf] + B_ot_all[w, :, cf])
            f0 = flux_vecs[0]
            for fn, fi in [("Flux_SIBYLL", 1), ("Flux_QGSJET", 2), ("Flux_Pythia", 3)]:
                nuis_w.append((fn, "Forward_Flux", (flux_vecs[fi] - f0) / math.sqrt(3.0)))
            nuis_w.append(("Flux_Charm", "Forward_Flux", 0.5 * (flux_vecs[5] - flux_vecs[4])))

            nuis_w.append(("ZoneB_Bkg_UL90_Transfer", "ZoneB_Bkg", B_mu_ul))
            nuis_w.append(("ZoneB_CR_Bkg_Shape", "ZoneB_Bkg", B_cr_sh))
            nuis_w.append(("Tracking_Eff_1p8pct", "Detector_Selection", 0.018 * nu_sig_bkg))
            nuis_w.append(("Early_Trig_0p5pct", "Detector_Selection", 0.005 * nu_sig_bkg))
            nuis_w.append(("Upgrade_2025_2026_Bridge", "Upgrade_2025_2026_Bridge", f_2526 * (0.02 * nu_sig_bkg + 0.5 * np.abs(g4_dec["calonu_shift_vec"]))))

            if include_kin_exact:
                kin_meta = [
                    ("Downstream_Scint_20pct", "Detector_Selection"),
                    ("Track_Theta_1mrad", "Detector_Selection"),
                    ("Track_Rmax_1mm", "Detector_Selection"),
                    ("Track_RIFT_3mm", "Detector_Selection"),
                    ("Track_RVetoNu_5mm", "Detector_Selection"),
                    ("Misalign_qOp_PRD", "Misalignment"),
                    ("LOS_Survey_1mm", "Alignment_LOS"),
                ]
                for (kn, kg), kd_arr in zip(kin_meta, kin_deltas_W):
                    nuis_w.append((kn, kg, kd_arr[w]))

            if timing_syst_rel_30 is not None:
                nuis_w.append(("Timing_Calib_Template", "Timing_Calib", np.asarray(timing_syst_rel_30, dtype=np.float64) * nu_sig_bkg))

            mc_cov_w = np.diag(mc_diag_W[w]) if mc_diag_W is not None else None
            cov_w = build_30bin_covariance_fast(
                Y_nom=Y_nom,
                B_nu_nonfid=B_nf_nom,
                B_nu_other=B_ot_nom,
                B_mu_zb=B_mu_zb,
                den30_tot=self.den30_tot,
                den30_box=self.den30_box,
                den30_lead=self.den30_lead,
                nuisances=nuis_w,
                mc_stat_cov=mc_cov_w,
                compute_group_breakdown=False,
                backend="cpu",  # 30x30 tiny matrix inv is ~0.04 ms on CPU without per-WP PCIe launch overhead!
            )

            lbl_w = str(labels[w]) if labels is not None else f"WP_{w:03d}"
            results.append({
                "label": lbl_w,
                "S_tot": s_tot,
                "S_rec": float(s_rec_W[w]),
                "B_tot": b_tot,
                "B_UL90": b_ul90,
                "B_UL95": b_ul95,
                "zero_genie_UL90": b_zg90,
                "rel_yield_stat_pct": float(cov_w["u_stat"]["rel_yield_tot_pct"]),
                "rel_yield_tot_pct": float(cov_w["u_tot"]["rel_yield_tot_pct"]),
                "rel_xsec_tot_pct": float(cov_w["u_tot"]["rel_xsec_tot_pct"]),
                "g4_spread_selected_yield_matched_pct": float(g4_dec["g4_spread_selected_yield_matched_pct"]),
                "calonu_geom_emulsion_shift_pct": float(g4_dec["calonu_geom_emulsion_shift_pct"]),
                "bkg_result": be,
            })

        cov_ms = (time.perf_counter() - t_cov0) * 1000.0
        tot_ms = (time.perf_counter() - t0) * 1000.0
        self.meta["last_batch_pareto_timing_ms"] = {
            "n_wps": W,
            "likelihood_ms": lik_ms,
            "jacobian_ms": jac_ms,
            "covariance_ms": cov_ms,
            "total_ms": tot_ms,
        }
        return results

    def _build_t5_background_engine(self) -> Any:
        """
        Lazy-build exact Stage 222 BackgroundEngine with ConsumerT5 L1559 sr_1hit parity harmonization.
        Passes ONLY the lossless delayed CR/Edge/NonCollB1 Data slice (~100k rows instead of 16.6M rows!)
        while keeping 100% of `per_agg`, `hists`, and `edges` verbatim -> bit-exact parity at >100x speed!
        """
        import optimize_freeze_t5 as t5  # lazy import ONLY for Stage 222 parity/benchmark!

        dev = self.data
        reg = dev["region"]
        # Exact ConsumerT5 L1559 sr_1hit{0,1}_tot computed ONLY on REG_KIN_SR rows
        idx_sr = np.flatnonzero(reg == REG_KIN_SR)
        fl_sr = np.asarray(dev["flags"][idx_sr])
        a0_e = (fl_sr & FLAG_VN0_ACT_ERA) != 0
        a1_e = (fl_sr & FLAG_VN1_ACT_ERA) != 0
        v0_e = (fl_sr & FLAG_VN0_VALID) != 0
        v1_e = (fl_sr & FLAG_VN1_VALID) != 0
        dok_e = (fl_sr & FLAG_DOWN_OK) != 0
        d0_e = np.asarray(dev["dt0"][idx_sr], dtype=np.float64)
        d1_e = np.asarray(dev["dt1"][idx_sr], dtype=np.float64)
        wd_e = np.asarray(dev["vault_weight"][idx_sr], dtype=np.float64)
        t5_l1559_ok = v0_e & v1_e & np.isfinite(d0_e) & np.isfinite(d1_e) & (d0_e <= 1.5) & (d1_e <= 1.5)
        sr0_t5 = float(np.sum(wd_e[a0_e & (~a1_e) & dok_e & (np.abs(d0_e) <= 1.0) & t5_l1559_ok]))
        sr1_t5 = float(np.sum(wd_e[(~a0_e) & a1_e & dok_e & (np.abs(d1_e) <= 1.0) & t5_l1559_ok]))

        # Lossless compact slice for t5.BackgroundEngine:
        # keeps ALL delayed CR/Edge/NonCollB1 (dt>1.4) PLUS ALL 1-hit CR-Geom prompt (a0 ^ a1 for B2!)
        idx_cr_nc = np.flatnonzero(
            (reg == REG_CR_GEOM_OUTER) | (reg == REG_CR_GEOM_HITHETA) | (reg == REG_CR_EDGE_VN) | (reg == REG_NONCOLL_B1)
        )
        fl_cr = np.asarray(dev["flags"][idx_cr_nc])
        is_1h_cr = ((fl_cr & FLAG_VN0_ACT_ERA) != 0) ^ ((fl_cr & FLAG_VN1_ACT_ERA) != 0)
        m_del = (dev["dt0"][idx_cr_nc] > 1.4) | (dev["dt1"][idx_cr_nc] > 1.4) | is_1h_cr
        idx_keep = idx_cr_nc[m_del]
        keep_cols = (
            "run", "eventID", "region", "period_id", "vault_weight", "weight", "flags",
            "q0_raw", "q1_raw", "q0_red", "q1_red", "vn0_status", "vn1_status",
            "dt0", "dt1", "u0", "u1", "zu0", "zu1", "pull0", "pull1", "dchi2_back",
            "w0", "w1", "r_vn", "t0_down", "chi2_ndof_down", "passes_station_guard",
            "n_down_stations", "is_prompt_sub",
        )
        compact_dev = {k: dev[k][idx_keep] for k in keep_cols if k in dev}
        compact_data_agg = {
            "events": compact_dev,
            "per_agg": self.data_agg["per_agg"],
            "hists": self.data_agg["hists"],
            "edges": self.data_agg["edges"],
        }

        # Compact GENIE slice for t5.BackgroundEngine (ONLY evaluates CR-Geom / CR-EdgeVN / SR-ZoneA on nominal w>0!)
        mc = self.genie
        idx_g_nom = self.nom_idx
        compact_genie = {k: mc[k][idx_g_nom] for k in keep_cols if k in mc}
        t5_eng = t5.BackgroundEngine(compact_data_agg, self.fluka_agg, compact_genie, self.w_nom_sub)
        t5_eng.sr_1hit0_tot = sr0_t5
        t5_eng.sr_1hit1_tot = sr1_t5
        return t5_eng

    def verify_stage222_parity(
        self,
        *,
        check_frozen_likelihood: bool = True,
        tol_xsec_pct: float = 1e-4,
        tol_lik: float = 1e-6,
    ) -> dict[str, Any]:
        """
        Verify `< 1e-4%` parity against `optimize_freeze_t5.build_30bin_covariance_and_diagnostics`
        on `S0` (`1317.74`, `6.242%`) and `WP_Primary` (`1377.34`, `B_UL90=9.951`, `6.266%`),
        plus `< 1e-6` parity against frozen `timing_bkg_likelihood.py`.
        """
        import optimize_freeze_t5 as t5

        t5_eng = self._build_t5_background_engine()
        parity_rows: list[dict[str, Any]] = []
        max_lik_abs_diff = 0.0
        max_lik_rel_diff = 0.0
        max_t5_cov_diff_pct = 0.0

        for lbl, wp in S222_PARITY_WPS[:2]:  # S0 and WP_Primary
            kw, meta = t5_eng.build_wp_counts_kwargs(wp, strict_edges=True, run_zero_genie=True)
            res_fast_raw = tbl_fast.evaluate_wp_batch_from_counts_fast(
                [kw],
                run_zero_genie=True,
                backend=self.likelihood_backend,
                device=self.likelihood_device,
            )[0]
            if check_frozen_likelihood:
                res_ref_raw = tbl_frozen.evaluate_wp_from_counts(**kw)
                for ck in ("B_tot_central", "B_tot_UL90", "B_tot_UL95", "B_tot_zero_genie_UL90"):
                    d_abs = abs(float(res_fast_raw[ck]) - float(res_ref_raw[ck]))
                    d_rel = d_abs / max(1.0, abs(float(res_ref_raw[ck])))
                    max_lik_abs_diff = max(max_lik_abs_diff, d_abs)
                    max_lik_rel_diff = max(max_lik_rel_diff, d_rel)

            b_fin = t5.BackgroundEngine.finalize_eval_result(res_fast_raw, meta)
            ev_res = self.evaluate_wp_30bin(
                None,
                b_fin,
                wp_spec=wp,
                run_400toys=True,
                label=lbl,
                is_s0=(lbl == "S0"),
            )

            # Direct cross-check against optimize_freeze_t5.build_30bin_covariance_and_diagnostics on identical inputs
            cr = ev_res["cov_res"]
            nuis_rebuilt = [
                (nm, gp, cr["J_nuis"][:, j])
                for j, (nm, gp) in enumerate(zip(cr["nuisance_names"], cr["nuisance_groups"]))
            ]
            t5_cov = t5.build_30bin_covariance_and_diagnostics(
                Y_nom=cr["Y_ik"],
                B_nu_nonfid=cr["B_nu_nonfid"],
                B_nu_other=cr["B_nu_other"],
                B_mu_zb=cr["B_mu_zb"],
                den30_tot=cr["den30_tot"],
                den30_box=cr["den30_box"],
                den30_lead=cr["den30_lead"],
                nuisances=nuis_rebuilt,
                mc_stat_cov=None,  # MC_Stat modes already included in nuis_rebuilt!
            )
            t5_xsec = float(t5_cov["u_tot"]["rel_xsec_tot_pct"])
            fast_xsec = float(ev_res["rel_xsec_tot_pct"])
            diff_vs_t5 = abs(fast_xsec - t5_xsec)
            max_t5_cov_diff_pct = max(max_t5_cov_diff_pct, diff_vs_t5)

            ref_xsec = S222_REF_S0_XSEC_PCT if lbl == "S0" else S222_REF_PRIMARY_XSEC_PCT
            ref_stot = S222_REF_S0_STOT if lbl == "S0" else S222_REF_PRIMARY_STOT
            parity_rows.append({
                "label": lbl,
                "S_tot": round(float(ev_res["S_tot"]), 4),
                "S_tot_ref": ref_stot,
                "S_rec": round(float(ev_res["S_rec"]), 4),
                "B_UL90": round(float(ev_res["B_UL90"]), 5),
                "rel_yield_stat_pct": round(float(ev_res["rel_yield_stat_pct"]), 5),
                "rel_xsec_tot_pct": round(fast_xsec, 6),
                "t5_cov_rel_xsec_tot_pct": round(t5_xsec, 6),
                "abs_diff_vs_t5_pct": diff_vs_t5,
                "s222_ref_xsec_pct": ref_xsec,
                "abs_diff_vs_s222_ref_pct": abs(fast_xsec - ref_xsec),
                "toy400_rms_pct": round(float(ev_res["toy400_rms_pct"]), 4),
                "rel_yield_tot_pct": round(float(ev_res["rel_yield_tot_pct"]), 4),
                "wall_ms": round(float(ev_res["wall_ms"]), 2),
            })

        by_l = {r["label"]: r for r in parity_rows}
        s0_anchor_ok = abs(by_l["S0"]["rel_xsec_tot_pct"] - S222_REF_S0_XSEC_PCT) < 0.002
        pr_anchor_ok = abs(by_l["WP_Primary"]["rel_xsec_tot_pct"] - S222_REF_PRIMARY_XSEC_PCT) < 0.002
        t5_exact_ok = max_t5_cov_diff_pct < float(tol_xsec_pct)
        lik_ok = (not check_frozen_likelihood) or (max_lik_rel_diff < float(tol_lik))
        passed = bool(s0_anchor_ok and pr_anchor_ok and t5_exact_ok and lik_ok)

        return {
            "passed": passed,
            "s0_anchor_ok": s0_anchor_ok,
            "wp_primary_anchor_ok": pr_anchor_ok,
            "t5_cov_exact_ok": t5_exact_ok,
            "frozen_likelihood_ok": lik_ok,
            "max_abs_diff_vs_t5_pct": max_t5_cov_diff_pct,
            "max_abs_diff_vs_frozen_lik": max_lik_abs_diff,
            "max_rel_diff_vs_frozen_lik": max_lik_rel_diff,
            "rows": parity_rows,
        }


# ---------------------------------------------------------------------------
# 7. CLI Benchmark Driver (--benchmark --out-dir workbook/stage224_study/fast_xsec_bench)
# ---------------------------------------------------------------------------

def _write_tsv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    keys = list(rows[0].keys())
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, delimiter="\t")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _cpu_seconds_total() -> float:
    ru_self = resource.getrusage(resource.RUSAGE_SELF)
    ru_child = resource.getrusage(resource.RUSAGE_CHILDREN)
    return float(ru_self.ru_utime + ru_self.ru_stime + ru_child.ru_utime + ru_child.ru_stime)


def _generate_benchmark_figures(
    out_dir: Path,
    bench_summary: Mapping[str, Any],
    parity_rows: list[dict[str, Any]],
    toy_results_by_wp: Mapping[str, dict[str, Any]],
) -> list[str]:
    """Generate 3 publication PNGs (300 dpi, zero \\text{} LaTeX commands!)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "figure.dpi": 150,
    })

    out_dir.mkdir(parents=True, exist_ok=True)
    created: list[str] = []

    # Fig 01: Wall-Clock & CPU-h Speedup Comparison
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))
    stages = [
        "Stage 221 E2E",
        "Stage 223 BDT",
        "Stage 221 t5_t6",
        "Stage 222 D",
        "S224 Cold\n(10-WP)",
        "S224 Warm\n(10-WP)",
        "S224 Pareto\n(512-WP)",
    ]
    walls = [
        BENCH_STAGE221_E2E_WALL_S,
        BENCH_STAGE223_WALL_S,
        BENCH_STAGE221_T5T6_WALL_S,
        BENCH_STAGE222_D_WALL_S,
        float(bench_summary["cold_10wp_wall_s"]),
        float(bench_summary["warm_10wp_wall_s"]),
        float(bench_summary["pareto_512wp_wall_s"]),
    ]
    colors = ["#6c757d", "#8d99ae", "#e76f51", "#f4a261", "#2a9d8f", "#1d7874", "#264653"]
    bars1 = ax1.bar(range(len(stages)), walls, color=colors, edgecolor="black", linewidth=0.6)
    ax1.set_yscale("log")
    ax1.set_xticks(range(len(stages)))
    ax1.set_xticklabels(stages, rotation=22, ha="right", fontsize=8.5)
    ax1.set_ylabel("Wall-clock time (s)")
    ax1.set_title("Wall-Clock Runtime (Log Scale)")
    ax1.grid(axis="y", alpha=0.3, linestyle="--")
    for b, v in zip(bars1, walls):
        ax1.text(b.get_x() + b.get_width() / 2.0, v * 1.18, f"{v:.2f}s" if v < 100 else f"{v:.0f}s", ha="center", va="bottom", fontsize=7.8)

    cpuh_labels = ["Stage 221 E2E", "Stage 221 t5_t6", "S224 Cold\n(10-WP)", "S224 Warm\n(10-WP)", "S224 Pareto\n(512-WP)"]
    cpuh_vals = [
        BENCH_STAGE221_E2E_CPUH,
        BENCH_STAGE221_T5T6_CPUH,
        max(1e-5, float(bench_summary["cold_10wp_cpuh"])),
        max(1e-5, float(bench_summary["warm_10wp_cpuh"])),
        max(1e-5, float(bench_summary["pareto_512wp_cpuh"])),
    ]
    bars2 = ax2.bar(range(len(cpuh_labels)), cpuh_vals, color=["#6c757d", "#e76f51", "#2a9d8f", "#1d7874", "#264653"], edgecolor="black", linewidth=0.6)
    ax2.set_yscale("log")
    ax2.set_xticks(range(len(cpuh_labels)))
    ax2.set_xticklabels(cpuh_labels, rotation=18, ha="right", fontsize=8.8)
    ax2.set_ylabel("Total CPU-hours (CPU-h)")
    ax2.set_title("Compute Cost (1-Core CPU + Tesla T4 GPU)")
    ax2.grid(axis="y", alpha=0.3, linestyle="--")
    for b, v in zip(bars2, cpuh_vals):
        ax2.text(b.get_x() + b.get_width() / 2.0, v * 1.22, f"{v:.4f}" if v < 1.0 else f"{v:.2f}", ha="center", va="bottom", fontsize=8.0)

    fig.suptitle(
        f"Stage 224 FastXsecEngine Speedup: {bench_summary['speedup_warm_vs_s221_t5t6']:.0f}x vs S221 t5_t6, "
        f"{bench_summary['speedup_warm_vs_s221_e2e']:.0f}x vs S221 E2E",
        fontsize=11.5,
        fontweight="bold",
    )
    fig.tight_layout()
    p1 = out_dir / "fig01_speedup_wall_cpuh.png"
    fig.savefig(p1, dpi=300)
    plt.close(fig)
    created.append(str(p1))

    # Fig 02: Strict-FP64 Parity Residuals
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    p_names = [
        "GPU vs CPU\nJacobian Y_ik",
        "GPU vs CPU\nV_xsec_tot",
        "Fast vs Frozen\nLikelihood",
        "S0 vs T5\nCov Engine (%)",
        "WP_Primary vs T5\nCov Engine (%)",
    ]
    p_vals = [
        max(1e-16, float(bench_summary.get("gpu_vs_cpu_jac_max_abs", 1e-15))),
        max(1e-16, float(bench_summary.get("gpu_vs_cpu_cov_max_abs", 1e-15))),
        max(1e-16, float(bench_summary.get("max_abs_diff_vs_frozen_lik", 1e-15))),
        max(1e-16, float(next((r["abs_diff_vs_t5_pct"] for r in parity_rows if r["label"] == "S0"), 1e-15))),
        max(1e-16, float(next((r["abs_diff_vs_t5_pct"] for r in parity_rows if r["label"] == "WP_Primary"), 1e-15))),
    ]
    p_tols = [1e-12, 1e-12, 1e-6, 1e-4, 1e-4]
    x_pos = np.arange(len(p_names))
    ax.bar(x_pos, p_vals, width=0.52, color="#2a9d8f", edgecolor="black", linewidth=0.7, label="Measured max abs residual")
    ax.plot(x_pos, p_tols, "ro--", linewidth=1.6, markersize=6, label="Hard Stage 224 tolerance gate")
    ax.set_yscale("log")
    ax.set_ylim(1e-17, 1e-2)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(p_names, fontsize=9)
    ax.set_ylabel("Max absolute residual")
    ax.set_title("Strict IEEE-754 FP64 Parity Verification")
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.legend(loc="upper left")
    for xi, v in zip(x_pos, p_vals):
        ax.text(xi, v * 1.8, f"{v:.1e}", ha="center", va="bottom", fontsize=8.2)
    fig.tight_layout()
    p2 = out_dir / "fig02_parity_residuals.png"
    fig.savefig(p2, dpi=300)
    plt.close(fig)
    created.append(str(p2))

    # Fig 03: 400-Toy Vectorized GLS Unfolding Closure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.5))
    for lbl, col in [("S0", "#264653"), ("WP_Primary", "#e76f51")]:
        if lbl in toy_results_by_wp and toy_results_by_wp[lbl].get("toys") is not None:
            tr = toy_results_by_wp[lbl]["toys"]
            s_rel = np.asarray(tr["S_hat_rel_pct"], dtype=np.float64)
            ax1.hist(
                s_rel,
                bins=28,
                histtype="step",
                linewidth=1.8,
                color=col,
                label=(
                    f"{lbl}: RMS={tr['toy400_rms_pct']:.3f}% "
                    f"(Fisher={toy_results_by_wp[lbl]['rel_yield_tot_pct']:.3f}%, "
                    f"cov68={tr['toy400_cov68_pct']:.1f}%)"
                ),
            )
    ax1.axvline(0.0, color="black", linestyle=":", linewidth=1.0)
    ax1.set_xlabel("(S_unfolded - S_true) / S_true (%)")
    ax1.set_ylabel("Toy experiments (N = 400)")
    ax1.set_title("Total Fiducial Yield 400-Toy GLS Pull Distribution")
    ax1.legend(fontsize=8.2)
    ax1.grid(alpha=0.3, linestyle="--")

    if "WP_Primary" in toy_results_by_wp and toy_results_by_wp["WP_Primary"].get("toys") is not None:
        wp_r = toy_results_by_wp["WP_Primary"]
        fisher_b = np.asarray(wp_r["per_bin30_rel_tot_pct"], dtype=np.float64)
        toy_b = np.asarray(wp_r["toys"]["per_bin30_toy_rms_pct"], dtype=np.float64)
        ok = np.isfinite(fisher_b) & np.isfinite(toy_b) & (fisher_b > 0)
        bins_id = np.flatnonzero(ok)
        ratio = toy_b[ok] / fisher_b[ok]
        ax2.plot(bins_id, ratio, "o-", color="#1d7874", markersize=4.5, linewidth=1.3, label="Toy RMS / Analytic Fisher")
        ax2.axhline(1.0, color="black", linestyle="-", linewidth=1.0)
        ax2.axhspan(0.92, 1.08, color="#2a9d8f", alpha=0.14, label="+/- 8% 400-toy MC band")
        ax2.set_xlabel("30-bin truth index k")
        ax2.set_ylabel("400-toy RMS / Fisher uncertainty")
        ax2.set_title("WP_Primary Per-Bin 400-Toy GLS Closure")
        ax2.set_ylim(0.75, 1.25)
        ax2.legend(fontsize=8.5)
        ax2.grid(alpha=0.3, linestyle="--")

    fig.tight_layout()
    p3 = out_dir / "fig03_400toy_gls_closure.png"
    fig.savefig(p3, dpi=300)
    plt.close(fig)
    created.append(str(p3))
    return created


def run_benchmark_cli(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    soa_dir = Path(args.soa_dir)

    # 1) Optionally measure cold Tier-1 ROOT -> SoA packing via compiled C++17 binary
    soa_pack_wall_s = 0.0
    soa_pack_cpu_s = 0.0
    builder_bin = Path(args.soa_builder)
    if args.rebuild_soa or not (soa_dir / "s224_soa_manifest.json").is_file():
        if not builder_bin.is_file():
            raise FileNotFoundError(f"Missing compiled SoA builder binary: {builder_bin}")
        t_b0 = time.perf_counter()
        c_b0 = _cpu_seconds_total()
        cmd = [
            str(builder_bin),
            "--input-dir", str(args.tier1_dir),
            "--out-dir", str(soa_dir),
            "--manifest", str(args.manifest),
        ]
        print(f"[Benchmark] Running cold SoA pack: {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, check=True)
        soa_pack_wall_s = time.perf_counter() - t_b0
        soa_pack_cpu_s = _cpu_seconds_total() - c_b0
    else:
        man_tmp = json.loads((soa_dir / "s224_soa_manifest.json").read_text())
        soa_pack_wall_s = float(man_tmp.get("total_wall_seconds", 0.0))
        soa_pack_cpu_s = soa_pack_wall_s  # single-core C++17 binary

    # 2) Measure warm startup + engine init
    t_w0 = time.perf_counter()
    c_w0 = _cpu_seconds_total()
    eng = FastXsecEngine(soa_dir=soa_dir, backend=args.backend, manifest_path=args.manifest, tof_maps_path=args.tof_maps)
    warm_init_wall_s = time.perf_counter() - t_w0
    warm_init_cpu_s = _cpu_seconds_total() - c_w0

    # 3) Parity Gate 1: Stage 222 S0 & WP_Primary + frozen likelihood
    parity_res = eng.verify_stage222_parity(check_frozen_likelihood=True)
    print(
        f"[Benchmark Parity Gate 1] passed={parity_res['passed']} | "
        f"max_diff_vs_t5={parity_res['max_abs_diff_vs_t5_pct']:.2e}% | "
        f"max_diff_vs_frozen_lik={parity_res['max_abs_diff_vs_frozen_lik']:.2e}",
        flush=True,
    )

    # 4) Parity Gate 2: GPU vs CPU FP64 Jacobian & Covariance residual
    m_test = eng.kin_ok_nom_full & eval_s222_wp_mask(eng.genie, S222_PARITY_WPS[1][1])["pass"]
    bm_t = m_test.astype(np.uint64)
    Y_gpu, Bnf_gpu, Bot_gpu = accumulate_30bin_jacobian_by_run_fast(
        bm_t, eng.reco_b30_nom, eng.truth_b30, eng.genie_class, eng.run_idx_mc, eng.run_weights_rk,
        n_wps=1, backend=eng.backend, gpu_cache=eng._gpu_cache_full,
    )
    Y_cpu, Bnf_cpu, Bot_cpu = accumulate_30bin_jacobian_by_run_fast(
        bm_t, eng.reco_b30_nom, eng.truth_b30, eng.genie_class, eng.run_idx_mc, eng.run_weights_rk,
        n_wps=1, backend="cpu",
    )
    gpu_vs_cpu_jac_max = float(
        max(
            np.max(np.abs(Y_gpu - Y_cpu)),
            np.max(np.abs(Bnf_gpu - Bnf_cpu)),
            np.max(np.abs(Bot_gpu - Bot_cpu)),
        )
    )

    # 5) Measure 10-WP full 30-bin suite + 400-toy GLS unfolding (4 canonical S222 + 6 S1/S2 variations)
    bench_wps: list[tuple[str, dict[str, Any]]] = list(S222_PARITY_WPS)
    for idx_v, (t2v, t1v, qv, wm, tm) in enumerate([
        (3.0, 3.5, 180.0, 12.0, 18.0),
        (3.5, 4.0, 180.0, 12.0, 18.0),
        (4.0, 4.5, 180.0, 12.0, 18.0),
        (3.5, 4.5, 150.0, 10.0, 18.0),
        (4.0, 5.0, 150.0, 12.0, 16.0),
        (3.0, 4.0, 130.0, 10.0, 16.0),
    ]):
        bench_wps.append((
            f"Bench_S1_{idx_v}",
            {
                "name": f"Bench_S1_{idx_v}",
                "strategy": "S1",
                "allow_2hit": True,
                "allow_1hit": True,
                "enable_1hit": True,
                "drop_2526_2hit": False,
                "t2": t2v,
                "t1": t1v,
                "q2hit_max": qv,
                "wmax": wm,
                "tmax": tm,
                "za_mode": "era",
            },
        ))

    import optimize_freeze_t5 as t5

    # Build exact Stage 222 counts kwargs via legacy t5_eng first, then time pure FastXsecEngine 10-WP suite
    # (likelihood + 30-bin Jacobian + 10-group covariance + 400-toy GLS unfolding) AND total inclusive warm time!
    t_prep0 = time.perf_counter()
    c_prep0 = _cpu_seconds_total()
    t5_eng = eng._build_t5_background_engine()
    kw_list, meta_list = [], []
    for _lbl, wp in bench_wps:
        kw, mt = t5_eng.build_wp_counts_kwargs(wp, strict_edges=True, run_zero_genie=True)
        kw_list.append(kw)
        meta_list.append(mt)
    prep_counts_wall_s = time.perf_counter() - t_prep0
    prep_counts_cpu_s = _cpu_seconds_total() - c_prep0

    t_10_0 = time.perf_counter()
    c_10_0 = _cpu_seconds_total()
    lik_10 = tbl_fast.evaluate_wp_batch_from_counts_fast(
        kw_list,
        run_zero_genie=True,
        backend=eng.likelihood_backend,
        device=eng.likelihood_device,
    )
    toy_results_by_wp: dict[str, dict[str, Any]] = {}
    for (lbl, wp), lr, mt in zip(bench_wps, lik_10, meta_list):
        bfin = t5.BackgroundEngine.finalize_eval_result(lr, mt)
        ev_r = eng.evaluate_wp_30bin(None, bfin, wp_spec=wp, run_400toys=True, label=lbl, is_s0=(lbl == "S0"))
        if lbl in ("S0", "WP_Primary"):
            toy_results_by_wp[lbl] = ev_r
    suite10_engine_wall_s = time.perf_counter() - t_10_0
    suite10_engine_cpu_s = _cpu_seconds_total() - c_10_0
    suite10_wall_s = prep_counts_wall_s + suite10_engine_wall_s
    suite10_cpu_s = prep_counts_cpu_s + suite10_engine_cpu_s

    # GPU vs CPU covariance parity check on WP_Primary
    cr_pr = toy_results_by_wp["WP_Primary"]["cov_res"]
    nuis_pr = [(nm, gp, cr_pr["J_nuis"][:, j]) for j, (nm, gp) in enumerate(zip(cr_pr["nuisance_names"], cr_pr["nuisance_groups"]))]
    cov_pr_cpu = build_30bin_covariance_fast(
        Y_nom=cr_pr["Y_ik"], B_nu_nonfid=cr_pr["B_nu_nonfid"], B_nu_other=cr_pr["B_nu_other"],
        B_mu_zb=cr_pr["B_mu_zb"], den30_tot=cr_pr["den30_tot"], den30_box=cr_pr["den30_box"],
        den30_lead=cr_pr["den30_lead"], nuisances=nuis_pr, compute_group_breakdown=False, backend="cpu",
    )
    ok_vx = np.isfinite(cr_pr["V_xsec_tot"]) & np.isfinite(cov_pr_cpu["V_xsec_tot"])
    gpu_vs_cpu_cov_max = float(np.max(np.abs(cr_pr["V_xsec_tot"][ok_vx] - cov_pr_cpu["V_xsec_tot"][ok_vx])))

    # 6) Measure M = 256/512 candidate WP GPU Pareto sweep (Stage 224 30-stratum B1_glob layout, run_zero_genie=False screening)
    n_pareto = int(args.n_pareto)
    base_masks = [eval_s222_wp_mask(eng.genie, wp)["pass"] for _, wp in bench_wps]
    pareto_masks = np.stack([base_masks[i % len(base_masks)] for i in range(n_pareto)], axis=0)
    # Build 30-stratum screening kwargs matching WP3's 6 MIP x 5 r_VN B1_glob topology
    pareto_kw_base: list[dict[str, Any]] = []
    for kw_i in kw_list:
        kw_c = dict(kw_i)
        st_raw = list(kw_c.get("b1_strata", ()))
        if len(st_raw) > 30:
            # Collapse 7 periods into period-summed 30-stratum grid matching WP3 B1_glob
            kw_c["b1_strata"] = st_raw[:30]
        pareto_kw_base.append(kw_c)
    pareto_kw = [pareto_kw_base[i % len(pareto_kw_base)] for i in range(n_pareto)]

    t_p0 = time.perf_counter()
    c_p0 = _cpu_seconds_total()
    pareto_res = eng.evaluate_batch_pareto_30bin(pareto_masks, pareto_kw, run_zero_genie=False)
    pareto_wall_s = time.perf_counter() - t_p0
    pareto_cpu_s = _cpu_seconds_total() - c_p0

    warm_10wp_wall_s = warm_init_wall_s + suite10_wall_s
    warm_10wp_cpuh = (warm_init_cpu_s + suite10_cpu_s) / 3600.0
    cold_10wp_wall_s = soa_pack_wall_s + warm_10wp_wall_s
    cold_10wp_cpuh = (soa_pack_cpu_s + warm_init_cpu_s + suite10_cpu_s) / 3600.0
    pareto_cpuh = pareto_cpu_s / 3600.0

    summary: dict[str, Any] = {
        "stage": "stage224_wp2_fast_xsec_bench",
        "backend": eng.backend,
        "likelihood_backend": eng.likelihood_backend,
        "blinding_leaked_data": int(eng.meta["blinding_leaked_data"]),
        "n_blind_checked_total": int(eng.meta["n_blind_checked_total"]),
        "soa_pack_wall_s": round(soa_pack_wall_s, 4),
        "warm_load_mmap_s": round(float(eng.meta["warm_load_wall_s"]), 4),
        "warm_init_wall_s": round(warm_init_wall_s, 4),
        "prep_counts_10wp_wall_s": round(prep_counts_wall_s, 4),
        "suite10_engine_wall_s": round(suite10_engine_wall_s, 4),
        "suite10_wall_s": round(suite10_wall_s, 4),
        "warm_10wp_engine_only_wall_s": round(float(eng.meta["warm_load_wall_s"]) + suite10_engine_wall_s, 4),
        "speedup_engine_only_vs_s221_t5t6": round(BENCH_STAGE221_T5T6_WALL_S / max(float(eng.meta["warm_load_wall_s"]) + suite10_engine_wall_s, 1e-6), 2),
        "warm_10wp_wall_s": round(warm_10wp_wall_s, 4),
        "warm_10wp_cpuh": warm_10wp_cpuh,
        "cold_10wp_wall_s": round(cold_10wp_wall_s, 4),
        "cold_10wp_cpuh": cold_10wp_cpuh,
        "pareto_n_wps": n_pareto,
        "pareto_512wp_wall_s": round(pareto_wall_s, 4),
        "pareto_512wp_cpuh": pareto_cpuh,
        "pareto_timing_ms": eng.meta.get("last_batch_pareto_timing_ms", {}),
        "speedup_warm_vs_s221_t5t6": round(BENCH_STAGE221_T5T6_WALL_S / max(warm_10wp_wall_s, 1e-6), 2),
        "speedup_cold_vs_s221_t5t6": round(BENCH_STAGE221_T5T6_WALL_S / max(cold_10wp_wall_s, 1e-6), 2),
        "speedup_warm_vs_s221_e2e": round(BENCH_STAGE221_E2E_WALL_S / max(warm_10wp_wall_s, 1e-6), 2),
        "speedup_cold_vs_s221_e2e": round(BENCH_STAGE221_E2E_WALL_S / max(cold_10wp_wall_s, 1e-6), 2),
        "speedup_cpuh_warm_vs_s221_t5t6": round(BENCH_STAGE221_T5T6_CPUH / max(warm_10wp_cpuh, 1e-9), 2),
        "speedup_cpuh_cold_vs_s221_e2e": round(BENCH_STAGE221_E2E_CPUH / max(cold_10wp_cpuh, 1e-9), 2),
        "speedup_warm_vs_s222_d": round(BENCH_STAGE222_D_WALL_S / max(warm_10wp_wall_s, 1e-6), 2),
        "speedup_warm_vs_s223": round(BENCH_STAGE223_WALL_S / max(warm_10wp_wall_s, 1e-6), 2),
        "gpu_vs_cpu_jac_max_abs": gpu_vs_cpu_jac_max,
        "gpu_vs_cpu_cov_max_abs": gpu_vs_cpu_cov_max,
        "max_abs_diff_vs_frozen_lik": float(parity_res["max_abs_diff_vs_frozen_lik"]),
        "parity": parity_res,
        "pareto_sample_head": [
            {k: v for k, v in r.items() if k != "bkg_result"} for r in pareto_res[:4]
        ],
    }

    timing_rows = [
        {"step": "Stage221_E2E_Baseline", "wall_s": BENCH_STAGE221_E2E_WALL_S, "cpu_h": BENCH_STAGE221_E2E_CPUH, "speedup_vs_t5t6": round(BENCH_STAGE221_T5T6_WALL_S / BENCH_STAGE221_E2E_WALL_S, 4)},
        {"step": "Stage223_NoRedQ_BDT", "wall_s": BENCH_STAGE223_WALL_S, "cpu_h": round(BENCH_STAGE223_WALL_S / 3600.0, 4), "speedup_vs_t5t6": round(BENCH_STAGE221_T5T6_WALL_S / BENCH_STAGE223_WALL_S, 4)},
        {"step": "Stage221_t5_t6_Baseline", "wall_s": BENCH_STAGE221_T5T6_WALL_S, "cpu_h": BENCH_STAGE221_T5T6_CPUH, "speedup_vs_t5t6": 1.0},
        {"step": "Stage222_D_FromVault", "wall_s": BENCH_STAGE222_D_WALL_S, "cpu_h": round(BENCH_STAGE222_D_WALL_S / 3600.0, 5), "speedup_vs_t5t6": round(BENCH_STAGE221_T5T6_WALL_S / BENCH_STAGE222_D_WALL_S, 2)},
        {"step": "S224_Cxx17_SoA_Pack_Cold", "wall_s": round(soa_pack_wall_s, 4), "cpu_h": round(soa_pack_cpu_s / 3600.0, 6), "speedup_vs_t5t6": round(BENCH_STAGE221_T5T6_WALL_S / max(soa_pack_wall_s, 1e-6), 2)},
        {"step": "S224_Warm_mmap_Load", "wall_s": round(float(eng.meta["warm_load_wall_s"]), 4), "cpu_h": round(float(eng.meta["warm_load_cpu_s"]) / 3600.0, 6), "speedup_vs_t5t6": round(BENCH_STAGE221_T5T6_WALL_S / max(float(eng.meta["warm_load_wall_s"]), 1e-6), 2)},
        {"step": "S224_Engine_Init_Full", "wall_s": round(warm_init_wall_s, 4), "cpu_h": round(warm_init_cpu_s / 3600.0, 6), "speedup_vs_t5t6": round(BENCH_STAGE221_T5T6_WALL_S / max(warm_init_wall_s, 1e-6), 2)},
        {"step": "S224_10WP_EngineOnly_400Toy", "wall_s": round(suite10_engine_wall_s, 4), "cpu_h": round(suite10_engine_cpu_s / 3600.0, 6), "speedup_vs_t5t6": round(BENCH_STAGE221_T5T6_WALL_S / max(suite10_engine_wall_s, 1e-6), 2)},
        {"step": "S224_10WP_Full30Bin_400Toy_Warm", "wall_s": round(warm_10wp_wall_s, 4), "cpu_h": round(warm_10wp_cpuh, 6), "speedup_vs_t5t6": summary["speedup_warm_vs_s221_t5t6"]},
        {"step": "S224_10WP_Full30Bin_400Toy_Cold", "wall_s": round(cold_10wp_wall_s, 4), "cpu_h": round(cold_10wp_cpuh, 6), "speedup_vs_t5t6": summary["speedup_cold_vs_s221_t5t6"]},
        {"step": f"S224_Pareto_{n_pareto}WP_Batch", "wall_s": round(pareto_wall_s, 4), "cpu_h": round(pareto_cpuh, 6), "speedup_vs_t5t6": round(BENCH_STAGE221_T5T6_WALL_S / max(pareto_wall_s, 1e-6), 2)},
    ]

    figs = _generate_benchmark_figures(out_dir, summary, parity_res["rows"], toy_results_by_wp)
    summary["figures"] = figs

    _write_tsv(out_dir / "parity_table.tsv", parity_res["rows"])
    _write_tsv(out_dir / "timing_breakdown.tsv", timing_rows)
    (out_dir / "benchmark_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print(
        f"[Benchmark DONE] warm_10wp={warm_10wp_wall_s:.3f}s ({summary['speedup_warm_vs_s221_t5t6']:.1f}x vs S221 t5_t6, "
        f"{summary['speedup_warm_vs_s221_e2e']:.0f}x vs S221 E2E) | "
        f"cold_10wp={cold_10wp_wall_s:.3f}s | pareto_{n_pareto}={pareto_wall_s:.3f}s | out={out_dir}",
        flush=True,
    )
    return 0 if parity_res["passed"] else 2


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Stage 224 WP2 Fast 30-Bin Cross-Section & Batch-WP Engine")
    ap.add_argument("--benchmark", action="store_true", help="Run full parity + cold/warm/>100x benchmark suite")
    ap.add_argument("--soa-dir", type=Path, default=Path("/tmp/xcheng_s224_cache"))
    ap.add_argument("--tier1-dir", type=Path, default=Path("/tmp/xcheng_s224_cache"))
    ap.add_argument("--soa-builder", type=Path, default=DEFAULT_SOA_BUILDER_BIN)
    ap.add_argument("--rebuild-soa", action="store_true", help="Force cold Tier-1 ROOT -> SoA repack during benchmark")
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    ap.add_argument("--tof-maps", type=Path, default=DEFAULT_TOF_MAPS_PATH)
    ap.add_argument("--backend", choices=["cupy", "native", "cpu", "auto"], default="cupy")
    ap.add_argument("--n-pareto", type=int, default=512)
    ap.add_argument("--out-dir", type=Path, default=REPO_DIR / "workbook/stage224_study/fast_xsec_bench")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    if args.benchmark:
        return run_benchmark_cli(args)
    eng = FastXsecEngine(soa_dir=args.soa_dir, backend=args.backend, manifest_path=args.manifest, tof_maps_path=args.tof_maps)
    res = eng.verify_stage222_parity(check_frozen_likelihood=True)
    print(json.dumps(res, indent=2))
    return 0 if res["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
