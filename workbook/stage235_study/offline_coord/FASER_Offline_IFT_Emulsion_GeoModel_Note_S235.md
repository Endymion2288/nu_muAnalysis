# Technical Coordination Note: Station-0 (IFT) `-27.000 mm` GeoModel Update, Upstream Emulsion/CaloNu/VetoNu Clearance Audit, Upstream Calypso `92edaf0d` Findings, and Full-Geant4 Validation

- **Document ID**: FASER-OFFLINE-S235-GEOMODEL-NOTE
- **Date**: 2026-12-28
- **Prepared for**: FASER Offline Software Team (D. Casper, P. Johnson, O. Valdes, Y. Okumura) and FASERν Emulsion / CaloNu Groups
- **Baseline Codebase & Database Audited**:
  - Calypso `HEAD = 92edaf0df6653501af30bdbe9a5e997237254914` (`Athena 24.0.41`, `ACTS v32.0.2`, `geant4.10.6.patch03.atlasmt13 [MT]`)
  - Live CVMFS Geometry DB: `/cvmfs/faser.cern.ch/repo/sw/database/DBRelease/current/geomDB/geomDB_sqlite` (`1,110,016 B`, SHA-256 `57a962c5220aa4377aca22baf22b49238ae1af808851a3d9c9e2d28cd7b70b2f`, identical to `DBRelease/1.7.0`)
- **Primary Quantitative Sources (all verified verbatim from Stage 235 on-disk artifacts)**:
  - `workbook/stage235_study/g4/s235_g4_overlap_matrix.json`
  - `workbook/stage235_study/analysis/s235_p3_g4_validation.json`
  - `workbook/stage235_study/analysis/s235_p1_schemes_abcd.json` & `s235_gate_p1_decision.json`
  - `workbook/stage235_study/analysis/s235_p2_exp2a_cliffs.json`, `s235_p2_exp2c_phase_diagram.json`, & `s235_exp2b_iter_trajectories.json`
  - `workbook/stage235_study/geom_align/geomdb/s235_geomdb_manifest.json`, `s235_conjugation_audit.json`, & `matmaps/matmaps_build_report.json`

---

## 1. Executive Summary & Recommended GeoModel Action

### 1.1 Physics Motivation: Five-Year Unbiased Measurement of Station-0 (IFT) Longitudinal Position

Using the curvature-slope observable $\mathrm{d}(\Delta q/p)/\mathrm{d}t_{y4}$ (momentum-charge difference between 4-station and 3-station tracks versus vertical slope $t_{y4}$, which isolates Station-0 longitudinal mispositioning $\Delta z$ cleanly from transverse alignment) on stock Calypso `92edaf0d` 4-station bidirectional CKF reconstruction across all five Run 3 data-taking years (`2022–2026`, with `2025–2026` strictly restricted to non-signal control-region muons; `0` signal-region rows), we measure a consistent, time-stable Station-0 (`Interface` / IFT) longitudinal offset of **`-27.000 mm`** relative to nominal `SCTTopLevel-02` (`z_St0,nom = -1860.150 mm`, matching the Nov 4, 2022 CAD survey offset of `-27.772 mm` in `04Nov2022_Survey.pdf` / branch `origin/Nov22Survey`):

| Year | Sample Tag | Events | 4ST Bi Tracks | Unbiased $\Delta z_{\text{opt}}(y)$ [mm] | Residual $\Delta z_{\text{cool}}$ vs `-27.0` [mm] | Pull vs `-27.0` [$\sigma$] | Nominal (`Scheme A`) $\mathrm{d}(\Delta q/p)/\mathrm{d}t_{y4}$ | Shifted `-27.0 mm` (`Scheme B`) $\mathrm{d}(\Delta q/p)/\mathrm{d}t_{y4}$ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **2022** | `008294` | `64,896` | `29,335` | **`-27.054 ± 0.466`** | `-0.054` | `-0.12` | `+0.02939 ± 0.00053` | `+0.00006 ± 0.00054` |
| **2023** | `011705` | `70,982` | `27,966` | **`-27.768 ± 0.451`** | `-0.768` | `-1.70` | `+0.03012 ± 0.00051` | `+0.00089 ± 0.00052` |
| **2024** | `016661` | `69,000` | `30,397` | **`-26.247 ± 0.485`** | `+0.753` | `+1.55` | `+0.02981 ± 0.00060` | `-0.00095 ± 0.00061` |
| **2025** | `raw25_cr` | `122,491` | `48,931` | **`-26.793 ± 0.366`** | `+0.207` | `+0.56` | `+0.03488 ± 0.00048` | `-0.00028 ± 0.00049` |
| **2026** | `data26_cr` | `55,191` | `12,967` | **`-27.573 ± 1.210`** | `-0.573` | `-0.47` | `+0.03559 ± 0.00158` | `+0.00076 ± 0.00161` |

- **Five-Year Hypothesis Test**: A single constant GeoModel shift `dz_geo = -27.000 mm` (**Scheme B**) achieves **`χ²_B = 5.87 / 5 dof` (`5.8686`, `p = 0.319`, max pull `1.70σ`)**, compared with nominal `dz_geo = 0.000 mm` (**Scheme A**), which is excluded at **`χ²_A = 14,746.07` (`14746.069`)**. Adding small per-year COOL residuals (`|dz_cool| <= 1.014 mm`) on top of fixed `dz_geo = -27.000 mm` (**Scheme C**) yields **`χ²_C = 1.63` (`1.6282`)**, indistinguishable from per-year custom GeoModel databases (**Scheme D**, **`χ²_D = 1.62` / `1.6165`**).

### 1.2 Why `-27.000 mm` MUST Reside in GeoModel (`SCTTOPLEVEL_DATA`, `ID=9`), Not COOL `/Tracker/Align`

Forensic inspection of Calypso `92edaf0d` and ACTS `v32.0.2` proves that a `-27.000 mm` longitudinal shift **cannot** be applied safely through COOL `/Tracker/Align` alone:

1. **Frozen Nominal `TrackingGeometry` Construction**: `FaserActsTrackingGeometrySvc::initialize()` (`FaserActsTrackingGeometrySvc.cxx:205-207`) builds the entire `Acts::TrackingGeometry` with `constructionContext.construction = true`. In this branch, `FaserActsDetectorElement::transform()` (`FaserActsDetectorElement.cxx:98-101, 155-167`) bypasses `FaserActsAlignmentStore` and explicitly calls `m_detElement->getMaterialGeom()->getDefAbsoluteTransform()` — the unaligned `geomDB_sqlite` transform with **zero** COOL `/Tracker/Align` constants.
2. **Event-Time COOL Alignment Moves Sensitive Surfaces Only**: At event time, `FaserActsAlignmentCondAlg::execute()` (`FaserActsAlignmentCondAlg.cxx:105-136`) caches aligned transforms for sensitive `PlaneSurface`s only. Every structural ACTS navigation object — `Station_0` `TrackingVolume` (`vol=2`, fixed `600 × 600 × 100 mm`, spanning `z_St0 ± 50.000 mm`), `LayerArray`, the 3 `PlaneLayer`s (`lay=2,4,6`), all 9 `ApproachSurface`s (`app=1,2,3`), and the 3 `SurfaceArray` lookup grids — stays permanently frozen at the `geomDB_sqlite` position.
   - Note: In `FaserActsLayerBuilder.cxx:345`, `if (std::abs(layerPosInner) > std::abs(layerPosOuter)) std::swap(layerPosInner, layerPosOuter);` reverses the approach ordering at Station 0 (`z < 0`): **`app = 1` (carrying `BinnedSurfaceMaterial`) is the downstream face (`z_plane + H`)**, `app = 2` is the midplane, and **`app = 3` is the upstream face (`z_plane - H`)**.
3. **Four ACTS `v32.0.2` Navigation Barriers Violated by Large `|dz_cool|`**:
   - **Barrier 1 — Entry `ApproachSurface` Overstep Skip**: `Navigator::resolveSurfaces` (`Navigator.hpp:1098-1111`) passes `nearLimit = EigenStepper::overstepLimit = -0.1000 mm`. Any COOL-shifted wafer extending past the entry approach surface by `> 0.1000 mm` is silently dropped (`no hit, no outlier, no ACTS TSOS hole`). Because `side = 0` (`Pl0, Pl2, Pl4`) sits outermost at `z_plane ± 6.4000 mm` (`H_raw = 6.5425 mm` including `±0.1425 mm` wafer half-thickness), zero-tilt entry skip occurs at `|dz_cool| = 0.2425 + envMargin` mm.
   - **Barrier 2 — Exit-Side Adjacent-Layer Overshoot**: Expanding `IFTLayerEnvelopeMarginMm` shrinks the inter-layer gap (`31.5 - 2H`: `14.415 mm` at `env = 2.0` → `4.415 mm` at `env = 7.0`). When an exit-side wafer overshoots the next layer's entry approach surface by `> 0.100 mm`, `Navigator::targetLayers` (`Navigator.hpp:816-827`) marks the entire adjacent layer unreachable and skips all 16 wafers in one shot (`|dz_cool| = 18.6575 - envMargin - Δz_tilt`).
   - **Barrier 3 — `Station_0` `TrackingVolume` (`vol=2`) Boundary Crossing (`±50.000 mm`)**: Independent of `envMargin`, `L0` upstream / `L2` downstream wafers exit `vol=2` at `|dz_cool| = 12.1000 - Δz_tilt` mm (`-10.864 / +10.586 mm` with survey tilt). `TrackingVolume::compatibleBoundaries` (`TrackingVolume.cpp:485, 497-513`) hard-codes **`nearLimit = 0`**, making recovery impossible.
   - **Barrier 4 — CKF Exit `farLimit = 1.5 × T = 3.0 H`**: Because `CombinatorialKalmanFilter::findTracks()` calls `makeState` with `targetSurface = nullptr`, `Layer::compatibleSurfaces` drops exit-side wafers beyond `|dz_cool| = 6.6851 + 2·envMargin - Δz_tilt` mm.
   - Consequently, a `-27.0 mm` COOL-only shift violates **all four barriers** simultaneously and is geometrically impossible in ACTS `v32.0.2`. Furthermore, in the official `4st-alignment` pipeline (`millepede/src/main.cpp:128`, `dumpz_layers = false`; `PedetoDB_ss.cpp:34-40`), freezing `tz ≡ 0` on nominal `dz_geo = 0` GeoModel forces Millepede to absorb the `-27 mm` error into large spurious `ry ≈ +45..+52 mrad` tilts (`align_2022_4ST_local.txt`), pushing wafer corners to `+10.87 mm` and breaching the legacy `env = 2.0 mm` (`H = 8.5425 mm`) envelope even at `tz = 0`.

### 1.3 Verification of Stock `92edaf0d` `IFTLayerEnvelopeMarginMm = 7.0 mm` Safe Window & Scheme C vs D Equivalence

Once the bulk `-27.000 mm` offset is placed in `SCTTOPLEVEL_DATA (ID=9)`, stock `92edaf0d`'s default **`IFTLayerEnvelopeMarginMm = 7.0 mm`** (`H = 13.5425 mm`, `T = 27.0850 mm`) provides a wide, artifact-free residual COOL alignment window:

- **Analytic 4-Barrier Safe Window (`s235_p2_exp2c_phase_diagram.json`)**: Including the full Nov-2022 physical survey IFT tilt (`rx = +4.061 mrad`, `ry = -7.756 mrad`, `rz = +2.998 mrad`), the exact safe window across all 48 wafers (`L0–L2`) at `env = 7.0 mm` is **`[-6.007, +5.728] mm`** on L0 Fwd / L2 Bwd (`[-5.987, +5.728] mm` worst-case across all 3 layers, total span **`11.715 mm`**; adjacent-layer overshoot at `-10.402 / +10.163 mm`; `vol=2` boundary at `-10.865 / +10.586 mm`; CKF `farLimit` at `-19.430 / +19.171 mm`). By contrast, legacy `env = 2.0 mm` shrinks the safe window to **`[-0.987, +0.728] mm`** (span `1.715 mm`), clipping inside `[-2, +2] mm`.
- **Empirical Cliff Scan (`s235_p2_exp2a_cliffs.json`)**: Scanning `dz_cool ∈ [-11.5, +11.5] mm` on Run `016661` (`27,600` ev), `raw25_cr`, and `mc_lowp` confirms that `env = 7.0 mm` stays completely flat across **`[-6.5, +6.5] mm`**, while `env = 2.0 mm` exhibits catastrophic cliffs:
  - On Run `016661` (`e70`): `CKF_4ST_Bi` `f_4st|3st` remains flat between `0.98700` and `0.98717` (`<n_IFT> = 5.8515–5.8533`, `Δ_nav_skip = 0.0701–0.0714`) across all measured points from `-6.50 mm` to `+6.50 mm` (and similarly flat on `raw25_cr` at `f_4st|3st = 0.97847–0.97868`, and on `mc_lowp` at `0.95497–0.95657`). Outside the safe window at `-10.0 / -11.5 mm`, `e70` drops sharply as predicted (`f_4st|3st = 0.76251 / 0.58527`, `Δ_nav_skip = 1.8397 / 2.8075`).
  - On Run `016661` (`e20`): `CKF_4ST_Bi` `f_4st|3st` already drops to `0.76234` at `-5.0 mm` and `0.58496` at `-6.5 mm` (`<n_IFT> = 3.1025`), while `CKF_4ST_Bwd` drops to `f_4st|3st = 0.76232` (`<n_IFT> = 4.0656`) at `+5.0 mm` and `0.59034` (`<n_IFT> = 3.1472`) at `+6.5 mm`.
- **Exact Scheme C vs Scheme D Equivalence (`s235_p1_schemes_abcd.json`, `s235_gate_p1_decision.json`, `s235_conjugation_audit.json`)**:
  - Exact `SE(3)` wafer-frame conjugation audit across all 5 years (`2022–2026`, `s235_conjugation_audit.json`) confirms `C` vs `D` wafer positions match to `<= 1.46 × 10⁻¹⁴ mm` in `r_perp`, `<= 4.55 × 10⁻¹³ mm` in `z`, and `0.0` in `u_hat` and `St1–St3`.
  - Paired track-level differences between Scheme C (`single geomDB -27.000 mm` + small per-year COOL `dz_cool(y)`) and Scheme D (`per-year geomDB`) across all 5 years satisfy:
    - **`max|Δf_4st|3st| = 3.40 × 10⁻⁵`** (`3.4009 × 10⁻⁵`, observed in 2022; `0.0` in 2023 and 2026),
    - **`max|Δ<n_IFT>| = 0.0`**,
    - **`max|Δ(d(Δq/p)/dty4)| = 1.65 × 10⁻⁸`**,
    - **`max|Δ(Δχ²_43)| = 1.86 × 10⁻³`** (`1.8582 × 10⁻³`),
    - Event-by-event curvature correlation `ρ(Δq/p_43) >= 0.9999925` (`1.000000000` in 2023).
- **Iterative Alignment Convergence (`s235_exp2b_iter_trajectories.json`)**: Across `5` full reco-fit iterations on `016661`, `raw25_cr`, and `mc_lowp_logE` from `seed0 / -3 mm / +3 mm`, rigid-station `fixed5_rigid` and `free6_rigid_dqop` converge seed-invariantly around `dz_geo = -27.000 mm` (e.g., on `016661`, `free6_rigid_dqop` converges from all 3 seeds to `dz_cool = +1.0829 mm`, `ry = +0.024..+0.025 mrad`, `f_4st|3st = 0.98700..0.98708`, `d(Δq/p)/dty4 = 0.00000 ± 0.00096`), whereas `legacy_local_rx` (per-layer independent tilt without rigid `dz`) diverges into `ry = +24.55 / -10.69 mrad` (`rx = +594.53 / -383.41 mrad` on `016661` `±3 mm` seeds, and `ry = +33.34 / -109.64 mrad`, `rx = +519.34 / -329.81 mrad` on `raw25_cr` `±3 mm` seeds), collapsing `±3 mm` seed `f_4st|3st` to `0.139–0.297` (`016661`) and `0.191–0.347` (`raw25_cr`; even `seed0` diverges to `rx = +262.5 / -45.6 mrad`, `f_4st|3st = 0.596 / 0.976`).

### 1.4 Recommended Offline Action

1. **Adopt `dz_geo = -27.000 mm` in `SCTTOPLEVEL_DATA (ID=9)`** (`POSZ = -3124.55 mm`) together with the matching co-shift of upstream `Emulsion` / `CaloNu` / `VetoNu` (**Option B** full `-27.000 mm` co-shift as the immediate overlap-free baseline, or **Option A / A′** minimal co-shift pending BE-GM survey confirmation — see Section 5), keeping stock `92edaf0d` `IFTLayerEnvelopeMarginMm = 7.0 mm` so any `O(1 mm)` per-year COOL `dz_cool(y)` residuals remain safely inside `[-6.01, +5.73] mm`.
2. **Update the Mode-1 rotated ACTS material maps** (`FASERNU-04` and `FASERNU-05`) so Station-0 `app = 1` surface positions shift by `-27.000 mm` (Section 5.2).
3. **Track and resolve three newly discovered upstream Calypso `92edaf0d` bugs** documented in Section 3.

---

## 2. Complete Geant4 Sub-Volume Overlap Audit (`G4-1..G4-6` at `Res=10k & 100k`, `Tol=1 μm`)

### 2.1 Exact Upstream-to-Downstream Geometry Map (`Trench` → `VetoStationA`)

All transverse centers for `VetoNu`, `Emulsion`, and `CaloNu` are `(x, y) = (+10.0, -21.0) mm`; `IFT` and `Veto` are centered at `(0.0, 0.0) mm`. For `FASERNU-04`, `FASERNU-05`, and `FASERNU-CALONU` (`EMULSIONTOPLEVEL_DATA_ID = 3` and `CALONUTOPLEVEL_DATA_ID = 0`, both at `POSZ = -2505.68 mm`; `EmulsionPlates::preBuild()` `m_zShift = +39.145 mm`):

| Volume / Sub-Volume | Material (`ρ` [g/cm³]) | Global `z_min` [mm] | Global `z_max` [mm] | Nominal Length / Gap [mm] |
| :--- | :--- | ---: | ---: | ---: |
| `Trench` upstream concrete wall (`Trench.gdml:213-214`) | `Concrete` (`2.40`) | `-∞` (wall) | **`-3162.7618`** | — |
| *Air gap: `Trench` wall → `VetoNuStationA`* | `std::Air` | `-3162.7618` | `-3132.5050` | **`+30.2568`** |
| `VetoNuStationA` outer air box (`ID=0`, `POSZ=-3112.0`) | `std::Air` + `2×Scint` | **`-3132.5050`** | **`-3091.4950`** | `41.010` |
| *Air gap: `VetoNuStationA` → `EmulsionStationA` / `CaloNu`* | `std::Air` | `-3091.4950` | `-3085.6800` | **`+5.8150`** *(in `-03`: `+1.2250`)* |
| `EmulsionStationA` / `CaloNu` outer box (`250 × 300 × 1160 mm`) | `std::Air` (`0.001214`) | **`-3085.6800`** | **`-1925.6800`** | `1160.000` *(in `-03`: `[-3090.27, -1930.27]`)* |
| ↳ `BoxFront` (`20 mm`) / `Pusher` (`30 mm`) / `BoxBack` (`20 mm`) | **`std::SSteel` (`7.87`)** | `BoxBack: -1945.6800` | **`-1925.6800`** | `20.000` (`BoxBack`) |
| ↳ `Absorber` (`EmulsionPlates-01`, `730` films) | `std::Wolfram` (`19.30`) | `-2987.3900` | `-1945.6800` | `1041.710` |
| *Nominal air gap: `Emulsion` / `CaloNu` → `IFT`* | `std::Air` | `-1925.6800` | `-1907.5550` | **`+18.1250`** *(in `-03`: `+22.7150`)* |
| `IFT` (`SCT` St0 `Interface`, nominal `dz_geo = 0.000`) | `std::Air` (`320.01² × 94.81`) | **`-1907.5550`** | **`-1812.7450`** | `94.810` |
| ↳ `WrappingA` (`sct::CFRP`, `0.4 mm`) | `sct::CFRP` (`1.78`) | `-1907.5500` | `-1907.1500` | `0.400` |
| ↳ `Plane#0` `AW5083` frame (`31.0 mm`) | `sct::AW5083` (`2.65`) | `-1907.1500` | `-1876.1500` | `31.000` |
| ↳ `Plane#0` upstream `Hybrid` (`side=0, mod=1,3`) | `sct::BrlHybrid` | **`-1899.5580`** | `-1895.6570` | `0.900` (each side) |
| ↳ `Plane#0` upstream active Silicon (`side=0, mod=1,3`) | `std::Silicon` (`2.33`) | **`-1898.1925`** | `-1897.0225` | `0.285` wafer |
| *Nominal air gap: `IFT` → `VetoStationA`* | `std::Air` | `-1812.7450` | `-1800.9050` | **`+11.8400`** |
| `VetoStationA` (`VetoTopLevel-02/-03`, `z = -1779.65`) | `std::Air` + `Scint` + `Al` | **`-1800.9050`** | `-1758.3950` | `42.510` |

### 2.2 Critical Sub-Volume Collisions When Shifting `IFT` Alone (`G4-2`, `G4-3`) or `Emulsion` Alone (`G4-3b`)

1. **Unmitigated `IFT`-only `-27.000 mm` shift (`G4-2` `FASERNU-04` and `G4-3` `FASERNU-CALONU`)**:
   - Moving `IFT` alone to `z_min = -1934.5550 mm` produces an **exact `8.875 mm` (`-1925.680 - (-1934.555)`) overlap** between `SCT/IFT` and `EmulsionStationA` `BoxBack` (`std::SSteel`, `7.87 g/cm³`) across `96.3%` of `BoxBack`'s transverse cross-section (`X ∈ [-115.0, +135.0] × Y ∈ [-160.005, +129.0] mm`).
   - Exact sub-volume penetration into `std::SSteel` `BoxBack` at `dz_geo = -27.000 mm` (`FASERNU-04`, `FASERNU-05`, and `FASERNU-CALONU`):
     - `IFT` outer air envelope: **`8.875 mm`**;
     - `WrappingA` (`sct::CFRP`): **`8.870 mm`** (completely buried inside steel);
     - `Plane#0` `sct::AW5083` frame: **`8.470 mm`**;
     - **`Plane#0` module electronics (`side=0, mod=1,3`, `sct::BrlHybrid`)**: **`0.878 mm`** (`ModEnv`: `0.888 mm`);
     - `Plane#0` active Silicon (`side=0, mod=1,3`): clears by `+0.4875 mm` at `-27.000 mm`, but **penetrates `BoxBack` by `0.2845 mm` at `-27.772 mm`** (essentially the full `0.285 mm` wafer thickness!).
   - **Important Correction for `FASERNU-CALONU` (`G4-3`)**: Contrary to naive expectations that removing `Emulsion` avoids overlap, `CaloNuGeoModel` loads `CaloNu00.gdml` (`250 × 300 × 1160 mm` box with `20 mm` steel `BoxBack`) at `CALONUTOPLEVEL_DATA_ID = 0` `(10.0, -21.0, -2505.68)` — **identical `z ∈ [-3085.680, -1925.680] mm` to `EmulsionStationA`** — producing the **exact same `8.875 mm` overlap** (`SCT__SCT` ↔ `CaloNu__topLevelVolume`).
2. **Empirical Proof That `EmulsionStationA` Cannot Move Upstream Alone (`G4-3b`)**:
   - Because the upstream air gap between `VetoNuStationA` (`z_max = -3091.495 mm`) and `EmulsionStationA` (`z_min = -3085.680 mm` in `-04/-05/-CALONU`; `-3090.270 mm` in `-03`) is only **`+5.815 mm`** (`+1.225 mm` in `-03`), shifting `EmulsionStationA` upstream by `-10.0 mm` alone (`geomDB_G4_3b_emulonly_m10.sqlite`) clears `IFT` (`+1.125 mm`), but causes a **`4.185 mm` collision** between `Emulsion__EmulsionStationA` (`BoxFront`) and `VetoNu__VetoNuStationA` (and even the minimal `-8.875 mm` shift to clear `IFT` causes a `3.060 mm` collision with `VetoNu`).

### 2.3 Complete Geant4 Overlap Check Matrix (`13` Jobs, `Res = 10k & 100k`, `Tol = 1 μm`)

All `13` checks were executed via `G4FaserAlg.GDMLfile` export from live `Athena 24.0.41` + `LCG_109` Geant4 `11.4.0` `G4GDMLParser` running the exact `FaserVolumeDebugger::recursiveCheck` algorithm (`Tolerance = 0.001 mm`, `MaxCopiesToCheck = 1000.0`, `Verbose = True`, `s235_g4_overlap_matrix.json`):

| Config ID | Res | `FaserVersion` (`GlobalTag`) | `geomDB` Variant (`Δz`: `IFT / Emul / VetoNu` [mm]) | Clearances: `Trench→VetoNu / VetoNu→Emul / Emul→IFT` [mm] | Parsed Overlaps (`GeomVol1002` lines) | Max Penet. [mm] | **New Overlaps vs Stock** | Verdict / Notes |
| :--- | ---: | :--- | :--- | :---: | :---: | ---: | :---: | :--- |
| **`G4-1`** | `10k` | `FASERNU-04` (`-06`) | Nominal CVMFS (`0 / 0 / 0`) | `+30.257 / +5.815 / +18.125` | **`0`** (`0`) | `0.000` | `0` | **`OVERLAP_FREE`** (`114.35 s`) |
| **`G4-1`** | `100k` | `FASERNU-04` (`-06`) | Nominal CVMFS (`0 / 0 / 0`) | `+30.257 / +5.815 / +18.125` | **`0`** (`0`) | `0.000` | `0` | **`OVERLAP_FREE`** (`123.89 s`) |
| **`G4-2`** | `10k` | `FASERNU-04` (`-06`) | Unmitigated (`-27 / 0 / 0`) | `+30.257 / +5.815 / -8.875` | **`2`** (`2`) | **`8.875`** | **`2`** | `EmulsionStationA ↔ SCT` (`88.51 s`) |
| **`G4-3`** | `10k` | `FASERNU-CALONU` (`-CALONU`) | Unmitigated (`-27 / 0 / 0`) | `+30.257 / +5.815 / -8.875` | **`8`** (`11`) | **`11.952`** (`8.875` SCT) | **`2`** | `2` new `SCT↔CaloNu` (`8.875 mm`) + `6` stock `CaloNu` (`136.73 s`) |
| **`G4-3b`** | `10k` | `FASERNU-04` (`-06`) | Broken single-move (`-27 / -10 / 0`) | `+30.257 / -4.185 / +1.125` | **`2`** (`2`) | **`4.185`** | **`2`** | `EmulsionStationA ↔ VetoNuStationA` (`92.53 s`) |
| **`G4-4`** | `10k` | `FASERNU-04` (`-06`) | **Option B** (`-27 / -27 / -27`) | **`+3.257 / +5.815 / +18.125`** | **`0`** (`0`) | `0.000` | **`0`** | **`OVERLAP_FREE`** (`118.23 s`) |
| **`G4-4`** | `100k` | `FASERNU-04` (`-06`) | **Option B** (`-27 / -27 / -27`) | **`+3.257 / +5.815 / +18.125`** | **`0`** (`0`) | `0.000` | **`0`** | **`OVERLAP_FREE`** (`123.82 s`) |
| **`G4-4b`** | `10k` | `FASERNU-CALONU` (`-CALONU`) | **Option B** (`-27 / -27 / -27`) | **`+3.257 / +5.815 / +18.125`** | `6` (`9`) | `11.950` (stock) | **`0`** | **`0` SCT/VetoNu/Trench overlaps**; only `6` pre-existing `CaloNu` (`90.86 s`) |
| **`G4-4b`** | `100k` | `FASERNU-CALONU` (`-CALONU`) | **Option B** (`-27 / -27 / -27`) | **`+3.257 / +5.815 / +18.125`** | `6` (`9`) | `11.953` (stock) | **`0`** | **`0` SCT/VetoNu/Trench overlaps**; only `6` pre-existing `CaloNu` (`335.34 s`) |
| **`G4-5`** | `10k` | `FASERNU-05` (`-06`) | **Option B** (`-27 / -27 / -27`) | **`+3.257 / +5.815 / +18.125`** | `170` (`170`) | `2.848` (stock) | **`0`** | **`0` SCT/Emul/VetoNu/Trench overlaps** (`dx=+60 mm` safe); `170` stock `Pixel/Muon` (`96.92 s`) |
| **`G4-5`** | `100k` | `FASERNU-05` (`-06`) | **Option B** (`-27 / -27 / -27`) | **`+3.257 / +5.815 / +18.125`** | `170` (`170`) | `2.852` (stock) | **`0`** | **`0` SCT/Emul/VetoNu/Trench overlaps**; `170` stock `Pixel/Muon` (`162.56 s`) |
| **`G4-6`** | `10k` | `FASERNU-04` (`-06`) | **Option A** (`-27 / -10 / -5`) | **`+25.257 / +0.815 / +1.125`** | **`0`** (`0`) | `0.000` | **`0`** | **`OVERLAP_FREE`** (`131.68 s`) |
| **`G4-6`** | `100k` | `FASERNU-04` (`-06`) | **Option A** (`-27 / -10 / -5`) | **`+25.257 / +0.815 / +1.125`** | **`0`** (`0`) | `0.000` | **`0`** | **`OVERLAP_FREE`** (`117.54 s`) |

*Lateral check for `FASERNU-05` (`TrenchTopLevel-01`, `dx = +60.0 mm`)*: The narrow trench wall sits at `X_min = -249.756 + 60.0 = -189.756 mm`, leaving **`+49.756 mm`** lateral clearance to `VetoNuStationA` (`X_min = -140.005 mm`) and **`+74.756 mm`** to `EmulsionStationA` (`X_min = -115.0 mm`), empirically confirmed overlap-free in `G4-5` at both `Res=10k` and `100k`.

- **Exact Resolution Precedent (`Option B`)**: Co-shifting `SCT/IFT + Emulsion/CaloNu + VetoNu` together by `-27.000 mm` into the `+30.257 mm` `Trench` clearance matches **D. Casper's Nov 4, 2022 commit `2f9f239d` on `origin/Nov22Survey`**, which rigidly shifted `SCTTOPLEVEL_DATA (ID=9)`, `EMULSIONTOPLEVEL_DATA (ID=2)`, and `VETONUTOPLEVEL_DATA (ID=0)` together by `-27.772 mm` (preserving all inter-detector gaps at `+5.815 mm` and `+18.125 mm`, while retaining `+3.257 mm` `Trench → VetoNu` clearance at `-27.000 mm` and `+2.485 mm` at `-27.772 mm`).
- **Minimal Alternative (`Option A` / `Option A′`)**: If metrology later proves `Emulsion` and `VetoNu` did not co-shift by the full `-27 mm`, **Option A** (`G4-6`: `Emul/CaloNu -10.0 mm`, `VetoNu -5.0 mm`, clearances `+25.257 / +0.815 / +1.125 mm`) or **Option A′** (`G4_6b_31984fix`: `Emul/CaloNu -14.59 mm`, `VetoNu -10.0 mm`, combining minimal co-shift with the `31984eee` fix for clearances `+20.257 / +1.225 / +5.715 mm`) also achieve **`0` overlaps**.

---

## 3. Three Newly Discovered Upstream Calypso `92edaf0d` Bugs Reported for Offline Team Tracking

During the forensic geometry and Geant4 audit, we identified three pre-existing upstream issues in stock Calypso `92edaf0d` (`Athena 24.0.41`) that we report here for offline tracking:

### Bug (a): Commit `31984eee` `+4.59 mm` `m_zShift` Double-Counting Bug in `EMULSIONTOPLEVEL_DATA (ID=3)`
- **Location**: `DetectorDescription/GeoModel/FaserGeoModel/data/geomDB.sql` (`EMULSIONTOPLEVEL_DATA`, `ID=3`, tag `EmulsionTopLevel-02`, used by `FASERNU-04` and `FASERNU-05`; also copied into `CALONUTOPLEVEL_DATA`, `ID=0`, tag `CaloNuTopLevel-00`) vs. `Neutrino/NeutrinoDetDescr/EmulsionGeoModel/src/EmulsionPlates.cxx:90-91`.
- **Root Cause**: On Oct 7, 2023 (commit `31984eee`, *"Update emulsion geometry to 730 layers"*), `EMULSIONTOPLEVEL_DATA_ID = 3` was changed from `POSZ = -2510.27 mm` (`FASERNU-03`, `770` films, absorber `DZ = 1050.90 mm`) to `POSZ = -2505.68 mm` (`+4.59 mm`), with the explicit SQL comment `-- Actual box hardware is in same global position as previous`. However, `EmulsionPlates::preBuild()` (`EmulsionPlates.cxx:90-91`) **already auto-centers** the `1160.0 mm` outer steel box (`BoxFront` to `BoxBack`) around `POSZ` via `m_zShift = -(maxZ + minZ)/2` (which automatically changed from `+34.550 mm` to `+39.145 mm` when the tungsten absorber shortened to `1041.71 mm`). Adding `+4.59 mm` to `POSZ` double-counted this internal centering offset and accidentally shifted the entire `1160 mm` steel box `+4.59 mm` downstream toward `IFT` (`z_max: -1930.270 → -1925.680 mm`), reducing nominal `Emulsion → IFT` clearance from `22.715 mm` (`FASERNU-03`) to `18.125 mm` (`FASERNU-04/05`) and widening `VetoNu → Emulsion` from `1.225 mm` to `5.815 mm`.
- **Impact**: Inflates the unmitigated `dz_geo = -27.0 mm` overlap with `IFT` from `4.285 mm` (`FASERNU-03`) to `8.875 mm` (`FASERNU-04/05/CALONU`), pushing `BoxBack` into `Plane#0 sct::BrlHybrid`.

### Bug (b): Stock `Athena 24.0.41` `libG4FaserDebuggingTool.so` Static-Geant4 `G4Exception: Run0041` (Plus `/geometry/test/run` `PreInit` Caveat)
- **Location**: `Simulation/G4Utilities/G4FaserDebuggingTools/CMakeLists.txt` (and `Simulation/G4Faser/G4FaserAlg/src/G4FaserAlg.cxx:201-215`).
- **Root Cause**: `G4FaserDebuggingTools/CMakeLists.txt` links `${GEANT4_LIBRARIES}` (`libG4*.a`) via `PRIVATE_LINK_LIBRARIES` directly into `G4FaserDebuggingToolsLib` / `G4FaserDebuggingTool`, producing a **`133 MB` `libG4FaserDebuggingTool.so`** that embeds private static copies of Geant4 singleton globals completely separate from **`libFaserGeant4.so` (`486 MB`)**. Consequently, enabling `G4UA::FaserVolumeDebuggerTool` aborts immediately at `BeginOfRunAction` with **`G4Exception: Run0041`** because its private static Geant4 run/transportation manager singletons are uninitialized.
- **Secondary Caveat**: Passing `flags.Sim.G4Commands = ["/geometry/test/run"]` also fails silently (returning UI status `200 Illegal Application State`) because `G4FaserAlg::initializeOnce()` (`G4FaserAlg.cxx:201-215`) applies `m_g4commands` **before** `rm->Initialize()`, while Geant4 is still in `G4State_PreInit`.
- **Suggested Upstream Fix**: Link `G4FaserDebuggingTool` against the shared `FaserGeant4` library target rather than private static `${GEANT4_LIBRARIES}`, and optionally add a post-initialization (`G4State_Idle`) G4 UI command property in `G4FaserAlg`.
- **Verified Stage 235 Workaround**: Export the exact live `Faser::Faser` Geant4 physical world via built-in `G4FaserAlg.GDMLfile` (`MaxEvents = 1` under `Athena 24.0.41`, `geant4.10.6.patch03.atlasmt13`), then invoke a clean `env -i` `LCG_109` Geant4 **`11.4.0`** (`G4VERSION_NUMBER = 1140`) executable executing `G4GDMLParser::Read(gdml, false)` followed by the exact `FaserVolumeDebugger::recursiveCheck` routine (`G4VPhysicalVolume::CheckOverlaps(res, tol=0.001*mm, verbose=true)` up to `MaxCopiesToCheck = 1000.0`). This produced all `13` verified overlap checks in Section 2.3 cleanly (`return_code = 0`).

### Bug (c): Pre-Existing Upstream Stock Overlaps in `FASERNU-CALONU` (`CaloNu00.gdml`) and `FASERNU-05` (`Pixel` / `Muon`)
Our `Res = 10k` & `100k` overlap checks prove that the Option B `-27.000 mm` co-shift introduces **`0` new overlaps** in both `FASERNU-CALONU` (`G4-4b`) and `FASERNU-05` (`G4-5`), while exposing two sets of **pre-existing upstream stock overlaps** for the respective subdetector maintainers:

1. **`FASERNU-CALONU` (`Calorimeter/CaloDetDescr/CaloNuGeoModel/data/CaloNu00.gdml`) — `6` Pre-Existing Internal Overlaps (`9` `GeomVol1002` lines, identical in `G4-3`, `G4-4b` `10k`, and `G4-4b` `100k`)**:
   - `1` mother protrusion: `CaloNu__caloNuVolume` protrudes outside `CaloNu__caloNuBoxVolume` by **`11.9501 mm`** (`G4-4b 10k`) / **`11.9535 mm`** (`G4-4b 100k`; `11.9523 mm` in `G4-3`).
   - `4` sister overlaps: `CaloNu__paperCellVolume` ↔ `CaloNu__plasticCellVolume`, each **`2.65394 mm`** (at local `z = 0.846061 mm`).
   - `1` encapsulating overlap: `CaloNu__plasticCellVolume` encapsulating `CaloNu__paperCellVolume`.
   - *Runtime check (`mc_calonu_nh`)*: Across `14,400` full-G4 neutral-hadron events simulated on `TI12MCCaloNu G4-4b` (`180` shards × `80` ev, `2,824` 3ST tracks processed) plus `10,000` `TI12MCCaloNu` MFIS events (`5` shards × `2,000` ev), `2 / 180` initial `mc_calonu_nh` shards (`s235_calonu_nh_n_j028` and `s235_calonu_nh_nbar_j007`) tripped `GeomNav1002 = 1, stuckTracks = 2` inside these pre-existing stock `CaloNu00.gdml` overlaps and were caught by our fail-closed health audit and cleanly replaced via `_r1` re-seed rescue (`stage235_w4a_g4_mfis_calonu_rescue`, yielding **`0` fatal exceptions, `0` `GeomNav1002`, and `0` stuck tracks** in the final merged `67,200`-event vaults). This runtime hit directly reinforces why `CaloNu00.gdml` should be repaired upstream so `FASERNU-CALONU` passes `CheckOverlaps` cleanly.
2. **`FASERNU-05` (`FaserPixel` & `FaserMuon`) — `170` Pre-Existing Internal Overlaps (`170` `GeomVol1002` lines, identical in `G4-5` `10k` and `100k`)**:
   - `24` mother overlaps: `Pixel__psModule` ↔ `Pixel__psBoard` (`0.082 mm` each).
   - `144` mother overlaps: `Pixel__psChip` ↔ `Pixel__psModule` (`0.010 mm` each).
   - `2` mother overlaps: `Muon__scintillator` ↔ `Muon__MuonDummy` (`2.079 mm` and `2.848 mm` at `10k`; `2.079 mm` and `2.852 mm` at `100k`).
   - Zero overlaps involve `SCT`, `Emulsion`, `VetoNu`, `Veto`, or `Trench`.

---

## 4. Full-Geant4 Simulation Validation (`3B-FullDet`, `3B-TargetExit`, `3B-GenieCC`)

To validate end-to-end Geant4 transport, digitization, `92edaf0d` 4-station tracking, and downstream GSF+SPA IFT information-ratio (`rho_info`) physics invariance under the Option B `-27.000 mm` co-shift, we executed paired-seed full-G4 campaigns comparing **`Nom0`** (`G4-1`, `dz_geo = 0.000 mm`, nominal `matmap_fasernu04_dz_0000.json`) against **`CoShiftM27`** (`G4-4`, `dz_geo = -27.000 mm`, matched `matmap_fasernu04_dz_m2700.json`), totaling **`6,400` simulated events per geometry** (`12,800` paired events across `128` HTCondor shards, `s235_p3_g4_validation.json` & `s235_g4_sim_vault_manifest.json`), supplemented by `54,400` Pillar 4 full-G4 production events on `CoShiftM27`:

### 4.1 Geant4 Transport & Navigation Stability Audit

| Campaign | Geometry | Shards | Simulated Events | Fatal / Unexpected G4 Exceptions | `GeomNav1002` | Stuck Tracks | Stock Startup Warnings (Benign, Identical) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **`3B-FullDet`** (`30/100/500/logE`, `z = -3990 mm`) | `Nom0` (`G4-1`) | `20` | `2,000` | **`0`** | **`0`** | **`0`** | `40 GeomSolids1001`, `20 GeomMgt1001` |
| **`3B-FullDet`** (`30/100/500/logE`, `z = -3990 mm`) | `CoShiftM27` (`G4-4`) | `20` | `2,000` | **`0`** | **`0`** | **`0`** | `40 GeomSolids1001`, `20 GeomMgt1001` |
| **`3B-TargetExit`** (`10/30/140/400/logE`, `z_BoxBack+2 mm`) | `Nom0` (`G4-1`) | `24` | `2,400` | **`0`** | **`0`** | **`0`** | `48 GeomSolids1001`, `24 GeomMgt1001` |
| **`3B-TargetExit`** (`10/30/140/400/logE`, `z_BoxBack+2 mm`) | `CoShiftM27` (`G4-4`) | `24` | `2,400` | **`0`** | **`0`** | **`0`** | `48 GeomSolids1001`, `24 GeomMgt1001` |
| **`3B-GenieCC`** (`epos_pi` Emulsion-CC, `S235ShiftVertexZAlg`) | `Nom0` (`G4-1`) | `20` | `2,000` | **`0`** | **`0`** | **`0`** | `40 GeomSolids1001`, `20 GeomMgt1001` |
| **`3B-GenieCC`** (`epos_pi` Emulsion-CC, `S235ShiftVertexZAlg`) | `CoShiftM27` (`G4-4`) | `20` | `2,000` | **`0`** | **`0`** | **`0`** | `40 GeomSolids1001`, `20 GeomMgt1001` |
| **Subtotal Paired 3B** | `Nom0` / `CoShiftM27` | `64` / `64` | **`6,400` / `6,400`** | **`0` / `0`** | **`0` / `0`** | **`0` / `0`** | Identical (`3` startup warnings/job) |
| **Pillar 4 `mc_mfis`** (`15` `G4-4` + `5` `G4-4b`) | `CoShiftM27` | `20` | `40,000` | **`0`** | **`0`** | **`0`** | `40 GeomSolids1001`, `20 GeomMgt1001` |
| **Pillar 4 `mc_calonu_nh`** (`TI12MCCaloNu G4-4b`, merged after `2/180` `_r1` rescue)* | `CoShiftM27` | `180` | `14,400` | **`0`** | **`0`** | **`0`** | `360 GeomSolids1001`, `180 GeomMgt1001` |

*\*Note: In the initial `180`-shard `TI12MCCaloNu G4-4b` pass, `2 / 180` shards (`s235_calonu_nh_n_j028`, `s235_calonu_nh_nbar_j007`) tripped `GeomNav1002 = 1, stuckTracks = 2` inside the pre-existing stock `CaloNu00.gdml` overlaps (Section 3, Bug (c)) and were caught fail-closed and replaced via `_r1` re-seed rescue (`stage235_w4a_g4_mfis_calonu_rescue`), yielding `0` fatal exceptions, `0` `GeomNav1002`, and `0` stuck tracks across all `67,200` events in the final merged vaults.*

Every merged 3B vault also passed exact GeoModel position verification (`max_dz_geo_err_mm = 4.55 × 10⁻¹³ mm`; `mean_z_st0_mm = -1860.150 mm` for `Nom0` vs `-1887.150 mm` for `CoShiftM27`) and left `0` intermediate `HITS/RDO/xAOD` files on disk.

### 4.2 Paired Tracking & `rho_info` Invariance (`Nom0` vs `CoShiftM27`)

| Observable (`CKF_4ST_Bi` / M8 GSF+SPA) | `3B-FullDet` (`Nom0` vs `CoShiftM27`) | `3B-TargetExit` (`Nom0` vs `CoShiftM27`) | `3B-GenieCC` (`Nom0` vs `CoShiftM27`) |
| :--- | :--- | :--- | :--- |
| Reconstructed 4ST Bi tracks (`n_events`) | `596` vs `603` (`2,000` ev) | `908` vs `903` (`2,400` ev) | `725` vs `706` valid M8 (`2,000` ev) |
| `f_4st|3st` (`CKF_4ST_Bi`) | `0.9799` vs `0.9834` | `0.9846` vs `0.9780` | *(evaluated via M8 Schema 23301)* |
| `<n_IFT>` (`CKF_4ST_Bi`) | `5.7819` vs `5.7761` | `5.8822` vs `5.8904` | — |
| `geoH` (`CKF_4ST_Bi`) | `0.1846` vs `0.1592` | `0.1575` vs `0.1462` | — |
| `du_iqr68` [μm] | `158.09` vs `169.49` | `165.21` vs `164.88` | — |
| `d(Δq/p)/dty4` (`p > 100 GeV`) | `+0.00083 ± 0.00113` vs `+0.00040 ± 0.00112` | `-0.00042 ± 0.00057` vs `-0.00008 ± 0.00052` | — |
| Charge mis-ID (`genie_weighted` / `extreme`) | `0.0` vs `0.0029` / — | `0.0` vs `0.0` / `0.0` vs `0.0` | — |
| M8 `gold_frac(rho_info >= 0.78)` | *(Schema 23401 only)* | `0.91622` vs `0.91383` (**`Δ = -0.239%`**) | `0.91696` vs `0.89416` (`Δ = -2.28%`, `n=289/274`) |
| M8 `med_rho_info` (`140 GeV` clean) | — | `0.97952` vs `0.97807` (**`Δ = -0.145%`**, `n=174/166`) | `0.62284` vs `0.84943` (`n=72/66`, low-stat shower) |
| M8 `med_rho_info` (`400 GeV` clean) | — | `0.97944` vs `0.97710` (**`Δ = -0.234%`**, `n=173/184`) | `0.96077` vs `0.96143` (**`Δ = +0.065%`**, `n=83/78`) |

- **Key Result**: Across `3B-TargetExit`, all three `rho_info` invariance metrics (`gold_frac`, `140 GeV` median, `400 GeV` median) agree between `Nom0` and `CoShiftM27` to **`|Δ| <= 0.239%`** (comfortably inside the `< 0.5%` physics tolerance), `d(Δq/p)/dty4` is consistent with zero in both geometries, and `3B-GenieCC` preserves `400 GeV` `med_rho_info` to `+0.065%` (with deterministic `S235ShiftVertexZAlg` preserving exact tungsten overburden `z_BoxBack - z_vtx` and the `+18.125 mm` `Emulsion → IFT` gap).

---

## 5. Ready-to-Apply SQL Patches, Material-Map Update Procedure & Survey Request

### 5.1 Ready-to-Apply `geomDB_sqlite` SQL Patches

All Stage 235 test databases were generated directly from `/cvmfs/faser.cern.ch/repo/sw/database/DBRelease/current/geomDB/geomDB_sqlite` (`1,110,016 B`, SHA-256 `57a962c5...`) with zero schema drift (`148 / 148` non-modified tables verified byte-identical, `s235_geomdb_manifest.json`).

#### Option B (Recommended Baseline — Full `-27.000 mm` Co-Shift, Matching `2f9f239d` `origin/Nov22Survey`)
Verified overlap-free in `G4-4` (`FASERNU-04`), `G4-4b` (`FASERNU-CALONU`, `0` new), and `G4-5` (`FASERNU-05`, `0` new) at `Res = 10k & 100k`, and validated over `60,800` full-G4 events (`3B` + Pillar 4):
- Clearances (`FASERNU-04/-05/-CALONU`): `Trench → VetoNu = +3.257 mm`, `VetoNu → Emulsion/CaloNu = +5.815 mm`, `Emulsion/CaloNu → IFT = +18.125 mm`, `IFT → VetoStationA = +38.840 mm`.
- Verified Stage 235 artifact: `geomDB_G4_4_coshift_m27.sqlite` (SHA-256 `1e4c9d7d3fa88364d78ad756bc23ee150950eecc4baa660b31bf5f8483bc1ee1`).

```sql
-- Option B: Rigid -27.000 mm co-shift of IFT + Emulsion/CaloNu + VetoNu
-- (Preserves all inter-detector gaps; leaves +3.257 mm Trench clearance)
UPDATE SCTTOPLEVEL_DATA      SET POSZ = -3124.55 WHERE SCTTOPLEVEL_DATA_ID      = 9 AND LABEL = 'Interface';
UPDATE EMULSIONTOPLEVEL_DATA SET POSZ = -2532.68 WHERE EMULSIONTOPLEVEL_DATA_ID = 3 AND LABEL = 'Emulsion';
UPDATE EMULSIONTOPLEVEL_DATA SET POSZ = -2537.27 WHERE EMULSIONTOPLEVEL_DATA_ID = 2 AND LABEL = 'Emulsion';
UPDATE CALONUTOPLEVEL_DATA   SET POSZ = -2532.68 WHERE CALONUTOPLEVEL_DATA_ID   = 0 AND LABEL = 'CaloNu';
UPDATE VETONUTOPLEVEL_DATA   SET POSZ = -3139.00 WHERE VETONUTOPLEVEL_DATA_ID   = 0 AND LABEL = 'VetoNu';
```
*(In an official upstream DBRelease, these rows should be added as new HVS tag IDs — e.g. `SCTTopLevel-03`, `EmulsionTopLevel-03`, `CaloNuTopLevel-01`, `VetoNuTopLevel-01` — bound to a new `FaserVersion` tag rather than mutating historical tags in-place.)*

#### Option A (Minimal Co-Shift) & Option A′ (Minimal Co-Shift + `31984eee` `-4.59 mm` Bug Fix)
If BE-GM survey data show that `Emulsion` and `VetoNu` remained near nominal while only `IFT` sat `-27 mm` upstream:

```sql
-- Option A (G4-6, verified 0 overlaps at Res=10k & 100k; SHA-256 47acbafe...):
-- Shifts: IFT -27.00, Emulsion/CaloNu -10.00, VetoNu -5.00 mm
-- Clearances (-04/-05/-CALONU): Trench->VetoNu +25.257, VetoNu->Emul +0.815, Emul->IFT +1.125 mm
UPDATE SCTTOPLEVEL_DATA      SET POSZ = -3124.55 WHERE SCTTOPLEVEL_DATA_ID      = 9 AND LABEL = 'Interface';
UPDATE EMULSIONTOPLEVEL_DATA SET POSZ = -2515.68 WHERE EMULSIONTOPLEVEL_DATA_ID = 3 AND LABEL = 'Emulsion';
UPDATE EMULSIONTOPLEVEL_DATA SET POSZ = -2520.27 WHERE EMULSIONTOPLEVEL_DATA_ID = 2 AND LABEL = 'Emulsion';
UPDATE CALONUTOPLEVEL_DATA   SET POSZ = -2515.68 WHERE CALONUTOPLEVEL_DATA_ID   = 0 AND LABEL = 'CaloNu';
UPDATE VETONUTOPLEVEL_DATA   SET POSZ = -3117.00 WHERE VETONUTOPLEVEL_DATA_ID   = 0 AND LABEL = 'VetoNu';
```

```sql
-- Option A' (G4_6b_31984fix; SHA-256 d69e197d...):
-- Minimal co-shift + reverts commit 31984eee +4.59 mm double-counting on ID=3 & CaloNu ID=0
-- Shifts: IFT -27.00, Emul(ID=3)/CaloNu -14.59, Emul(ID=2) -10.00, VetoNu -10.00 mm
-- Clearances (-04/-05/-CALONU): Trench->VetoNu +20.257, VetoNu->Emul +1.225, Emul->IFT +5.715 mm
UPDATE SCTTOPLEVEL_DATA      SET POSZ = -3124.55 WHERE SCTTOPLEVEL_DATA_ID      = 9 AND LABEL = 'Interface';
UPDATE EMULSIONTOPLEVEL_DATA SET POSZ = -2520.27 WHERE EMULSIONTOPLEVEL_DATA_ID = 3 AND LABEL = 'Emulsion';
UPDATE EMULSIONTOPLEVEL_DATA SET POSZ = -2520.27 WHERE EMULSIONTOPLEVEL_DATA_ID = 2 AND LABEL = 'Emulsion';
UPDATE CALONUTOPLEVEL_DATA   SET POSZ = -2520.27 WHERE CALONUTOPLEVEL_DATA_ID   = 0 AND LABEL = 'CaloNu';
UPDATE VETONUTOPLEVEL_DATA   SET POSZ = -3122.00 WHERE VETONUTOPLEVEL_DATA_ID   = 0 AND LABEL = 'VetoNu';
```

### 5.2 Mode-1 Rotated Material-Map Update Procedure (`FASERNU-04` & `FASERNU-05`)

Because `FaserJsonMaterialDecorator` enforces a startup beam-coordinate tolerance `kBeamCoordToleranceMm = 15.0 mm` (`FaserJsonMaterialDecorator.h:61`) against `kCanonicalBeamMm` (`FaserJsonMaterialDecorator.cxx:38-43`), shifting `SCTTOPLEVEL_DATA (ID=9)` by `dz_geo = -27.000 mm` requires a paired update of the Mode-1 rotated ACTS material map (`matmaps_build_report.json`):

1. **Exact Surface Update**: For both `FASERNU-04` (`24` surfaces, silicon volumes `[2, 25, 27, 29]`, total radiator `17.8196 X₀`) and `FASERNU-05` (`25` surfaces, silicon volumes `[2, 26, 28, 30]`, total radiator `1.2777 X₀`), translate the three Station-0 (`vol = 2`) `app = 1` surface beam coordinates by `dz_geo = -27.000 mm`:
   - Nominal (`dz_geo = 0.000 mm`): `[-1885.1075, -1853.6075, -1822.1075] mm`
   - Shifted (`dz_geo = -27.000 mm`): **`[-1912.1075, -1880.6075, -1849.1075] mm`**
   - All downstream volumes (`St1–St3`, radiator, dipole) remain untouched.
2. **Validation**: Both `matmap_fasernu04_dz_m2700.json` and `matmap_fasernu05_dz_m2700.json` passed stock `FaserActsGeometry/RotatedMaterialMap.py` validation (`pass_mode1 = true`, `max_beam_err_mm = 0.0 mm`).
3. **Upstream C++ Sync**: When `dz_geo = -27.000 mm` is promoted to an official `FaserVersion` tag, update `kCanonicalBeamMm[0]` in `FaserJsonMaterialDecorator.cxx:38-43` (or derive the expected `app = 1` beam coordinate dynamically from `FaserActsTrackingGeometrySvc` / `GeoModel` rather than hard-coding `dz_geo = 0`).

### 5.3 Explicit Survey Information Request to FASERν & CERN BE-GM / Franck Cadoux

An exhaustive search of all available FASER documentation (`04Nov2022_Survey.pdf`, `cad_survey_nov22.txt`, internal notes, EOS `/eos/project-f/faser-commissioning/`, Calypso git history, and published detector papers including `arXiv:2207.11427`) confirms that **no as-installed CERN BE-GM / Leica laser tracker survey coordinates for `EmulsionStationA` (`BoxFront`/`BoxBack`), `CaloNu`, or `VetoNuStationA` relative to `IFT` / `St1–St3` are currently recorded in Calypso or offline repositories**. Even the Nov 4, 2022 survey branch (`2f9f239d`) assumed rigid `-27.772 mm` co-movement with `IFT`.

**Actionable Request**: To make the final upstream GeoModel choice between **Option B** and **Option A / A′** with zero ambiguity, we respectfully request from the **FASERν Emulsion/CaloNu groups and CERN BE-GM / Franck Cadoux**:
1. The as-installed TI12 Leica laser-tracker metrology survey table (EDMS survey report and/or CAD export) in the same global coordinate frame as `04Nov2022_Survey.pdf` (`St0/IFT`, `St1–St3`) giving the global `z` (and transverse `x, y` + tilts) of:
   - **`EmulsionStationA`** (`BoxFront` upstream steel face and `BoxBack` downstream steel face, plus whether the `2023–2026` `730`-film emulsion box hardware remained at the exact `2022` `BoxBack` global `z`),
   - **`CaloNu`** outer frame (`BoxFront`/`BoxBack`) during `2024–2025` `FASERNU-CALONU` operations,
   - **`VetoNuStationA`** (`Plate#0` / `Plate#1` scintillator frame) and the measured physical air gap between `VetoNu` and the upstream TI12 concrete trench wall (`Trench.gdml` `z = -3162.762 mm`).
2. **Decision Criterion Once Survey Coordinates Arrive**:
   - If the physical `Emulsion BoxBack → IFT` gap is `~15–20 mm` (i.e., `Emulsion` and `VetoNu` sit ~`20–27 mm` upstream near the trench wall) → **adopt Option B** (`-27.000 mm` full co-shift; exact `Emulsion/VetoNu` `POSZ` set to the BE-GM values).
   - If the physical `Emulsion BoxBack` sits near `-1930` to `-1935 mm` (closer to nominal, with a tighter `~1–6 mm` physical gap to `IFT`) → **adopt Option A / A′** (applying the exact BE-GM `POSZ` values and correcting the `31984eee` `+4.59 mm` double-counting bug).
   - Meanwhile, **Option B (`G4-4` / `G4-4b` / `G4-5`)** is fully verified overlap-free and ready for immediate offline testing and MC validation.
