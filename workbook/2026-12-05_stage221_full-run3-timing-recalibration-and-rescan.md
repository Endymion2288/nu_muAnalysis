# Stage 221：全量 Run-3 时序重标定、生产晋升、端到端 T1–T6 重扫与本地 Tesla T4 GPU 验证报告

- **日期**：2026-12-05
- **阶段编号**：Stage 221
- **关联前序阶段**：
  - [2026-11-22_stage219_timing-audit-remediation-and-zero-muon-bkg.md](2026-11-22_stage219_timing-audit-remediation-and-zero-muon-bkg.md)（全量 Run-3 Stage 219 冻结基线）
  - [2026-12-05_stage220_timing-quirk-upgrade-and-gpu.md](2026-12-05_stage220_timing-quirk-upgrade-and-gpu.md)（Stage 220 物理/算法升级与 40-run 试点验证）
- **基线提交与改动规模**：基于 Stage 220 主干提交 `96ae183`，共修改 `10` 个受控文件（`+703 / -89` 行，含 `.gitignore` `+8 / -0`、晋升至生产目录的 3 份 Stage 221 标定 JSON 及 E1–E3/E5–E6 最小化脚本/单测更新）并新增 `1` 个只读后处理脚本 [analyze_timing_stage221_extras.py](../AnalysisZipFramework/scripts/analyze_timing_stage221_extras.py)（`2,113` 行），连同本报告与 `145` 份紧凑图表/数据归档共构成 **`157`** 文件的本地 Stage 221 提交；全部冻结契约文件（[TimingBlindingGuard.h](../AnalysisZipFramework/include/TimingBlindingGuard.h)、[timing_blinding_guard.py](../AnalysisZipFramework/scripts/timing_blinding_guard.py)、[timing_bkg_likelihood.py](../AnalysisZipFramework/scripts/timing_bkg_likelihood.py)、全部 5 份 `cuts_timing*.yaml`、[TimingCalibration.h](../AnalysisZipFramework/include/TimingCalibration.h)、[TimingCalibration.cxx](../AnalysisZipFramework/source/TimingCalibration.cxx) 及全部 6 个 `*_scanner.cxx`）均保持 **0 行改动**。
- **核心产物目录**：`workbook/stage221_timing_full_rescan/`（`163` 个文件、总计 `24.61 MiB` / `25,802,675 B`；其中纳入 Git 跟踪的紧凑 JSON/TSV/PNG 共 `145` 个文件、`11.46 MiB` / `12,021,539 B`，由 `.gitignore` 排除 `1` 个 `.root` + `12` 个 F7 `.ubj` + `5` 个 `.npz` 共 `18` 个二进制文件 `13.14 MiB` / `13,781,136 B`；全部临时 EOS 分片 `ntuples/stage221_timing_tmp/` 已清理归零至 **`0 B`**）。
- **盲法、独立预审与计算纪律核验**：
  - 全程严格执行 `TimingBlindingGuard v2.0-stage219-strict`，真实对撞数据 `SR-ZoneB` 保持 **`leaked = 0`**（`T1 Pass-1/2` 盲化跳过 `31,123,302` 条、`T2 data-closure` 盲化排除 `5,037,602` 条、`GPU-02` DCTR 遍历 `36,113,300` 条 `max(pz) = 90.00 GeV`、`T4` 盲化 `60,008,298` 条、`T5` 跳过 `46,050,602` 条、`T6` 跳过 `46,088,616` 条、`G4.3` 三入口等价验证 `Data r14647` `leaked = 0`）；
  - 全程落实**“先独立全源码审查、后编译/执行”**制度，围绕 E1–E6 执行 3 组全新独立 `Neon XHigh` 审查（`audit-s221-core`、`audit-s221-extras`、`audit-s221-e6`），在运行前拦截并根治多起统计/物理/边界缺陷；
  - 全部全量扫描与多核后处理经 HTCondor 提交至 `~/condor/nu_muAnalysis/stage221_timing_full_rescan/`（`bigbird20.cern.ch`，共 `29` 个集群 / `5,775` 个作业，其中 `5,774` 个作业 100% `exit 0`、`1` 个初版 `t3` 作业因上游 EOS 缺失 14 个 HITS run 触发 fail-closed 门禁后由 E6 修复并 100% 重跑通过）；全部本地 `lxplus-gpu` 单核验证与 `Tesla T4` GPU 验证（`GPU-01`/`GPU-02`/`GPU-03`）严守 `OMP_NUM_THREADS=1 --workers 1` 规范。

---

## 1. 阶段目标

Stage 220 在 40-run 试点上证明了 LHC 精确时钟周期（`P0-1`）、后裁剪异常标志（`BUG-1`）、顶置 PMT 空间规范零空间消除（`BUG-3-ROOT`）、14×14 Cholesky 相关弥散与 2D GLS（`BUG-4/5`）、精确溢出安全 EMG 反卷积（`P1-3`）、硬件仿真闭环（`P1-1`）、相位无关非对撞守卫（`BUG-6`）及 `torch.float64` GPU 似然/DCTR/XGBoost 加速的有效性，但生产目录 `AnalysisZipFramework/config/timing_calib/` 仍冻结在 Stage 219 标定表。本阶段（Stage 221）旨在完成**全量 Run-3 生产闭环**：

1. **全量 Run-3（717 个配置 Data runs / 711 个有效 DQ-clean runs、`333.3985 fb^-1` 有效亮度 / `335.9197 fb^-1` 总亮度、`19.64B` 对撞事例 + FLUKA + 69 个 GENIE runs + Cosmic）时序重标定**：补齐 Wave S0 跨 3 个 GENIE 家族的孤立 HITS `VetoNu0/1` 锚定（根治 Stage 220 试点中 `VetoNu` 缺失 HITS 导致的 `+3.5–4.8 ns` 偏移），完成全量 717-run `T1 Pass-1/2`（75%/25% run 级留出审计 + 100% 生产图）与全量 `T2` 零先验单遍共模/EMG 拟合、硬件仿真闭环与本地 `Tesla T4` 10D DCTR 审计。
2. **严格门禁下的生产标定晋升（Promotion Gate `GP`）**：仅当 `G1.1`、`G1.2`、`G2.1`、`G2.2`、`G2.3` 全部量化门禁通过后，将 Stage 221 标定表（`ref_offsets_run3.json`、`tof_maps_run3.json`、`mc_timing_calib.json`）正式晋升至 `AnalysisZipFramework/config/timing_calib/`，同步至 `build_stage220/config/timing_calib/`，并通过全部 6 套单核 C++/Python/盲化/E2E 回归套件。
3. **基于晋升标定表的全量端到端 `T3`、`T4`、`T4_extras`、`T5`、`T6` HTCondor 重扫**：全面量化 Stage 221 标定与物理升级对反散射强子真值解剖（`T3`）、全量 711-run 五分量本底预算与 `BUG-1`/`BUG-6`/`CR-LowPz`/`dchi2_back_cone`/`WP_ZeroMuon`（`T4` + `T4_extras`）、全量冻结工作点与 30-bin 展开/F7 能量 ML（`T5`）以及跨 2022–2026 七时期闭环与 `VetoGm` 审计（`T6`）的真实物理影响；核验在全量 Run-3 上是否满足解除盲化前置门限（若不满足则继续冻结 `S0` 默认与严格盲化）。
4. **本地 `lxplus-gpu` `Tesla T4`（`LCG_109_cuda`）全量统计/ML 核验与三入口数值等价闭环**：在真实 Stage 221 `T4`/`T5` 产物上完成 `GPU-01`（`31/31` CPU 预言机对拍 + `12,000` 个 FP64 Neyman 覆盖率玩具）、`GPU-02`（10D DCTR 闭环）、`GPU-03`（CUDA XGBoost 与 12 个 Stage 221 F7 `.ubj` 模型推理奇偶性）及 `G4.3` 三入口（`analysis` vs `t4_bkg_scanner` vs `t5_scanner`）逐事例数值等价性验证。

---

## 2. 工作内容与代码/审核记录

### 2.1 Stage 221 最小化代码更新（E1–E6）与冻结契约零变动核验

Stage 221 直接复用 Stage 220 经审查构建的 `build_stage220/`（`analysis` 及 `timing_calib`、`mc_timing`、`t4_bkg`、`t5`、`t6` 五个扫描器均与 `96ae183` 逐位一致，零重新编译），仅在 `setup_env.sh --official` 下单核编译了与 `96ae183` 同步的 `build_t3_stage221/t3_genie_hits_scanner`（`40 s`，`--mode self-test` 退出码 `0`），并实施 6 项最小化代码/脚本更新（E1–E6）：

| 编号 | 文件路径与改动规模 | 核心改动内容与工程动因 |
| :---: | :--- | :--- |
| **E1** | [submit_timing_t2_condor.py](../AnalysisZipFramework/submission/submit_timing_t2_condor.py)<br>(`+10 / -1` 行) | 新增 `--no-common-mode` 命令行开关（双重限定于 `mode == "fluka-closure"`，透传至 `mc_timing_scanner --no-common-mode`），使 `S2b fluka-bare` 在单遍零先验扫描下直接给出精确 `period_common_mode` 与无偏 EMG `vetonu_tail_model` 拟合，100% 兼容 Stage 219/220 调用与 `jobs_plan.meta.json`。 |
| **E2** | [test_timing_calibration.py](../AnalysisZipFramework/scripts/test_timing_calibration.py)<br>(`+1 / -1` 行, `L140`) | 将 `sigma_common_ns` 物理区间断言由 `0.25 < ... < 0.36` 放宽为 `0.15 < ... < 0.36`，同时覆盖 Stage 219 标定（`~0.315 ns`）与消除 `BUG-3-ROOT` 后的 Stage 221 标定（`0.2165–0.2233 ns`），仍严拒零值/NaN/超界值。 |
| **E3** | [test_timing_calibration_cpp.cxx](../AnalysisZipFramework/scripts/test_timing_calibration_cpp.cxx)<br>(`+39 / -6` 行) | 在 `testAudit006PeriodsRunsAndMcCommonMode` 中动态读取 `calib.periodCommonMode("2024_preCaloNu" / "2024_postCaloNu")` 并检验精确双时期混合方差 $\text{Var}_{\text{mix}} = \sigma_{\text{ind}}^2 + \mathbb{E}[\sigma^2] + \text{Var}(\mu)$，在本地副本 `calibNoTail` 上关闭 `VetoNuTailModel` 以核验纯高斯分量；在 `testStage220CholeskySmearingAnd2DGls` 中对 `calibCov` 关闭尾模型以保留 `< 3%` 纯高斯 Cholesky 方差检验（独立 `calibTail` Copula 单元测试保持原样）。 |
| **E4** | [analyze_timing_stage221_extras.py](../AnalysisZipFramework/scripts/analyze_timing_stage221_extras.py)<br>(**新增**, `2,113` 行) | 全新只读、多进程可配置（`--workers` 默认 `1` 保障 `lxplus` 安全，Condor 上用 `--workers 8/16` + `forkserver`）、$O(1)$ 内存逐分片归约的 Stage 221 专项审计脚本：子命令 `t2-extras` 输出硬件仿真闭环、`CR-LowPz` 三区间标度、6×6 状态奇偶性与 `Timing` 单端抢救；子命令 `t4-extras` 强制 Data 零泄漏断言并读取 `t4_tail_events`（修正 Stage 220 临时脚本误写 `t4_events` 的缺陷），输出 `BUG-1` 后裁剪恢复、`BUG-6` 相位无关非对撞增益、`CR-LowPz` 三区间平坦度与 `|dt10|<2.5 ns` 存活率、`dchi2_back_cone` vs 点查表对比，以及只读调用冻结 [timing_bkg_likelihood.py](../AnalysisZipFramework/scripts/timing_bkg_likelihood.py) 的 `WP_ZeroMuon` 联合评估。 |
| **E5** | [test_t5_syst_ml_t3.py](../AnalysisZipFramework/scripts/test_t5_syst_ml_t3.py)<br>(`+6 / -1` 行, `L43`) | 支持 `NU_MU_T3_BINARY` 环境变量覆盖 `t3_genie_hits_scanner` 路径（未设置时保持默认 `build/t3_genie_hits_scanner`），便于直接验证 `build_t3_stage221/t3_genie_hits_scanner`。 |
| **E6** | [analyze_t3_backward_hadrons.py](../AnalysisZipFramework/scripts/analyze_t3_backward_hadrons.py) (`+355 / -76` 行)<br>[submit_timing_postproc_condor.py](../AnalysisZipFramework/scripts/submit_timing_postproc_condor.py) (`+12 / -1` 行)<br>[test_t5_syst_ml_t3.py](../AnalysisZipFramework/scripts/test_t5_syst_ml_t3.py) (`+269 / -0` 行，含 E5 合计 `+275 / -1` 行) | 针对上游 EOS 已清除 `14/23` 个 `genie_2022_2023` run 的 `*-HITS.root` 实情：新增独立可测门禁 `audit_hits_run_integrity` 与 `--allow-missing-hits-runs`（默认 `False` 闭故障）/`--min-hits-present-runs`（默认 `50`）；仅当 `n_sr>0 & n_hits==0 & n_vtx==0 & g4_nhits==0` 时识别为 `missing_upstream_hits`，对全部 HITS 存在 run 仍强制单 run `>=99.0%`、汇总 `>=99.9%`、`vtx/hits >= 99.9%` 及严格计数器上界 `0 <= n_vtx <= n_hits <= n_sr`；在 `task1_truth_dissection` 与 `make_figures` 中保持全 69 run PHYS-only 统计不变的同时，将物种/异常/血统分母严格限定于 `hits_present_runs` 以杜绝 `25–33%` 零稀释与虚假 `electronic_noise_no_g4`；在 `submit_timing_postproc_condor.py` 透传 `--t3-allow-missing-hits-runs`，并在 `test_t5_syst_ml_t3.py` 新增全面覆盖 6 大类闭故障与零稀释场景的 `test_06_t3_missing_hits_gate_and_zero_dilution`。 |

**冻结文件零改动核验**：`git diff HEAD` 确认 [TimingBlindingGuard.h](../AnalysisZipFramework/include/TimingBlindingGuard.h)、[timing_blinding_guard.py](../AnalysisZipFramework/scripts/timing_blinding_guard.py)、[timing_bkg_likelihood.py](../AnalysisZipFramework/scripts/timing_bkg_likelihood.py)、全部 5 份 `AnalysisZipFramework/config/cuts_timing*.yaml`、[TimingCalibration.h](../AnalysisZipFramework/include/TimingCalibration.h)、[TimingCalibration.cxx](../AnalysisZipFramework/source/TimingCalibration.cxx)、[Analyis.cxx](../AnalysisZipFramework/source/Analyis.cxx) 与 6 个扫描器 C++ 源码的改动行数严格为 **`0`**。

---

### 2.2 独立预编译/预执行全源码审查记录（3 组独立 `Neon XHigh` 审查）

全部 E1–E6 源码改动均在编译或运行前交由未参与编写的全新独立 `Neon XHigh` 审查者逐行复核，在运行前共拦截并根治 **8 项**真实缺陷：

| 审查任务 | 审查范围 | 首审 -> 终审 | 审查拦截的真实物理 / 统计 / 边界缺陷及闭环修复 |
| :--- | :--- | :---: | :--- |
| **`audit-s221-core`** | E1 / E2 / E3 / E5 | **`PASS`** | 首审 0 缺陷通过：逐行核验 `--no-common-mode` 仅限 `fluka-closure`、C++17 API 与 `TimingCalibration.h` 完全匹配、`Var_mix` 代数公式精确、Stage 219/221 双向兼容及冻结文件 0 diff。 |
| **`audit-s221-extras`** | E4 (`analyze_timing_stage221_extras.py`) | `FAIL -> PASS` | 首审拦截 5 项关键问题并在运行前全部修复：(1) **[严重/物理]** `m_wp_2hit` 含 `r_vn < 120` 导致 `REG_CR_EDGE_VN`（`120 <= r < 180`）被恒等清零、抹杀 `B4` -> 移除冗余 `r_lt120`；(2) **[严重/统计]** 将已施加 `|dt10|<2.5 ns` 的 2-hit 同步尾直方图送入 `B1Input` 会误将 2-hit 概率平方（低估 $10^5$–$10^8\times$）-> 改由未裁剪单层直方图解析计算精确二维重叠因子 `f_dt10_stoch` 乘于 `c_t0`；(3) **[严重/统计]** 禁止跨控制区将未过滤 `CR-LowPz` `B1` 混入已过滤 `CR-Geom` `B3_2hit` 相减，且 `c_t0` 应由 `1.0` 对齐至 `1.25` -> 拆分 `wp_zeromuon_crgeom_b3_plus_b4_b5`、`cr_lowpz_b1_plus_b4_b5_*` 与 `cr_lowpz_direct_2hit_gt3p5_plus_b4_b5_*` 三套正交评估；(4) **[严重/统计]** `z_comb_cone` 与 `sqrt(dchi2_back)` 比较存在非对称正分支选择偏差且缺 `passes_phase_free_guard` -> 强制对称 `(z_pt>0)&(z_cn>0)` 并补齐非对撞 `phasefree_*` 子集；(5) **[工程/盲化]** 规范化 XRootD `/eos/home-x/` -> `/eos/user/x/`、ROOT cycle 去重、直方图盲化审计纳入 `flow=True` 溢出箱并跳过纯死 VetoNu 分片的 `lowpz_hists`。复审 0 缺陷通过。 |
| **`audit-s221-e6`** | E6 (`analyze_t3_backward_hadrons.py`, `submit_timing_postproc_condor.py`, `test_t5_syst_ml_t3.py`) | `FAIL -> PASS` | 首审核验 HITS 零稀释、PHYS-only 完整性、图表标签与 Condor 透传全部通过，同时拦截 3 项边界与测试缺陷：(1) **[严重/崩溃]** `test_06` 夹具缺失 6 个分支键（`vn_t0_mc`、`vn_sigma`、`sigma_t0_down`、`g4_sum_quenched_e_mev`、`g4_t_first`、`g4_lead_prov`）；(2) **[重要/闭故障]** `audit_hits_run_integrity` 对 `n_sr_r == 0` 的 run 会误判为 `present` 垫高门限、缺 `0 <= n_vtx <= n_hits <= n_sr` 上界核验、未拒未知 run 与非 `{0,1}` 哨兵值；(3) **[中等/测试]** 补齐聚合门限失败、单 run `vtx/hits` 失败、所有边界异常及 `hits_present_runs=None` 必然稀释的正对照测试。全部修复后复审 0 缺陷通过。 |

---

### 2.3 生产晋升门禁（Promotion Gate `GP`）6/6 单核回归核验

在 `G1.1`–`G2.3` 全部通过后，将 Stage 221 `ref_offsets_run3.json`（`477,598 B`）、`tof_maps_run3.json`（`482,551 B`）与 `mc_timing_calib.json`（`31,997 B`）正式晋升至 `AnalysisZipFramework/config/timing_calib/`，经 `cmake -S AnalysisZipFramework -B build_stage220` 同步至 `build_stage220/config/timing_calib/`（`diff -q` 零差异），并单核编译 E3 独立测试可执行文件 `build_stage220/test_timing_calibration_cpp`（`g++ -std=c++17 -O2 -Wall -Wextra`，`0` 警告）。在启动 Wave S3 前执行全部 6 套严格单核（`OMP_NUM_THREADS=1`）回归测试：

| 门禁项 | 执行命令 / 测试套件 | 实测关键结果 | 结论 |
| :---: | :--- | :--- | :---: |
| **`GP-a`** | `./build_stage220/test_timing_calibration_cpp` | `sigma(t0): 0.1100 -> 0.2478 ns`, `mu = -0.0231 ns`; 14×14 Cholesky `chi2/ndof = 0.9954`; 硬件仿真 `max\|Δt\| = 1.78×10^-15 ns`; 解析锥形 `max\|Δt_bar\| = 1.21×10^-6 ns`。 | **PASS** |
| **`GP-b`** | `python3 AnalysisZipFramework/scripts/test_timing_calibration.py` | 全套 T1/T2 标定、EMG、SPD 协方差与对抗单测 100% 通过。 | **PASS** |
| **`GP-c`** | `python3 AnalysisZipFramework/scripts/test_timing_blinding_guard.py` | **`36/36` PASS**（`v2.0-stage219-strict`）。 | **PASS** |
| **`GP-d`** | `python3 AnalysisZipFramework/scripts/test_analysis_blinding_e2e.py --build-dir build_stage220` | 覆盖全部 5 份 `cuts_timing*.yaml` + `cuts.yaml` + `p0013` + `--isMC`/`--isAsimov` + `BUG-1` 后裁剪；真实数据 `leaked == 0` 且零差异。 | **PASS** |
| **`GP-e`** | `NU_MU_T3_BINARY=build_t3_stage221/t3_genie_hits_scanner python3 AnalysisZipFramework/scripts/test_t5_syst_ml_t3.py` | 晋升时 **`5/5` OK**（`196.7 s`）；合入 E6 后复测 **`6/6` OK**（`196.6 s`，含 `test_06_t3_missing_hits_gate_and_zero_dilution`）。 | **PASS** |
| **`GP-f`** | `./build_t3_stage221/t3_genie_hits_scanner --mode self-test` (`setup_env.sh --official`) | 自检退出码 **`0`**。 | **PASS** |

---

### 2.4 Wave S0–S4 全量 HTCondor 与本地 `Tesla T4` 执行总账

所有多核 C++ 扫描与 Python 后处理统一路由至空闲生产 schedd **`bigbird20.cern.ch`**，提交目录统一置于 `~/condor/nu_muAnalysis/stage221_timing_full_rescan/`；所有 GPU 验证在本地 `lxplus-gpu` `Tesla T4`（`LCG_109_cuda/x86_64-el9-gcc13-opt/setup.sh`，`PyTorch 2.10.0`，`XGBoost 2.1.3`）上严格单核（`OMP_NUM_THREADS=1 --workers 1`）完成。全阶段共提交 **`29` 个 HTCondor 集群（`5,775` 个作业）**，其中 **`19` 个扫描集群（`5,765` 分片）** 与 **`9` 个生产后处理集群** 共 **`5,774` 个作业全部 `exit 0`**（`0` 挂起、`0` 中止，仅 `3` 次瞬态 worker 重连驱逐被 HTCondor 自动重调度并 `exit 0`）；`1` 个初版 `S3 t3` 后处理作业（`1590613`）按设计闭故障退出并触发 E6 修复后以 `1590623` 100% 通过：

| 波次与步骤 | ClusterID (`bigbird20.cern.ch`) / 执行节点 | 分片 / 作业数 | 扫描数据量 / 范围 | 退出状态 | 执行耗时（分片中位/最大 或 墙钟） | 峰值内存 / 显存 | 核心产物位置 |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| **S0 `vn-calib`** | `1590525` | `1` | 48 PHYS+HITS 文件（6 runs / 3 GENIE 家族） | `1/1 exit 0` | `430.5 s` 墙钟 (`455 s` TE) | `404 MB` RSS (`144 MB` Condor) | `t2/vn_hits_calib.root` |
| **S1a `T1 Pass-1`** | `1590524` | `854` | 717 Data runs (`1,354` 任务, `30.83 TB`) | `854/854 exit 0` | `28 / 71.0 / 220 s` | `1,532.5 / 3,518 MB` | 临时 EOS（已清理） |
| **S1a `t1_pass1_fit`** | `1590532` (16 CPU) | `1` | 854 Pass-1 分片 + `P0-COOL` | `1/1 exit 0` | `34.64 s` 墙钟 (`36 s` TE) | `1,573 MB` (`1,191 MB` RSS) | `t1_pass1_fit/` |
| **S1b `T1 Pass-2`** | `1590540` | `854` | 717 Data runs (`1,354` 任务, `30.83 TB`) | `854/854 exit 0` | `33 / 73.0 / 274 s` | `1,528.0 / 3,043 MB` | 临时 EOS（已清理） |
| **S1b `t1_pass2_fit`** | `1590553` (16 CPU, 48 GB) | `1` | 854 Pass-2 分片（75/25 留出 + 100% 生产） | `1/1 exit 0` | `40:01.15` 墙钟 (`2,402 s` TE) | `41,623 MB` (`47,446 MB` RSS) | `t1_pass2_fit/` |
| **S2a `T2 fluka-s219`** | `1590554` | `60` | 19 FLUKA runs (`1,813` 文件, Stage 219 基线) | `60/60 exit 0` | `7 / 52.0 / 62 s` | `126.0 / 481 MB` | 临时 EOS（已清理） |
| **S2a `T2 mc-scan`** | `1590588` | `87` | 34 MC runs (`2,605` 文件) | `87/87 exit 0` | `5 / 28.0 / 60 s` | `119.0 / 430 MB` | 临时 EOS（已清理） |
| **S2a `T2 data-closure`** | `1590589` | `76` | 60 Data runs (`639` 文件, `--export-dctr-tree`) | `76/76 exit 0` | `6 / 187.5 / 746 s` | `939.0 / 3,134 MB` | 临时 EOS（已清理） |
| **S2b `t2_fit`** | `1590591` (8 CPU) | `1` | 87 `mc-scan` + `vn_hits_calib.root` | `1/1 exit 0` | `36.31 s` 墙钟 (`38 s` TE) | `583 MB` (`781 MB` RSS) | `t2_fit/` |
| **S2b `T2 fluka-bare`** | `1590595` | `60` | 19 FLUKA runs (`--no-common-mode`, E1) | `60/60 exit 0` | `4 / 49.5 / 65 s` | `124.0 / 506 MB` | 临时 EOS（已清理） |
| **S2b `t2_fit_cm_tail`** | `1590598` (8 CPU) | `1` | 单遍零先验共模 + EMG 尾拟合 (`shift=1.55 ns`) | `1/1 exit 0` | `19.49 s` 墙钟 (`22 s` TE) | `241 MB` (`177 MB` RSS) | `t2_fit_cm_tail/` |
| **S2c `T2 fluka-final`** | `1590601` | `60` | 19 FLUKA runs (`--emulate-data-hw --export-dctr-tree`) | `60/60 exit 0` | `7 / 50.0 / 67 s` | `125.5 / 508 MB` | 临时 EOS（已清理） |
| **S2c `t2_closure+extras`** | `1590604` (8 CPU) | `1` | T2 闭环 + `t2-extras`（Data/S219/S221） | `1/1 exit 0` | `29.40 s` 墙钟 (`31 s` TE) | `227 MB` (`188 MB` RSS) | `t2_closure/` |
| **S2c `GPU-02` 10D DCTR** | 本地 `Tesla T4` (`1` CPU + `1` GPU) | `1` | `36.11M` Data + `24.2k` MC（3 变体 × 2 特征集） | `exit 0` | `318.07 s` 墙钟 | `36.68 MB` VRAM | `gpu_dctr/` |
| **S3 `T3` 扫描** | `1590606` | `191` | 69 GENIE runs (`3,297` PHYS 文件, `build_t3_stage221`) | `191/191 exit 0` | `16 / 437.0 / 1,022 s` | `224.0 / 432 MB` | 临时 EOS（已清理） |
| **S3 `T4` data / fluka / genie / cosmic** | `1590607` / `1590608` / `1590609` / `1590610` | `921` / `66` / `32` / `12` (`1,031`) | `10,618` / `1,813` / `546` / `2,217` 文件 | `1,031/1,031 exit 0` | 中位 `235.0` / `35.5` / `6.0` / `14.0 s` | 峰值 `3,667` / `816` / `148` / `67 MB` | 临时 EOS（已清理） |
| **S3 `t3` 后处理（初版 -> E6 重跑）** | `1590613` (`exit 1`) -> `1590623` (16 CPU) | `1` -> `1` | 191 `t3` 分片（`--t3-allow-missing-hits-runs`） | `1/1 exit 0` (`1590623`) | `33.25 s` 墙钟 (`35 s` TE) | `1,002 MB` (`2,444 MB` RSS) | `t3/` |
| **S3 `t4` 后处理** | `1590614` (16 CPU, 24 GB) | `1` | 1,031 `t4` 分片（全量 711 active runs） | `1/1 exit 0` | `22:46.43` 墙钟 (`1,370 s` TE) | `2,425 MB` (`2,059 MB` RSS) | `t4/` |
| **S3 `t4_extras` 后处理** | `1590615` (16 CPU, 24 GB) | `1` | 1,031 `t4` 分片（`analyze_timing_stage221_extras.py`） | `1/1 exit 0` | `1:22.30` 墙钟 (`83 s` TE) | `1,478 MB` | `t4_extras/` |
| **S4 `T5` data / fluka / genie** | `1590616` / `1590617` / `1590618` | `1,138` / `66` / `107` (`1,311`) | `10,618` / `1,813` / `3,297` 文件 | `1,311/1,311 exit 0` | 中位 `172.0` / `43.0` / `19.0 s` | 峰值 `6,442` / `568` / `326 MB` | 临时 EOS（已清理） |
| **S4 `T6` data / fluka / genie** | `1590619` / `1590620` / `1590621` | `1,046` / `65` / `69` (`1,180`) | `10,618` / `1,813` / `3,297` 文件 | `1,180/1,180 exit 0` | 中位 `141.0` / `23.0` / `18.0 s` | 峰值 `5,461` / `573` / `180 MB` | 临时 EOS（已清理） |
| **S4 `t5_t6` 后处理** | `1590625` (16 CPU, 24 GB) | `1` | 1,311 `t5` + 1,180 `t6` 分片（`--ul90-budget 0.50`） | `1/1 exit 0` | `20:37.58` 墙钟 (`1,240 s` TE) | `4,796 MB` (`6,329 MB` RSS) | `t5/`, `t6/` |
| **S4 `GPU-01` 似然与 12k 玩具** | 本地 `Tesla T4` (`1` CPU + `1` GPU) | `1` | 31 verify-cpu 用例 + `6 × 2,000 = 12,000` FP64 玩具 | `exit 0` | `57.30 s` + `3,155.55 s` | `330.2 MB` / `677.3 MB` alloc (`1,758 MB` res) | `gpu_likelihood/` |
| **S4 `GPU-03` CUDA XGBoost** | 本地 `Tesla T4` (`1` CPU + `1` GPU) | `1` | `S3_GBDT` + `F7` 3-seed + `FASER 62f` + 12 个 `.ubj` | `exit 0` | `2.80` / `33.90` / `12.74 s` (GPU) | 单卡 `Tesla T4` | `gpu_xgb/` |
| **S4 `G4.3` 三入口等价性** | 本地单核 (`OMP_NUM_THREADS=1`) | `1` | `Data r14647` + `FLUKA 210020` + `GENIE 200094` | `exit 0` | — | 单核轻量 | `equivalence/` |

代表性核心执行命令归档（均按 `AGENTS.md` 规范执行）：
- **Wave S1 T1 Pass-1/2**：`python3 AnalysisZipFramework/submission/submit_timing_t1_condor.py --mode pass1|pass2 --build-dir build_stage220 --eos-subdir ntuples/stage221_timing_tmp/t1 --condor-base "$HOME/condor/nu_muAnalysis/stage221_timing_full_rescan/s1_t1" --schedd auto --workers 1`（Pass-2 传入 `--ref-offsets .../calib_staging/t1_pass1/ref_offsets_run3.json`）。
- **Wave S2 T2 单遍零先验与闭环**：`submit_timing_t2_condor.py --mode fluka-closure --no-common-mode ...`（`1590595`）与 `--mode fluka-closure --emulate-data-hw --export-dctr-tree ...`（`1590601`）。
- **Wave S3/S4 全量扫描与后处理**：`submit_timing_t3_condor.py --build-dir build_t3_stage221 ...`、`submit_timing_t{4,5,6}_condor.py --mode all --build-dir build_stage220 --calib-dir AnalysisZipFramework/config/timing_calib ...` 与 `submit_timing_postproc_condor.py --stage t3 --t3-allow-missing-hits-runs` / `--stage t4` / `--stage t5_t6 --ul90-budget 0.50`。
- **本地 `Tesla T4` `GPU-01`**：`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 python3 AnalysisZipFramework/scripts/timing_bkg_likelihood_gpu.py --t4-dir workbook/stage221_timing_full_rescan/t4 --device cuda --verify-cpu --toys 2000 --cpu-ref-toys 50 --out-dir workbook/stage221_timing_full_rescan/gpu_likelihood`。

---

## 3. 详细数据与对比验证（`Stage 219 vs Stage 220 Pilot vs Stage 221 Full Run-3`）

### 3.1 Wave S0 `vn-calib`：跨 3 个 GENIE 家族孤立 HITS `VetoNu0/1` 锚定

在 Stage 220 试点中，因未传入 `vn_hits_calib.root`，GENIE `VetoNu0/1` 直接使用受延迟反散射强子污染的 PHYS 波形拟合，导致 `t_mc_ref` 偏移 `+3.5–4.8 ns` 且 `floor_c` 偏高 `23×`。Stage 221 在 Wave S0 专门利用 `build_t3_stage221/t3_genie_hits_scanner --mode vn-calib`（ClusterID `1590525@bigbird20.cern.ch`，墙钟 `430.471 s`，峰值 RSS `403,804 KB`）对称扫描横跨全部 3 个 GENIE 家族的 **`6` 个 run × `8` 文件 = `48` 个 PHYS+HITS 配对文件**（`genie_2022_2023`: `200107, 200108`；`genie_2024_noCaloNu`: `200093, 200164`；`genie_2024_CaloNu`: `200139, 200172` — 因上游 EOS 已清除 `200083` HITS 而改选同家族有效 HITS run `200107/200108`）：

- **实测孤立单击样本量**：`kept_vn0 = 4,518`、`kept_vn1 = 5,407`（两板合计 `9,925` 个孤立 HITS 事例，远超 `>= 2,000/plate` 门限）；
- **产物大小与一致性**：`vn_hits_calib.root`（`482,290 B`，归档于 `workbook/stage221_timing_full_rescan/t2/vn_hits_calib.root`），直接送入 `S2b t2_fit` 实现全部 3 个 GENIE 家族无偏 `VetoNu0/1` 锚定（见 §3.3）。

---

### 3.2 Wave S1 全量 717-Run T1 重标定与 25% 留出闭环

数据来源：[bcid_cool_run_audit_summary.json](stage221_timing_full_rescan/t1_pass1_fit/p0_cool/bcid_cool_run_audit_summary.json)、[closure_acceptance_checks.json](stage221_timing_full_rescan/t1_pass2_fit/closure_holdout25/closure_acceptance_checks.json)、[closure_spatial_flatness_holdout.tsv](stage221_timing_full_rescan/t1_pass2_fit/closure_holdout25/closure_spatial_flatness_holdout.tsv)、[closure_speed_and_cone_summary.tsv](stage221_timing_full_rescan/t1_pass2_fit/closure_holdout25/closure_speed_and_cone_summary.tsv)、[closure_multitrack_pull_summary.tsv](stage221_timing_full_rescan/t1_pass2_fit/closure_holdout25/closure_multitrack_pull_summary.tsv)、[pass2_unwrap_summary_full.tsv](stage221_timing_full_rescan/t1_pass2_fit/pass2_unwrap_summary_full.tsv) 及晋升表 [tof_maps_run3.json](../AnalysisZipFramework/config/timing_calib/tof_maps_run3.json)。

- **全量覆盖与 `P0-COOL` 审计（`S1a t1_pass1_fit`）**：合并 `715/717` 个非空 Data runs（缺失 `2` 个已知空 run `[20009, 20270]`），总扫描 **`19,666,814,300`** 条对撞事例（盲化排除 `31,123,302` 条，单缪子 `2,791,570,137` 条，周期回退 `587` 次）。`P0-COOL` 审计覆盖全部 `715` 个标定 run：`n_missing_cool_bcid_expected = 21`、**`n_missing_cool_bcid_present = 21`、`n_missing_cool_bcid_passing = 0`**（100% 捕获全部 21 个缺失 COOL BCID 2025 runs）；其余 `5` 个 `R_bcid < 0.95` run 为 4 个死 VetoNu HV runs `[20667, 20668, 20675, 20677]`（同时是全部 `4` 个 `|delta_local_minus_bcid| > 0.25 ns` run）与 `1` 个 2026 run `22283`。
- **全量 Pass-2 与 25% Run 级留出闭环（`S1b t1_pass2_fit`）**：累计 **`16,768,147`** 个标定缪子；按 run 分层 75%/25% 划分 **`521` 训练 runs / `173` 未见留出 runs（`4,285,722` 留出事例）**；全 7 时期全部 `76` 条（时期×通道）Pass-2 解卷失败数严格为 **`0`**；生产 JSON 总大小 `ref_offsets_run3.json (477,598 B) + tof_maps_run3.json (482,551 B) = 960,149 B`（留出打包统计 `973,800 B < 2 MB`）。

#### 3.2.1 三阶段核心标定质量对照（`Stage 219 vs Stage 220 40-Run Pilot vs Stage 221 Full 717-Run`）

| 物理观测量（真实对撞数据） | Stage 219 全量基线（存在 `BUG-3-ROOT`） | Stage 220 40-Run 试点（8 留出 runs / `549,594` 事例） | Stage 221 全量 717-Run（173 留出 runs / `4,285,722` 事例） | 改进倍数与验收状态 |
| :--- | :---: | :---: | :---: | :--- |
| **`max \|mu(t0_down)\|`（未见留出集）** | **`-0.1657 ns`**（全 `2022–2024`） | `0.00549 ns` (`-0.00308 .. +0.00549 ns`) | **`0.00377 ns`** (`-0.00187 .. +0.00377 ns`) | 较 Stage 219 压缩 **`44.0×`**（门限 `< 0.015 ns`，**PASS**） |
| **基准缪子 `sigma(t0_down)`（全 7 时期留出）** | `0.3337 ns`（`2024`: `0.3349 ns`） | `0.25962 – 0.28007 ns` | **`0.24982 – 0.27733 ns`**（`T2 CR_Prompt`: **`0.2556 ns`**） | 下游参考分辨实质变窄 **`16.9% – 25.1%`**（主 `CR_Prompt` **`-23.4%`**） |
| **训练集主通道 `max \|LOO mu\|`** | — | `0.01075 ns` | **`0.00884 ns`** | `< 0.03 ns`，**PASS** |
| **留出集全部通道 `max \|mu\|`** | `0.01788 ns` | `0.01547 ns` | **`0.00969 ns`** | `< 0.05 ns`，**PASS** |
| **留出集 `max \|y_slope\|` [ns/mm]** | `~0.0040`（`BUG-3-ROOT`） | `0.000868` | **`0.000143`** | 较试点再压缩 **`6.1×`** |
| **留出集全局 `max P2V` [ns]** | `0.585`（`r14647 PS0`） | `0.34205`（2025/26 钨-硅 PS） | **`0.12727`**（`2026 Preshower3`, `y_slope=-0.000088`） | 较试点再压缩 **`2.69×`**（次高 `2025 PS1 = 0.07750 ns`） |
| **`2024_preCaloNu` `Veto20` / `PS0` / `VetoNu0` P2V [ns]** | `0.493` / `0.585` / `-0.382` 反号 | `0.03232` / `0.05010` / `0.05229` | **`0.01440`** / **`0.01376`** / **`0.02356`** | 较 Stage 219 分别压缩 **`34.2×`** / **`42.5×`** / 符号完全纠正 |
| **单缪子 2D GLS 速度 $\beta$（`Run3_all_cat0`）** | — | `1.00024 ± 0.01522` (`1.20M` 事例) | **`1.00020 ± 0.01491`**（`9,270,384` 事例，`chi2/ndof` 中位 `0.8983`） | 与光速 `1.0000` 精准一致（`2025/26`: `1.00006/1.00006`） |
| **`VetoNu0` 锥形 pull 宽度（`R = 0/15/30/50 mm`）** | — | `0.9985 / 0.9953 / 0.9914 / 0.9860` | **`0.9897 / 0.9885 / 0.9856 / 0.9800`**（`mu = -0.0037..-0.0023`） | 严格稳定在 `[0.98, 1.00]` 理想带内 |

#### 3.2.2 全 7 时期留出 `t0_down`、经验 SPD 协方差与 `Timing01/23` 左右端差 `r_LR` 参数

| 时期 (`period`) | 留出 `n_fid` | `mu(t0_down)` [ns] | `sigma(t0_down)` [ns] | `Veto20` / `PS0` / `VN0` P2V [ns] | 经验 SPD `rho_pl` / `rho_st` / `sig_bd` [ns] | `Timing01` `dt_ref` [ns] / `slope_LR` [ns/mm] | `Timing23` `dt_ref` [ns] / `slope_LR` [ns/mm] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`2022`** | `98,005` | `-0.00044` | `0.24982` | `0.01012` / `0.00866` / `0.02717` | `0.5000` / `0.2354` / `0.040` | `+1.51337` / `+0.013581` | `+0.20072` / `+0.015135` |
| **`2023`** | `134,991` | `+0.00212` | `0.27128` | `0.01102` / `0.01274` / `0.01611` | `0.5000` / `0.2388` / `0.040` | `+1.52148` / `+0.013586` | `+0.20037` / `+0.015119` |
| **`2024_preCaloNu`** | `76,035` | `+0.00377` | `0.26877` | `0.01440` / `0.01376` / `0.02356` | `0.5000` / `0.1710` / `0.040` | `+1.52455` / `+0.013444` | `+0.20285` / `+0.014915` |
| **`2024_CaloNu`** | `75,594` | `-0.00073` | `0.26949` | `0.01061` / `0.00978` / `0.01746` | `0.5000` / `0.1910` / `0.000` | `+1.52469` / `+0.013503` | `+0.19830` / `+0.014920` |
| **`2024_postCaloNu`** | `76,223` | `-0.00072` | `0.26618` | `0.01640` / `0.00911` / `0.03458` | `0.5000` / `0.1791` / `0.040` | `+1.52481` / `+0.013476` | `+0.19924` / `+0.014887` |
| **`2025`** | `76,884` | `+0.00090` | `0.27587` | `0.01952` / `0.05386` / `0.03569` | `0.1791` / `0.1417` / `0.000` | `+1.53368` / `+0.013739` | `+0.19613` / `+0.015127` |
| **`2026`** | `79,216` | `-0.00187` | `0.27733` | `0.01305` / `0.04352` / `0.02578` | `0.1600` / `0.1398` / `0.000` | `+1.59461` / `+0.013643` | `+0.19616` / `+0.015063` |

全 7 时期协方差矩阵均严格正定（SPD，`min_eig = 0.0932..0.1054 > 0`），且 2/3 径迹多径迹 pull 宽度均落入目标带（`multitrack_pull_widths_in_band = true`，例如 2-track `VetoNu0/1` `pull_sigma = 0.9907 / 0.9996`，`Timing01/23 = 0.9760 / 1.0128`，3-track `VetoNu0/1 = 0.9665 / 0.9886`）。

---

### 3.3 Wave S2 全量 T2 MC 标定、零先验 CM+EMG、闭环、硬件仿真器与本地 `Tesla T4` `GPU-02` 10D DCTR

数据来源：[mc_timing_calib.json](../AnalysisZipFramework/config/timing_calib/mc_timing_calib.json)、[t2_acceptance_summary.json](stage221_timing_full_rescan/t2_closure/t2_acceptance_summary.json)、[t2_data_vs_fluka_closure.tsv](stage221_timing_full_rescan/t2_closure/t2_data_vs_fluka_closure.tsv)、[t2_chi2_sf_summary.tsv](stage221_timing_full_rescan/t2_closure/t2_chi2_sf_summary.tsv)、[emu_closure_summary.json](stage221_timing_full_rescan/t2_closure/extras/emu_closure_summary.json)、[timing_pair_rescue_summary.tsv](stage221_timing_full_rescan/t2_closure/extras/timing_pair_rescue_summary.tsv)、[cr_lowpz_vn_joint_counts.tsv](stage221_timing_full_rescan/t2_closure/extras/cr_lowpz_vn_joint_counts.tsv) 与 [dctr_closure_summary.json](stage221_timing_full_rescan/gpu_dctr/dctr_closure_summary.json)。

1. **Gate `G2.1` — 3 GENIE 家族孤立 HITS `VetoNu0/1` 锚定（`S2b t2_fit`）**：合并 `34` MC runs / `679,400` 单缪子 + `9,925` 孤立 HITS 事例，全部 3 个 GENIE 家族彻底杜绝 Stage 220 试点的 `+4 ns` 偏移：
   - `genie_2022_2023`：`VetoNu0` `t_mc_ref = 792.19518 ns, floor_c = 0.02550 ns`；`VetoNu1` `t_mc_ref = 792.19331 ns, floor_c = 0.02020 ns`（`has_power_law = True`）；
   - `genie_2024_noCaloNu`：`VetoNu0` `t_mc_ref = 792.19231 ns, floor_c = 0.02550 ns`；`VetoNu1` `t_mc_ref = 792.19341 ns, floor_c = 0.02020 ns`（`has_power_law = True`）；
   - `genie_2024_CaloNu`：`VetoNu0` `t_mc_ref = 792.19250 ns, floor_c = 0.02550 ns`；`VetoNu1` `t_mc_ref = 792.19732 ns, floor_c = 0.02020 ns`（`has_power_law = True`）。
2. **单遍零先验 `period_common_mode` 与 EMG `vetonu_tail_model`（`S2b t2_fit_cm_tail`）**：
   - `2022 / 2023`：`mu_common = -0.00663 ns`, `sigma_common = 0.21652 ns`；`vetonu_tail_model` (`shift = 1.55 ns`, `copula_rho = 0.0`): `tail_frac = 0.008873 / 0.009526`, `scale = 0.1200 / 0.1200 ns`；
   - `2024_{preCaloNu,CaloNu,postCaloNu}`：`mu_common = -0.01902 ns`, `sigma_common = 0.22325 ns`；`tail_frac = 0.018098 / 0.010779`, `scale = 0.1200 / 0.1492 ns`；
   - `2025 / 2026`（桥接）：`mu_common = -0.01733 ns`, `sigma_common = 0.22273 ns`；`tail_frac = 0.016202 / 0.010600`, `scale = 0.1200 / 0.1344 ns`。
3. **Gate `G2.2` — 全量 T2 Data vs FLUKA 闭环、硬件仿真器与单端饱和抢救（`S2c t2_closure + t2-extras`，60 Data runs / `5,037,602` 盲化排除 / `19` FLUKA runs，`blinding_leaked_data = 0`）**：

| 闭环指标 | Stage 220 40-Run Pilot (v2) | Stage 221 Full Run-3 (`t2_closure`) | 验收门限与物理含义 |
| :--- | :---: | :---: | :--- |
| **`t0_down` 宽度相对差（`Run3_2022_2024_all` `CR_Prompt`）** | `0.91%` | **`0.29%`**（Data `0.2556 ns` vs FLUKA `0.2549 ns`；`2022–23`: `-0.47%`，`2024`: `-0.15%`） | `< 5%` **PASS**（几乎精确闭合） |
| **`max_dt01_width_rel_diff_pct`（`VetoNu0/1` `CR_Prompt`）** | `5.48%`（试点涨落略超） | **`4.06%`**（全 `2022–24`: `VetoNu0 +2.50%`, `VetoNu1 +2.00%`；`CR_Geom`: `-2.42% / -1.30%`） | `< 5%` **PASS**（全量标定彻底消除试点涨落） |
| **`SF(chi2_down < 3.0)`（`CR_Prompt` / `All1Trk` / `ShowerSB`）** | `0.99781` / `0.99777` / — | **`0.99973 ± 0.00039`** / **`0.99946 ± 0.00035`** / **`1.00893 ± 0.00094`** | 与 `1.000` 偏差仅 **`-0.027%`**，Cholesky 相关弥散近乎完美闭合 |
| **硬件仿真器闭环（`fluka_stage221`, `n_direct=382,898`, `2.96M` 通道对）** | — | **`emu_both_pass = 99.910%`** (`emu - direct = -0.0465%`)；`zoneb_mean = +0.035 ps`, **`zoneb_rms = 2.82 ps`** (`n=13,162`)；`t0_down_rms = 2.83 ps` (`n=381,197`) | 证明 MC 经由完整 Data `calibrateDataEvent()` 硬件解卷状态机无偏闭合至 `~3 ps` |
| **`Timing01/23` 单端饱和抢救（`P1-4`）** | — | 60 Data runs 抢救 **`7,449` (T01, `0.0061%`) + `16,774` (T23, `0.0161%`)**；FLUKA 抢救 `40 + 44`（Stage 219 为 `0 + 0`） | 无损恢复单端溢出事例并保持 Data/MC 同率 |
| **`CR-LowPz` `VetoNu` 正尾 `p(dt > 1.5 ns)`（`n_both = 35.77M` Data / `24,089` MC）** | — | Data **`1.818% / 1.700%`**（联合 `0.0429%`）<br>Stage 219 MC `1.067% / 1.158%`（联合 `0.0332%`）<br>Stage 221 MC **`2.096% / 1.777%`**（联合 `0.0498%`） | Stage 221 EMG 尾模型准确恢复纯缪子 `>1.5 ns` 尾率 |

4. **Gate `G2.3` — 本地 `Tesla T4` `GPU-02` 10D DCTR 多维无分箱闭环审计（`318.07 s` 墙钟，峰值显存 `36.68 MB`）**：
   - **前置全量盲化审计**：遍历全部 `76/76` 非空数据分片 **`36,113,300`** 条 `dctr_tree` 行（`skipped_empty_shards = 0`，`max(pz) = 90.0000 GeV`，`n_data_pz_gt_90 = 0`，**`leaked = 0`**），平衡子采样 `200,000` Data vs `24,211–24,234` MC，5 折 `StratifiedGroupKFold(run)`（`60` Data runs / `19` FLUKA runs）。

| MC 模型变体 | 特征集合 | MLP OOF AUC（较 S219 ΔAUC） | MLP 权重 ESS 占比 | XGBoost OOF AUC（较 S219 ΔAUC） | XGB 权重 ESS 占比 | Top-3 置换特征重要性（MLP $\Delta\text{AUC}$） |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Stage 219 基线 MC** | `timing_only_6d` | `0.6633` | `53.94%` | `0.6699` | `56.02%` | **`t0_down (+0.1047)`**, `chi2_ndof (+0.0319)`, `split_dt (+0.0188)` |
| **Stage 221 Cholesky+EMG MC** | `timing_only_6d` | **`0.5575`** (**`-0.1058`**) | **`75.83%`** | **`0.5625`** (**`-0.1074`**) | **`70.77%`** | `chi2_ndof (+0.0322)`, `split_dt (+0.0147)`, `vn1_dt (+0.0120)`（**`t0_down = +0.0022` 归零！**） |
| **Stage 221 HW-Emulated MC** | `timing_only_6d` | **`0.5614`** (**`-0.1019`**) | **`77.03%`** | **`0.5670`** (**`-0.1029`**) | **`69.92%`** | `chi2_ndof (+0.0368)`, `split_dt (+0.0158)`, `vn1_dt (+0.0100)`（`t0_down = +0.0029`） |
| **Stage 219 基线 MC** | `full_10d` | `0.6649` | `37.58%` | `0.7016` | `20.46%` | **`t0_down (+0.0938)`**, `chi2_ndof (+0.0268)`, `vn1_dt (+0.0147)` |
| **Stage 221 Cholesky+EMG MC** | `full_10d` | **`0.5744`** (**`-0.0905`**) | **`48.90%`** | **`0.6225`** (**`-0.0791`**) | **`22.50%`** | `chi2_ndof (+0.0242)`, `pz (+0.0148)`, `q_vn1 (+0.0125)`（**`t0_down = -0.0008` 彻底归零！**） |
| **Stage 221 HW-Emulated MC** | `full_10d` | **`0.5783`** (**`-0.0866`**) | **`41.97%`** | **`0.6251`** (**`-0.0765`**) | **`21.01%`** | `chi2_ndof (+0.0268)`, `pz (+0.0185)`, `vn1_dt (+0.0146)`（`t0_down = +0.0021`） |

较 Stage 220 40-run 试点（`timing_only_6d` MLP AUC `0.5726` / ESS `52.2%`），Stage 221 全量 717-run 标定进一步将纯时序 6D AUC 压低至 **`0.5575`** 并把有效样本量占比（ESS）大幅推升至 **`75.83%`**（HW-Emulated 更达 **`77.03%`**），且 **`t0_down` 的置换重要性在 6D 与 10D 中彻底消失（`<= 0.0029`）**。

---

### 3.4 生产晋升门禁（`GP`）与 `G4.3` 三入口数值等价性核验

数据来源：[three_entry_equivalence.json](stage221_timing_full_rescan/equivalence/three_entry_equivalence.json) 与 [three_entry_equivalence.tsv](stage221_timing_full_rescan/equivalence/three_entry_equivalence.tsv)。

使用晋升后的 `AnalysisZipFramework/config/timing_calib/`，在单核模式下对 3 个独立生产入口（`build_stage220/analysis`、`build_stage220/t4_bkg_scanner`、`build_stage220/t5_scanner`）在 3 类代表性样本（`Data r14647` 500k 切片 `CR_Geom`、`FLUKA 210020` 5 文件、`GENIE 200094`）上逐事例交叉核验 **`3,405` 对匹配事例**（`9` 组 `(sample, pair)`，`min_pair_matches = 8`）：

- **严格零盲化泄漏**：`Data r14647` 中 `analysis_sr_zoneb_leaked = 0`、`analysis_allow_sr_zoneb_true = 0`（覆盖 SR 与 `22,419` 个非盲化 `CR_Geom` 事例）、`t4_data_leaked = 0`、`t5_data_leaked = 0`。
- **全量数值等价性**：
  - `t4_bkg_scanner` vs `t5_scanner`：全部 3 类样本所有观测量（`t0_down`、`vn0_dt`、`vn1_dt`、`delta_chi2_back`）最大绝对差严格为 **`0.0`**；
  - `analysis`（`float64` 分支）vs `t4/t5_scanner`（`float32` 分支）：全部 3,405 对事例全局时间差 **`max |Δt| = 7.585×10^-6 ns`**（`Data`: `2.131×10^-7 ns`、`FLUKA`: `2.011×10^-7 ns`、`GENIE`: `7.585×10^-6 ns`），全部 `float64 -> float32` 转换后差值 **`max_f32_cast_diff_time_ns = 0.0`** 且 **`max_f32_cast_diff_delta_chi2_back = 0.0`**，`delta_chi2_back` 最大相对差仅 **`5.607×10^-8`**（仅 2 个大 $\Delta\chi^2$ GENIE 事例 `ev=5040` 在 `15244.857` 处差 `2.786×10^-4`、`ev=3831` 在 `2110.129` 处差 `1.108×10^-4`，均为标准 IEEE-754 单精度尾数截断，转 `float32` 后严格为 `0.0`）。

---

### 3.5 Wave S3 `T3` 反散射强子真值解剖（含 14-Run 上游 EOS HITS 缺失审计与 E6 零稀释验证）

数据来源：[t3_summary.json](stage221_timing_full_rescan/t3/t3_summary.json)、[t3_h5_model_spread.tsv](stage221_timing_full_rescan/t3/t3_h5_model_spread.tsv)、[t3_calonu_geometry_shift.tsv](stage221_timing_full_rescan/t3/t3_calonu_geometry_shift.tsv) 与 [t3_5models_acceptance.tsv](stage221_timing_full_rescan/t3/t3_5models_acceptance.tsv)。

1. **上游 EOS HITS 完整性审计与 E6 零稀释闭环**：
   - 全量 `69/69` 个 GENIE runs 共计 `total_gen_events = 32,656,934`、`total_fid_pz100 = 3,272,104`、`total_kin_sr = 991,251`。
   - **显式记录上游 EOS 缺失边界**：`14/23` 个 `genie_2022_2023` runs（`[200080, 200081, 200082, 200083, 200084, 200085, 200086, 200087, 200088, 200089, 200090, 200104, 200105, 200106]`，对应 `total_kin_sr_missing_hits = 247,944`）在 `/eos/experiment/fasernu-data0` 上于 2026-11-27 被上游清除 `*-HITS.root`（0 文件），导致初版 `S3 t3` 后处理（`1590613`）按设计闭故障拦截（`0.749795 < 0.999`）。
   - 经独立审查合入 **E6** 后重新运行（`1590623`，`33.25 s` 墙钟）：全部 **`55/69` 个 HITS 存在 runs**（`total_kin_sr_hits_present = 743,307`）实测 **`hits_match_fraction_present_runs = 743,235 / 743,307 = 99.9903%`**、`hits_vtx_given_matched_fraction = 100.000%`（`53/55` runs 为 `100.000%`，`200098` 为 `99.9843%`，单 run 最低为 `200092 = 99.7581% >= 99.0%`）；同时所有 HITS 物种/异常/血统分母被严格限定在 HITS 存在 runs 上，**零稀释**（标称范围内 **`electronic_noise_no_g4 = 0`**、**`unexplained = 0`**、**`zero_hit_events = 0 / 7,950`**），而 PHYS-only 运动学/Zone-B 抢救/5-G4/CaloNu 统计完整保留全部 `69/69` runs。
2. **Zone-B 反散射强子抢救、组分与血统解剖（标称 `FTFP_BERT` & 全 69 runs）**：
   - **标称 `FTFP_BERT`**（`30 ab^-1` PHYS / `20 ab^-1` HITS-present，含 6 个 HITS-present runs `[200093, 200094, 200100, 200139, 200140, 200146]` 与 3 个缺失 HITS runs `[200082, 200083, 200089]`）：`n_kin_sr = 123,932`（`73,318` HITS-present）、`n_zoneA_s0 = 110,295`、`n_zoneB = 13,637`（占比 `11.00%`；`7,950` HITS-present；拓扑 `both=6,527`, `vn1_only=4,173`, `vn0_only=2,937`）；**`S1` 抢救 `9,064`（`66.47%` of Zone-B，Stage 219 为 `9,053` / `66.39%`）**、**`S2` 抢救 `9,128`（`66.94%`，Stage 219 为 `9,117` / `66.85%`）**；`t0_down_winner = TimingGeom`。
   - **全 69 runs**：`n_kin_sr = 991,251`、`n_zoneA_s0 = 876,666`、`n_zoneB = 114,585`（`11.56%`；`86,012` HITS-present）；**`S1` 抢救 `76,333`（`66.62%`）**、**`S2` 抢救 `77,037`（`67.23%`）**；`electronic_noise_no_g4 = 3`、`unexplained = 0`、`zero_hit_events = 9 / 86,012`。
   - **HITS 粒子组分（标称 HITS-present `n = 7,950`）**：`n_recoil_nuc = 49.52%`（`3,937`, `dt_med = 7.04 ns`）、`unm_high_dEdx = 21.40%`（`1,701`, `9.21 ns`）、`gamma_to_e = 10.73%`（`853`, `8.02 ns`）、`proton = 7.41%`（`589`, `6.97 ns`）、`unm_low_dEdx = 5.69%`（`452`, `9.92 ns`）、`other = 3.30%`、`pi+- = 1.14%`、`e_cascade = 0.79%`、`K+- = 0.03%`。
   - **能量沉积血统来源（标称 `zoneB_active` `n = 7,950`, `1,145,447` hits, `165.84 GeV`）**：`linked = 3.79%`、`inferred = 79.78%`、`unmatched = 16.43%`（`noncausal_hits = 0`）；中子反冲能损边界：直接链接下界 `0.79%`、链接+推断启发式 `47.09%`、高 dE/dx 上界 `60.72%`、全未匹配上界 `63.52%`（全 69 run `86,012` 事例分别为 `0.83% / 46.75% / 56.97% / 59.44%`）。
3. **5-G4 强子模型散布与 `CaloNu` 几何漂移**：
   - **全 Run-3 匹配几何 5-G4 模型散布（`Run3_MatchedGeom_Combined_335.92fb`）**：`S0_red30` 相对包络 `1.67%`（RMS `0.60%`；条件 VetoNu 包络 `2.00%`），引入时序抢救后 **`S1_timing` 降至 `0.74%`（RMS `0.28%`，条件 VetoNu `1.12%`）**、**`S2_pull_chi2` 降至 `0.69%`（RMS `0.26%`，条件 VetoNu `1.07%`）**；在 `2022_2023_matched_5models` 上同样由 `S0_red30` `1.99%`（RMS `0.71%`）骤降至 `S1_timing` **`1.11%`** / `S2_pull_chi2` **`1.06%`**，验证了反散射强子抢救可显著压低 Geant4 反照率建模系统误差。
   - **`CaloNu` 几何漂移（`s0015` vs `master_dev` 4 模型均值）**：`S0_red30` 效率漂移 `+0.43% ± 0.80%`（条件 VetoNu `+4.19% ± 0.30%`），`S1_timing` 为 `-2.93% ± 0.72%`（条件 VetoNu 压低至 **`+0.70% ± 0.16%`**），`S2_pull_chi2` 为 `-3.10% ± 0.72%`（条件 VetoNu **`+0.52% ± 0.15%`**）。

---

### 3.6 Wave S3 `T4` 与 `T4_extras` 全量 711-Run 本底审计

数据来源：[t4_summary.json](stage221_timing_full_rescan/t4/t4_summary.json)、[t4_background_budget_scan.tsv](stage221_timing_full_rescan/t4/t4_background_budget_scan.tsv)、[t4_extras_summary.json](stage221_timing_full_rescan/t4_extras/t4_extras_summary.json)、[t4_bug1_posttrim_recovery.tsv](stage221_timing_full_rescan/t4_extras/t4_bug1_posttrim_recovery.tsv)、[t4_bug6_phasefree_cosmic.tsv](stage221_timing_full_rescan/t4_extras/t4_bug6_phasefree_cosmic.tsv)、[t4_cr_lowpz_scaling.tsv](stage221_timing_full_rescan/t4_extras/t4_cr_lowpz_scaling.tsv)、[t4_cone_vs_point_summary.tsv](stage221_timing_full_rescan/t4_extras/t4_cone_vs_point_summary.tsv)、[t4_station_status_parity.tsv](stage221_timing_full_rescan/t4_extras/t4_station_status_parity.tsv) 与 [t4_cr_lowpz_wp_zeromuon.json](stage221_timing_full_rescan/t4_extras/t4_cr_lowpz_wp_zeromuon.json)。

全量覆盖 **`711` 个有效 Data runs**（排除 4 个死 VetoNu HV runs `[20667, 20668, 20675, 20677]`，`L_active = 333.3985 fb^-1` / `L_total = 335.9197 fb^-1`），扫描 **`19,643,479,827`** 个对撞事例（`CR-Geom = 606,293,131`），盲化拦截 **`60,008,298`** 个 `SR-ZoneB` 事例（Stage 219 为 `59,296,740`），**`blinding_leaked_data = 0`**。

#### 3.6.1 Stage 219 vs Stage 221 全量 Run-3 关键本底基准对照

| 本底基准工作点（全量 `711` active runs） | Stage 219 `S_rec` | Stage 221 `S_rec` | Stage 219 `B_tot ± err` | Stage 221 `B_tot ± err`（变化率） | Stage 219 `B_tot_UL90` | Stage 221 `B_tot_UL90`（变化率） | Stage 221 分量 `UL90`（`B1 / B2 / B3_1h / B3_2h / B4 / B5`） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`S1_unfiltered_allQ_2p2_3p0_w19p5`** | `122.87` | `122.73` | `19,791.8 ± 2,581.9` | **`18,159.8 ± 2,058.2`** (`-8.2%`) | `23,332.6` | **`20,852.9`** (`-10.6%`) | `7,332 / 0.001 / 13.09 / 16,620 / 4.578 / 0.084` |
| **`S1_mip_clean_2p5_3p0_w12_Qlt200`** | `67.97` | `68.04` | `975.73 ± 300.99` | **`598.98 ± 182.69`** (**`-38.6%`**) | `1,374.14` | **`843.44`** (**`-38.6%`**) | `843.4 / 0.001 / 13.47 / 213.6 / 4.578 / 0.067` |
| **`S1_mip_tight_3p0_3p0_w12_Qlt180`** | `65.97` | `66.04` | `34.69 ± 11.32` | **`24.19 ± 10.36`** (**`-30.3%`**) | `49.95` | **`38.75`** (**`-22.4%`**) | `17.78 / 0.001 / 13.47 / 25.07 / 4.578 / 0.067` |
| **`S1_1hit_only_3p0_w12`** | `57.84` | `57.87` | `0.0004 ± 6.78` | `0.0004 ± 7.62` | `12.58` | `13.47` (`+7.1%`) | `0 / 0.001 / 13.47 / 0 / 4.578 / 0.067` |
| **`S2_mip_dc25_z3_z6_Qlt200`** | `72.49` | `72.59` | `108,845 ± 33,553` | **`73,699 ± 22,557`** (**`-32.3%`**) | `152,836` | **`103,493`** (**`-32.3%`**) | `103,493 / 0.148 / 54.89 / 3,366 / 6.943 / 0.064` |
| **`zero_muon_frontier` (`red30_2hit_only_t4_Q150_w10`)** | `4.63` | `4.74` | `0.0033 ± 3.57` | **`0.0022 ± 4.43`** (`-33.3%`) | `4.598` | `5.620` (`CLs=6.861`) | `0.0036 / 0 / 0 / 5.472 / 4.578 / 0.062`（`meets_budget=False`） |

**核心物理观察**：在信号抢救产额 `S_rec` 保持基本恒定（`-0.1%` 至 `+2.4%`）的同时，由 `B1` 随机时序尾主导的基准工作点本底显著下降 **`-22.4%` 至 `-38.6%`**，直接归功于 `BUG-3-ROOT` 消除 `0.50 ns` 空间波纹使 `sigma(t0_down)` 变窄 `~23%` 从而锐化了下游时间锚定。

#### 3.6.2 `T4_extras` 五项 Stage 221 专项全量 Run-3 物理审计

1. **`BUG-1` 后裁剪解卷异常恢复（全 711 active runs）**：
   - 全 Run-3 合计：裁剪前 `1,251,814` -> 裁剪后 `1,007,582`，**净恢复 `+244,232` 条（`19.51%`）**；
   - 分时期呈现极其清晰的硬件物理图像：单板主导的 2022–2024 年恢复率高达 **`73.25% – 84.72%`**（`2022`: `84.72%` / `+12,398`、`2023`: `81.61%` / `+9,223`、`2024_pre`: `73.25%` / `+28,737`、`2024_CaloNu`: `73.88%` / `+52,786`、`2024_post`: `78.11%` / `+9,183`）；`2025` 年为 `+21.06%`（`+182,926`）；而在双数字化仪配置更易发生同板相干跳变的 **`2026` 年为 `-21.74%`**（`234,682 -> 285,703`，净增 `51,021` 条拦截），精确反映了 `BUG-1` 新增的“同板 $\ge 2$ 通道同号 $\pm 16\text{ ns}$ 相干偏移捕获”在 2026 年 Digitizer-2 故障上有效发挥了安全拦截作用；FLUKA/GENIE/Cosmic 异常数均为 `0`。
2. **`BUG-6` 相位无关非对撞宇宙线与 Beam-1 守卫**：
   - **`Data_NonColl_B1`**（Beam-1 孤立束团，`n_downtrk = 72,892`）：名义 `43,612` -> 相位无关 **`70,312`**，实现 **`1.6122×` 有效统计增益**（精确复现并超越 Stage 220 试点的 `1.592×`）；
   - **`Data_NonColl_Unpaired`**：`19,383 -> 19,790`（`1.0210×`）；**`Data_NonColl_Empty`**：`8,239,197 -> 8,253,276`（`1.0017×`，Zone-B 延迟 `484 -> 489` / `1.0103×`）；**`Cosmic_2024_cos`**（`269` 个非对撞宇宙线 run）：`n_downtrk = 0`（宇宙线不满足高能水平 20 GeV 径迹选择）。
3. **非盲化 `CR-LowPz`（$25 \le p_z < 90\text{ GeV}$）三动量区间平坦度与 `|dt10| < 2.5 ns` 甄别力（`n_downok = 278,620,740` Data、`212,043,955` 2-hit 瞬发）**：

| `CR-LowPz` 动量区间 [GeV] | `n_downok` (Data) | `rate(dt > 1.5 ns)` [%] | `rate(dt > 3.5 ns)` [%] (`n`) | `rate(dt > 3.5 & \|dt10\| < 2.5)` [%] (`n`) | **`\|dt10\| < 2.5 ns` 存活率（CP90）** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`25 – 45`** | `113,677,509` | `0.04185 ± 0.00019` | `0.00111 ± 0.00003` (`1,261`) | `0.00094 ± 0.00003` (`1,074`) | **`85.17%`** (`[83.42%, 86.79%]`) |
| **`45 – 68`** | `97,478,060` | `0.04134 ± 0.00021` | `0.00108 ± 0.00003` (`1,057`) | `0.00091 ± 0.00003` (`889`) | **`84.11%`** (`[82.14%, 85.93%]`) |
| **`68 – 90`** | `67,465,171` | `0.04155 ± 0.00025` | `0.00110 ± 0.00004` (`739`) | `0.00091 ± 0.00004` (`611`) | **`82.68%`** (`[80.23%, 84.94%]`) |
| **全区间 (`all`) & 平坦度检验** | **`278,620,740`** | **`0.04160 ± 0.00012`**<br>(`chi2/ndof = 1.70`, `sig_ln_pz = 0.024`) | **`0.00110 ± 0.00002`** (`3,057`)<br>(**`chi2/ndof = 0.15`**, `sig_ln_pz = 0.095`) | **`0.00092 ± 0.00002`** (`2,574`)<br>(`chi2/ndof = 0.46`, `sig_ln_pz = 0.132`) | **`84.20%`** (`[83.07%, 85.28%]`)<br>**对比 GENIE 信号存活率仅 `53.15%`！** |

   *(注：单层 `[4.0, 18.0) ns` 尾率在 25–90 GeV 呈显著正动量斜率 `7.54 -> 8.82 -> 10.03 × 10^-6`、`chi2/ndof = 30.63`、`sig_ln_pz = 0.548`，反映随动量增长的轫致辐射/簇射单层延迟，而双层同时 `dt > 3.5 ns` 尾率则高度平坦；此外在 `t4_station_status_parity.tsv` 中，`Secondary (bit 1)` 在全量 711-run 无偏 `CR-LowPz`（`572.5M` VetoNu 通道次）与 `KIN_SR` 中占比仍严格为 **`0.0000%`**。)*

4. **`t4_tail_events` 解析锥形 `dchi2_back_cone`（$R = 30\text{ mm}$）vs 点查表 `dchi2_back`**：
   - 在全部样本上高度稳健（`median_ratio_cone_over_point_gt9 = 0.9700 – 0.9905`）：
     - **`GENIE_KIN_SR_Signal`** (`clean_all`, `n = 16,153`)：`dchi2 > 25` 点查 `15,407` vs 锥形 `15,397`，**信号保留率 `99.94%`**（`median ratio = 0.9882`）；
     - **`Data_CR_Geom`** (`clean_delayed_gt1p5`, `n = 19,135,654`)：`dchi2 > 25` 点查 `79,943` vs 锥形 `77,924`（条件保留率 `96.89%`，净计数压制 `2.53%`）；
     - **`Data_NonColl`** (`phasefree_delayed_gt1p5`, `n = 269,303`)：`dchi2 > 25` 点查 `920` vs 锥形 `898`（条件保留率 `96.63%`，净计数压制 `2.39%`）。
5. **`WP_ZeroMuon` 全系本底评估（`t4_cr_lowpz_wp_zeromuon.json`，GENIE 预期信号 `4.74` 事例 / 加 `|dt10|<2.5 ns` 后 `2.52` 事例）**：
   - **`wp_zeromuon_crgeom_b3_plus_b4_b5`**（零交叉相减 `CR-Geom` `B3_2hit + B4 + B5`）：`B_tot = 0.000`，**`B_tot_UL90 = 5.622`**（`UL95 = 7.359`, `CLs90 = 6.861`; `B3_2h_UL90 = 5.477`, `B4_UL90 = 4.578`, `B5_UL90 = 0.062`，主导项 `B3_2hit`）；
   - **`cr_lowpz_b1_plus_b4_b5`**（未过滤 `w<19.5, allQ` 随机不相关下界 `B1 + B4 + B5`，`c_t0 = 1.25`）：`B1 = 0.108`（`B1_UL90 = 0.157` 名义 / `0.438` 含 $p_z$ 系统误差），总 **`UL90 = 4.686`**（主导项 `B4 = 4.578`）；施加 `|dt10| < 2.5 ns`（精确 2D 重叠 `0.5808`）后 `B1 = 0.063`（`B1_UL90 = 0.091 / 0.254`），总 `UL90 = 4.641`；
   - **`cr_lowpz_direct_2hit_gt3p5_plus_b4_b5`**（保守未过滤 `w<19.5, allQ` `CR-LowPz` 直接 2-hit 上包络）：`B_tot = 9,834`（`UL90 = 11,957` 名义 / `41,143` 含 $p_z$ 系统误差；加 `|dt10|<2.5 ns` 后 `B_tot = 8,281`, `UL90 = 10,738`），直观印证了 `w<10 ns` 与 `Q<150 pC` MIP 过滤对压制相关簇射本底的决定性作用。

---

### 3.7 Wave S4 `T5` 与 `T6` 全量 Run-3 冻结工作点、能量 ML 与跨时期闭环

数据来源：[t5_summary.json](stage221_timing_full_rescan/t5/t5_summary.json)、[frozen_working_points.tsv](stage221_timing_full_rescan/t5/frozen_working_points.tsv)、[energy_ml_f7_ablation.tsv](stage221_timing_full_rescan/t5/energy_ml_f7_ablation.tsv)、[paired_bootstrap_and_toys.json](stage221_timing_full_rescan/t5/paired_bootstrap_and_toys.json)、[t6_summary.json](stage221_timing_full_rescan/t6/t6_summary.json)、[period_stability_summary.tsv](stage221_timing_full_rescan/t6/period_stability_summary.tsv)、[preshower23_t0down_gain.tsv](stage221_timing_full_rescan/t6/preshower23_t0down_gain.tsv) 与 [vetogm_geometry_and_b4_crosscheck.tsv](stage221_timing_full_rescan/t6/vetogm_geometry_and_b4_crosscheck.tsv)。

#### 3.7.1 全量 `T5` 冻结工作点对照（`Stage 219 vs Stage 221`、`711` active runs、`46,050,602` 盲化跳过、`leaked = 0`）

| 冻结工作点 | Stage 221 `S_tot` (`S_rec`, 相对 `S0` 增益) | Stage 219 `B_c` | Stage 221 `B_c`（变化率） | Stage 219 -> Stage 221 `B_UL90` (`UL95`) | `B_tot_zero_genie_UL90` | 30-bin 展开总截面误差 `rel_xsec` | 30-bin SPD `min_eig` (`cond_full`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`S0`（冻结默认）** | `1,317.74` (`0.00`, `+0.00%`) | `0.0000` | `0.0000` | `0.000 -> 0.000` (`0.000`) | `0.000` | `6.242%` | `1.552×10^-2` (`84.01`) |
| **`WP_Primary`** (`S1_t2_3.5_t1_4.0_Q180_w10_tm18`) | `1,377.34` (**`59.60`**, `+4.52%`) | `0.2725` | **`0.1582`** (**`-41.9%`**) | `9.920 -> 9.946` (`14.259`) | `71.271` | `6.247%` | `1.470×10^-2` (`88.39`) |
| **`WP_Strict`** (`S1_t2_3.5_t1_4.0_Q150_w10_tm16`) | `1,371.07` (`53.33`, `+4.05%`) | `0.2545` | **`0.1418`** (**`-44.3%`**) | `10.761 -> 10.792` (`15.162`) | `67.951` | `6.255%` | `1.479×10^-2` (`87.86`) |
| **`WP_S2`** (`S2_dc25_z2_5.5_z1_6.0_Q150_w12`) | `1,374.69` (`56.95`, `+4.32%`) | `0.9945` | `0.9690` (`-2.6%`) | `9.799 -> 9.807` (`14.046`) | `72.591` | `6.310%` | `1.475×10^-2` (`125.19`) |
| **`S3_GBDT`**（嵌套 5×4 CV, `thr=0.999847`） | `1,387.80` (`70.06`, `+5.32%`) | `0.9499` | `3.8426` (`B3_2h`) | `29.691 -> 28.968` (`37.175`) | `79.815` | `6.801%` | `1.464×10^-2` (`390.47`) |

- **关键冻结门禁结论**：`s1_frontier_meets_budget = False`（`ul90_budget = 0.50`），瓶颈仍严格锁定在 **`B3_1hit`**（`WP_Primary` 有效活跃亮度缩放后 `B_UL90_active = 9.871`，Phase-1 10% 投影为 `0.987`）；因此 **`S0` 保持默认冻结，真实数据 `SR-ZoneB` 严禁解除盲化**。
- **S3 嵌套交叉验证与 30-bin 覆盖率**：`S3_GBDT` 延迟支撑 `AUC = 0.999909`（LogReg `0.999858`，全 Zone-B `0.999941`），`matched G4 spread = 1.63%`，`n_prompt_leak = 0`；全部 5 个 30-bin 协方差矩阵满秩严格 SPD（`rank = 30`, `min_eig = 1.464×10^-2 .. 1.552×10^-2`）；300 次配对自助法给出 $\Delta S = 59.59 \pm 0.98$（95% CI `[57.58, 61.51]`），400 次展开玩具覆盖率 `tot_yield_cov68 = 69.75%`、`tot_yield_cov95 = 95.25%`（`mean_bin_cov95 = 94.97%`）。
- **F7 能量 ML 消融**：`key_overlap_count = 0`、`inc_overlap_count = 0`，响应矩阵对角优势由基线 **`M0` `70.14%`** 提升至 **`M3` `70.43%`**；在 `Test_WP_Primary_All`（`N = 66,503`）上 `R68` 由 `M0` `29.06%` 压缩至 `M1` `22.20%` / `M4` `22.12%`（无 VetoNu 的 `M2/M3` 为 `24.18% / 24.38%`），在 `Test_ZoneB_Rescued`（`N = 2,852`）上 `M3_F7_58_noVN_trainS1` `R68 = 26.32%`、`tail50 = 9.51%` 显著优于含 VetoNu 的 `M1`（`32.28% / 14.00%`）。

#### 3.7.2 全量 `T6` 跨时期闭环、`Preshower23` 增益与 `VetoGm` 审计

- **运行覆盖与零泄漏**：`717` 配置 runs / `715` 实测非空 runs（缺失 `[20009, 20270]`）/ `711` 有效 DQ-clean runs（排除 4 个死 VetoNu runs `2.4606 fb^-1`），`lumi_active = 333.3985 fb^-1`、`80` 个 `2025/p0013` 故障 PS runs、`21` 个缺失 COOL BCID runs；盲化跳过 `46,088,616` 条、**`sr_zoneb_leaked = 0`**；`manifest_active_run_coverage`: `0` 缺失（**PASS**）。
- **Zone-A 跨时期产额闭环**：
  - `sr_zonea_clean5_red30`（`413` runs, `176.38 fb^-1`）：产额率 `4.490 ± 0.160 / fb^-1`，$\chi^2/\text{ndof} = 2.973 / 4$，**`p = 0.5623`**（**PASS**，与 Stage 219 一致）；
  - `sr_zonea_clean6_raw40`（`486` runs, `206.07 fb^-1`）：产额率 `4.557 ± 0.149 / fb^-1`，$\chi^2/\text{ndof} = 4.950 / 5$，**`p = 0.4221`**（**PASS**）；
  - 全 7 时期（含 `2024_CaloNu` `2.613/fb^-1` 与 `2025_p0013_brokenPS` `0.961/fb^-1`）全局 `3.593/fb^-1`（与预期硬件差异吻合），且 `dt0_mean = +0.0038..+0.0069 ns`、`dt0_sigma = 0.614–0.629 ns`、`sigt0_with = 0.0996–0.1239 ns` 高度平稳。
- **`Preshower23` `t0_down` 增益**：在 `2025–2026` 全部 `317.72M` 事例上，纳入 `Preshower2/3` 将 `>=3` 站效率由 `99.821%` 提至 `99.962%`，在双失效极难子集 `v2sat_nomuon`（`3.03M` 事例）上将 `>=2` 站效率由 `91.61%` 拉升至 **`99.58%`**、`mean_sigt0` 改善 **`-3.03%`**（在 `2025_p0013_brokenPS` `v2sat_nomuon` 上效率由 `48.72%` 跃升至 **`97.46%`**、`mean_sigt0` 改善 **`-8.83%`**）。
- **`VetoGm` 几何覆盖与 `B4` 交叉核验**：`2025/p0014` 在线对撞亮度 `57.22 fb^-1`（2026 `p0015` HV 关闭 `31.90 fb^-1`）；方位角覆盖审计显示 `50%` 方位角扇区未覆盖（`f_uncovered_azimuth_geom = 0.50`），`CR_HaloVN_ZoneB_WP_Primary` 仅 `1/5` 标记（CP90 下界 `0.10 < 0.80`），因此 `VetoGm` 不可独立界定 `B4`，必须维持与 `CR-EdgeVN` 联合约束。

---

### 3.8 本地 `Tesla T4` `GPU-01` 与 `GPU-03` 全量验证

数据来源：[gpu_likelihood_benchmark.json](stage221_timing_full_rescan/gpu_likelihood/gpu_likelihood_benchmark.json)、[gpu_verify_cpu_cases.tsv](stage221_timing_full_rescan/gpu_likelihood/gpu_verify_cpu_cases.tsv)、[gpu_neyman_coverage.tsv](stage221_timing_full_rescan/gpu_likelihood/gpu_neyman_coverage.tsv)、[gpu03_xgb_benchmark.json](stage221_timing_full_rescan/gpu_xgb/gpu03_xgb_benchmark.json) 与 [gpu03_xgb_benchmark.tsv](stage221_timing_full_rescan/gpu_xgb/gpu03_xgb_benchmark.tsv)。

1. **`GPU-01`（`timing_bkg_likelihood_gpu.py --device cuda --verify-cpu --toys 2000 --cpu-ref-toys 50`，严格 `torch.float64`）**：
   - **CPU 预言机 31/31 全通过**：全部 **`31/31` 用例 PASS**（`11` 个真实 Stage 221 T4 基准工况 + `20` 个边界用例；`4` 严格通过 + `27` 经 SciPy 扇贝/松弛精确验证，`n_failed = 0`，`all_passed = True`，墙钟 `57.30 s`，峰值显存 `330.19 MB`）。在全部 11 个真实 Stage 221 T4 工况上，**`max |ΔB_tot_UL90| = 3.100×10^-5`**（`t4_allQ_not0_t2_2.2_t1_3.0`: CPU `21179.034986` vs GPU `21179.034955`，相对误差 `< 1.5×10^-9`），GPU 最大求根残差 **`6.235×10^-10`**。
   - **12,000 个 FP64 Neyman 频率学派覆盖率玩具（`6` 个真值点 × `2,000` 玩具，`batch_size = 64`）**：总墙钟 `3,155.55 s`（`3.67–4.25 toys/s`；注：`Tesla T4` FP64 吞吐为 FP32 的 `1/32`，较单核 CPU `2,760.1 s` 估算比值为 `0.87×`，但内存安全并发无压力），峰值分配显存 **`677.31 MB`**（保留 `1,758.0 MB < 4 GB`）；覆盖率全面达标且零欠覆盖：

| 真值本底 $\mu_{B,\text{true}}$ | 玩具数 | `cov90` | `cov95` | `cov_garwood90` | `cov_garwood95` | `cov_CLs90` | `mean_central` | `median_UL90` | `median_UL95` | 墙钟耗时 [s] |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`0.00`** | `2,000` | **`1.0000`** | **`1.0000`** | `1.0000` | `1.0000` | `1.0000` | `2.00718` | `7.69452` | `9.62782` | `470.12` |
| **`0.05`** | `2,000` | **`1.0000`** | **`1.0000`** | `1.0000` | `1.0000` | `1.0000` | `2.20713` | `7.91982` | `9.87585` | `545.66` |
| **`0.10`** | `2,000` | **`1.0000`** | **`1.0000`** | `1.0000` | `1.0000` | `1.0000` | `2.19836` | `7.98071` | `9.91096` | `529.78` |
| **`0.25`** | `2,000` | **`1.0000`** | **`1.0000`** | `0.9995` | `1.0000` | `1.0000` | `2.27579` | `8.18185` | `10.15445` | `543.64` |
| **`0.50`** | `2,000` | **`1.0000`** | **`1.0000`** | `0.9965` | `1.0000` | `1.0000` | `2.48715` | `8.32404` | `10.33502` | `527.18` |
| **`1.00`** | `2,000` | **`1.0000`** | **`1.0000`** | `0.9945` | `1.0000` | `1.0000` | `2.82389` | `8.92830` | `10.95834` | `539.17` |

2. **`GPU-03`（`Tesla T4` CUDA XGBoost vs 单核 CPU 奇偶性与加速比，`all_parity_passed = True`）**：
   - `resolve_compute_device` 路由验证：`auto -> (cuda, cuda)`、`cuda -> (cuda, cuda)`、`cpu -> (cpu, cpu)` 全部通过；
   - 训练与评估奇偶性及加速比：
     - `s3_gbdt_5fold_200k`（`200k × 10`）：CPU AUC `0.912732`（`11.77 s`）vs CUDA `0.912737`（`2.80 s`），**`|\Delta\text{AUC}| = 5.68×10^-6`**，加速 **`4.198×`**；
     - `real_f7_energy_ml_3seed_400r`（`256,450 × 62`）：CPU R68 `21.9966%`（`75.95 s`）vs CUDA `21.9729%`（`33.90 s`），**`|\Delta R_{68}| = 0.0237%`**（中位相对预测差 `0.9115%`），加速 **`2.240×`**；
     - `real_faser_xgb_classifier_400r`（`256,450 × 62`）：CPU AUC `0.971156`（`27.93 s`）vs CUDA `0.971132`（`12.74 s`），**`|\Delta\text{AUC}| = 2.34×10^-5`**，加速 **`2.193×`**；
   - **全部 `12/12` 个 Stage 221 生产 F7 `.ubj` 模型（`M1`–`M4` × 3 seeds，各 `5,000` 评估事例）**：CPU vs CUDA 推理最大绝对预测差 **`7.63×10^-6 .. 1.24×10^-5`**（全部严格 `< 10^-4`，**12/12 PASS**）。

---

### 3.9 性能、资源占用、存储清理（`G4.4`）与关键产物路径索引

- **EOS 与 AFS 严格清理（Gate `G4.4` PASS）**：每波后处理验收通过后即刻删除该波临时 EOS ROOT 分片（依次释放 `t1/pass1`、`t1/pass2`、`s0_vn` + `t2_*`、`t4` `14 GB`、`t3` `303 MB`、`t5` `926 MB`、`t6` `668 MB`），并 `rmdir ntuples/stage221_timing_tmp` 实现 **临时 EOS 占用 `0 B`**；同步裁剪各波 AFS `bundle.tar.gz` 与冗长 `logs/*.{out,err}`（保留 `.sub`/`.sh`/`jobs_plan*.json`/`condor_*.log` 审计记录），最终 AFS 占用稳定在 **`63%`**（`6,620,547 / 10,485,760 KiB`，低于 `75%` 门限），且 `bigbird20.cern.ch` 剩余活跃 Stage 221 Condor 作业数为 **`0`**。
- **关键产物目录与代表性图表索引（全部 100% 位于磁盘可点击核验）**：
  - **晋升生产标定配置**：[ref_offsets_run3.json](../AnalysisZipFramework/config/timing_calib/ref_offsets_run3.json)（`477,598 B`）、[tof_maps_run3.json](../AnalysisZipFramework/config/timing_calib/tof_maps_run3.json)（`482,551 B`）、[mc_timing_calib.json](../AnalysisZipFramework/config/timing_calib/mc_timing_calib.json)（`31,997 B`）、[run3_timing_manifest.json](../AnalysisZipFramework/config/timing_calib/run3_timing_manifest.json)（未变更）。
  - **T1 重标定与留出闭环**：[bcid_cool_run_audit_summary.json](stage221_timing_full_rescan/t1_pass1_fit/p0_cool/bcid_cool_run_audit_summary.json)、[closure_acceptance_checks.json](stage221_timing_full_rescan/t1_pass2_fit/closure_holdout25/closure_acceptance_checks.json)、[fig1_pass1_offsets_and_digitizer2.png](stage221_timing_full_rescan/t1_pass2_fit/closure_holdout25/fig1_pass1_offsets_and_digitizer2.png)、[fig3_loo_single_muon_closure.png](stage221_timing_full_rescan/t1_pass2_fit/closure_holdout25/fig3_loo_single_muon_closure.png)、[fig4_tof_and_sigma_2d_maps.png](stage221_timing_full_rescan/t1_pass2_fit/closure_holdout25/fig4_tof_and_sigma_2d_maps.png)、[fig7_speed_chi2_cone_and_back_closure.png](stage221_timing_full_rescan/t1_pass2_fit/closure_holdout25/fig7_speed_chi2_cone_and_back_closure.png)。
  - **T2 标定、闭环与 10D DCTR**：[fig1_mc_slopes_flatness.png](stage221_timing_full_rescan/t2_fit/fig1_mc_slopes_flatness.png)、[t2_acceptance_summary.json](stage221_timing_full_rescan/t2_closure/t2_acceptance_summary.json)、[fig3_data_vs_fluka_dt01_closure.png](stage221_timing_full_rescan/t2_closure/fig3_data_vs_fluka_dt01_closure.png)、[fig4_chi2_down_sf_and_coverage.png](stage221_timing_full_rescan/t2_closure/fig4_chi2_down_sf_and_coverage.png)、[emu_closure_summary.json](stage221_timing_full_rescan/t2_closure/extras/emu_closure_summary.json)、[dctr_closure_summary.json](stage221_timing_full_rescan/gpu_dctr/dctr_closure_summary.json)。
  - **T3–T6 全量结果与图表**：[t3_summary.json](stage221_timing_full_rescan/t3/t3_summary.json)（[fig1_species_topology.png](stage221_timing_full_rescan/t3/fig1_species_topology.png)、[fig5_g4_models_h5.png](stage221_timing_full_rescan/t3/fig5_g4_models_h5.png)）、[t4_summary.json](stage221_timing_full_rescan/t4/t4_summary.json)（[fig5_five_component_bkg_vs_threshold.png](stage221_timing_full_rescan/t4/fig5_five_component_bkg_vs_threshold.png)）、[t4_extras_summary.json](stage221_timing_full_rescan/t4_extras/t4_extras_summary.json)、[t4_cr_lowpz_wp_zeromuon.json](stage221_timing_full_rescan/t4_extras/t4_cr_lowpz_wp_zeromuon.json)、[t5_summary.json](stage221_timing_full_rescan/t5/t5_summary.json)（[fig1_wp_optimization_plane.png](stage221_timing_full_rescan/t5/fig1_wp_optimization_plane.png)、[fig6_energy_ml_f7_vetonu_ablation.png](stage221_timing_full_rescan/t5/fig6_energy_ml_f7_vetonu_ablation.png)）、[t6_summary.json](stage221_timing_full_rescan/t6/t6_summary.json)（[fig1_run3_lumi_normalized_yield_stability.png](stage221_timing_full_rescan/t6/fig1_run3_lumi_normalized_yield_stability.png)、[fig5_vetogm_2d_aperture_and_timing.png](stage221_timing_full_rescan/t6/fig5_vetogm_2d_aperture_and_timing.png)）。
  - **GPU-01/03 与三入口等价性**：[gpu_likelihood_benchmark.json](stage221_timing_full_rescan/gpu_likelihood/gpu_likelihood_benchmark.json)、[gpu03_xgb_benchmark.json](stage221_timing_full_rescan/gpu_xgb/gpu03_xgb_benchmark.json)、[three_entry_equivalence.json](stage221_timing_full_rescan/equivalence/three_entry_equivalence.json)。

---

### 3.10 未测量项与已知边界显式声明

严格按照 `AGENTS.md` 纪律，对本阶段未测量或存在上游数据边界的项目显式声明如下（绝不以推测替代实测）：

1. **真实对撞数据 `SR-ZoneB` 信号区保持严格盲化（未测量）**：全程锁定 `Timing_Allow_SR_ZoneB = false`（`v2.0-stage219-strict`），未检视任何真实数据 `SR-ZoneB` 延迟事例；因全量 `B_tot_UL90 = 9.95 > 0.50`，`S0` 继续作为默认冻结工作点。
2. **`mc25` / `mc26` 官方 MC 样本尚未在 EOS 发布（未测量）**：`T6` 实时探测 `/eos/experiment/faser/sim` 与 `/eos/experiment/fasernu-data0/faser/sim` 仅见 `mc22` 与 `mc24`（`mc25_mc26_status = NOT_PRESENT_ON_PROBED_EOS_ROOTS`），`2025/2026` MC 标定沿用经审计的桥接映射并计入 `Upgrade_2025_2026_Bridge` 系统误差（`~1.09%`）。
3. **`14/23` 个 `genie_2022_2023` run 上游 EOS HITS 文件缺失（HITS 血统未测量）**：runs `[200080..200090, 200104..200106]` 的 `*-HITS.root` 在 `/eos/experiment/fasernu-data0` 已被上游清除；`T3` 通过 E6 完整保留其全量 69-run PHYS-only 效率/抢救/5-G4 统计，同时将其从 HITS 物种/异常/血统分母中严格剔除（在其余 `55/69` HITS-present runs 上达成 `99.9903%` 匹配与零稀释）。
4. **单点 10,000 玩具 FP64 统计压测未单独执行**：受 `Tesla T4` FP64 吞吐（1/32 FP32）约束，本地 `GPU-01` 以 `6` 真值点 × `2,000` 玩具 = `12,000` 总玩具（墙钟 `52.6 min`）完成覆盖率验证（`min_cov90 = min_cov95 = 100.00%`）；更高并发的大规模玩具扫描留待具备原生 FP64 算力的 HTCondor `A100/H100` 节点空闲时执行。
5. **不执行 `git push`**：本阶段仅准备本地干净提交，严禁向远端推送。

---

## 4. 阶段性物理与工程结论

1. **全量 Run-3 生产标定升级已全面闭环并具备生产就绪度**：Stage 221 标定表正式晋升至 `AnalysisZipFramework/config/timing_calib/` 后，在 `173` 个未见留出 runs（`4.29M` 事例）上将 `max |mu(t0_down)|` 压至 **`0.00377 ns`**（较 Stage 219 改善 **`44×`**），`sigma(t0_down)` 实质变窄 **`17%–25%`**，全 7 时期 SPD 协方差与 3 GENIE 家族孤立 HITS `VetoNu` 锚定全部无偏闭合；`T2` 达成 `t0_down` `0.29%`、`dt01` `4.06%`、`SF(chi2<3.0) = 0.99973`、硬件仿真 `99.910%`（`~2.8 ps`），10D DCTR `timing_only_6d` AUC 降至 `0.5575`（ESS `75.8%`，`t0_down` 失配归零），且 `analysis`/`t4_bkg_scanner`/`t5_scanner` 三入口在 `3,405` 对匹配事例上达到 `float32` 逐位等价（`max |Δt| = 7.585×10^-6 ns`）。
2. **为何信号产额不变而中心本底显著下降 `30%–44%`**：在 `T4` 与 `T5` 全量重扫中，`WP_Primary` 与 `WP_Strict` 的信号抢救产额稳定在 `59.60` / `53.33` 事例，而中心预期本底 `B_c` 分别大降 **`-41.9%`**（`0.2725 -> 0.1582`）与 **`-44.3%`**（`0.2545 -> 0.1418`），`T4` 中 `S1_mip_clean` 与 `S1_mip_tight` 的 `B_tot` 亦分别下降 **`-38.6%`** 与 **`-30.3%`**。物理根因明确：`BUG-3-ROOT` 根治消除了原下游参考时间中 `~0.50 ns` 的 $y$ 向波纹与 `-0.166 ns` 偏心，使 `sigma(t0_down)` 由 `0.334 ns` 收窄至 `0.256 ns`，显著压缩了高斯核心尾部向 `dt > 2.5–3.5 ns` 泄漏的随机双板本底 `B1`；同时 `BUG-1` 后裁剪恢复了 2022–2024 年 `73–85%` 的被误杀单道离群事例并在 2026 年精准拦截了 `+21.74%` 的 Digitizer-2 同板相干异常。
3. **为何 `|dt10| < 2.5 ns` 在 `CR-LowPz` 保留 `84.20%` 的 Data `dt > 3.5 ns` 尾却仅保留 `53.15%` 的 GENIE 信号**：在 `278.62M` 无偏 `CR-LowPz` 数据上，双层 `dt > 3.5 ns` 尾率在 `25–90 GeV` 高度平坦（`chi2/ndof = 0.15`）且 **`84.20%`**（`2,574/3,057`）满足 `|dt10| < 2.5 ns`，表明高能缪子在无 `w/Q` MIP 过滤下的远正尾主要由**同步穿透双板的电磁/强子相关簇射或共模延迟**主导（双板时间同步偏移故 `|dt10|` 较小）；相比之下，真实 GENIE 反散射强子（`T3` 证实 `~50%` 为低能反冲核子、`~21%` 高 $dE/dx$）在两层 VetoNu 间存在显著慢速飞行时间差或独立多径散射，导致 `|dt10| < 2.5 ns` 反而损失 `46.85%` 的信号。因此 `|dt10| < 2.5 ns` **不宜**直接作为 `WP_ZeroMuon` 压制本底的主切，而 `w < 10 ns` + `Q < 150 pC` MIP 过滤仍是隔离相关簇射的核心物理抓手。
4. **为何 `S0` 必须保持冻结默认且真实数据严禁解除盲化**：尽管 Stage 221 令中心预期本底 `B_c` 骤降至 `0.14–0.16` 事例，但由于单层未击中/单击反散射强子控制区 `CR-Geom` 的有限统计量与 GENIE 扣减不确定度，**`B3_1hit`** 依然主导了联合剖面似然上限（`WP_Primary` `B_tot_UL90 = 9.946`、`WP_Strict = 10.792`、`WP_S2 = 9.807`；即使纯 2-hit `WP_ZeroMuon` 亦受限于 `B3_2hit = 5.477` 与 `B4 = 4.578` 而达 `UL90 = 5.622`，均远高于 `0.50` 预算门限）。因此维持 `S0` 为当前默认选择、严守 `SR-ZoneB` 盲化是唯一严谨的物理学决策。

---

## 5. 下一步计划

| 序号 | 具体任务 | 所需输入 | 明确量化验收标准 |
| :---: | :--- | :--- | :--- |
| **1** | **完成 Stage 221 独立发布审查与本地 Git 规范提交** | 本报告、`workbook/stage221_timing_full_rescan/`（`145` 个紧凑 JSON/TSV/PNG）、晋升的 `config/timing_calib/*.json` 与 E1–E6 源码 | 独立 `audit-release-221` 核验所有数值、链接与冻结文件 0 diff 签发 `[AUDIT-PASS]`；核验已更新的 `.gitignore`（`+8/-0`）并按显式 `157` 文件清单以 Angular Conventional Commits 创建本地提交（排除 `16` 个预存无关未跟踪文件，严禁 `git push`）。 |
| **2** | **攻克 `B3_1hit` 与 `B4` 统计瓶颈以压低 `B_tot_UL90`** | `T4` / `T6` 现有控制区统计、`CR-Geom` / `CR-EdgeVN` 径迹外推与 VetoNu 电荷/波形宽度特征、未来 `2026+` 新增对撞数据与 `VetoGm` 有效运行数据 | 设计并验证在不依赖盲区数据的前提下扩展高纯度 `1-hit` 与擦边缪子控制区样本量（或引入已验证 `99.94%` 信号保留率的 `dchi2_back_cone` 辅助判据）的方案，目标使 `B3_1hit_UL90` 与 `B4_UL90` 均降至 `< 1.0` 并给出是否可达 `B_tot_UL90 < 0.50` 的定量可行性判据。 |
| **3** | **接入官方 `mc25` / `mc26` 模拟样本并消除 `2025/2026` 桥接系统误差** | 官方在 `/eos/experiment/faser/sim` 发布 `mc25`/`mc26` FLUKA 与 GENIE Ntuples（含 `Preshower2/3`、`Muon0/1` 及 `VetoGm` 几何） | 复跑 `T2`–`T6` 标定与闭环：`t0_down` 宽度闭合 `< 2%`、`SF(chi2<3.0)` 偏差 `< 0.5%`、消除 `Upgrade_2025_2026_Bridge`（`1.09%`）桥接系统误差，并验证 `2025/2026` 10D DCTR `timing_only_6d` AUC `< 0.57`。 |
| **4** | **10D DCTR 残余高维失配（`chi2_ndof` / `split_dt`）针对性物理调研** | `GPU-02` `dctr_feature_importance.tsv` 诊断定位的 Top-2 残余特征（`chi2_ndof` $\Delta\text{AUC}=+0.032$、`split_dt` $+0.015$） | 评估下游非高斯 Student-$t$ 弥散或轻量条件流仅作用于残差 $\delta t$（严禁污染反散射强子 $\Delta t$）对 `timing_only_6d` AUC 的进一步压缩效果，验收门限：AUC 降至 `< 0.53` 且 30-bin 展开误差不劣化、`Timing` 单端抢救与三入口等价性零回归。 |
| **5** | **HTCondor `A100/H100` 大规模 FP64 玩具压测与 Phase-1 盲化评审准备** | CERN HTCondor `cap >= 8.0` GPU 槽位、本阶段 `T5`/`T6` 产物与 `GPU-01` 验证引擎 | 在原生 FP64 GPU 上完成每真值点 `10,000` 玩具覆盖率压测（较 CPU 加速 `> 10×`，`min_cov90 >= 0.90`、`min_cov95 >= 0.95`），并形成面向合作组评审的 Phase-1 10% 盲化核查材料（仍保持严格盲化直至合作组正式批准）。 |
