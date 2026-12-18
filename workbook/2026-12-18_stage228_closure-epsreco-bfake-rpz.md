# Stage 228 阶段报告：P0–P3 全链路定量闭环——Ben/PRD-2 消融、`B_ineff` 瀑布、4 因子 `ε_reco` 与真实 Geant4 MFIS、`B_fake` 5 类剖析及 `R(p_z, θ)` 交叉验证

- **日期**：2026-12-18
- **仓库基线**：HEAD `a4fd2f8`（`feat(stage227): add selection-agnostic 9-class background engine, custom pilot, and cut-relaxation atlas`）
- **核心产物目录**：[stage228_study/](stage228_study/)（总占用 `4.5 MB`，`0` 个 `.root/.bin/.npz/.pt` 二进制大文件；共 `28` 份产物，含 `12 / 12` 张 300 DPI RGBA PNG 图表、`13` 份 TSV 与 `3` 份 `summary.json` 审计产物）
- **关联报告**：Stage 227 报告（已同步外科勘误）[2026-12-17_stage227_selection-agnostic-bkg-and-geom-muon.md](2026-12-17_stage227_selection-agnostic-bkg-and-geom-muon.md)
- **盲化与数值契约**：`schema_version = 22802 / 22803 / 22804`；`2022–24_back`（`run <= 17230`）按已发表 PRD-2 / INT-6 完整解盲；`2025–26`（`run > 17230`）严禁新扫描器触碰，仅通过冻结的 Stage 227 五层盲化防火墙（`TimingBlindingGuard.h` v2.0 + `L1–L5`）读取；全链路实测 **`p0_ben_ineff` 与 `p2_p3` 均 `blinding_leaked_data_2526 = 0`、`p1_epsreco_vr` 实测 `blinding_leaked_2025_26_sr = 0`、`p0_ben_ineff` 实测 `max_run_ledger = max_run_ineff_cand = 17230`**（另有清理前临时归并审计 `data2224_unblind` 实测 `n_run_gt_17230_seen = 0`）、`0` 条 `|dist_coll| >= 3564` 泄漏；GPU/CPU 严格 IEEE-754 FP64（`max_rel_diff = 1.830 × 10^-14 < 10^-12`）；本地交互节点严格单核 CPU（`OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1`）。

---

## 一、阶段目标与 Stage 227 审查意见逐项响应总表

Stage 227 虽建成选择规则无关（Selection-Agnostic）9 类本底框架与 `128,000` 规则 GPU SAT 图谱，但在深入复盘中暴露出多项物理闭环缺口与表述过强之处（如 PRD-2 `625 vs 868` 差异、`B_ineff = 5.135 vs 2.3e-6`、Ben `10×` 低估与 `N_eff = 1.0`、CR/SR 正交性误判、`VR1/VR2` 高估 `53.5×/3.78×`、`B_fake = 72.6/126.9` 阶跃来源不明、SAT 快筛与精确引擎口径未对齐等）。Stage 228 围绕 **P0（PRD/Ben/`B_ineff`）**、**P1（4 因子 `ε_reco`/`VR1–VR2`/MFIS）**、**P2（`B_fake` 机制与判别量）**、**P3（精确同口径对比与 `R(p_z, θ)` 交叉验证）** 及 **Stage 227 报告外科勘误** 展开，全部问题闭环状态如下：

| 序号 | Stage 227 遗留问题 / 审查质疑 | Stage 228 实测发现与定量闭环 | 解决状态 |
|---|---|---|---|
| **1** | PRD-2 观测 `625 vs 868` 缺口原因不明 | 在全量 `2022–24_back`（`4,261` 文件，`2.537B` 事例）复现 `PRD_excl8248 = 839`（`Δ = -29` vs `868`，run `8248` 去 `3` 事例，`AuxOK` 零损失）；`q_red < 9.6`（`789` / 去早期 `2022_pre8651` 49 事例后 `740`）→ `q_red < 30 + fb40`（`842`）精确回收 `+53` 背散射与 `+49` 早期 2022 事例 | **闭环**（残余 `-29` 已记录为上游文件列表差异 `未测量`） |
| **2** | Ben `GeoBkgSim` 复现与 8 项偏差未单开关拆解 | 精确复现 `in_ben_3827`：`2024_pos = 116`（`Δ=0`）、`2024_neg = 614`（`Δ=-1`）、`2223 = 43/68 vs 24/40`（放开 `PZ_MIN=20` 抬升 `[10,20)` 箱）、CR1 精确 `12 = 0+3+2+7`（全部满足 `pz<=600 / θ<50 / q<30`）；8 阶消融 `R0 → R7` 给出 `0.06921 → 0.06399 ± 0.01087` | **完全闭环** |
| **3** | `cr_sr_orthogonality_broken` 误写成“事例级重叠”与“Ben 低估 10×” | 96-bit `(run, event_id)` 实测所有 WP 下 **`|CR ∩ SR| ≡ 0`**（真正问题是 CR1 GENIE 中微子污染 `89.3%/60.9%/26.0%`）；在真实 `2022–24_back` 上 Ben `WP2 = 13.269 ± 0.046`（而非 Vault 截断的 `2.078`），而 Stage 227 `WP2 = 20.032` 仅有 `N_eff = 1.0`（`UL90 = 8,731.74`）；Stage 227 报告已勘误 | **完全闭环** |
| **4** | `B_ineff = 5.135` vs PRD `2.3 × 10^-6` 相差 6 个量级 | 精确拆解 `5.1352 = 68.17%` 硬编码 `3.55e-8` CaloNu 偏置 + `31.83%` 宽松 T&P；9 阶瀑布 `W0 (16.60) → W4 (-2,614×) → W7 (1.630e-6, UL90 2.586e-6)` 与 PRD `2.3e-6` 完全闭环；同步完成 `Veto10/11`、`2025 VetoGm W3`（`ρ_01 = 488.1`）及 CaloNu `q_red|q_raw>40` 共模审计 | **完全闭环** |
| **5** | 低保真代理 $f^{(2)}$ 缺 4 因子 `ε_reco` 导致 `VR1 = 53.55×`、`VR2 = 3.784×` 与 `ρ_12 = 0` | 发现 **`CaloNu00.gdml` 真实钨厚为 `400 mm`**（纠正 Stage 227 `500 mm` 多算 `+100 mm W` = `+28.5 X0` 纯钨，`calonu_override` 叠层总厚差 `167.86 − 140.31 = 27.55 X0`）及 Stage 227 遗留 **`r_vn_true` P0 bug**（`vn_miss & WP* ≡ ∅`，改用 16 步 RK2 零 MCS 反向外推修复，GPU/CPU `1.830e-14`）；`VR1` 压降至 `0.162×`（`Sub-A` 峰值 `39,831× → 0.064×`），`VR2` 压降至 `1.116×`（`both` 脱离 `0.0`） | **大幅闭环**（残余通量绝对归一与低 `E` 偏置入 Stage 229） |
| **6** | `96k` 真实 Geant4 MFIS Pilot 能否提升 `N_eff(WP2) > 50` 与 `M1 > 1.5×` | 完成 `48/48` 作业 `96,000` 事例（`18.02 CPU-h`）：`WP0/WP1 = 0/96,000`（`UL90 = 27.98/39.53`）；`WP2_circle = 3/96,000` 揭示重大物理机制——**`3/3` 为 `μ^- → μ^+` 电荷翻转（`p ≈ 1.0e-5`）、`2/3` 为 `32–40 GeV` 磁体壁 `4.0×/7.4×` 动量上迁**，导致 `B_geom = 9.92e5`、`N_eff = 1.04`、`M1 = 1.0`（诚实报告未达 `N_eff > 50` 与 `M1 > 1.05×` 目标及物理根因） | **诚实闭环并揭示新物理机制** |
| **7** | `B_fake` 在 `r_max = 105 mm` 跳变 `0 → 72.64` 并在 `pz = 125` 归零的成因与 8 项真值问题 | 100% 复现 Stage 227 GMM 3 项代码 bug（`0 → 72.8204`、`124.5855 → 0`）；5 类穷举 MC 真值剖析证明组合假径迹 `C1 < 0.5%`，`r = 100 mm` 悬崖由 `C4` 动量误测缪子（`16.33% → 31.17% → 46.25%`）主导；量化 `4ST` `E4ST`（`13.72% → 6.59%`）与无预分频局部 `f_fake(r, θ)` | **完全闭环**（逐项回答全部 8 问） |
| **8** | `WP0`（SAT `4.710%`）vs `WP2`（精确 `4.892%`）口径不对齐，需动态 `R(p_z, θ)` CV | 统一精确 9 类 + 30-bin Woodbury：`WP0_s227_exact = 4.7037%`、`WP0_s228_exact = 4.7558%`、`WP1_s228_exact = 5.5433%`（`B_beamgas = 9,532.78`）、`WP2_s228_exact = 58,912.83%`（`B_geom = 9.92e5`）；2-fold CV 一致选出均匀 `R = 105.0 mm`（`oof = 4.6976%`、`-0.0831 pp`，`30-bin = 18.1504%`、`-7.20%` 相对改善，`S = 1,337.65` `+16.3%`，乐观偏差 `0.0000 pp`，不推广 Tier B），同时标注 `100–105 mm` 壳层风险 | **完全闭环** |

---

## 二、工作内容、代码清单与执行/独立审计架构

### 2.1 Stage 228 新增代码与修改清单（全部磁盘实测）

Stage 228 严格冻结全部 Stage 223–227 源码与产物（`AnalysisZipFramework/include/*`、`s227_*.py`、`build_s227/`、`workbook/stage227_study/**` 零修改），新增 **7 个源码文件**、更新 `.gitignore`（追加 Stage 228 忽略块），并产出本报告与 Stage 227 报告外科勘误：

| 工作包 | 文件路径 | 行数 | 字节数 | 核心职责 |
|---|---|---:|---:|---|
| WP0 配置 | [.gitignore](../.gitignore) | `+13/-0`（12 非空 + 1 空行） | — | 忽略 `build_s228/`、`ntuples/stage228_*`、`*.s228.tmp` 及 `workbook/stage228_study/` 内大二进制，显式保留 `*.png` 与 `!AnalysisZipFramework/s228_g4_slab_kernel.cc` |
| WP1 C++ 提取 | [s228_phys_and_mc_extractor.cxx](../AnalysisZipFramework/s228_phys_and_mc_extractor.cxx) | 2,566 | 133,309 | C++17 `data2224_unblind`（硬拒绝 `run > 17230`）与 `mc_phys_s228`（100% 保留 `longTracks==0`）双模式提取，Zstd-9 压缩 |
| WP1 Condor | [submit_s228_condor.py](../AnalysisZipFramework/scripts/submit_s228_condor.py) | 1,021 | 39,105 | 规划、提交并单核 `hadd -f509` 归并 `data2224_unblind`（538 作业）与 `mc_phys_s228`（71 作业），清理 EOS 临时目录 |
| WP1b G4 核 | [s228_g4_slab_kernel.cc](../AnalysisZipFramework/s228_g4_slab_kernel.cc) | 369 | 16,321 | 独立 Geant4 11.4.0（`FTFP_BERT`）4 变体纯钨/CaloNu 平板散射核，直接填充 `0.1 mrad` 精细 3D 核，零事例树 |
| WP1b Condor | [submit_s228_g4_and_pilot_condor.py](../AnalysisZipFramework/scripts/submit_s228_g4_and_pilot_condor.py) | 1,340 | 74,938 | 提交与归并 `g4_slab`（50 作业）、`E4ST` 双 3ST/4ST（1+10 作业）与 `mfis_pilot`（2+48 作业），节点内销毁 HITS/RDO/xAOD |
| WP2 P0/`B_ineff` | [s228_p0_ben_and_ineff.py](../AnalysisZipFramework/scripts/s228_p0_ben_and_ineff.py) | 1,377 | 81,143 | PRD `868` 切流、Ben Method A 逐项复现、8 阶单开关消融、96-bit 正交矩阵、`B_ineff` 9 阶瀑布、`VetoGm/CaloNu` 共模审计与 `fig01–03` |
| WP3 P1/`VR` | [s228_p1_epsreco_and_vr_closure.py](../AnalysisZipFramework/scripts/s228_p1_epsreco_and_vr_closure.py) | 2,018 | 129,474 | 4 因子 `ε_reco`、解析 8-模块 SCT 验收、GPU/CPU FP64 16 步 RK2 反向外推 $f^{(2)}$、`VR1/VR2` 闭环、2-fold RB-CV MFIS、`bgeom_cell_lut` 与 `fig04–07` |
| WP4 P2/P3 | [s228_p2_bfake_and_p3_rpz.py](../AnalysisZipFramework/scripts/s228_p2_bfake_and_p3_rpz.py) | 2,798 | 153,955 | Stage 227 GMM 3 缺陷消融、5 类穷举 MC 真值、CKF/4ST 判别量、无预分频局部 GMM、同口径 9 类对比、2-fold `R(p_z, θ)` CV 与 `fig08–12` |
| **新增源码合计** | **7 个源码文件** | **11,489** | **628,245** | — |
| WP5 报告与勘误 | [2026-12-18_stage228_closure-epsreco-bfake-rpz.md](2026-12-18_stage228_closure-epsreco-bfake-rpz.md)<br>[2026-12-17_stage227_selection-agnostic-bkg-and-geom-muon.md](2026-12-17_stage227_selection-agnostic-bkg-and-geom-muon.md) | 见本文件实际行数<br>`+11/-8` | — | Stage 228 中文阶段报告（含全部 12 张图）+ Stage 227 报告 4 处措辞外科勘误（不改动历史数值） |

### 2.2 三环境严格隔离与计算架构

- **Env A（CPU C++/ROOT/Geant4/数据中转）**：`/cvmfs/sft.cern.ch/lcg/views/LCG_109/x86_64-el9-gcc15-opt/setup.sh`（Geant4 11.4.0，C++17 `-O3 -DNDEBUG -march=x86-64-v3 -fno-math-errno -fno-trapping-math`，单线程 ROOT，严禁 `ROOT::EnableImplicitMT`）。用于编译 `build_s228/`、单核 `hadd -f509`、运行 `WP2` 全量及 `WP3/WP4` 的 `extract` 数据中转。
- **Env B（GPU CuPy FP64，Tesla T4 15.36 GB）**：`/cvmfs/sft.cern.ch/lcg/views/LCG_109_cuda/x86_64-el9-gcc13-opt/setup.sh`，**零 `import ROOT`**，仅读取由 Env A 中转至节点本地临时缓存 `$S228_CACHE` 的 `.npz`/`.bin`/`.json`。用于 `WP3` GPU FP64 Rao-Blackwellized $f^{(2)}$（`128M` 光线）与 `WP4` P2/P3 全量计算。
- **Env C（Calypso，仅 HTCondor 工作节点）**：完整 `unset` 后加载 `Athena,24.0.41` + `feat_georotation_tracking_mr/run/setup.sh`（`E4ST` 叠加 Stage 16B `exp_stage16_kf_merge_fix/run` 补丁），运行完单作业立刻在节点内删除 HITS/RDO/xAOD，仅回传紧凑小 ROOT 与审计 JSON，确保 **`zero_xaods_on_eos = true`**。

### 2.3 `875 / 875` HTCondor 生产作业总表（0 失败、0 挂起、0 重试）

全部大批量数据提取与 Geant4 模拟 100% 在 HTCondor 上完成，严格避开黑名单调度器 `bigbird20/21`，路由至 `bigbird11.cern.ch` 与 `bigbird18.cern.ch`，提交与审计目录统一置于 `~/condor/nu_muAnalysis/stage228_study/`：

| 批次名称 | Schedd | Cluster ID | Flavour | 作业数 (`成功/总`) | 总生成 / 读入事例数 | Condor 总耗时 (`CPU-h`) | 最大单作业壁钟 | 归并产物（`$S228_CACHE`，后已清理） |
|---|---|---|---:|---:|---:|---:|---:|---|
| `s227_reuse/vault` | `bigbird11.cern.ch` | `21960142` | `longlunch` | `34 / 34` | `s227` 冻结 5 层盲化重建 | （复用 `s227` 流水线） | — | `s227_soa/`（`57.828 GB` / `53.856 GiB`，`blinding_leaked_data = 0`，SoA 构建 `1,068.90 s`） |
| `s227_reuse/mc_muon_nh` | `bigbird11.cern.ch` | `21960143` | `longlunch` | `16 / 16` | 同上 | — | — | 同上 |
| `s227_reuse/mc_genie_down` | `bigbird11.cern.ch` | `21960144` | `longlunch` | `32 / 32` | 同上 | — | — | 同上 |
| `s227_reuse/data_vetogm` | `bigbird11.cern.ch` | `21960145` | `longlunch` | `43 / 43` | 同上 | — | — | 同上 |
| `s227_reuse/data_wide` | `bigbird11.cern.ch` | `21960146` | `longlunch` | `30 / 30` | 同上 | — | — | 同上 |
| `data2224_unblind` | `bigbird18.cern.ch` | `14423727` | `longlunch` | `538 / 538` | `2,536,742,125`（`4,261` 文件，`50` 空文件） | 未单独汇总 | — | `s228_data2224_merged.root`（`331.79 MiB`） |
| `mc_phys_s228` | `bigbird11.cern.ch` | `21962675` | `microcentury` | `71 / 71` | `119,835,696`（`1,356` 文件，`frac_truth_ok\|lt0 = 1.0`） | 未单独汇总 | — | `s228_mc_merged.root`（`1,419.96 MiB`） |
| `g4_slab/full` | `bigbird18.cern.ch` | `14423722` | `microcentury` | `50 / 50` | `25,000,000`（4 变体） | `2.383` (`8,578.7 s`) | `299.9 s` | `s228_g4_kernels.root`（`1.08 MiB`） |
| `e4st/canary` | `bigbird11.cern.ch` | `21962369` | `workday` | `1 / 1` | `200`（预飞门禁） | — | — | `s228_e4st_canary_merged.root`（`0.06 MiB`） |
| `e4st/full` | `bigbird11.cern.ch` | `21963247` | `workday` | `10 / 10` | `20,000`（双 3ST + Stage 16B 4ST） | `7.113` (`25,606.2 s`) | `4,570.5 s` | `s228_e4st_merged.root`（`4.05 MiB`） |
| `mfis_pilot/canary` | `bigbird11.cern.ch` | `21962370` | `workday` | `2 / 2` | `400`（预飞门禁） | — | — | `s228_mfis_pilot_canary_merged.root`（`0.11 MiB`） |
| `mfis_pilot/full` | `bigbird11.cern.ch` | `21966018` | `workday` | `48 / 48` | `96,000`（`48k TI12MC04` + `48k TI12MCCaloNu`） | `18.020` (`64,872.1 s`) | `2,411.8 s` | `s228_mfis_pilot_merged.root`（`17.85 MiB`） |
| **总计** | `bigbird11 / 18` | **12 个集群** | — | **`875 / 875`** | **`ExitCode = 0`，`0` held，`0` retry** | **G4/Calypso 实测 `27.516 h`** | — | **全部 EOS 临时分片已归零（`0 B`）** |

### 2.4 独立 `Neon XHigh` 预执行审计链路与核心复现命令

本阶段每个核心代码包均经独立只读审查者多轮代码级审计通过后再冻结执行：
- **WP1**：`A-S228-WP1-R1 → R2` PASS（验证 `run > 17230` 硬退出、`96-bit` 键、`4` 套 veto schema 兼容与 `AuxReducedChargeLoader` 逐 run 释放内存）；
- **WP1b**：`A-S228-WP1b-R1 → R2` PASS（验证 `CaloNu00.gdml` 实测 `400 mm W` 构型、MC-only 锁、`eval_mfis_log_q_slope` 雅可比与 `strata_hash = 27f95f05535c503e`）；
- **WP2**：`A-S228-WP2-R1 → R2` PASS（验证 Ben Method A 逐行复现、8 阶消融、96-bit 正交性与 `B_ineff` 瀑布）；
- **WP3**：`A-S228-WP3-R1 → R2 → R3 (FAIL: P1-1 sc=1.0 发现) → R4` PASS（闭环修复 Stage 227 遗留 `r_vn_true` P0 bug、确认 `log_ratio_3d_grid` 为形状张量并锁定 `s227_exact_1p8e7_proposal_independent_per_era` 契约）；
- **WP4**：`A-S228-WP4-R1 → R2 → R3 → R4 (执行中捕获 L1754 ~python_bool P0) → R5` PASS（修复 `L1754` 布尔掩码、`L2190` 零命中 `WP0` 方差口径对齐及 `fig12(a)` 对数坐标）；
- **WP5 发布前审核**：本报告及 Stage 227 勘误完成后，将交由独立 `audit-release-228` 审核通过后再执行本地 Git commit。

核心分析复现命令摘要（均设置 `OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1`）：
```bash
# WP2: P0 Ben/PRD 闭环与 B_ineff 瀑布（Env A, 1-core）
python3 AnalysisZipFramework/scripts/s228_p0_ben_and_ineff.py \
  --data2224-root $S228_CACHE/s228_data2224_merged.root \
  --mc-root $S228_CACHE/s228_mc_merged.root \
  --g4-root $S228_CACHE/s228_g4_kernels.root \
  --s227-soa-dir $S228_CACHE/s227_soa \
  --wp3-summary workbook/stage228_study/p1_epsreco_vr/summary.json \
  --out-dir workbook/stage228_study/p0_ben_ineff

# WP3: P1 4 因子 ε_reco、VR1/VR2 与 MFIS（Env A extract -> Env B T4 GPU stage2）
python3 AnalysisZipFramework/scripts/s228_p1_epsreco_and_vr_closure.py \
  --stage stage1_extract --mc-root $S228_CACHE/s228_mc_merged.root \
  --data2224-root $S228_CACHE/s228_data2224_merged.root \
  --pilot-root $S228_CACHE/s228_mfis_pilot_merged.root \
  --e4st-root $S228_CACHE/s228_e4st_merged.root \
  --staged-npz $S228_CACHE/s228_wp3_staged.npz
python3 AnalysisZipFramework/scripts/s228_p1_epsreco_and_vr_closure.py \
  --stage stage2 --device cuda_strict --m2-stage2 2000000 \
  --staged-npz $S228_CACHE/s228_wp3_staged.npz \
  --s227-soa-dir $S228_CACHE/s227_soa \
  --proposal-npz $S228_CACHE/mfis_proposal.npz \
  --lut-out $S228_CACHE/bgeom_cell_lut.npz \
  --out-dir workbook/stage228_study/p1_epsreco_vr

# WP4: P2 B_fake 剖析与 P3 R(p_z, θ) 2-fold CV（Env A extract -> Env B run）
python3 AnalysisZipFramework/scripts/s228_p2_bfake_and_p3_rpz.py \
  --stage extract --data2224-root $S228_CACHE/s228_data2224_merged.root \
  --mc-root $S228_CACHE/s228_mc_merged.root \
  --e4st-root $S228_CACHE/s228_e4st_merged.root \
  --staged-npz $S228_CACHE/s228_wp4_staged.npz
python3 AnalysisZipFramework/scripts/s228_p2_bfake_and_p3_rpz.py \
  --stage run --staged-npz $S228_CACHE/s228_wp4_staged.npz \
  --s227-soa-dir $S228_CACHE/s227_soa \
  --wp2-summary workbook/stage228_study/p0_ben_ineff/summary.json \
  --wp3-summary workbook/stage228_study/p1_epsreco_vr/summary.json \
  --bgeom-lut $S228_CACHE/bgeom_cell_lut.npz \
  --out-dir workbook/stage228_study/p2_p3
```

---

## 三、详细数据：P0 — PRD `868` / Ben `GeoBkgSim` 闭环、正交性与 `B_ineff` 瀑布

数据来源：[p0_ben_ineff/summary.json](stage228_study/p0_ben_ineff/summary.json)、[prd868_cutflow.tsv](stage228_study/p0_ben_ineff/prd868_cutflow.tsv)、[ben_ablation_8rung.tsv](stage228_study/p0_ben_ineff/ben_ablation_8rung.tsv)、[overlap_matrix.tsv](stage228_study/p0_ben_ineff/overlap_matrix.tsv)、[bineff_waterfall.tsv](stage228_study/p0_ben_ineff/bineff_waterfall.tsv)。

### 3.1 PRD-2 `868` 切流闭环（`2022–24_back`，`4,261` 文件，`186.175 fb^-1`）

在全量 `2022–24_back` 上（排除 `101,760` 个 `|dist_coll| >= 3564` 异常行后余 `2,536,640,365` 事例），逐级复现 PRD-2 选择并精确解释 Stage 227 Vault `625 → 868` 的主要缺口：

| 切流阶段 | `2022_pre8651` | `2022_ben` | `2023` | `2024_noCaloNu` | `2024_CaloNu` | `2022–24` 合计 | `Δ vs 868` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `all`（`|dist_coll|<3564`） | 78,111,167 | 208,433,874 | 246,448,342 | 832,287,971 | 1,171,359,011 | 2,536,640,365 | — |
| `caloNuClean` | 77,452,140 | 208,171,636 | 226,227,201 | 823,110,824 | 1,130,981,360 | 2,465,943,161 | — |
| `trackQual`（`r_max<95, r_IFT<95, θ<25, pz>100`） | 19,487,198 | 51,077,288 | 55,477,121 | 253,289,073 | 340,550,528 | 719,881,208 | — |
| `AuxOK`（`AuxReducedChargeLoader`） | 19,487,198 | 51,077,288 | 55,477,121 | 253,289,073 | 340,550,528 | 719,881,208 | **损失 `0`** |
| `q_red < 9.6 pC`（类似 Stage 227 L2 下限） | 49 | 130 | 157 | 240 | 213 | **789**（去 `pre8651` 为 `740`） | -79 |
| `q_raw < 30 pC` | 49 | 126 | 160 | 237 | 220 | **792** | -76 |
| `q_raw < 40 pC` | 49 | 131 | 162 | 248 | 223 | **813** | -55 |
| `q_red < 30 pC + fb < 40 pC`（含 run 8248） | 52 | 139 | 166 | 256 | 229 | **842** | -26 |
| **`PRD_excl8248`（PRD 规范排除 run 8248）** | **49** | **139** | **166** | **256** | **229** | **`839`** | **`-29`** |
| `Ben_raw40_inBen3827` / `Ben_raw40_all` | 0 / 49 | 131 / 131 | 162 / 162 | 248 / 248 | 240 / 240 | **781 / 830**（去 8248 为 `827`） | -87 / -38 |

关键取证结论：
1. **Stage 227 `625 → 839` 精确回收**：解除 Vault L2 在 `[9.6, 30) pC` 的盲化截断回收 **`+53`** 个背散射/基线事例（`789 → 842`）；补齐早期 `2022_pre8651`（runs `007729–008649`）回收 **`+49`** 个事例；`AuxOK` 波形查找损失严格为 **`0`**（`719,881,208 / 719,881,208`）。
2. **run `8248` 剔除 3 个精确事例**：`(8248, 11902480, pz0 = 391.60 GeV)`、`(8248, 15826634, pz0 = 452.39 GeV)`、`(8248, 39739155, pz0 = 234.20 GeV)`，使 `842 → 839`。
3. **残余 `Δ = -29`（`839 vs 868`）**：确认 `AuxOK`、run `8248`、fitted vs raw scint 均非原因，剩余 `29` 个事例源于公开 `_back` 目录与 PRD-2 内部生产 run/file 列表（或上游重组建 tag）的微小差异（精确逐 run 缺失文件清单当前标注为 **`未测量`**，列入 Stage 229）。

### 3.2 Ben Method A 逐项复现（`in_ben_3827`）与 CR1 `12 vs 8` 审计

使用独立 Geant4 11.4.0 生成的 `ben_1052mm_W_muminus` 散射核（`10^7` 事例），在精确 Ben `in_ben_3827` 文件集上复现 INT-6 Tabs. 15–16：

| 通道 | `CR2 [10,100)` 观测和 (vs Ref) | `CR2 [10,100)` 分箱向量 | `CR1 hpz` Data / GENIE | Tab. 16 SR `>100` 实测 (vs Ref) | Tab. 15 Alt SR 实测 (vs Ref) |
|---|---:|---|---:|---:|---:|
| `2223_pos` | **43** (vs 24, `+19`) | `[25, 3, 4, 1, 1, 3, 2, 3, 1]` | `0` / `1.020` | `0.00000` (vs `0.00000`) | `0.00291` (vs `0.00134`) |
| `2223_neg` | **68** (vs 40, `+28`) | `[36, 5, 4, 3, 7, 4, 4, 3, 2]` | `3` / `3.262` | `0.05926` (vs `0.02364`) | `0.00816` (vs `0.00374`) |
| `2024_pos` | **116** (vs 116, **`Δ=0`**) | `[72, 10, 6, 3, 4, 6, 5, 5, 5]` | `2` / `2.059` | **`0.00193`** (vs `0.00198`) | **`0.01015`** (vs `0.01047`) |
| `2024_neg` | **614** (vs 615, **`Δ=-1`**) | `[568, 14, 4, 4, 4, 4, 5, 6, 5]` | `7` / `6.466` | **`0.00803`** (vs `0.00812`) | **`0.11397`** (vs `0.11471`) |
| **合计 (`R0`)** | **841** (vs 795) | — | **`12`** / `12.808` | **`0.06921 ± 0.01205`** (`ed1: 0.01705`, `incl_cr1: 0.04447`) | **`0.13519 ± 0.00529`** |

- **`2024` 通道几乎逐事例闭合**：`2024_pos` 9 个分箱向量与官方完全一致（`Δ = 0`），`2024_neg` 仅在 `[10, 20) GeV` 差 `1` 个事例（`568 vs 569`），Tab. 16 与 Tab. 15 SR 预测与 INT-6 吻合至 `1%–3%`。`2223` 通道中 `[10, 20) GeV` 箱因放开 Ben 上游 ntuple `PZ_MIN = 20 GeV` 过滤而高出 `+13/+21`（将拟合下限改回 `[20, 100) GeV` 时总 SR 从 `0.06921` 变为 `0.00562`，`[0, 100)` 为 `0.13973`；全 `4,261` 文件 `full_4261` 为 `0.06125 ± 0.00878`；Ben 的 `25 mrad` 窗口覆盖变体 `w25 = 0.07669`）。
- **CR1 `12 vs 8` 精确诊断**：在 `in_ben_3827` 中精确测得 **`0 + 3 + 2 + 7 = 12`** 个 CR1 高 $p_z$ 事例，且 **`12 / 12` 全部满足 `pz <= 600 GeV`、`θ < 50 mrad`、`q_raw < 30 pC`、`q_red < 30 pC`**——直接证伪了“INT-6 Fig. 17 显示 `8` 个事例是 `600 GeV`/`50 mrad`/`30 pC` 切口导致”的猜测（`full_4261` 为 `15` 个 `raw40`、`14` 个 `red30`）。

### 3.3 8 阶单开关消融阶梯（`R0 → R7` + `WP3_MFIS`）

| 阶梯 | 单开关改动说明 | `B_SR (2022–24)` | `± σ_fit` | `± σ (ed=1)` | 相对前阶比 | `2223` | `2024` (`noCN / CN`) | CR1 Data / GENIE |
|---|---|---:|---:|---:|---:|---:|---|---:|
| `R0` | Exact Ben（`1052 mm W`, `3,827`, `raw40`, `bin0` bug, 无 CR1 GENIE 扣除） | 0.06921 | 0.01205 | 0.01705 | — | 0.05926 | 0.00996 | `12 / 12.81` |
| `R1` | 修复 `bin0` 伪峰（`0.1 mrad` 精细核，排除未散射 `Δθ < θ - 0.025`） | 0.05713 | 0.01033 | 0.01462 | `0.825×` | 0.05089 | 0.00624 | `12 / 12.81` |
| `R2` | 取消注释 CR1 GENIE 中微子扣除（`max(0, data - MC)`） | 0.05715 | 0.01034 | 0.01462 | `1.000×` | 0.05091 | 0.00624 | `12 / 12.81` |
| `R3` | 修复 2D 方位角立体角弧长因子与精确 `[θ-θ_c, θ+θ_c]` 积分窗 | 0.08484 | 0.01629 | 0.02303 | `1.485×` | 0.08040 | 0.00445 | `12 / 12.81` |
| `R4` | 全 `4,261` + `!deadVN` + `caloNuClean` + `!run8248` + 拟合闪烁体 + 精确 3 时期亮度 | 0.07047 | 0.01130 | 0.01597 | `0.831×` | 0.06603 | 0.00444 | `14 / 13.50` |
| `R5` | 收紧 `VetoNu` 原始电荷：`q_raw <= 40 → q_raw < 30 pC` | 0.06872 | 0.01120 | 0.01584 | `0.975×` | 0.06432 | 0.00440 | `15 / 12.51` |
| `R6` | 切换 PRD 约化电荷：`q_raw < 30 → q_red < 30 + fallback < 40 pC` | 0.06945 | 0.01115 | 0.01577 | `1.011×` | 0.06502 | 0.00443 | `15 / 12.51` |
| **`R7`** | **分时期 G4 核（`793.5 mm W μ±` + `400 mm CaloNu00.gdml`）+ 精确 3 时期权重** | **`0.06399`** | **`0.01087`** | `0.01537` | `0.921×` | `0.06326` | `0.00073` (`2.86e-4 / 4.43e-4`) | `15 / 12.51` |
| `WP3_MFIS` | WP3 4 因子 MFIS `B_geom(2022–24, WP0_q30)`（`0/96k`, `UL90 = 27.98`） | `0.00000` | `0.00000` | — | — | — | — | — |
| `WP3_MFIS_q40` | WP3 4 因子 MFIS `B_geom(2022–24, WP0_q40)`（`0/96k`, `UL90 = 27.98`） | `0.00000` | `0.00000` | — | — | — | — | — |

（注：`R7` 合并四通道口径 `R7_4ch = 0.06400`，与三时期之和 `0.06399` 高度一致。单开关消融表明：`WP0` 紧致切口下 8 项修正正负部分抵消，最终 `0.064 ± 0.011` 维持在 $\mathcal{O}(0.06)$，远低于统计误差。）

![PRD-2 868 切流回收与 Ben GeoBkgSim 8 阶单开关消融阶梯](stage228_study/p0_ben_ineff/fig01_prd868_and_ben_ablation.png)

### 3.4 96-bit 事例级正交性矩阵与 `WP2` Ben Method A 纠正

使用 `(uint32_t run, uint64_t event_id)` 96-bit 唯一键在解盲 `2022–24_back` 数据、2022–24 GENIE MC 与 2025–26 MC-only 上逐事例核验全部 CR/SR 交集：

| 工作点规则 | 数据集 | `ben_applicability_exceeded` | `CR1` GENIE 污染 | `CR2` GENIE 污染 | `n_CR1_new` | `n_CR2_new` | `n_SR_new` | `|CR1_old∩SR_new|` | `|CR2_old∩SR_new|` | `|CR1_new∩SR_new|` | `|CR2_new∩SR_new|` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `WP0` | `data_2224_unblinded` | `False` | **89.34%** | 12.33% | 80,621 | 3,937 | 839 | **0** | **0** | **0** | **0** |
| `WP1_box`* | `data_2224_unblinded` | `True` | **60.92%** | 0.65% | 149,208 | 96,299 | 1,043 | **0** | **0** | **0** | **0** |
| `WP2_circle` | `data_2224_unblinded` | `True` | **26.03%** | 0.16% | 255,861 | 301,502 | 3,902 | **0** | **0** | **0** | **0** |
| `WP0 / WP1 / WP2` | `mc_genie_2224` | `F / T / T` | 100% | 100% | `28.6 / 48.7 / 98.4` | `108.2 / 147.3 / 170.7` | `621.8 / 717.3 / 846.2` | **0** | **0** | **0** | **0** |
| `WP0 / WP1 / WP2` | `mc_genie_2526 (MC-only)` | `F / T / T` | 100% | 100% | `26.1 / 44.5 / 92.0` | `92.6 / 127.2 / 150.0` | `598.4 / 690.1 / 814.6` | **0** | **0** | **0** | **0** |

（`*` 注：`s228_p0` 与 `s228_phys_and_mc_extractor.cxx` 账本保留了旧版窄 `WP1_box` 标签 `r_max < 105, θ < 35 mrad`，而 `s228_p1` 与 `s228_p2` 共享规范 `box_aligned` `WP1`：`r_max < 210, r_IFT < 180, d_vn >= 65, d_box >= 55, θ < 45 mrad`。）

- **彻底澄清 Stage 227“10× 低估”与“正交性崩溃”**：
  1. 全部工作点与数据集上 **`|CR ∩ SR| ≡ 0`**，不存在事例级 CR–SR 泄漏；真正失效机制是 `CR1` 中极高的 GENIE 中微子污染（`WP0: 89.3%`、`WP1_box: 60.9%`、`WP2_circle: 26.0%`）以及 1D 纯钨散射模型无法描述 `r_max > 100 mm` 磁体壁物理。
  2. 在真实无截断 `2022–24_back` 数据上重跑 Ben Method A 于 `WP2_circle`：`q_raw < 30 pC` 得 **`13.269 ± 0.046`**、`q_raw <= 40 pC` 得 **`13.251 ± 0.046`**、`q_red < 30 + fb40` 得 **`13.251 ± 0.046`**（`CR1 >= 100 GeV, θ >= 45 mrad` 为 `80` 事例，`CR2` 为 `101,750 / 102,380` 事例，拟合 $\chi^2/\text{ndof} = 355.4$ 严重失拟）。Stage 227 报告的 `2.078` 系在 Vault 截断数据（`r_vn > 120` 缺失）上算得，而 Stage 227 拿来对比的 MFMC `20.032` 仅有 `N_eff = 1.0`（`UL90 = 8,731.74`）——因此 Stage 227 不能宣称“证伪了 10× 低估”；真正推翻 `WP2_circle` 的是 Stage 228 真实 Geant4 发现的低 $E$ 磁体壁 4–7× 动量上迁（见第 4.5 节）。

### 3.5 `B_ineff` 9 阶瀑布分解（`W0–W8`）、`ρ_01` 与 CaloNu 共模审计

首先精确拆解 Stage 227 `B_ineff(2022–24, Q_red) = 5.1352` 的构成：
- **`68.17%`（`3.5008` 事例）**：源于 `s227` 代码中硬编码的 INT-6 Fig. 14 `3.55 × 10^-8` CaloNu 偏置（按 `2024_CaloNu` 比例折合 `ε_calonu_offset = 7.401 × 10^-9`，乘以 `2022–24` 标度化 prompt 缪子数）；
- **`31.83%`（`1.6344` 事例）**：源于 `s227` 在 `W4` 宽松 T&P（无 `trackQual`、无 `pz > 100`、无 `θ < 25`）下测得的 `ε_uncorr = 3.455 × 10^-9`（全 Run-3 `N_mu = 8.535 × 10^8` 得 `2.9491`）。

在全量无预分频（`w = 1`）`2022–24_back` 数据上执行 9 阶瀑布 `W0 → W8`（`all_2224`）：

| 阶段 | 增量筛选条件 | `n_2p`（双层击中） | `k_miss0` | `k_miss1` | `k_00` | `ε_uncorr` | `B_ineff (fact)` | `UL90 (fact)` | `Veto10/11 k_00` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `W0` | 碰撞 `lt>0, d_in_vn>30, q_raw>=30` | 2,215,304,683 | 257,187 | 142,971 | 7,930,163 | `7.491e-9` | `16.595` | `16.694` | 3,507,348 |
| `W1` | `+ GRL, !Excl, trig, !deadVN, caloNuClean` | 2,164,335,798 | 251,960 | 140,824 | 7,788,534 | `7.573e-9` | `16.391` | `16.489` | 3,436,241 |
| `W2` | `+ run != 8248` | 2,158,736,060 | 251,488 | 140,472 | 7,774,936 | `7.579e-9` | `16.362` | `16.460` | 3,428,642 |
| `W3` | `+ 下游 MIP (V20/21_fit>40, Tim_fit, PS>2.5)` | 2,148,958,179 | 212,765 | 102,439 | 5,333,687 | `4.719e-9` | `10.141` | `10.210` | 2,362,248 |
| **`W4`** | **`+ trackQual (nL>=7, ndof>=9, χ²/ndf<15, r_max<95, r_IFT<95)`** | 1,002,489,406 | 5,193 | 749 | 32,732 | `3.870e-12` | **`3.880e-3` (`-2,614×`!)** | `4.141e-3` | 29,833 |
| `W5` | `+ SR 运动学 (pz>100, θ<25, q_raw>=30)` | 717,962,631 | 52 | 31 | 796 | `3.127e-15` | `2.245e-6` | `3.433e-6` | 332 |
| `W6` | `+ 深内区 (d_in_vn > 50 mm)` | 714,382,294 | 50 | 30 | 768 | `2.939e-15` | `2.100e-6` | `3.236e-6` | 320 |
| **`W7`** | **`W5` 切换 PRD 原始阈值 `q_raw > 40 pC`** | **717,962,622** | **45** | **26** | **817** | **`2.270e-15`** | **`1.630e-6`** | **`2.586e-6`** | **345** |
| `W8` | `W5` 切换 `AuxOK` + PRD 约化电荷 `q_red<30 / fb40` | 717,962,592 | 42 | 30 | 846 | `2.444e-15` | `1.755e-6` | `2.753e-6` | 358 |

物理与程序双重核查结论：
1. **完全闭合 PRD `2.3 × 10^-6`**：加入 `trackQual`（`W4`）一步即将松散 T&P 污染压低 **`-2,614×`**（`W3/W4 = 2,613.70`，去除大半径旁路与劣质径迹）；到 `W7` 时单层漏检仅余 `k_m0 = 45, k_m1 = 26`，**`B_ineff = 1.630 × 10^-6`（`UL90 = 2.586 × 10^-6`）**，与 PRD-2 公布的 `2.3 × 10^-6` 完全自洽。
2. **为何 `Veto10/11` 在 `W7` 仍有 `k_00 = 345`**：`Veto10/11` 位于 FASER$\nu$ 靶模块**下游**，因此所有在 FASER$\nu$ 靶内发生的真实 $\nu_\mu$ CC 事例天然击中 `Veto10/11` 而对上游 `VetoNu` 保持安静！故直接计数 `k_00` 包含真实中微子信号，不可当作纯硬件双板失效率。
3. **`2025 VetoGm W3` 交叉验证（严格在 `~PASS_KIN_SR_NOM` 外区，`blinding_leaked_data_2526 = 0`）**：在 `d_in_vn > 30 mm` 测得 `n = 1,236,821`、`k_m0 = 3,568`、`k_m1 = 2,194`、`k_00 = 133,886`，**`ρ_01 = 488.1`（90% CI `[470.9, 506.0]`）**。必须指出：该大 `ρ_01` 主要源于 `VetoGm` 标记的外环晕缪子经磁体壁散射后被错误反向外推至 `VetoNu` 内部（几何旁路误外推），而非闪烁体本征双层共模失效。
4. **CaloNu `q_red | q_raw > 40` 共模审计（`2024_CaloNu`, `n_raw40 = 4.568 × 10^8`）**：
   - `pz < 100 GeV`（`n = 1.163 × 10^8`）：`k_both = 1`（`p_both = 8.60 × 10^-9`, `UL90 = 3.35 × 10^-8`，与 INT-6 Fig. 14 的 `3.55 × 10^-8` 吻合）；
   - `pz >= 100 GeV`（`n = 3.406 × 10^8`）：`k_both = 1`（`p_both = 2.94 × 10^-9`, `UL90 = 1.14 × 10^-8`，独立乘积 `p_fact = 2.16 × 10^-16`，共模放大因子 `ρ_cm = 1.36 × 10^7`），定量弥合了 Stage 227 因子化 `1.44 × 10^-12` 与 INT-6 `3.55 × 10^-8` 之间的差距，再次印证主线坚持 `Q_raw` 的稳健性。

![B_ineff 9 阶瀑布分解、W0-W8 压低与 2025 VetoGm W3 ρ_01 交叉验证](stage228_study/p0_ben_ineff/fig02_bineff_waterfall_and_rho01.png)

![2024 CaloNu q_red | q_raw > 40 共模塌缩审计（pz < 100 vs pz >= 100 GeV）](stage228_study/p0_ben_ineff/fig03_calonu_qred_vs_qraw.png)

---

## 四、详细数据：P1 — 4 因子 `ε_reco`、硬件几何修补、`VR1/VR2` 闭环与真实 Geant4 MFIS

数据来源：[p1_epsreco_vr/summary.json](stage228_study/p1_epsreco_vr/summary.json)、[eps_reco_factors.tsv](stage228_study/p1_epsreco_vr/eps_reco_factors.tsv)、[vr_closure_before_after.tsv](stage228_study/p1_epsreco_vr/vr_closure_before_after.tsv)、[mfis_neff_m1.tsv](stage228_study/p1_epsreco_vr/mfis_neff_m1.tsv)。

### 4.1 4 因子分解、两项关键根因修复与 GPU/CPU FP64 一致性

Stage 228 将几何缪子接受度严格分解为 4 个物理可解释因子 $P_{\text{geom}} = P_1(\text{miss VN}) \cdot P_2(\text{enter 3ST SCT}) \cdot \varepsilon_{\text{reco}}(r, \phi, p_z, \theta, q, \text{era}) \cdot \varepsilon_{\text{cuts}}$，并在全链路中发现并修复了两项重大根因缺陷：
1. **`CaloNu00.gdml` 真实钨厚为 `400 mm`**：直接审查 Calypso 几何文件确认 `TI12MCCaloNu` 钨靶厚 **`400 mm`**（而非 Stage 227 沿用的 `500 mm`，修正了 `+100 mm W` = `+28.5 X0` 纯钨 [`100 / 3.504 = 28.54 X0`] 的多余物质厚度；对应 `p1_epsreco_vr/summary.json` `calonu_override` 叠层总厚差 `167.857 − 140.308 = 27.55 X0`）；该真实厚度已同步写入 `g4_slab`（`R7`）与 GPU/CPU 光线追踪器 $f^{(2)}$。
2. **修复 Stage 227 `r_vn_true` P0 缺陷**：Stage 227 $f^{(2)}$（`s227_mfmc_geom_muon.py:1342, 1954–1980`）在**散射前的真实入口坐标 `(x_vn, y_vn)`** 上评估 `WP0/WP1/WP2` 切口，而 `vn_miss` 强制真实坐标位于 `VetoNu` 外侧（`r_vn_true >= 140 mm, d_vn_true < 0`），数学上导致 **`vn_miss & WP* ≡ ∅`**（WP3 初版全 `12.8M` RB 光线零命中）。Stage 228 在 CUDA 与 CPU 两侧同步实现**16 步 RK2 零 MCS 磁场反向外推**（从 Station 1 经 Dipole 0 推回 IFT 与 VetoNu，与 Calypso `LeadTrack_rVetoNu` 1:1 对齐），经 `10,000` 条光线 × `k_rb = 4` 双几何（`fasernu` + `calonu`）全部 `46` 个输出数组验证：**GPU vs CPU 最大相对误差 `1.830 × 10^-14 < 10^-12`**（`passed_lt_1e12 = True`，GPU `0.180 s` vs CPU `1.503 s`），修复后 WP3-R4 Stage-1 GPU-only 验证运行日志立即给出非零物理值 `WP0 = 0.1434 ± 0.1434`（与 Ben `0.064–0.070` 同量级）而 `WP1_box = 0.0000`（深内缘抑制；注：Stage-1 中间诊断值记录于前期运行日志，终版 `summary.json` 保存的是接入 `96k` pilot 后的 Stage-2 最终值）。
3. **解析 8 模块 ATLAS SCT 硅片几何验证**：基于 `arXiv:2112.01116` 构建的解析 SCT 硅片多边形在 `stage15` `hits_micro`（`10` 文件，`50,107` 击中）上实测覆盖 **`94.82%`**（实测边界 `x ∈ [-119.4, +122.8] mm, y ∈ [-132.1, +131.4] mm`）。

### 4.2 `ε_reco` 多维剖面与全量 `20k` `E4ST`（`3ST vs 4ST`）对比

在 `mc_phys_s228`（`119.84M` 全量 MC，100% 保留 `longTracks == 0`）上精确测得 `P2_sct`、`ε_reco_sct` 与纯 `t_mc_fake` 质量/闪烁体效率 `ε_cuts_r_1d`（`core_cut_eff = 0.9622`, `bend_asym_coeff = -2.84 × 10^-4`）：
- **全合并 `all_mu` 径向剖面**：`ε_reco_sct` 为 `0.962 (0–70 mm)` → `0.903 (70–80 mm，中心接缝)` → `0.957 (90–95)` → `0.949 (95–100)` → `0.913 (100–105)` → `0.871 (105–110)` → `0.816 (110–120)` → `0.591 (120–135)` → `0.373 (135–150)` → `0.257 (165–180)` → `0.000 (180–220)`；同期 `P2_sct` 从 `0.892 (95–100)` 骤降至 `0.626 (120–135)` → `0.066 (165–180)` → `1.2 × 10^-5 (180–220)`。
- **几何、时期与电荷对比**：`FASERν`（`100047/48`）与 `CaloNu`（`100049/50`）在 `r_prod <= 100 mm, θ <= 5 mrad` 内全程一致在 **`< 0.5%`** 以内（核心 `0.9675 vs 0.9672`）；`2023` 与 `2024` 宽角样本高度一致（核心 `0.947 vs 0.945`，`120–135 mm` 为 `0.726 vs 0.745`），`2022 FLUKA` 因能谱偏软较低（`0.484` / `0.065`）；$\mu^+$ 与 $\mu^-$ 在核心区一致（`0.9624 vs 0.9616`），在 `110–135 mm` 因磁体回流场弯曲方向不对称呈现 `5–9 pp` 差异（`0.844 vs 0.788`、`0.641 vs 0.547`）。
- **全量 `20,000` 事例 `E4ST` 双重建（`3ST vs 4ST`，解耦 `r_max_s123_4st`）**：

| 径向区间 (`mm`) | `n_den` | `ε_3ST` | `ε_4ST`（解耦 `r_IFT`） | 绝对增益 (`4ST - 3ST`) | 比值 (`4ST / 3ST`) | `95 mm` `r_IFT` 耦合陷阱损失 |
|---|---:|---:|---:|---:|---:|---:|
| `70–85` | 667 | 0.9475 | **0.9580** | **+1.05 pp** | 1.0111 | `0.0000` |
| `85–95` | 662 | 0.9607 | **0.9728** | **+1.21 pp** | 1.0126 | `0.0000` |
| `95–100` | 384 | 0.9740 | **0.9870** | **+1.30 pp** | 1.0134 | `0.0000` |
| `100–105` | 411 | 0.9586 | **0.9732** | **+1.46 pp** | 1.0152 | `0.0000` |
| `105–115` | 797 | 0.8582 | **0.8883** | **+3.01 pp** | 1.0351 | `0.0000` |
| `115–135` | 1,446 | 0.7517 | **0.7773** | **+2.56 pp** | 1.0340 | `0.0000` |

`4ST`（Stage 16B `exp_stage16_kf_merge_fix`）在**每一个径向区间均优于 `3ST` `+1.1%` 至 `+3.0%`**，且解耦 `r_max(S1..S3)` 彻底消除 Stage 14 的 `r_IFT` 耦合效率陷阱（`ift_rmax_trap_frac_at_95mm = 0.0000`）。

![4 因子 ε_reco 随 r、φ、p_z、θ 的多维效率剖面](stage228_study/p1_epsreco_vr/fig04_epsreco_r_phi_pz_theta.png)

![ε_reco 分时期、FASERν vs CaloNu、电荷及 20k E4ST 3ST vs 4ST 对比](stage228_study/p1_epsreco_vr/fig05_epsreco_era_geom_q_3st4st.png)

### 4.3 5D 通量绝对归一契约诊断（`log_ratio_3d_grid` 与核心缪子缺口）

独立审计 `A-S228-WP3-R3/R4` 定位了一项深层通量建模特性：`s227` 的 `log_ratio_3d_grid` 是除去了绝对归一 `g_norm` 的**纯形状 `Data/FLUKA` 比值张量**。在 `s227_exact_1p8e7_proposal_independent_per_era`（全相空间严格归一至 `1.800 × 10^7 / fb^-1`、与提案分布无关）下，实测各时期比例因子与核心区（`r < 120 mm, θ < 25 mrad, E >= 100 GeV`）通量如下：

| 时期组 | `sc_era` | 全域未缩放 (`sc=1`) `/ fb^-1` | 全域缩放后 `/ fb^-1` | 核心 `E>=100` 缩放后 `/ fb^-1` | 实测 `2022–24 W5` 核心率 `/ fb^-1` | 物理原因 |
|---|---:|---:|---:|---:|---:|---|
| `2022_2023` | `0.4435` | `4.059e7` | `1.800e7` | `5.286e5` | `1.879e6` (`124.1M / 66.05`) | 软 `E^-2.35` 解析先验将 85% 权重压在 `E∈[25,100)`，叠加 LHC 交叉角反转 |
| `2024_noCaloNu` | `0.5121` | `3.515e7` | `1.800e7` | `5.507e5` | `5.056e6` (`253.3M / 50.10`) | 同上（2024 交叉角翻转使核心缪子通量翻倍） |
| `2024_CaloNu` | `0.5330` | `3.377e7` | `1.800e7` | `5.630e5` | `4.863e6` (`340.6M / 70.03`) | 同上 |
| `2025_2026` | `0.4313` | `4.173e7` | `1.800e7` | `5.503e5` | `未测量`（SR 盲化口径） | 同上（另注全域 vs `r<=340` 截断存在 `+1.19%` 至 `+2.71%` 边界偏移） |

这完美解释了为何加入 SCT 4 因子验收后 `VR1` 总体落于 `0.16–0.42×`（而非 `1.0×`）：**模型在高动量核心与近外环的绝对通量被软 `E^-2.35` 先验与形状张量压低了约 `3–9×`**，直接锁定为 Stage 229 第一优先级（构建绝对归一 `Data/prior` 5D 通量张量）。

### 4.4 `VR1` / `VR2` 闭环前后对比与 `VetoNu ±10 mm` 系统包络

| 验证区 / 子区 | 观测 `N_obs` | Stage 227 预测 (`pred/obs`) | Stage 228 预测 (`pred/obs`) | `med |Pull|` (`s227 → s228`) | 核心物理改善与残余诊断 |
|---|---:|---|---|---|----|
| **`VR1` 合计 (`9` 箱)** | 465,184 | `24,908,362` (**`53.55×`**) | `75,304` (**`0.162×`**) | `7.82 → 3.67` | 彻底消除 Stage 227 大半径发散；残余低于 1 系上述 `sc_era` 软谱先验压低 |
| `VR1 Sub-A` 外环 `[165, 200)` | 333,440 | `24,500,873` (`73.48×`, 峰 **`39,831×`**) | `20,532` (`0.062×`, 峰 **`0.064×`**) | — | 186–200 mm 由 `5.6M/6.1M` 压回 `0.00`，符合 SCT 外缘物理截断 |
| `VR1 Sub-B` `VetoGm` `[100, 150)` | 131,744 | `407,488` (`3.093×`) | `54,772` (`0.416×`) | — | `[112.5, 125)` 达 `0.575×`（`Pull = +2.97`） |
| `VR1` `2022–24` 3 时期（`lt1 / tight`） | `905k / 523k` (`2223`) 等 | `未测量`（s227 无 3 时期分拆） | `2223: 0.253/0.321`; `24noCN: 0.184/0.246`; `24CN: 0.197/0.324` | `5.98–19.1` | `2024_CaloNu tight [110,120)` 达 `0.919×`（`Pull = +0.38`） |
| **`VR2` `2025 VetoGm` 盲测** | **136,522** | `516,540` (**`3.784×`**) | **`152,377` (`1.116×`)** | **`6.76 → 4.76`** | `gm0_only: 83,018 vs 125,298 (0.663×)`、`gm1_only: 68,279 vs 11,204 (6.09×)`、`gm0_and_gm1: geom_only = 0.0` vs **`plus_crosstalk = 1,079.8`** vs `20` 观测（`p01_gm = 0.007086 ± 0.000074`，在正交外环 CR 测得，丢弃 `8.55M` `dist_coll` 行） |

- **`VetoNu` CAD `±10 mm` 几何系统包络**（`40k × 8` RB 光线，Run-3 `WP2`）：`shrink (-10 mm) / nom (0 mm) / expand (+10 mm) = 0.0 / 0.0 / 0.0`（与极稀有尾部在 `40k` 抽样下零命中一致）。

![VR1 外环及 2022–24 三时期闭环前后对比](stage228_study/p1_epsreco_vr/fig06_vr1_before_after.png)

### 4.5 `96,000` 事例真实 Geant4 MFIS Pilot 与重大物理发现（`WP2_circle` `3/3` 电荷翻转）

使用锁定提案分布 `mfis_proposal.npz`（`strata_hash = 27f95f05535c503e`，`4` 个定向掠射层 + `16.67%` 均匀防爆外环层）在 HTCondor 完成 `48 / 48` 生产作业（`96,000` 事例 = `48k TI12MC04` + `48k TI12MCCaloNu`，`18.02 CPU-h`，`n_nan_inf_weights = 0`）：
- **全样本原始计数**：重建 3ST `27,881`（`13,916 FN / 13,965 CN`），质量+闪烁体+`pz > 100` 共 `16,538`，静默 VetoNu（`q_raw < 30`）共 **`10,145`**（`5,062 FN / 5,083 CN`）。全 pilot 重建径迹总电荷翻转率：**`pdg = +13 (μ^-): 301 / 13,939 (2.159%)`**、**`pdg = -13 (μ^+): 297 / 13,942 (2.130%)`**。
- **各工作点 2-Fold RB-CV MFIS 实测结果（`mfis_neff_m1.tsv`）**：
  - **`WP0_q30 / q40`**：`0 / 96,000` 命中 → `2022–24` `B = 0`, `UL90 = 27.98`；`Run-3` `B = 0`, `UL90 = 39.53`（`N_eff = 0, ρ_12 = 0, M1 = 1.0`）；
  - **`WP1_box_q30 / q40`**：`0 / 96,000` 命中 → `2022–24` `UL90 = 27.98`；`Run-3` `UL90 = 39.53`（`N_eff = 0, ρ_12 = 0, M1 = 1.0`）；
  - **`WP2_circle_q30 / q40`**：**`3 / 96,000` 命中**（其中静默 VN 且 `r_max < 105 mm` 仅 **`1`** 例 `idx = 58139`）→ `2022–24` **`B = 9.801 × 10^5 ± 9.710 × 10^5`**（`UL90 = 2.591 × 10^6`, `N_eff = 1.02`）；`Run-3` **`B = 9.918 × 10^5 ± 9.712 × 10^5`**（`UL90 = 2.600 × 10^6`, `N_eff = 1.04`, `ρ_12 = 0.0`, `M1 = 1.0`）。

对全部 **`3`** 个真实 Geant4 `WP2_circle` 命中事例进行逐事例显微取证（清理前直接读取自节点本地临时合并缓存 `s228_wp3_staged.npz`，未冗余写入终版 `summary.json`）：

| `pilot` 索引 | 几何 / 分层 | 真值 PDG → 重建电荷 | 真值顶点 `(v_x, v_y)` [mm] | 真值 $E$ → 重建 $p_{z0}$ [GeV] | `r_max / r_IFT / r_VN` [mm] | $\theta$ [mrad] | $\chi^2/\text{ndf}$ (`nL/ndof`) | 真值 3 站最大 $r$ [mm] | `log_q_mfis` | `w_186` | 物理机制 |
|---:|---|---|---|---|---|---:|---|---:|---:|---:|---|
| **`58139`** | `CaloNu` / `strat 0` | `13 (μ^-) → +1` (**翻转**) | `(-155.7, +26.6)` | `324.3 → 205.1` (`0.63×`) | `70.9 / 57.9 / 99.6` | `29.2` | `3.53` (`9 / 9`) | `106.77` (`S3: 104.8, 20.6`) | `-12.69` | **`0.793`** | 真实高能掠射（唯一 `r_max < 105` 命中；仅因 `θ=29.2>25` 错失 `WP0`） |
| **`8342`** | `FASERν` / `strat 0` | `13 (μ^-) → +1` (**翻转**) | `(-164.0, -15.5)` | **`32.0 → 128.1` (`4.0×` 上迁!)** | `131.3 / 87.7 / 68.1` | `12.8` | `4.10` (`9 / 9`) | `131.15` (`S3: -103.9, 80.1`) | `-10.37` | **`9.19e3`** | 低能 Halbach 磁体壁穿透 + 电荷翻转 + 4× 动量上迁 |
| **`89786`** | `CaloNu` / `strat 4` | `13 (μ^-) → +1` (**翻转**) | `(-151.3, +46.8)` | **`40.1 → 297.8` (`7.4×` 上迁!)** | `115.9 / 89.2 / 77.6` | `9.0` | `5.12` (`8 / 9`) | `115.54` (`S3: -104.4, 49.6`) | `-15.27` | **`9.71e5`** | 防爆层低能磁体壁穿透 + 电荷翻转 + 7.4× 动量上迁（主导总权重） |

- **重大物理发现与诚实未达标说明**：
  1. **全部 `3 / 3` 均为 `μ^- → μ^+` 电荷翻转**（在 `2.159%` 基线翻转率下随机巧合概率仅 $p \approx 0.02159^3 \approx 1.01 \times 10^{-5}$），且 **`3 / 3` 真实径迹在追踪站内最大半径均超过孔径壁（`truth_r_st123_max = 106.77 / 131.15 / 115.54 mm > 100 mm`）**。物理机制清晰无比：负电荷缪子掠过 VetoNu 左侧（`x ≈ -155 mm`）后穿过 Halbach 磁体回流场壁（`B_y` 反向），ACTS CKF 在 `r > 100 mm` 边缘将其拟合为反向电荷（`q = +1`）且拉直的假高动量径迹（`32–40 GeV → 128–298 GeV`），从而反推回 `r_vn = 68–78 mm < 110 mm` 落入 `WP2_circle`！
  2. **诚实报告未达标项**：本次 `96k` MFIS Pilot **未能达到** 计划的 `N_eff(WP2) > 50`（实测 `1.02 / 1.04`）与 `M1 > 1.05×`（实测 `1.000`）。根因并非抽样缺陷，而是**低保真代理 $f^{(2)}$ 尚未包含径迹拟合器的电荷翻转与 `4–7×` 动量上迁响应函数**，导致 $Y_1$（真实 Geant4 翻转上迁）与 $Y_2$（无翻转代理）失相关（`ρ_12 = 0`），且权重被防爆层 `strat 4` 的 `idx = 89786` 单事例主导。
  3. **`bgeom_cell_lut.npz` 统计**：输出 6D 查表 `bgeom_yield` 形状 `(15, 4, 5, 8, 2, 4)` 与 `bgeom_bin30_yield` 形状 `(15, 4, 5, 2, 4, 30)`，100% 有限无 NaN，经 pilot 缩放（`rb_scale_fn = rb_scale_cn = 4.0`）后非零格数 `nnz = 1`、总和 **`4.1866`**（未缩放 GPU `k0` 总和 `1.0466`，方差和 `17.5275`），直接供 WP4 的 P3 跨阶段查表使用。

![VR2 VetoGm 盲测闭环与 96k Geant4 MFIS Pilot 诊断（WP2_circle 3 例电荷翻转；注：右图 fig07(b) 中 WP0/WP1 的 0.1 为对数纵轴对 N_eff = 0 的下界显示截断）](stage228_study/p1_epsreco_vr/fig07_vr2_and_mfis_neff.png)

---

## 五、详细数据：P2 — `B_fake` GMM 缺陷剖析、5 类 MC 真值与 8 项物理问题全解

数据来源：[p2_p3/summary.json](stage228_study/p2_p3/summary.json)、[bfake_gmm_bug_ablation.tsv](stage228_study/p2_p3/bfake_gmm_bug_ablation.tsv)、[bfake_mc_5class.tsv](stage228_study/p2_p3/bfake_mc_5class.tsv)、[bfake_discriminators.tsv](stage228_study/p2_p3/bfake_discriminators.tsv)、[bfake_local_gmm.tsv](stage228_study/p2_p3/bfake_local_gmm.tsv)。

### 5.1 逐项回答用户提出的 8 个 `B_fake` 核心物理与方法问题

| # | 核心物理问题 | Stage 228 磁盘实测定量答案 |
|---|---|---|
| **Q1** | 组合假径迹（`t_truthHitRatio < 0.7`）占比有多大？ | 在全合并 MC（`ALL_MC tight`）中 **`C1_combinatorial` 在所有半径均 `< 0.5%`**（`0–85 mm: 0.011%`、`95–100: 0.040%`、`100–105: 0.219%`、`105–115: 0.334%`、`135–165: 0.450%`；即使 `GENIE tight` 也仅 `0.16%–0.37%`），组合假径迹**不是** `r_max = 100 mm` 悬崖的主因 |
| **Q2** | 真实非缪子次级径迹（`|truthPdg| != 13`）占比与粒子成分？ | `C3_secondary_mat` 在 `ALL_MC tight` 中仅 `0.025%–0.090%`；在 `GENIE tight` 中为 `5.66% (0–85) → 3.33% (95–100) → 1.98% (100–105) → 0.58% (105–115)`，主要由带电 $\pi^\pm$（`79%–86%`）、$K^\pm$（`9%–13%`）、质子（`4%–10%`）和电子（`<1.5%`）构成（而 `PG` 中 `C3` 仅 `0.001%–0.006%`，以 `e±` 为主） |
| **Q3** | 磁体壁/物质穿透（`wall_punch`）何时启动？ | `pct_wall_punch_rgt100` 在 `95–100 mm` 仅 `1.88%`，跨越磁体孔径 `r = 100 mm` 后在 **`100–165 mm` 全部跃升至 `100.0000%`**（所有样本家族 `GENIE/FLUKA/PG` 一致） |
| **Q4** | 动量严重误测（`|Δp/p| > 0.5`）、电荷翻转与低能伪高能幽灵（`p_true < 50 → pz_reco > 100`）？ | **这才是 `r = 100 mm` 的真正主悬崖！** `C4_muon_mismeas_p`（`ALL_MC tight`）从 `14.07% (0–85) → 16.33% (95–100)` 陡增至 **`31.17% (100–105) → 46.25% (105–115) → 55.26% (135–165)`**；`pct_charge_flip` 同步从 `3.56% (95–100) → 7.75% (100–105) → 15.47% (105–115) → 20.61% (135–165)`；`ghost_p50_to_100` 从 `0.0017% (95–100) → 0.0546% (100–105) → 0.1673% (105–115) → 2.58% (135–165)`（在 `PG` `135–165` 高达 `9.06%`） |
| **Q5** | 重复/分裂/反向径迹（`C2_dup_split_rev`）占比？ | 极低：`ALL_MC tight` 仅 `0.0002% (0–85) → 0.0027% (100–105) → 0.0110% (105–115) → 0.0545% (135–165)`（`loose` 下也不超过 `0.068%`） |
| **Q6** | IFT（Station 0）在 3ST 中是否有判别力？ | 在常规 `3ST` `mc_t_mc_fake` 中 `IFT_in_st0` 的 ROC AUC = `0.5000`（无额外判别力，`IFT_n_cl0` 仅 `0.516–0.559`）；但在 **`4ST`（`stage16_gun_4st` / `s228_e4st`）中 `in_st0` 跃升至强判别量**（AUC **`0.7887`** `105–135` / **`0.7355`** `95–105`） |
| **Q7** | `4ST` GeoRotation（`stage16_matrix` + `20k E4ST`）对边缘假/误测径迹的抑制效果？ | 在 `20,000` 事例 `E4ST`（`tight_qual, pz>100, r_IFT<95`）中，假/坏径迹占比从 **`0.95% → 0.00%`**（`85–95`）、**`1.00% → 0.00%`**（`95–105`）、**`13.72% (3ST) → 6.59% (4ST)`**（`105–135`，直接腰斩！），且解耦 vs 耦合效率损失严格为 **`0.0 pp`**（`n_4st = 509/316/349` vs `n_3st = 210/200/328`） |
| **Q8** | 哪些 CKF/径迹质量判别量在 `95–135 mm` 最有效？ | 在 `t_mc_fake` 上：`sagitta_kink_dp_over_p` 最强（AUC `0.7062` `95–105` / `0.6476` `105–135`，@50% fake rej 保留 `83.9%` 信号），其次 `chi2_ndf`（`0.6374`）与 `ps0+ps1`（`0.6306`，GENIE 达 `0.7249`）；在全 CKF 诊断树 `stage16_mc24_col4/col5` 上：`chi2_ndf` AUC **`0.9556 / 0.9619`**（@80% fake rej 保留 `96.9%` 信号）、`n_meas` AUC **`0.8904 / 0.9783`**；`stage16_gun_4st` `n_meas` 达 **`0.9078`**（@80% 保留 `92.0%`）；而单点残差 `stage15_hits_micro abs_du` 仅 `0.5004` |

### 5.2 P2a：Stage 227 GMM 3 项代码 Bug 精确复现（`bfake_gmm_bug_ablation.tsv`）

逐项消融证明 Stage 227 在 `r_max = 95 → 105 mm` 的 `0 → 72.64` 阶跃及 `pz_min = 100 → 125 GeV` 的 `126.94 → 0` 归零**完全是三项叠加的程序/公式伪影**（`A0_s227_verbatim` 与 Stage 227 引擎 `s227_engine_ref` 逐位一致）：

| 扫描点 | `A0_s227_verbatim` (`use_phys=1`, `stride=67`) | `A1_fix_use_phys` (`use_phys=0`) | `A2_fix_raw_count_guard` | **`A3_fix_radially_local`** | 缺陷归因 |
|---|---:|---:|---:|---:|---|
| `r_max = 95 mm` | `0.0000` (`nf_raw=16`, `f_eff=0.5625`) | `107.5817` (`nf_raw=208`) | `107.5817` | **`0.0000`** (`nf_raw=0`) | `A0` 中 `r_eff=0.764` 与 `f_eff=0.563` 恰好截断于 0 |
| `r_max = 105 mm` | **`72.8204`** (`nf_raw=19`, `sum_w=1,273`) | `191.0408` (`nf_raw=271`) | `191.0408` | **`0.0000`** (`nf_raw=0`) | 仅增 `3` 个 `w=67` 事例使 `f_eff` 跌破阈值，且全局乘以全核 `N_cand_SR = 1,383.1`！ |
| `r_max = 210 mm` (`pz=100`) | **`124.5855`** (`nf_raw=22`, `sum_w=1,474`) | `262.4817` (`nf_raw=361`) | `262.4817` | **`0.0000`** (`nf_raw=2`) | 同上：外环 `+40 mm` 伪率错乘核心全部 `1,676.8` 事例 |
| `pz_min = 125 GeV` | **`0.0000`** (`nf_raw=15`, `f_eff=0.6000`) | `0.0000` (`nf_raw=263`) | `67.5344` | **`0.0000`** (`nf_raw=2`) | 原始计数 `nf_raw` 从 `22 → 15` 触发 `sum_w` 门限失真与 `f_eff` 抖动归零 |

### 5.3 P2b & P2d：5 类 MC 真值表（`ALL_MC tight`）与无预分频局部数据 GMM

| `r_max` 区间 [mm] | `C1` 组合 [%] | `C2` 重复 [%] | `C3` 次级 [%] | **`C4` 误测 `p` [%]** | `C5` 良好 $\mu$ [%] | 5 类总和 [%] | 电荷翻转 [%] | `wall_punch` [%] | 无预分频 Data `f_fake (θ<15)` [%] (`n_raw`) | 反向 TOF (`pz>100`) 原始数 (`UL90`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `0–85` | 0.011 | 0.0002 | 0.089 | 14.07 | 85.83 | 100.0000 | 2.73 | 0.0002 | `2.25%` (`0–70`, `554`) / `0.72%` (`70–85`, `444`) | `0` (`2.30`) |
| `85–95` | 0.016 | 0.0006 | 0.088 | 14.62 | 85.28 | 100.0000 | 2.99 | 0.0006 | `3.31%` (`737`) | `0` (`2.30`) |
| `95–100` | 0.040 | 0.0006 | 0.090 | 16.33 | 83.54 | 100.0000 | 3.56 | 1.88 | **`14.90%`** (`708`) | `0` (`2.30`) |
| **`100–105`** | 0.219 | 0.0027 | 0.063 | **`31.17`** | 68.55 | 100.0000 | **`7.75`** | **`100.00`** | **`26.94%`** (`1,179`) | `0` (`2.30`) |
| **`105–115`** | 0.334 | 0.0110 | 0.028 | **`46.25`** | 53.37 | 100.0000 | **`15.47`** | **`100.00`** | **`90.05%`** (`4,102`) | `1` (`3.89`) |
| `115–135` | 0.435 | 0.0184 | 0.025 | 42.46 | 57.06 | 100.0000 | 12.73 | 100.00 | `100.0%` (`115–125`, `4,301`) / `88.96%` (`125–135`, `2,244`) | `11` (`16.60`) + `5` (`9.27`) |
| `135–165` | 0.450 | 0.0545 | 0.026 | 55.26 | 44.20 | 100.0000 | 20.61 | 100.00 | `64.49%` (`135–150`, `899`) / `91.25%` (`150–165`, `72`) | `17` (`23.61`) + `5` (`9.27`) |

（注：全径向反向 TOF 溅射总计 `39.0` 原始事例，**在 `r_max < 105 mm` 内严格为 `0`**，`105 mm` 以上始现 `1 + 11 + 5 + 17 + 5 = 39`；无预分频局部数据 GMM 与 5 类 MC 真值在 `105 mm` 处同时出现陡峭悬崖：`26.94% → 90.05%`、`C4: 31.17% → 46.25%`。）

![Stage 227 GMM 3 项代码缺陷消融与无预分频径向局部 f_fake 剖面](stage228_study/p2_p3/fig08_bfake_gmm_bugs_and_local.png)

![5 类穷举互斥 MC 真值划分随 r_max 变化（C1 < 0.5%，C4 在 100 mm 形成主悬崖）](stage228_study/p2_p3/fig09_bfake_mc_5class_vs_rmax.png)

![CKF 径迹质量判别量 ROC AUC 与 20k E4ST 3ST vs 4ST 假径迹压低对比](stage228_study/p2_p3/fig10_bfake_discriminators_4st.png)

---

## 六、详细数据：P3 — 严格同口径全精度对比与 `R(p_z, θ)` 2-Fold 交叉验证

数据来源：[wp_apples_to_apples.tsv](stage228_study/p2_p3/wp_apples_to_apples.tsv)、[rpz_theta_cv.tsv](stage228_study/p2_p3/rpz_theta_cv.tsv)、[p2_p3/summary.json](stage228_study/p2_p3/summary.json)。

### 6.1 全精度同口径工作点对比总表（Run-3 `335.92 fb^-1`，同一 9 类 + 30-bin Woodbury）

| 基线 ID | 评估口径 | 追踪 | `r_max` / $\theta$ | `S` | `B_geom` | `B_ineff` | `B_nh` | `B_fake` | `B_nonnu` | `B_nu` | `B_UL90` | `N_eff` | **$\sigma_{\text{inc}}$ [%]** | **$\sigma_{30\text{bin}}$ [%]** | `EW_100_1000` / `>1000` [%] |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `WP0_s227_SAT_ref` | `SAT`（非精确参考） | `3st` | `95 / 25` | 1,149.72 | 0.0000 | 0.8337 | 0.0345 | 0.0000 | 0.8682 | 85.52 | 1.15 | — | `4.7101` | `19.2835` | `10.34 / 8.19` |
| `WP0_s227_exact` | 精确 `s227` | `3st` | `95 / 25` | 1,149.72 | 0.0000 | 2.9491 | 0.0345 | 0.0000 | 2.9836 | 83.26 | 15.10 | `0.00` | **`4.7037`** | **`19.2596`** | `10.33 / 8.19` |
| **`WP0_s228_exact`** | **精确 `s228`** | `3st` | `95 / 25` | 1,149.72 | 0.0000 | `5.1e-6` | 0.0345 | 20.6258 | 20.6603 | 83.26 | 68.62 | `0.00` | **`4.7558`** | **`19.3784`** | `10.37 / 8.24` |
| `WP1_s228_exact` | 精确 `s228` | `hyb` | `210 / 45` | 1,326.59 | 0.0000 | `6.0e-6` | 0.0001 | 285.0094 | **9,817.78**\* | 174.11 | 47,299.2 | `0.00` | `5.5433` | `24.5964` | `10.50 / 8.69` |
| `WP2_s227_exact` | 精确 `s227` | `hyb` | `210 / 45` | 1,601.58 | 4,157.67 | 3.3004 | 0.0065 | 433.1720 | 4,594.15 | 88.97 | 16,193.4 | `1.00` | `7.2347` | `22.6228` | `10.31 / 8.24` |
| **`WP2_s228_exact`** | **精确 `s228`** | `hyb` | `210 / 45` | 1,601.58 | **`991,809.7`** | `7.0e-6` | 0.0065 | 290.8754 | **`992,100.6`** | 88.97 | `2.600e6` | `1.04` | **`58,912.8`** | `447.21` | `141,929 / 103,844` |
| **`P3_TierA_RpzTheta_OOF`** | **2-Fold OOF** | `hyb` | `R=105 / 35` | **`1,337.65`** | `4.1866` | `2.0e-6` | 0.0054 | `43.3256` | `47.5176` | 94.98 | 104.72 | `lut` | **`4.6976`** | **`18.1504`** | **`10.00 / 8.11`** |
| `P3_TierB_PhiQEra_OOF` | 2-Fold OOF | `hyb` | `R=105 / 35` | `1,337.65` | `4.1866` | `2.0e-6` | 0.0054 | `43.3256` | `47.5176` | 94.98 | 104.72 | `lut` | `4.6976` | `18.1504` | `10.00 / 8.11` |

关键口径说明：
- **\* `WP1_s228_exact` 的 `B_nonnu = 9,817.78`**：精确拆解为 `B_beamgas_noncoll = 9,532.78`（主导壁垒，与 `s227` `ABL_box_aligned_hybrid_43st_gm0_era_split` 一致）+ `B_fake = 285.01` + `B_nh = 0.0001` + `B_ineff = 6.0e-6`；`B_cosmic = B_acc = 0.0`。因此 `WP1`（`B_beamgas` 壁垒）与 `WP2`（`B_geom = 9.92e5` 磁体壁翻转上迁壁垒）在精确 9 类物理下**均告失败**。
- **`WP0_s228_exact` 零命中方差口径**：当 `b_geom == 0.0` 时，R5 统一采用与 `s227` 和 `WP0_exact_fold_ref` 一致的 `var_mc = 0`（将 `UL90 = 39.53` 保留在 `B_UL90 = 68.62` 栏中），得 `4.7558%`；若按前期 WP4-R4 探索运行日志口径将 0 命中泊松上限 `UL90 = 39.53` 保守折算为高斯 $1\sigma$ 方差 `(39.53 / 1.28155)^2`，则 `WP0_s228_exact` 会额外上移 `+0.69 pp` 至 **`5.4445%`**（该对比值来自 R4 运行日志，终版提交的 `summary.json` 仅保存对齐后的 R5 值 `4.7558%`）。

### 6.2 严格 2-Fold 样本外交叉验证（`rpz_theta_cv.tsv`）与 `100–105 mm` 壳层警示

| 模型（2-Fold 均值） | `in σ_inc` [%] | **`oof σ_inc` [%]** | `F0→1 / F1→0` [%] | 乐观偏差 [pp] | **`oof σ_30bin` [%]** | `S_oof` | `B_nonnu` | `B_UL90` | `y_marg` 纯度 | `mean` 纯度 | `κ / κ(WP0)` |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `WP0_exact_fold_ref_AVG` | 4.7807 | **4.7807** | `4.7874 / 4.7739` | `0.0000` | **19.5578** | 1,149.72 | 20.66 | 68.62 | 0.8464 | 0.7316 | `1.0000` |
| `WP0_r95_th18_43st_AVG` | 4.8670 | 4.8670 | `4.8744 / 4.8597` | `0.0000` | 20.9165 | 1,053.13 | 20.48 | 42.27 | 0.8581 | 0.7383 | `0.9670` |
| **`TierA_Monotone_12cell_AVG`** | 4.6976 | **`4.6976`** | `4.6994 / 4.6957` | **`0.0000`** | **`18.1504`** | **`1,337.65`** | 47.52 | 104.72 | **0.8355** | 0.7224 | **1.0624** |
| `TierA_Smooth_3DOF_AVG` | 4.6976 | `4.6976` | `4.6994 / 4.6957` | `0.0000` | `18.1504` | `1,337.65` | 47.52 | 104.72 | 0.8355 | 0.7224 | 1.0624 |
| `TierB_3DOF_PhiQEra_AVG` | 4.6976 | `4.6976` | `4.6994 / 4.6957` | `0.0000` | `18.1504` | `1,337.65` | 47.52 | 104.72 | 0.8355 | 0.7224 | 1.0624 |

- **跨折一致收敛至 `R = 105.0 mm`**：`Tier A`（12 格单调 DP 与 3-DOF 平滑模型）及 `Tier B`（方位角/电荷/时期 3-DOF）在两折中全部收敛至均匀边界 **`r_max < 105.0 mm`**（`R_inf = 105.0, a = 0, b = 0, γ_bend = 0, δ_CaloNu = 0`；配 `r_IFT < 95 mm` 解耦、`r_vn < 120 mm`、`θ < 35 mrad`、`hybrid_43st`），严守在 `105–115 mm` 假径迹/磁体壁悬崖之下！相对 `WP0_exact_fold_ref`，**`σ_inc` 降 `-0.0831 pp`（`-1.74%` 相对）、`σ_30bin` 降 `-1.4074 pp`（`-7.20%` 相对）、信号增 `+16.3%`**，且满足解折叠纯度 `0.8355 >= 0.75` 与条件数比 `1.0624 <= 1.10`。因 `p3_tier_b_gain_vs_tier_a_pp = 0.0`（折间标准差 `0.00187 pp`），按防过拟合门禁判定 **`p3_promote_tier_b = False`**。
- **两项审慎技术注记**：
  1. **响应矩阵归一化注记（`audit-s228-wp4-r5` P2）**：`_unfolding_metrics` 计算条件数 $\kappa$ 时对 `M_resp` 按列归一化（$P(t \mid r)$）而非按行归一化（$P(r \mid t)$）；因 `WP0` 与 `P3` 使用完全对称的列归一矩阵，比值 `kappa_ratio = 1.0624` 不受偏置，Stage 229 将补齐标准行归一 $P(r \mid t)$ 复核。
  2. **`100–105 mm` 壳层风险警示**：尽管 `R = 105 mm` 在 2-fold CV 上为最优解，但该 `5 mm` 壳层已触及 `r = 100 mm` 磁体壁内缘——包含缩放查表 `B_geom = 4.19`、MC `C4 = 31.17%`、无预分频局部 `f_fake = 26.94%` 以及真实 Geant4 掠射事例 `idx = 58139`（`w_186 = 0.793`, `truth_r_max = 106.77 mm`）。因此进入正式解盲前，必须在 Stage 229 对 `100–105 mm` 壳层叠加 `4ST + n_meas / chi2/ndof / sagitta_kink` 专项清洗验收！

![2-Fold CV 动态 R(p_z, θ) 图谱与模型对比（全部一致选出 R = 105.0 mm）](stage228_study/p2_p3/fig11_rpz_theta_map_and_cv.png)

![WP0 / WP1 / WP2 / P3 严格同口径全精度 σ_inc 与 B_UL90 对比](stage228_study/p2_p3/fig12_apples_to_apples_sigma.png)

---

## 七、性能、资源、存储、盲化、清理审计与“未测量”清单

### 7.1 本地单核 CPU / GPU 实测性能表

| 步骤 | 环境 / 设备 | 进程壁钟 | 脚本内耗时 | 峰值 RSS | `Swaps` | GPU 显存残留 | 盲化泄漏 (`2025–26`) |
|---|---|---:|---:|---:|---:|---:|---:|
| `s227_fast_soa_builder`（`s227_reuse`） | Env A / 1-core | — | `1,068.90 s` | — | `0` | N/A | **`0`** (`L1–L5 = 0`) |
| `e4st` / `mfis_pilot` `hadd -f509` 归并 | Env A / 1-core | `5.60 s` / `7.22 s` | — | `333.5` / `336.8 MB` | `0` | N/A | **`0`** |
| **WP2 `s228_p0_ben_and_ineff.py`（终跑）** | Env A / 1-core | `41.63 s` | `36.96 s` | `10.00 GB` (`10,482,864 KB`) | `0` | N/A | **`0`** |
| **WP3 `stage1_extract`** | Env A / 1-core | `21.22 s` | `13.78 s` | `264 MB` (`270,740 KB`) | `0` | N/A | **`0`** |
| **WP3 `stage2`（`128M` RB 光线）** | Env B / 1-core + T4 | `4:03.27` | `239.11 s` | `17.96 GB` (`18,828,692 KB`) | `0` | **`0 MiB`** | **`0`** |
| **WP4 `extract`** | Env A / 1-core | `1:10.62` | `66.9 s` | `1.62 GiB` | `0` | N/A | **`0`** |
| **WP4 `run`（R5 终跑，0 警告）** | Env B / 1-core | `35:46.45` | `2,140.79 s` | `55.95 GiB` | `0` | **`0 MiB`** | **`0`** |

### 7.2 实时清理、存储与配额审计（全部清理后实测）

| 审计项 | 清理后实测结果 | 验收标准与状态 |
|---|---|---|
| HTCondor 队列（`bigbird26` / `bigbird11` / `bigbird18`） | **`0` 活动作业**（`0` queued, `0` running, `0` held） | PASS |
| 节点本地临时缓存 `$S228_CACHE` 及只读参考副本 | **已彻底删除（不存在，`0 B` 残留）**；`wp3_pool_mmap_*` 为 `0` | PASS |
| Stage 228 Condor 目录（`~/condor/nu_muAnalysis/stage228_study/`） | **`13 MB → 8.5 MB`**（已删全部 `12` 个 `bundle.tar.gz`，零 `.root/.npz`，保留紧凑 `.sub`/logs/清单与 `strata.json`） | PASS |
| EOS 临时目录（`ntuples/stage228*tmp`） | **不存在（`0 B` on EOS）**；`zero_xaods_on_eos = true` | PASS |
| 既有物理保险库（`ntuples/run3_physics_vault_v1`） | **完整无损** | PASS |
| 仓库产物目录 `workbook/stage228_study/` | **`4.5 MB`**（`p0: 1.5M`, `p1: 1.4M`, `p2_p3: 1.6M`；`0` 个 `.root/.bin/.npz/.pt`；`12/12` PNG 全部 300 DPI 非空白） | PASS（远低于 `10 MB` 门限） |
| Python 字节码缓存（`*s227*.pyc` / `*s228*.pyc`） | **`0` / `0`** | PASS |
| GPU 状态（`nvidia-smi`） | **`Tesla T4, 0 MiB / 15,360 MiB, 0 %`** | PASS |
| 本地临时卷占用（`df -h` 本地临时盘 `/dev/vdb`） | **`121G / 1.2T`（`11%` 已用，`1.1T` 可用）** | PASS |
| AFS Home 配额（`fs lq ~`） | **`6,754,116 / 10,485,760 KB`（`64%` 已用）** | PASS |
| EOS 卷占用（`df -h /eos/home-x/xcheng`） | `home-x` 总卷 `2.6P / 4.1P (63%)`；个人级 `eos quota` 在非交互子 shell 中需 X509 密码短语，故个人精确字节配额标注为 **`未测量`**（本阶段永久新增 EOS 占用仅 `4.5 MB` + 源码 `0.63 MB ≈ 5.1 MB`） | PASS |

### 7.3 明确标注“未测量”项清单

依据 `AGENTS.md` 规范，以下本阶段未实际测量的项目明确标注为 **`未测量`**，严禁推测替代：
1. **`2025–2026` 碰撞信号区（SR）观测事例数与解盲截面**：**未测量**（严格盲化保护，`blinding_leaked_data_2526 = 0`）。
2. **`cosmic_vault` 宇宙线独立数据流**：**未测量**（`0` 事例，延续 Stage 227 现状）。
3. **真实 LHC BCID-slot 活时间曝光比（$\tau_{\text{empty}}^{\text{true}}, \tau_{\text{unp}}^{\text{true}}$）**：**未测量**（`WP1` 的 `B_beamgas_noncoll = 9,532.78` 仍沿用触发计数代理 $\tau_{\text{trig}}$）。
4. **全量 `10^7` 级 Geant4 MFIS 样本及包含径迹拟合器翻转/上迁响应的 $f^{(2)}$ 闭环结果**：**未测量**（本阶段实测为 `96,000` 事例 pilot）。
5. **PRD-2 `839 vs 868` 残余 `Δ = -29` 事例的上游 run/文件列表精确差异**：**未测量**（待获取 PRD-2 内部完整输入文件清单逐 run 比对）。
6. **非交互式子 shell 下的个人 EOS 精确字节配额（`eos quota`）**：**未测量**（需交互输入 PEM 密码；本阶段 EOS 净增量已由 `du -sh` 精确测得为 `~5.1 MB`）。

---

## 八、核实文献引用（12 条编号条目，共 14 篇独立文献）与对当前分析的可行性评估

以下全部 12 条编号文献条目（共涵盖 14 篇独立文献，其中第 12 条合并引用 3 篇动态基准体积文献）的 arXiv 编号与 DOI 均已逐条核实：

| 类别 | 文献与核实链接 | 核心方法 | 对 FASER $\nu_\mu$ Stage 228/229 的可行性与采纳结论 |
|---|---|---|---|
| **否决效率与 T&P 污染** | 1. **FASER Collaboration** (2023), *First Direct Observation of Collider Neutrinos with FASER at the LHC*, [arXiv:2303.14185](https://arxiv.org/abs/2303.14185) | 干净单径迹缪子数据驱动测量上游 VetoNu 单层与双层失效率（`<10^-6`） | **已采纳为 P0 基线**：指导本阶段建立 `W0–W8` 瀑布以分离 T&P 污染与本征效率 |
| | 2. **FASER Collaboration** (2024), *First Measurement of the Muon Neutrino Interaction Cross Section and Flux as a Function of Energy at the LHC with FASER*, [arXiv:2412.03186](https://arxiv.org/abs/2412.03186) | 逐时期测量单层与符合否决失效率，静态圆柱基准区 $p>100\text{ GeV}, r<95\text{–}120\text{ mm}$ | **已采纳为 P0/P3 基准**：直接驱动按时期拆解 `B_ineff` 并对比静态 `95 mm` 与动态 `R(p_z, θ)` |
| | 3. **FASER Collaboration** (2022), *The FASER Detector*, [arXiv:2207.11427](https://arxiv.org/abs/2207.11427) | VetoNu/Veto/Timing/Preshower 闪烁体与偶极磁体精确物理几何与边缘响应 | **已采纳为 P1 几何锚点**：解释边缘缝隙与磁体壁诱导的空间关联 |
| | 4. **SND@LHC Collaboration** (2025), *Installation and performance of the 3rd Veto plane at the SND@LHC detector*, *JINST* 20 P07011, [arXiv:2502.10188](https://arxiv.org/abs/2502.10188) | 姊妹前向中微子实验原位测量多层否决失效率，证明 DAQ/几何边缘相关性主导朴素乘积 | **高度适用**：直接印证本阶段 `VetoGm W3` `ρ_01 = 488.1` 与 CaloNu `q_red` 共模分解的必要性 |
| | 5. **NA62 Collaboration** (2020), *An investigation of the very rare $K^+\to\pi^+\nu\bar{\nu}$ decay*, [arXiv:2007.08218](https://arxiv.org/abs/2007.08218) | 数据驱动 T&P 测量超低（`<10^-5`）光子否决失效率并严格控制探针分母污染 | **已采纳为 P0 方法模板**：直接对应 `W4` 净化将 `B_ineff` 压低 `-2,614×` |
| **多保真代理与追踪效率** | 6. **B. Peherstorfer, K. Willcox, M. Gunzburger** (2016), *Optimal model management for multifidelity Monte Carlo estimation*, *SIAM J. Sci. Comput.* 38(5), A3163–A3194, [DOI:10.1137/15M1046472](https://doi.org/10.1137/15M1046472) | 零偏 MFMC 控制变量最优样本分配框架 | **已落地 P1**：揭示 `ρ_12 = 0` 源于 $f^{(2)}$ 缺少电荷翻转/动量上迁响应 |
| | 7. **B. Peherstorfer, K. Willcox, M. Gunzburger** (2018), *Survey of multifidelity methods in uncertainty propagation, inference, and optimization*, *SIAM Review* 60(3), 550–591, [DOI:10.1137/16M1082469](https://doi.org/10.1137/16M1082469) / [arXiv:1806.10761](https://arxiv.org/abs/1806.10761) | 综述多保真重要抽样（MFIS）与稀有尾估计的防爆混合提案策略 | **已落地 P1**：用于构建 `0.85 q* + 0.15 q_unif` 防爆提案并指导 Stage 229 针对性加密磁体壁 `E∈[25,100]` |
| | 8. **FASER Collaboration** (2022), *The Tracking Detector of the FASER Experiment*, *Nucl. Instrum. Meth. A*, [arXiv:2112.01116](https://arxiv.org/abs/2112.01116) | 4 站 ATLAS SCT 硅微条追踪器尺寸、接缝、圆孔径与低动量磁偏转特性 | **已落地 P1**：直接提供 8-模块解析硅片多边形（与 `stage15` 吻合 `94.82%`） |
| **ACTS/CKF 假径迹判别** | 9. **X. Ai et al.** (2022), *A Common Tracking Software Project*, *Comput. Softw. Big Sci.*, [arXiv:2106.13593](https://arxiv.org/abs/2106.13593) | ACTS CKF `nMeasurements`、`nHoles`、`nOutliers`、共享击中与 $\chi^2/\text{ndf}$ 状态诊断 | **已落地 P2c**：验证 `n_meas`（AUC `0.89–0.98`）与 `chi2/ndof`（`0.94–0.96`）为最强判别量 |
| | 10. **C. Allaire, F. Bouvet, H. Grasland, D. Rousseau** (2023), *Ranking-based neural network for ambiguity resolution in ACTS*, [arXiv:2312.05070](https://arxiv.org/abs/2312.05070) | 基于 CKF 质量特征的轻量级神经网络歧义解算器排序抑制假/重复径迹 | **高可行性（Stage 229）**：适合为 `100–105 mm` 壳层构建轻量级多变量径迹质量打分器 |
| | 11. **ATLAS Collaboration** (2017), *Performance of the ATLAS track reconstruction algorithms in dense environments in LHC Run 2*, *Eur. Phys. J. C* 77, 673, [arXiv:1704.07983](https://arxiv.org/abs/1704.07983) | 基于真值击中匹配将径迹正交划分为初级、次级、组合假径迹与动量误测类 | **已落地 P2b**：直接提供 5 类穷举划分体系，揭示 FASER 边缘由 `C4` 误测缪子主导 |
| **动态基准体积与解折叠** | 12. **T2K Collaboration** (2015), [arXiv:1509.06940](https://arxiv.org/abs/1509.06940); **MINERvA Collaboration** (2015), [arXiv:1501.06114](https://arxiv.org/abs/1501.06114); **T2K/MicroBooNE/MINERvA Benchmark** (2024), [arXiv:2407.10962](https://arxiv.org/abs/2407.10962) | 空间基准边界与动量/角度相空间约束耦合，保证效率悬崖外与解折叠迁移稳定性 | **已落地 P3**：指导将纯度 `>= 75%` 与条件数比 `<= 1.10` 纳入 `R(p_z, θ)` 2-fold CV 门禁 |

---

## 九、阶段性结论

1. **P0 全口径闭环并彻底澄清 Stage 227 历史误判**：在全量 `2022–24_back` 上实现 `PRD_excl8248 = 839`（回收 `+53` 背散射与 `+49` 早期 2022 事例、`AuxOK` 零损失）、逐箱复现 Ben Method A（`2024_pos Δ=0, 2024_neg Δ=-1`, 8 阶消融 `R7 = 0.06399 ± 0.01087`）；96-bit 键实测全部 WP **`|CR ∩ SR| ≡ 0`**，确认 Ben 的失效机制为 CR1 高中微子污染（`89.3%/60.9%/26.0%`）及 1D 纯钨模型局限，同时在真实数据上纠正 `WP2` Ben 值至 `13.269 ± 0.046`；`B_ineff` 9 阶瀑布精确拆解 Stage 227 `5.1352` 并于 `W7` 收敛至 **`1.630 × 10^-6`（`UL90 = 2.586 × 10^-6`）**，完美闭合 PRD `2.3 × 10^-6`。
2. **P1 定位并修复两项几何/物理根因，真实 Geant4 发现 `WP2_circle` 致命物理机制**：纠正 `CaloNu00.gdml = 400 mm W` 与 Stage 227 `r_vn_true` P0 bug（16 步 RK2 反向外推 GPU/CPU 精度 `1.830 × 10^-14`），`VR1` 压降 `330×`（`53.55× → 0.162×`，峰值 `39,831× → 0.064×`），`VR2` 收敛至 `1.116×`；`20k E4ST` 证实 `4ST` 在全径向区间优于 `3ST` `+1.1%–3.0%` 且零 `r_IFT` 耦合损失；`96k` 真实 Geant4 MFIS 揭示 **`WP2_circle` 的 `3 / 3` 命中全为 `μ^- → μ^+` 电荷翻转（$p \approx 1.0 \times 10^{-5}$）且 `2 / 3` 伴随 `32–40 GeV` 磁体壁 `4.0×/7.4×` 动量上迁**，从物理根源宣判 `r_max = 210 mm` 不可行，也诚实解释了为何 `N_eff(WP2) = 1.04` 与 `M1 = 1.0` 未达目标。
3. **P2 彻底破解 `r_max = 100 mm` 假径迹悬崖**：100% 复现 Stage 227 GMM 3 项代码伪影；5 类 MC 真值与无预分频数据一致表明组合假径迹 `C1 < 0.5%`，`r = 100 mm` 磁体壁后的真正主导污染是 **`C4` 动量误测与电荷翻转缪子**（`16.33% → 31.17% → 46.25%`；无预分频 `f_fake: 14.9% → 26.9% → 90.1%`），且 `4ST`（`13.72% → 6.59%`）、`chi2/ndof`（AUC `0.956`）、`n_meas`（AUC `0.890–0.908`）与 `sagitta_kink`（AUC `0.706`）提供强力抑制手段。
4. **P3 同口径全精度确立当前最优候选工作点 `R = 105 mm`（附 `100–105 mm` 清洗条件）**：精确 9 类 + 30-bin Woodbury 下 `WP1` 败于 `B_beamgas = 9,532.78`、`WP2` 败于 `B_geom = 9.92e5`，而 2-fold CV 零乐观偏差（`0.0000 pp`）选出均匀 **`r_max < 105 mm, r_IFT < 95 mm, r_vn < 120 mm, θ < 35 mrad, hybrid_43st`**，使总精度优于 `WP0` `-0.0831 pp`（`4.6976% vs 4.7807%`）、30-bin 双微分精度大幅改善 **`-7.20%` 相对**（`18.1504% vs 19.5578%`）、信号提升 **`+16.3%`**（`1,337.65 vs 1,149.72`）。

---

## 十、下一步计划（Stage 229）

| 序号 | 具体任务 | 所需输入 | 明确验收标准 |
|---|---|---|---|
| **1** | **构建绝对归一 `Data/prior` 5D 缪子通量张量**（修复 `sc_era` 软谱先验与交叉角反转 `3–9×` 压低） | `2022–24_back` 无预分频核心/外环缪子谱、2025 `fort.30` 与 `2022–26` 逐时期交叉角记录 | 各时期核心 `E>=100` 预测率与实测 `W5` 闭合在 `±15%` 内；`VR1` 全 9 箱及 3 时期 `pred/obs` 落入 `[0.7, 1.4]` 且 `VR2` 维持 `[0.85, 1.15]` |
| **2** | **在 $f^{(2)}$ 中加入径迹拟合器电荷翻转与磁体壁 `pz` 上迁响应 + 针对性 `E∈[25, 100]` 磁体壁 MFIS 加密** | `t_mc_fake` 4D 迁移核 `P(q_reco, pz_reco \| q_true, E_true, r_max)`、`48` 作业新加密 `mfis_pilot`（聚焦 `E∈[25,100], r_wall > 100 mm`） | `WP0/WP1` 及 `R = 105 mm` 的 MFIS `UL90` 从 `27.98–39.53` 压低至 `< 2.0`；`WP2` 或 `100–105 mm` 壳层的真实 `ρ_12 > 0.5`、`N_eff > 50`、`M1 > 2×` |
| **3** | **`100–105 mm` 壳层专项清洗与 `4ST` GeoRotation 联合验证** | `E4ST` + `stage16_matrix` CKF 特征（`n_meas, chi2/ndof, sagitta_kink, in_st0`）、行归一 $P(r \mid t)$ 响应矩阵复核 | 在 `100–105 mm` 壳层将 `C4` 误测率由 `31.17%` 压降至 `< 10%`、局部 `f_fake` 由 `26.94%` 压降至 `< 5%`、`B_geom` 压降至 `< 0.5`，同时保持 `σ_30bin < 18.2%` 与行归一 `κ_ratio <= 1.10` |
| **4** | **`WP1` `B_beamgas_noncoll = 9,532.78` 根源审计与真实 LHC BCID 活时间表接入** | `data_wide`/`data_vault` 非碰撞 `UnpB1+B2` 通过事例显微日志 + LHC Timber/COOL 逐填充 BCID 活时间比 | 逐事例查明 `r_IFT >= 105 mm` 触发 `9,532.78` 的物理/程序来源，并用真实 $\tau_{\text{unp}}^{\text{true}}$ 替换 $\tau_{\text{trig}}$ 代理，重新评估 `box_aligned` 路线可行性 |
| **5** | **PRD-2 `839 vs 868`（`Δ = -29`）逐 Run/文件精确差分** | PRD-2 内部完整输入文件列表（待获取）与 `s228_data2224` 逐 run 账本 | 若获取上游清单，100% 定位缺失 `29` 事例的精确 `(run, file, event_id)`，确认零分析代码逻辑差异 |
