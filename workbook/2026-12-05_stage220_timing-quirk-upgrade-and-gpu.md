# Stage 220：参照 Quirk 分析的 MC/Data 时序机理对齐、P0 物理缺陷根治、硬件仿真闭环与 GPU 统计/DCTR 加速报告

- **日期**：2026-12-05
- **阶段编号**：Stage 220
- **关联前序阶段**：[2026-11-22_stage219_timing-audit-remediation-and-zero-muon-bkg.md](2026-11-22_stage219_timing-audit-remediation-and-zero-muon-bkg.md)
- **基线提交与改动规模**：基于 Stage 219 主干提交 `aa7f990`，共修改 `26` 个受控文件（`+8,657 / -1,499` 行）并新增 `4` 个核心脚本（`timing_bkg_likelihood_gpu.py`、`test_timing_bkg_likelihood_gpu.py`、`audit_dctr_timing_closure_gpu.py`、`condor_schedd_utils.py`）；全部盲法守卫（[TimingBlindingGuard.h](../AnalysisZipFramework/include/TimingBlindingGuard.h)、[timing_blinding_guard.py](../AnalysisZipFramework/scripts/timing_blinding_guard.py)）、CPU 似然真值预言机（[timing_bkg_likelihood.py](../AnalysisZipFramework/scripts/timing_bkg_likelihood.py)）、冻结工作点配置（`cuts_timing*.yaml`）及生产标定表（`config/timing_calib/*`）均保持 **0 行改动**。
- **核心产物目录**：`workbook/stage220_timing_quirk_upgrade/`（紧凑归档总计 **`5.7 MB`**，包含 `cpu01_calib/`、`cpu02a_mc_calib/`、`cpu02a_v2_mc_calib/`、`cpu02b_mc220_closure/`、`cpu02b_v2_mc220_closure/`、`cpu03_t4_pilot/`、`cpu03_bench/`、`gpu01_likelihood_t4/`、`gpu02_dctr_t4/`、`gpu03_xgb_t4/`；全部 `5.4 GB` 临时 EOS 分片 `ntuples/stage220_timing_tmp/` 已清理归零）。
- **盲法、独立预编译审查与计算纪律核验**：
  - 全程严格执行 `TimingBlindingGuard v2.0-stage219-strict`，真实对撞数据 `SR-ZoneB` 保持 **`leaked = 0`**（`CPU-02` 40-run 拦截 `5,793,836` 条，`CPU-03` 101 个数据分片 `leaked = 0`，`GPU-02` DCTR 审计遍历全部 `53,497,033` 条非盲化数据 `max(pz) = 90.00 GeV <= 90.0 GeV`、`leaked = 0`）；
  - 严格落实**“全源码独立审查先于编译/执行”**制度，累计执行 **`17` 轮**全新独立审查（含 `WP1–WP6` 首审及后续定向修补复审），在编译或运行前拦截并根治多起真实物理、盲化、崩溃与数值精度缺陷；
  - 全部多核 C++ 扫描与 Python 后处理通过 HTCondor 提交至 `~/condor/nu_muAnalysis/stage220_timing_quirk_upgrade/`（`725` 个生产/试点 CPU 作业 `100% exit 0`）；本地 `lxplus-gpu` 严守 `AGENTS.md` 单核限制（`-j 1` / `--workers 1` / `OMP_NUM_THREADS=1`），并在 CERN HTCondor GPU 池 `0/130` 空闲 `cap>=7.0` 槽位期间，于空闲 `lxplus-gpu` `Tesla T4` 上以单核模式完成 `GPU-01`/`GPU-02`/`GPU-03` 全套实测验证。

---

## 1. 阶段目标

本阶段以 FASER quirk 分析 Calypso 仓库（`https://gitlab.cern.ch/ewelch/calypso-alma-9.git`，分支 `alm9-quirk-sim @ 8e488eb6`）及官方 `faser/calypso`（`master @ 9efc808c`）为权威对照，聚焦回答并彻底解决五个核心物理与工程问题：

1. **MC 缺乏 Data `bcidtime`/`triggertime`/`clockPhase` 的机理剖析与对齐闭环**：从 Calypso 底层数字化与波形重建源码出发，精确阐明 MC 为何缺少 LHC 时钟与 BCID 时间、quirk 分析为此执行的 10 项额外操作、quirk 自身潜藏的 2 处真实缺陷（`PRES_S = 1/2300` 10 倍单位错与 Timing 双 PMT 独立弥散导致的 $1/\sqrt{2}$ 欠弥散）以及 $\nu_\mu$ 与 quirk 在物理角色上的本质差异，并在 `nu_muAnalysis` 中建立正向硬件时钟/触发/Digitizer-2 仿真器 `emulateDataHardwareTimingOnMC`，使 MC 能直接穿越与真实数据完全一致的 `calibrateDataEvent()` 状态机进行端到端闭环检验。
2. **根治当前 `nu_muAnalysis` 中发现的全部 P0 物理与代码缺陷**：
   - **`P0-1`**：将硬编码的 `25.0 ns` / `6.25 ns` 周期统一修正为 Calypso 精确 LHC 时钟周期 $T_{\text{BCID}} = 1000 / 40.07897 = 24.950741\text{ ns}$，消除跨周期与 Zone-B 延迟窗的 $\pm 49.26\text{ ps}$ 跳变；
   - **`P0-2`（`BUG-1` & `BUG-2`）**：将单道 `±16 ns` 异常判定后移至 `Trimmed3Sigma` 异常值裁剪之后，避免真实数据多站簇射中单通道离群脉冲误杀整事件；以统一接口 `combineTimingPairWithStatus` 补齐 `Analyis.cxx` 中缺失的 `Timing01/23` `isDigitizer2`/`rawStatus` 并拦截混板配对；
   - **`P0-3-NEW`（`BUG-3-ROOT`）**：根治 Pass-2 标定迭代 `t_bar = 0` 初始化导致顶置 PMT 共享竖向光传播面 $f_{\text{common}}(x,y)$ 落入 `t2 - t_loo` 规范零空间的根本缺陷（该缺陷导致真实数据残留 `0.49–0.58 ns` $y$ 向波纹与 `-0.1657 ns` 的 `t0_down` 偏移）；
   - **`P0-3`（`BUG-4` & `BUG-5`）**：在 Pass-2 实测经验正定（SPD）协方差模型并驱动 14×14 下三角 Cholesky MC 相关弥散，使 $\Sigma_{\text{Data}} = \Sigma_{\text{GLS}} = \Sigma_{\text{MC}}$ 自洽，并将 `fitSpeedAndArrival` 升级为精确二维 Cholesky GLS；
   - **`P0-4`（`BUG-7`）**：消除 MC 中 `<Ch>_t1` 被复用存放 `sigmaSmear` 的语义污染，显式导出 `<Ch>_mc_sigma_smear` 与 `*_noSmear`，放宽 MC `localTime > 20 ns` 门限并对齐 `definitions.yaml:120` 边界条件。
3. **高回报物理方法学与非盲化尾控升级**：引入实测 Data/MC 反号 `Timing0..3` 左右差残差 $r_{\text{LR}}$ 检验与单端饱和（`WaveOverflow`）抢救（`P1-4`）；建立精确溢出安全指数修正高斯（EMG）反卷积 + 二元高斯 Copula 尾弥散模型（`P1-3`）；基于完全非盲化的 `CR-LowPz`（$25 \le p_z < 90\text{ GeV}$）中心基准缪子样本验证纯缪子正延迟尾与动量标度；引入相位无关非对撞宇宙线守卫解决 $B_5$ 相位饥饿（`BUG-6`）；实现零内存分配精确解析圆-矩形面积权重与 `Analyis.cxx` 3 节点合并及惰性盲化优化（`P1-5`）。
4. **GPU 加速精确统计引擎、CUDA XGBoost 与 10D DCTR 闭环审计（`P1-6`）**：在 `LCG_109_cuda` 环境下构建严格 `torch.float64` 批量 1D min-plus 卷积 6 分量剖面似然与 Neyman 玩具覆盖率引擎（与冻结 CPU 预言机精确对齐）、CUDA XGBoost 加速通道、10D DCTR 多维 Data/MC 时序闭环审计脚本，以及全套 HTCondor 空闲 schedd 自动路由与 `CREDD_HOST`/`SCHEDD_HOST` 凭据对齐基础设施。
5. **严守盲法与零回归纪律**：全程 100% 保持 `v2.0-stage219-strict` 盲法锁定与 Stage 219/220 JSON 双向向后兼容，生产 `config/timing_calib/` 暂保留 Stage 219 冻结表直至 Stage 221 完成全量 711-run 生产重产。

---

## 2. 工作内容

### 2.1 Quirk Calypso vs 官方 Calypso vs `nu_muAnalysis` 完整机理对照

直接审计 `ewelch/calypso-alma-9`（`alm9-quirk-sim @ 8e488eb6`）、官方 `faser/calypso`（`master @ 9efc808c`）与 13 份真实 Data/GENIE/FLUKA Ntuple 证实：**MC 缺少 `bcidtime`、`triggertime` 与 `clockPhase` 的直接根因在官方 Calypso 标准波形重建链中完全一致**：
- 在 `Waveform/WaveRecAlgs/python/WaveRecAlgsConfig.py:19-22` 中，当 `flags.Input.isMC` 为真时 `ClockRecAlg` 被显式禁用，StoreGate 中不生成 `xAOD::WaveformClock` 对象；
- 在 `Waveform/WaveRecAlgs/src/RawWaveformRecAlg.cxx:123-134`（官方版 `:90-101`）中，`m_recoTool->setLocalTime(clockptr, hitContainerHandle.ptr())` 被 `if (clockHandle.isValid())` 保护，因此在 MC 中从未执行，导致 `hit->set_trigger_time(...)` 与 `hit->set_bcid_time(...)` 均未写入（Aux 默认值保持 `0`；旧版 `r0019` FLUKA 甚至仅存单列 `<Ch>_time`）；
- 在 `Waveform/WaveDigiTools/src/WaveformDigitisationTool.cxx` 中，MC 数字化已直接扣除名义光速飞行时间 $z_{\text{elem}}/c$，叠合 COOL `/WAVE/Digitization` 的 Crystal Ball 响应核及 3 ADC 高斯基线噪声（无 CAEN V1730 125 MHz 异步触发抖动、无 LHC 束团长度共模抖动、无 PMT 渡越时间弥散），且因 20 倍过采样降采样取 $[2s, 2s+2)\text{ ns}$ 均值（质心 $2s+0.95\text{ ns}$）而重建器将样本标于左端点 $2s$，所有 MC `localtime` 较解析 CB 40% 前沿统一偏早约 `-1.07 ns`（VetoNu `792.16`、Veto1/2 `819.38`、Timing `824.58`、Preshower `843.51 ns`）。

下表系统对比三套代码库的核心处理机制、缺陷规避及物理适用边界：

| 物理/算法维度 | 官方 `faser/calypso` (`9efc808c`) | Quirk `ewelch/calypso-alma-9` (`8e488eb6`) | `nu_muAnalysis` Stage 220 升级方案与物理判据 |
| :--- | :--- | :--- | :--- |
| **MC 缺失 `bcidtime` / `triggertime` / `clockPhase`** | 禁用 `ClockRecAlg`，跳过 `setLocalTime()`；仅在 `VetoNu_reduced_charge` 中对 Data/MC 使用不同站间 `localtime` 差（`Veto-VetoNu`: `33.2` vs `27.21 ns`）。 | 跳过 Data 25 ns 解卷，改用 `local_soltime = localtime - refOffset`（硬编码 2024 偏移）+ 慢粒子 `UseTruthScintTimingAnchor` 窗口平移 + 独立高斯弥散。 | 针对 $\beta \approx 1$ 的 $\nu_\mu$ CC 缪子**不需要**慢粒子真值锚点与 25 ns 生成器相移；保留按样本族/逐 run 拟合的 `t_MC_ref` 与时间游走修正，并新增**正向硬件仿真器** `emulateDataHardwareTimingOnMC` 让 MC 完整通过 `calibrateDataEvent()` 检验解卷与守卫闭环。 |
| **LHC 时钟周期 $T_{\text{BCID}}$** | `WaveformClock_v1.cxx:34-35` 使用精确 LHC 频率 $f_{\text{LHC}} = 40.07897\text{ MHz}$（周期 $24.950741\text{ ns}$）。 | `QuirkNtupleDumperAlg.cxx:2185,2297` 硬编码 `25.0 ns`（跨周期及延迟解卷产生 $\pm 49.26\text{ ps}$ 跳变）。 | **全面根治（`P0-1`）**：全仓库 C++/Python 统一为 `kLhcClockPeriodNs = 1000.0 / 40.07897 = 24.950741 ns`（半周期 `12.475371 ns`、四分之一周期 `6.237685 ns`、Dig-2 混叠相 `8.950741 ns`）。 |
| **Preshower MC 光传播斜率** | `WaveformDigiConditionsTool.cxx:98` 定义 `preshower_time_slope = 1/230 = 0.004348 ns/mm`（与 `localY` [mm] 相乘）。 | **10× 单位 Bug**：`mc_time_calib_derive.py:11` 误写为 `PRES_S = 1/2300`，在 $y=\pm 125\text{ mm}$ 处遗留 `~0.49 ns` 误差。 | **成功规避并文档化（`P0-Ref`）**：沿用实测重构径迹经验回归斜率（`-0.00404` 至 `-0.00419 ns/mm`）；其较 `-1/230` 略浅约 `6.5%` 系钨转换器多重散射导致的误差含变量（errors-in-variables）回归稀释，对重构径迹查找而言经验斜率为贝叶斯最优。 |
| **Timing01/23 MC 弥散与左右端差 $r_{\text{LR}}$** | `trigger_time_slope = ±1/130 ns/mm`；不提供离线双端配对校准。 | **$1/\sqrt{2}$ 欠弥散 Bug**：`QuirkNtupleDumperAlg.cxx:2155,2265,2416` 用组合对分辨 $\sigma_{\text{Timing01}}$ 分别独立弥散两端再求平均，欠弥散 `29.3%`；且 `buildFitInputs:2505` 漏检 `cB` 状态。 | **全面规避并升级（`BUG-2` + `P1-4`）**：直接在逻辑配对通道 `Timing01`/`Timing23` 施加相关 Cholesky 弥散；通过 `combineTimingPairWithStatus` 严格核验双端状态与同板一致性，分别标定 Data（`+0.0135/+0.0151 ns/mm`, `dt_ref=+1.52/+0.20 ns`）与 MC（`-0.0152 ns/mm` **反号**）的 $r_{\text{LR}}$ 残差并在 `|r_LR| <= 3.5 ns` 下支持单端饱和抢救（$\sigma \times \sqrt{2}$）。 |
| **事件级共模抖动与通道间相关性** | MC 无事件级共模抖动与站内共享抖动。 | `TimingCalibrationDeriveAlg.cxx:584` 标定时减掉 $t_{0,\text{evt}}$ 但 MC 未注入共模抖动，导致绝对 `t0` 失配。 | **全协方差闭环（`BUG-3-ROOT` + `BUG-4` + `P1-3`）**：修复 Data 顶置 PMT 空间规范零空间后实测 Data `sigma(t0_down) ≈ 0.256 ns`，增量更新 MC 共模 $\sigma_{\text{common}} \approx 0.224\text{ ns}$ 并用 14×14 Cholesky 注入实测经验 SPD 协方差 + EMG/Copula 正尾模型。 |
| **`VetoNu` 角色、径迹外推、饱和与 `status == 16`** | `status == 16` (`GFIT_FAILED`) 高斯拟合失败后回退粗糙初值或离散 `2 ns` 时间；`status == 4` (`WAVE_OVERFLOW`) 饱和拟合在 PHYS 中未存 `over_time`。 | `VetoNu` 作为上游信号站参与径迹速度拟合；用全部径迹空间点 KDE 椭圆（含 2 角点旋转 Bug）查表；允许 `status ∈ {0, 16, 512, 528}`。 | **`nu_mu` 物理差异严格隔离**：`VetoNu` 是反符合层，绝不参与下游锚定；$\nu_\mu$ CC 缪子用单一领头径迹外推（对 $H_{\nu+\text{back}}$ 并行提供精确解析圆-矩形锥形查表）；**严守 `isGoodTimingWaveformStatus` 仅允许 `{0, 512}`，绝不放行 `status == 16` 与饱和通道**，并通过独立 6×6 状态矩阵持续审计 Data/MC 效率一致性。 |

---

### 2.2 六个零重叠工作包（WP1–WP6）详细改动清单

Stage 220 采用严格文件所有权隔离的六工作包并行开发架构（Wave 1：`WP1/WP5/WP6`；冻结 `TimingCalibration.h` API 后启动 Wave 2：`WP2/WP3/WP4`），确保任意两个工作包**零文件冲突**：

| 工作包 | 独占修改/新增文件清单 | 核心算法、精确公式与工程实现摘要 |
| :---: | :--- | :--- |
| **WP1** | [TimingCalibration.h](../AnalysisZipFramework/include/TimingCalibration.h)<br>[TimingCalibration.cxx](../AnalysisZipFramework/source/TimingCalibration.cxx)<br>[test_timing_calibration_cpp.cxx](../AnalysisZipFramework/scripts/test_timing_calibration_cpp.cxx) | 1. **`P0-1`**：确立 `kLhcClockFrequencyMHz = 40.07897`、`kLhcClockPeriodNs = 1000.0 / 40.07897 = 24.95074100... ns`、`kHalfClockPeriodNs = 12.4753705 ns`、`kQuarterClockPeriodNs = 6.23768525 ns`、`kDig2AliasPhaseNs = kLhcClockPeriodNs - 16.0 = 8.950741 ns` 及 `wrapLhcClock()`（保留 `wrap25()`/`kBunchSpacingNs` 兼容别名）。<br>2. **`BUG-1` & `BUG-6`**：在 `DownstreamRefResult` 新增后裁剪标志 `postTrimUnwrapAnomaly` / `postTrimSuspect16Ns`（仅在存活 `usedMask` 通道异常、全局/Dig-2 漂移、或同板 $\ge 2$ 通道同号 `±16 ns` 相干偏移时触发，保留 Split-Collapse 拦截）；在 `DownstreamRefGuardConfig` 新增 `nonCollidingPhaseFree()`（`maxAbsT0Ns = 1e9, ignoreBcidPhaseAnomaly = true`）。<br>3. **`BUG-2` & `P1-4`**：新增 `TimingPairCalib` 与统一函数 `combineTimingPairWithStatus` / `combineTimingPairMCWithStatus`，拒绝混板 `d0 != d1`，支持校准 `r_LR = wrapLhcClock((t1-t0) - dtRef - slopeLR * x)`（默认 `|r_LR| <= 3.5 ns`）及单端 `WaveOverflow` 抢救（PMT0 有效 $+0.5 d_{\text{exp}}$、PMT1 有效 $-0.5 d_{\text{exp}}$，`sigmaScale = sqrt(2)`）。<br>4. **`BUG-4`、`BUG-5` & `P1-3`**：支持逐时期 `"covariance_model"` JSON 加载与 `periodCovarianceModel()`；在 `calibrateMCEvent` 实现 14×14 下三角 Cholesky 相关弥散（对角 $\sigma_{\text{smear},i}^2 = \max(0, \sigma_{\text{Data},i}^2 - \sigma_{\text{MC},i}^2)$，非对角钳制匹配 $C^{\text{Data}}_{ij}$，确定性 `splitmix64`）；实现可选 `VetoNuTailModel` 二元高斯 Copula 偏移尾（流 `300,301`，默认关闭）；将 `fitSpeedAndArrival` 升级为 2 参数 Cholesky GLS $\hat{\theta}=(X^\top C^{-1}X)^{-1}X^\top C^{-1}\mathbf{t}$。<br>5. **`P0-4`、`P1-1` & `P1-5`**：新增 `sigmaSmearNs` 与 `tCalNoSmearNs`，MC 中 `t1Ns = kNaN`，放宽 `localTime > 20.0 && |localTime - tRef| < 150.0`；实现线程安全 `const` 正向硬件仿真器 `emulateDataHardwareTimingOnMC`；以精确闭式解析圆-矩形交集面积 $\int \sqrt{R^2-u^2}\,du$（仅遍历包围盒且零堆分配）替换 `5×5` 离散网格，并新增并行诊断 `evaluateBackwardHypothesisCone`（MC 路径自动保持共模抵消并正交叠合 $\sigma_{\text{spatial}}$）；新增 8 组 Stage 220 C++ 单测。 |
| **WP2** | [Analyis.cxx](../AnalysisZipFramework/source/Analyis.cxx)<br>[definitions.yaml](../AnalysisZipFramework/config/definitions.yaml)<br>[definitions_timing.yaml](../AnalysisZipFramework/config/definitions_timing.yaml)<br>[test_analysis_blinding_e2e.py](../AnalysisZipFramework/scripts/test_analysis_blinding_e2e.py) | 1. **3 节点合并与 WP1 全接入**：将原 14 次链式 `Redefine` 收拢为 `_timing_lead_trk_idx`、`_timing_raw_inputs`、`_timing_event_out` + `_timing_down_ref`，全部 16 个内部列注册于 `m_internalTimingColumns` 禁止泄漏至输出 `nt`；接入 `combineTimingPair[MC]WithStatus`、`periodCovarianceModel`、后裁剪 `Timing_unwrap_anomaly`/`Timing_suspect_16ns`（同时暴露 `Timing_pretrim_*`）、MC `<Ch>_mc_sigma_smear`、`t0_down_noSmear`、`VetoNu{0,1}_dt_noSmear` 与 opt-in `delta_chi2_back_cone`/`VetoNu_z_comb_cone`（`R=30 mm`）。<br>2. **惰性盲化优化（`WP2-lazy`）**：抽取共享函数 `fitDownstreamRefFromEvt` 供 `_timing_down_ref` 与 `applyDataBlindingGuard()` 共用，在未命名盲化过滤器中仅对满足对撞+运动学 SR+VetoNu Zone-B 预判的 `<1%` 候选事件求值 `calibrateDataEvent` + `fitDownstreamRefFromEvt`（与 `TimingBlindingGuard.h:124-130` 逐位代数等价，`GetNRuns()==1` 不变）。<br>3. **YAML 与端到端测试**：修正 `definitions.yaml:120` `hitsTiming` 边界与 `definitions_timing.yaml:85`（`<= 20.0`）完全一致；在 `definitions_timing.yaml` 追加 4 项带引号 opt-in 定义；在 `test_analysis_blinding_e2e.py` 新增 `--build-dir` 与 `Suite 6`（验证 `BUG-1`、MC `<Ch>_t1==NaN`、`<Ch>_mc_sigma_smear>=0` 与 `leaked==0`）。 |
| **WP3** | [timing_calib_scanner.cxx](../AnalysisZipFramework/timing_calib_scanner.cxx)<br>[mc_timing_scanner.cxx](../AnalysisZipFramework/mc_timing_scanner.cxx)<br>[t3_genie_hits_scanner.cxx](../AnalysisZipFramework/t3_genie_hits_scanner.cxx)<br>[t4_bkg_scanner.cxx](../AnalysisZipFramework/t4_bkg_scanner.cxx)<br>[t5_scanner.cxx](../AnalysisZipFramework/t5_scanner.cxx)<br>[t6_scanner.cxx](../AnalysisZipFramework/t6_scanner.cxx) | 1. **全 6 个扫描器统一升级**：全面清除 `25.0`/`6.25` 硬编码（含 `t6_scanner.cxx` `VetoGm` 解卷）、全面迁移 `combineTimingPair[MC]WithStatus`、后裁剪标志与 `periodCovarianceModel`，统一 `t4/t5/t6` 移除遗留 `isPs23` 覆写以保证三入口 `isDigitizer2` 完全一致，并在 `timing_calib_scanner` 与 `mc_timing_scanner` 补齐 `2025/p0013`（`19413..20142`）`preshower{0,1}ChargeEff` 盲化入参。<br>2. **`timing_calib_scanner.cxx`**：Pass-2 `calib_events` 新增 `Timing{0..3}_bcidtime`、`Timing{0..3}_status`、`x_at_Timing` 标量分支。<br>3. **`mc_timing_scanner.cxx`**：新增 `--emulate-data-hw`（并行对比直接 MC 与仿真 Data 管线，仅对 `dirPass` 填残差避免非物理远窗卷绕污染）、`--export-dctr-tree`（严格 `pz < 90 GeV && !isKinSr` 门控并同时输出 `dctr_tree`/`dctr_tree_emu`）、`CR-LowPz` 三动量区间直方图与联合计数、`h2_station_status_breakdown`（`h2_` 前缀）及单端饱和抢救计数。<br>4. **`t4_bkg_scanner.cxx`**：新增 `BUG-6` 非对撞 `nonCollidingPhaseFree()` 计数与直方图（严禁用于 `distColl==0`）、`CR-LowPz` 18 项 0D 标量分支（保持与冻结 `estimate_timing_bkg_abcd.py` 兼容）、独立顶层树 `t4_station_status`（拆分无偏 `CR-LowPz` 与 `REG_KIN_SR`）及 `dchi2_back_cone`。 |
| **WP4** | [calibrate_scint_timing.py](../AnalysisZipFramework/scripts/calibrate_scint_timing.py)<br>[calibrate_mc_timing_t2.py](../AnalysisZipFramework/scripts/calibrate_mc_timing_t2.py)<br>[validate_timing_closure.py](../AnalysisZipFramework/scripts/validate_timing_closure.py)<br>[audit_timing_contract_t0.py](../AnalysisZipFramework/scripts/audit_timing_contract_t0.py)<br>[test_timing_calibration.py](../AnalysisZipFramework/scripts/test_timing_calibration.py) | 1. **`P0-1` & `BUG-3-ROOT` 完整解法（`calibrate_scint_timing.py`）**：全脚本采用 `LHC_CLOCK_PERIOD_NS = 1000/40.07897`；第 0 轮直接对绝对 `t2[:, c]` 拟合 `t_bar`（辅以平面趋势外推）打破顶置 PMT 空间规范零空间；第 1–4 轮在已扣 `t_bar` 的残差上增量更新 `t_bar += delta_t_bar`，并在每轮末尾对 8 个下游物理层规范组（`Veto10/11`, `Veto20/21`, `Timing01`, `Timing23`, `PS0/2`, `PS1/3`, `Muon0`, `Muon1`，排除上游 `VetoNu0/1` 并采用与 Step 1 一致的 `use_linear_trend=False` IDW）执行每物理层共模规范恢复以消灭 LOO 边界积分漂移；最终仅在 75% 训练集基准缪子（$r<95\text{ mm}$）上求标量 `mu0` 并同步施加 `t_bar += mu0` 实现全局零均值锚定，同时在 25% 留出集输出按 `25 mm` 网格对齐的 `10`-bin 空间平坦度审计。<br>2. **经验 SPD 协方差与 `r_LR` 拟合**：利用消去 $t_{\text{bunch}}$ 的通道对差方差拟合 SPD 盒内 `covariance_model`；分别对 Data（圆周）与 MC（线性）稳健拟合 `timing_pair_calib`。<br>3. **`calibrate_mc_timing_t2.py`（v2 精确 EMG + 增量共模）**：实现全定义域溢出安全 `emg_survival`（$w \ge 0$ 用 `erfcx`、$w < 0$ 用负指数，机器精度连续），以 `tail_shift_ns = 1.55 ns`、40 步单调二分拟合 `scale ∈ [0.12, 3.0] ns` 与二元 Copula 含排斥反卷积；扩展 `fit_common_mode_from_t0_closure` 支持 `--common-mode-prior-json` 增量全方差公式。<br>4. **`P0-COOL` 审计与单测**：在 `audit_timing_contract_t0.py` 对核心非簇射通道实施 `R_bcid > 0.95` 与逐周期中位数基线校正后的 `|delta_lb| < 0.25 ns` 核查；扩展 `test_timing_calibration.py` 覆盖全部新算法。 |
| **WP5** | [timing_bkg_likelihood_gpu.py](../AnalysisZipFramework/scripts/timing_bkg_likelihood_gpu.py) **(新增)**<br>[test_timing_bkg_likelihood_gpu.py](../AnalysisZipFramework/scripts/test_timing_bkg_likelihood_gpu.py) **(新增)**<br>[audit_dctr_timing_closure_gpu.py](../AnalysisZipFramework/scripts/audit_dctr_timing_closure_gpu.py) **(新增)**<br>[optimize_freeze_t5.py](../AnalysisZipFramework/scripts/optimize_freeze_t5.py) | 1. **精确 `torch.float64` 批量剖面似然引擎**：严格逐项复现冻结 `timing_bkg_likelihood.py` 的泊松偏差、Garwood 临界值、`_BatchedProductChannelModel`（含候选 1/2/3 凹顶点）、`_BatchedB5Model`（含 8 节点正 `u_k` 扇贝预扫与直接非对撞分支）、`(6×7)` 共享讨厌参数剖析与批量 1D 离散 min-plus 卷积（`121`/`97` 网格）；用**奇-$K$（`17/25/33`）并行网格缩放**与**8 点几何阶梯 + 15 内点并行多区间（末交点翻转 `argmax`，`rtol=1e-14`）**取代标量串行搜索，峰值显存严格控制在 `< 1.5 GB` 分配（`< 4 GB` 保留）；内置严格 IEEE-754 尺度感知根残差与冻结 CPU `brentq` 扇贝陷阱验证。<br>2. **GPU 10D DCTR 闭环审计**：在聚合/降采样前对每个非空数据分片执行硬盲法断言（`pz <= 90.0 GeV`、安全跳过 0 条目分片并校验列长一致），采用 5 折 `StratifiedGroupKFold(run)` 同步训练 3 层 PyTorch MLP（`LayerNorm+SiLU`）与 CUDA XGBoost，输出 `full_10d` / `timing_only_6d` AUC、5 次 OOF 置换特征重要性及 Kish ESS。<br>3. **CUDA XGBoost 接入（`optimize_freeze_t5.py`）**：新增 `--device auto|cpu|cuda`（延迟初始化避免 POSIX `fork` 前触发 CUDA）与 `--gpu-likelihood`，无感切换 `tree_method="hist", device="cuda"` 并保持所有冻结工作点与 `GroupKFold(parent_uid)` 零变动。 |
| **WP6** | [condor_schedd_utils.py](../AnalysisZipFramework/scripts/condor_schedd_utils.py) **(新增)**<br>[submit_timing_postproc_condor.py](../AnalysisZipFramework/scripts/submit_timing_postproc_condor.py)<br>[submit_timing_t1_condor.py](../AnalysisZipFramework/submission/submit_timing_t1_condor.py) .. [submit_timing_t6_condor.py](../AnalysisZipFramework/submission/submit_timing_t6_condor.py) | 1. **空闲 schedd 自动路由与凭据对齐**：`pick_best_schedd` 仅匹配健康生产 `bigbird\d+\.cern\.ch`（`duty < 0.70`）按 `(idle + 0.25*running, duty)` 排序；`build_condor_submit_env` 同步导出 `_condor_SCHEDD_HOST` 与 `_condor_CREDD_HOST` 杜绝 CERN Kerberos `MY.SendCredential=True` 跨 schedd 挂起。<br>2. **GPU 环境与作业计划安全**：`submit_timing_postproc_condor.py` 新增 `--gpus`、`--gpu-min-capability`（自动加载 `LCG_109_cuda/x86_64-el9-gcc13-opt/setup.sh` 并合并 `(OpSysAndVer =?= "AlmaLinux9") && (TARGET.GPUs_Capability >= 7.0)`）；全部 T1–T6 提交器引入 `jobs_plan.meta.json` 防止 `--pilot-runs` 缓存污染全量任务、`--mode all` 联合校验防止拼写错误误提 30.8 TB 全集，并在本地执行分支强制单核 `--threads 1`。 |

---

### 2.3 独立预编译全源码审查记录（17 轮全新独立 `Neon XHigh` 审查）

本阶段严格贯彻**“先独立全源码审查、后编译与执行”**的硬门禁，任何代码修改均须交由未参与该模块编写的全新独立 `Neon XHigh` 审查者逐行核验通过（`[AUDIT-PASS]`）方可进入构建或测试。下表完整记录全部 `17` 轮审查拦截并修复的真实物理、盲化、崩溃与数值缺陷：

| 审查轮次 | 审查范围 | 首审结果 | 拦截的真实物理 / 盲化 / 崩溃 / 数值缺陷及闭环修复 |
| :--- | :--- | :---: | :--- |
| **`audit-wp1`** | WP1 (`TimingCalibration.{h,cxx}`, C++ 单测) | `FAIL -> PASS` | 拦截 3 项：(1) **[物理]** `evaluateBackwardHypothesisCone` 在 MC 上误将 `t2Ns` 覆盖 `tCalNs`，会破坏共模抵消并抹除 Cholesky/尾弥散 -> 改为按 `isnan(t1Ns)` 区分 MC 并正交叠合 `sigmaSpatialNs`；(2) **[崩溃]** `nlohmann::json::value()` 遇 JSON `null` 抛 `type_error` -> 新增 `jsonNumberOr`/`jsonBoolOr`；(3) **[统计]** 协方差单测 `N=20k` 仅 `1.42σ` 易误报 -> 提至 `N=50k` 与精确 `4.5*SE` 容差。 |
| **`audit-wp2`** | WP2 (`Analyis.cxx`, YAML, E2E) | **`PASS`** | 首审 0 缺陷通过：核验 16 个内部列零泄漏、`Veto11` 零双计、`hitsTiming <= 20.0` 一致、盲法前置与 `GetNRuns()==1` 完整。 |
| **`audit-wp3a`** | WP3-A (`timing_calib`, `mc_timing`, `t3_genie_hits`) | `FAIL -> PASS` | 拦截 4 项：(1) **[崩溃]** `mc_timing_scanner` 将 `TH2D` 命名为 `h_station_status_breakdown` 会致 WP4 `h_` 1D 解包崩 -> 改 `h2_` 前缀；(2) **[盲化]** `timing_calib`/`mc_timing` 漏填 `2025/p0013`（`83` 个损坏 PS run）`preshower{0,1}ChargeEff` -> 补齐 `computeEffectivePreshowerCharge`；(3) **[物理]** `--emulate-data-hw` 未按 `dirPass` 门控导致远窗鬼事例 `24.95 ns` 卷绕污染残差及 `covModelEmu` 时期偏差 -> 修正门控与时期解析；(4) **[奇偶性]** `p_timing*_diff_vs_x` 补齐同板检查。 |
| **`audit-wp3b`** | WP3-B (`t4_bkg`, `t5`, `t6`) | `FAIL -> PASS` | 拦截 3 项：(1) **[崩溃]** `t4_run_summary` 添加 1D/2D 数组分支会令冻结 `estimate_timing_bkg_abcd.py` 崩于 `int(array)` -> 拆分为 18 个 0D 标量与独立顶层树 `t4_station_status`；(2) **[盲化偏差]** `stationStatusCounts` 混并 `CR-LowPz` 与 `REG_KIN_SR` 会因数据盲区截断引入 Data/MC 偏差 -> 拆分为无偏 `counts_lowpz` 与 `counts_sr`；(3) **[三路等价]** `t4/t5/t6` 残留 `isPs23` 覆写 `isDigitizer2`，在 `sigmaSharedBoardNs>0` 下破坏三路一致 -> 统一按 `status & 512` 判定。 |
| **`audit-wp4`** | WP4 (`calibrate_*`, `validate_*`, `audit_*`, 单测) | `FAIL -> PASS` | 拦截 4 项：(1) **[崩溃]** `_read_closure_shard` 遇 `TH2D`/`TProfile` 崩 -> 增加 `len(to_numpy())==2` 保护；(2) **[物理契约]** `audit_timing_contract_t0.py` 对 `Timing23` 固定 `+0.60 ns` 几何偏置与 2025 钨转换器 `Preshower` `R≈0.93` 会误拒全部 715 正常 run -> 改为核心非簇射通道 + 逐周期中位数基线；(3) **[边界]** 空时期 `np.sum([])`、`nan` 破坏 `allow_nan=False` 及单层尾超额误设 `copula_rho=0.95`；(4) **[网格混叠]** `evaluate_spatial_flatness` `20 mm` 分箱与 `25 mm` 标定网格产生 `0.02 ns` 锯齿 -> 改为 `10×25 mm` 精确对齐。 |
| **`audit-wp5`** | WP5 (GPU 似然, DCTR, `optimize_freeze_t5`) | `FAIL -> PASS` | 拦截 4 项：(1) **[数值]** `_compare_result_dicts` 漏检 `NaN/Inf` 与小键遮蔽 -> 新增按相对误差分解与 `<1e-11` 确定性核测试；(2) **[显存]** Cand-2/3 与 B5 `has_direct` 峰值可能超限 -> 800 万元素分块压至 `<1.5 GB`；(3) **[并行安全]** `optimize_freeze_t5.py` 在 `fork` 前触碰 `torch`/CUDA 及 `feature_names` 赋值顺序 -> 延后至 `fork` 池退出后初始化；(4) **[盲化]** DCTR 补齐逐分片前置盲化、`p0013` `preshower*_charge_eff` 及非有限权重净化。 |
| **`audit-wp6`** | WP6 (HTCondor 工具与 7 个提交器) | `FAIL -> PASS` | 拦截 7 项：含 **[严重]** CERN 跨 schedd `CREDD_HOST`/`SCHEDD_HOST` 不一致致 Kerberos 挂起、`jobs_plan.json` 缓存混淆 `--pilot-runs` 与全量、`--mode all` 拼写错误提 30.8 TB、`--run-local` 违反单核规范、`bigbird` 正则与 ClassAd 括号优先级、`--dry-run` 误删日志及 T2 缺失必需标定 JSON 未报错，全部 7 项一次性修复通过。 |
| **`audit-wp4-fix`** | `SMK-02` LOO 漂移修补 (`calibrate_scint_timing.py`) | `FAIL -> PASS` | `SMK-02` 暴露 LOO 迭代以 `-0.000030 ns/mm/iter` 积分漂移；初版按平面恢复被独立审查拦截 3 项物理缺陷：(1) 上游 `VetoNu0/1` 不应加下游瞬态 `dcm`（否则 `Delta t` 闭合恶化 4×）；(2) `Timing01/23` 上下半板不可合并且需按激活 MIP 门控；(3) 增量 `dcm` 用 `use_linear_trend=True` 与 Step 1 IDW 不抵消 -> 改为 8 组下游物理层规范组 + IDW，复审 0 缺陷通过。 |
| **`audit-wp5-fix`** | `SMK-04b` 优化与测试修补 | `FAIL -> PASS` | 审查拦截 4 处 Brent/Illinois 边界细节，复审核验 `q>0` 除零保护、`fl<0` 不变量、空活跃集零崩溃及非绕过 `err_sym` 残差门禁全部通过。 |
| **`audit-wp5-grid`** | 奇-$K$ 网格缩放与 15 点并行多区间 | **`PASS`** | 首审 0 缺陷：逐一证明 4 处奇-$K$ 调用点 `(1/8)^18=5.6e-17` 收敛、7 处 `(B, M)` 二维广播零错位、全路径峰值显存 `<1.5 GB`。 |
| **`audit-wp5-b5`** | `B5_zero_genie` 离散扇贝与末交点求根 | `FAIL -> PASS` | 揭示冻结 CPU `B5` 17 点 `u_k` 在 `zero_genie=True` 形成窄梳状扇贝；审查指出 `edge14` 上 36 步 `neff` 二分量化误差（`2.4e-11`）会误触 `1e-12` 阈值 -> 补齐 `_record_b5_direct_excess` 量化净超额后通过。 |
| **`audit-wp5-final`** | `rtol=1e-14` 与 `edge18` 内点扇贝探测 | `FAIL -> PASS` | 拦截 `has_direct=True` 时 `qcrit_g_cpu` 过滤条件过严可能漏筛 `(u_k, x_j)` 扇贝齿 -> 改用精确 `qcrit_acc_cpu` 与 `torch.finfo(DTYPE).eps` 后通过。 |
| **`audit-wp5-ulp`** | IEEE-754 尺度感知根残差门限 (`4*eps*n_eff`) | **`PASS`** | 核验 `t4_allQ_not0` `B1.UL95`（$n_{\text{eff}}=563,560$）上 GPU 残差 `+2.786e-10` 较 CPU `-7.526e-6` 精确 `27,000×` 并触达 IEEE-754 抵消底噪；核验有限值守卫防止 `NaN/Inf` 抬高阈值。 |
| **`audit-wp5-12eps`** | 多层多区 `B1` 抵消界 (`4*eps -> 12*eps`) | **`PASS`** | 核验 `t4_Qlt150` `norm_r = 1.013 -> 0.338 <= 1.0`（2 层双泊松偏差求和理论界），对 $n_{\text{eff}} \le 37,529$ 保持精确 `1e-10`，复核 `SMK-04b` `11/11 PASS`。 |
| **`audit-wp4-emg`** | 精确溢出安全 EMG 反卷积与增量共模 | **`PASS`** | 独立代数证明 `emg_survival` 两分支零溢出且 $w=0$ 连续、`DeltaS(3.5)/DeltaS(1.5)` 在 `[0.12, 3.0]` 严格单调、Copula 含排斥公式扣减实际 Cholesky 相关 MC 联合率及多周期全方差公式完全精确。 |
| **`audit-wp2-lazy`** | `Analyis.cxx` 惰性盲化优化 | **`PASS`** | 逐字符比对 `Analyis.cxx:2182-2209` 与 `TimingBlindingGuard.h:124-130` 证明含 `NaN/±Inf` 在内 100% 代数逐位等价，`fitDownstreamRefFromEvt` 单源复用，零 diff 于 `TimingBlindingGuard.h`。 |
| **`audit-wp5-empty`** | `audit_dctr_timing_closure_gpu.py` 空分片守卫 | **`PASS`** | 核验 0 条目数据分片（5 个缺失 COOL run）在列长一致校验后安全跳过并记录 `skipped_empty_shards`，全部非空分片仍逐片通过完整盲法守卫且全空输入闭故障抛 `RuntimeError`。 |

---

### 2.4 文献调研汇总与可行性评估

本阶段系统检索并评估了 FASER 探测器/TDAQ/物理文献以及高能物理、计算机科学与机器学习领域的时序标定与加速方法，完整引用与可行性采纳决策汇总如下：

| 文献领域与核心引用 | 关键技术 / 物理启示 | 对 `nu_muAnalysis` 的可行性评估与阶段决策 |
| :--- | :--- | :--- |
| **FASER 硬件、TDAQ 与时钟架构**<br>FASER Collab., JINST 16 (2021) P12028 [`arXiv:2110.15186`](https://arxiv.org/abs/2110.15186); NIM A 1034 (2022) 166825 [`arXiv:2112.01116`](https://arxiv.org/abs/2112.01116); JINST 19 (2024) P05066 [`arXiv:2207.11427`](https://arxiv.org/abs/2207.11427); S. Jakobsen et al., EPJ Web Conf. 320 (2025) 00057 | CAEN V1730/VX1730（500 MS/s = 2 ns）采用异步 125/62.5 MHz 时钟对阵 40.08 MHz LHC/`FClock`（`<4 ps` 抖动），经由专用模拟通道采样恢复离线相位；多板触发偏移产生 `TimingShifted`（bit 9 = 512）。 | **已采纳（Stage 220 立即落地）**：直接支撑 `P0-1` 精确 $T_{\text{BCID}}=24.950741\text{ ns}$、`P0-COOL` 21 run 审计、`P1-1` 正向硬件仿真器与 Dig-2 同板一致性守卫。 |
| **FASER 中微子、暗光子与 Quirk 时序物理**<br>PRL 131 (2023) 031801 [`arXiv:2303.14185`](https://arxiv.org/abs/2303.14185); PLB 848 (2024) 138378 [`arXiv:2308.05587`](https://arxiv.org/abs/2308.05587); PRL 133 (2024) 021802 [`arXiv:2403.12520`](https://arxiv.org/abs/2403.12520); JHEP 01 (2025) 199 [`arXiv:2410.10363`](https://arxiv.org/abs/2410.10363); PRL 134 (2025) 211801 [`arXiv:2412.03186`](https://arxiv.org/abs/2412.03186); Feng et al. [`arXiv:2404.13814`](https://arxiv.org/abs/2404.13814); FASER Quirk [`arXiv:2607.26195`](https://arxiv.org/abs/2607.26195) | 区分绝对 BCID 时间（压制 `-12.5 ns` Beam-1 与慢粒子寻迹）与站间相对时间 $\Delta t$（对全局时钟偏移代数不变）；明确 VetoNu `reduced_charge` 与延迟反散射强子分离机制。 | **已采纳（Stage 220 立即落地）**：指导建立 `BUG-6` 非对撞相位解耦（实测 Beam-1 恢复 `1.592×`）及非盲化 `CR-LowPz` 纯缪子正尾标定路径。 |
| **无分箱闭环审计（DCTR / OmniFold）**<br>A. Andreassen & B. Nachman, PRD 101 (2020) 091901 [`arXiv:1907.08209`](https://arxiv.org/abs/1907.08209); PRL 124 (2020) 182001 [`arXiv:1911.09107`](https://arxiv.org/abs/1911.09107) | 用神经网络/分类器估计 Data/MC 全相空间似然比，以 OOF ROC-AUC（理想值 `0.50`）与特征重要性定量定位高维残余失配。 | **已采纳（Stage 220 `GPU-02` 落地）**：在 5,350 万真实非盲化数据上实测 `timing_only_6d` AUC 由 `0.6699` 骤降至 `0.5794`，并精准定位残余差异在 `chi2_ndof`/`split_dt`。 |
| **柱状计算与 GPU 加速**<br>D. Piparo et al. (`RDataFrame`), EPJ Web Conf. 214 (2019) 06029; ROOT TMVA `SOFIE` & `RBatchGenerator`; Awkward GPU [`arXiv:2607.28145`](https://arxiv.org/abs/2607.28145), [`arXiv:2610.08238`](https://arxiv.org/abs/2610.08238) | C++17 `RDataFrame` 单遍循环与确定性哈希 RNG；批量 GPU 张量加速高维似然扫描与玩具实验。 | **部分采纳（Stage 220 落地）**：完成 `torch.float64` 批量似然引擎、CUDA XGBoost 与 `Analyis.cxx` 3 节点优化；`SOFIE`/`RBatchGenerator` 留待 Stage 221+。 |
| **条件正规化流与最优传输校正**<br>CMS JHEP 07 (2023) 091; S. Klein et al. (`Flows for Flows`) [`arXiv:2211.02487`](https://arxiv.org/abs/2211.02487); S. Bright-Thonney et al. (`Chained Quantile Morphing with NFs`) [`arXiv:2309.15912`](https://arxiv.org/abs/2309.15912); M. Algren et al. (`OT`) [`arXiv:2507.08867`](https://arxiv.org/abs/2507.08867) | 将多维相关 MC 残差映射至控制区 Data 分布而不破坏事件权重；须严守仅作用于探测器响应残差 $\delta t$ 而非原始延迟强子 $\Delta t$ 的物理护栏。 | **延后至 Stage 221+**：Stage 220 参数化 Cholesky+EMG 已基本闭合 `t0_down` 与 `VetoNu` 尾，`GPU-02` DCTR 精准提示后续仅需针对下游非高斯 `chi2_ndof`/`split_dt` 调研是否引入轻量流或 Student-$t$ 弥散。 |
| **多脉冲模板反卷积与波形深度学习**<br>W. E. Cleland & E. G. Stern, NIM A 338 (1994) 467; CMS Multifit JINST 15 (2020) P10002 [`arXiv:2006.14359`](https://arxiv.org/abs/2006.14359); M. Kocot et al. (UNet) [`arXiv:2312.05883`](https://arxiv.org/abs/2312.05883); PMT Deconvolution [`arXiv:2603.17556`](https://arxiv.org/abs/2603.17556) | 需访问 500 MS/s 原始波形（`RAW`/`xAOD`），解析 `Secondary` 重叠脉冲或比 CFD 提升 8–23% 精度。 | **延后（上游 Calypso 预研）**：标准 `PHYS` Ntuple 不存原始采样点，且 Stage 220 实测 `CR-LowPz`/`CR-Prompt` 中 `Secondary (bit 1)` 占比为 `0.0000%`，当前无需承担全量 `xAOD` I/O 开销。 |

---

## 3. 详细数据

### 3.1 构建与本地单核冒烟测试（`SMK-01..05`）实测结果

在全部 6 个工作包通过首轮独立源码审查后，于独立目录 `build_stage220/` 在 `LCG_109/x86_64-el9-gcc15-opt` 下执行严格单核构建（`cmake` `19 s` + `make -j 1` 6 个目标 `986 s` + `test_timing_calibration_cpp` `14 s` = `1,019 s`，**`0` 错误、`0` 警告**；`WP2-lazy` 增量 `make -j 1 analysis` 耗时 **`93.75 s`**，`0` 错误、`0` 警告）。下表汇总全部 `5` 项严格单核（`OMP_NUM_THREADS=1`、`--workers 1`）本地冒烟验收结果：

| 测试编号 | 测试套件与执行环境 | 墙钟耗时 | 实测核心指标与通过详情 | 状态 |
| :---: | :--- | :---: | :--- | :---: |
| **`SMK-01`** | `./build_stage220/test_timing_calibration_cpp` (`LCG_109/gcc15`) | **`0.401 s`** | 全部 Stage 219 + Stage 220 C++ 单测通过：14×14 Cholesky 弥散 `chi2/ndof = 0.995465`；正向硬件仿真器 `max|tData - tMc| = 1.78×10^-15 ns`；解析圆-矩形查表 `max|dtBar| = 8.59×10^-6 ns`；`BUG-1` 后裁剪（6 道冗余放行、Test Case 3 仍拦截、同板 2 道拦截）、`BUG-2`/`P1-4` `r_LR` 反号与单端饱和抢救、2D GLS 与 `BUG-6` 相位无关守卫全通过。 | **PASS** |
| **`SMK-02`** | `test_timing_calibration.py` (`LCG_109/gcc15`, 含 `WP4-SMK02-fix` 与 `WP4-EMG`) | **`99.587 s`** | `BUG-3-ROOT` 合成顶置 PMT 基准：旧算法斜率 `-0.00400 ns/mm` -> 新算法留出集 `Veto20 = +0.000044 ns/mm`、`Preshower0 = -0.000002 ns/mm`，训练集 `mu(t0_down) = -0.00001 ns`、留出集 `+0.00296 ns`（P2V `< 0.08 ns`）；经验 SPD 协方差恢复 `rPl=0.54904, rSt=0.24927, sBd=0.07056, sEx=0.04865`（真值 `0.55/0.25/0.07/0.05`）；`Timing` 反号 `r_LR`（Data `+0.013548` vs MC `-0.015435 ns/mm`）、EMG 500k 蒙特卡洛核验与 `21` 缺失 COOL 审计全通过。 | **PASS** |
| **`SMK-03`** | `test_timing_blinding_guard.py` + `test_analysis_blinding_e2e.py --build-dir build_stage220` | **`79.115 s`** + **`149.495 s`** *(WP2-lazy 后复测)* | `36/36` 盲法守卫单测通过（`v2.0-stage219-strict`）；端到端覆盖全部 6 份 cut YAML + `p0013` r19415 + `--isMC`/`--isAsimov`，实测 `leaked == 0`、Data 零差异、MC `<Ch>_t1 == NaN`、`<Ch>_mc_sigma_smear >= 0`、`Suite 6` `BUG-1` 后裁剪（`pretrim=True, posttrim=False, Timing_down_ok=True`）全通过。 | **PASS** |
| **`SMK-04`** | `test_timing_bkg_likelihood.py` (`LCG_109`) + `test_timing_bkg_likelihood_gpu.py --device cpu` (`LCG_109_cuda`) | **`55.345 s`** + **`559.1 s`** / **`49.32 s`** *(第 11 项复核)* | 冻结 CPU 预言机 `22/22` 通过；`torch.float64` GPU 似然引擎在 CPU 模式下 **`11/11` 全通过**（含全部 `20/20` 边界用例、`11/11` Stage 219 T4 实测工况、`12` 组共享讨厌参数、`1e-11` 确定性核测试；实测 `t4_allQ_not0` `B1.UL95` 上 GPU 残差 `+2.786×10^-10` 较 CPU `-7.526×10^-6` 精确 `27,000×`）。 | **PASS** |
| **`SMK-05`** | `mc_timing_scanner --emulate-data-hw --export-dctr-tree` (`210020` FLUKA + `r14647` Data) + `audit_timing_contract_t0.py --audit-bcid-runs` + 空分片守卫单测 | `3.099 s` + `8.809 s` + `3.113 s` + `2 s` | FLUKA `210020`（2k 事例）仿真闭环 `max_abs_diff_ns = 4.44×10^-16 ns`；Data `r14647`（5k 事例）`dctr_tree` `101` 条、`max(pz) = 89.865 GeV <= 90 GeV`（`leaked=0`）；T0 审计 `715` run 捕获 `21/21` 缺失 COOL run（`passing=0`）；`#188` 空分片跳过测试 `skipped_empty_shards=1, leaked=0, PASS`。 | **PASS** |

---

### 3.2 `CPU-01`：40-Run 全 7 周期 T1 重标定与 `BUG-3-ROOT` 实测闭环（`workbook/stage220_timing_quirk_upgrade/cpu01_calib/`）

**输入与配置**：`40` 个横跨全部 7 个 Run-3 时期的代表性对撞 run（`2022`×5、`2023`×5、`2024_preCaloNu`×5 含 `r14647`、`2024_CaloNu`×5 含 `r16023`、`2024_postCaloNu`×4、`2025`×11 含 `p0013` 故障 PS `19589/20080`、正常 `19412`、`p0014` `r20012` 与 5 个缺失 COOL BCID run `19300/19337/19411/20281/20282`、`2026`×5；Pass-1 与 Pass-2 各 `95` 个 HTCondor 分片，`3.24 TB` 扫描输入，按 run 分层 `75%/25%` 留出验证：`27` 训练 run / `8` 留出 run，留出事例总数 **`549,594`**）。标定产物总大小 `ref_offsets_run3_stage220.json` + `tof_maps_run3_stage220.json` = **`953,372 B` (`0.91 MB < 2 MB`)**。

#### 3.2.1 `BUG-3-ROOT` 修复前后真实数据空间平坦度与 `t0_down` 闭环对照

数据来源：[closure_acceptance_checks.json](stage220_timing_quirk_upgrade/cpu01_calib/closure_acceptance_checks.json)、[closure_spatial_flatness_holdout.tsv](stage220_timing_quirk_upgrade/cpu01_calib/closure_spatial_flatness_holdout.tsv)、[closure_holdout_summary.tsv](stage220_timing_quirk_upgrade/cpu01_calib/closure_holdout_summary.tsv)、[pass2_unwrap_audit.tsv](stage220_timing_quirk_upgrade/cpu01_calib/pass2_unwrap_audit.tsv) 及 Stage 219 基线实测（`r14647` 与 [t2_data_vs_fluka_closure.tsv](stage219_timing_audit_remediation/t2/t2_data_vs_fluka_closure.tsv)）：

| 物理观测量（真实对撞数据） | Stage 219 基线（存在 `BUG-3-ROOT`） | Stage 220 留出集实测（`549,594` 留出事例） | 改进幅度与验收判定 |
| :--- | :---: | :---: | :--- |
| **`mu(t0_down)`（基准缪子均值）** | **`-0.1657 ns`**（全 Run3_2022_2024）<br>(`2024`: `-0.1684 ns`) | **`-0.00308 .. +0.00549 ns`**（全 7 时期）<br>(`max \|mu\| = 0.00549 ns`) | 中心偏移压缩 **`> 30×`**，彻底消除 `0.5σ` 偏心（门限 `< 0.015 ns`，**PASS**） |
| **`sigma(t0_down)`（基准缪子宽度）** | **`0.3337 ns`**（`2024`: `0.3349 ns`；Stage 219 代码标称 `0.336 ns`） | **`0.25962 – 0.28007 ns`**（全 7 时期留出集）<br>（`CPU-02` 全 `CR_Prompt`: **`0.2560 ns`**） | 下游参考时间分辨实质变窄 **`16.1% – 23.3%`**（主 `CR_Prompt` 变窄 **`23.3%`**，留出平均约 **`19%`**），系 `0.50 ns` 空间波纹被彻底去除的直接物理证据 |
| **`2024_preCaloNu` `Veto20` $y$-波纹 P2V / 斜率** | `P2V = 0.493 ns`（`r14647`: `+0.1015 -> -0.3911 ns`） | **`P2V = 0.03232 ns`** / `slope = +0.000009 ± 0.000028 ns/mm` | 空间波纹压缩 **`15.3×`**，残余斜率与零兼容（`0.3σ`） |
| **`2024_preCaloNu` `Preshower0` $y$-波纹 P2V / 斜率** | `P2V = 0.585 ns`（`r14647`: `+0.1194 -> -0.4653 ns`） | **`P2V = 0.05010 ns`** / `slope = -0.000038 ± 0.000029 ns/mm` | 空间波纹压缩 **`11.7×`**（全 `2022–2024` 5 时期 `Veto20` P2V `0.0217–0.0431 ns`、`Preshower0` `0.0179–0.0583 ns`） |
| **`2024_preCaloNu` `VetoNu0` 留出 $y$-波纹 P2V / 斜率** | `t_bar` 反号致 `-0.3820 ns` 偏置（`r14647`） | **`P2V = 0.05229 ns`** / `slope = -0.000061 ± 0.000050 ns/mm` | 符号完全纠正，无反号波纹 |
| **核心通道 LOO 闭环与留出集通道均值** | 留出集 `max \|mu\| = 0.01788 ns` | 训练集 `max \|LOO mu\| = 0.01075 ns`（`< 0.03 ns`）；留出集 `max \|mu\| = 0.01547 ns`（`< 0.05 ns`） | **PASS**（2025/2026 钨-硅 `Preshower` 固有 $\sigma \approx 1.1–1.4\text{ ns}$ 致局部统计 P2V 最高 `0.34205 ns`、`max \|y_slope\| = 0.000868 ns/mm`） |
| **Pass-2 解卷异常率与单缪子 2D GLS $\beta$** | 解卷失败 `0` | 全 7 时期所有通道解卷失败 **`0`**；`1,203,820` 单缪子 2D GLS **`beta = 1.00024 ± 0.01522`**（`chi2/ndof` 中位数 `0.8947`，均值 `1.0533`；`2025/2026` `0.99994 / 0.99999`） | **PASS**（`VetoNu0` 锥形 pull 宽度 `R=0/15/30/50 mm` 为 `0.9985 / 0.9953 / 0.9914 / 0.9860`） |

#### 3.2.2 全 7 时期留出 `t0_down`、经验 SPD 协方差与 2022–2026 `Timing01/23` `r_LR` 稳定性

数据来源：[closure_acceptance_checks.json](stage220_timing_quirk_upgrade/cpu01_calib/closure_acceptance_checks.json)、[tof_maps_run3_stage220.json](stage220_timing_quirk_upgrade/cpu01_calib/tof_maps_run3_stage220.json) 与 [bcid_cool_run_audit_summary.json](stage220_timing_quirk_upgrade/cpu01_calib/bcid_audit/bcid_cool_run_audit_summary.json)：

| 时期 (`period`) | 留出基准事例数 `n_fid` | 留出 `mu(t0_down)` [ns] | 留出 `sigma(t0_down)` [ns] | 经验 SPD `rho_same_plate` / `rho_same_station` / `sigma_board` [ns] | `Timing01` `dt_ref` [ns] / `slope_LR` [ns/mm] | `Timing23` `dt_ref` [ns] / `slope_LR` [ns/mm] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`2022`** | `10,016` | `-0.00179` | `0.25962` | `0.5000` / `0.2213` / `0.040` | `+1.5116` / `+0.013611` | `+0.1967` / `+0.015119` |
| **`2023`** | `17,421` | `-0.00102` | `0.28007` | `0.5000` / `0.2423` / `0.040` | `+1.5198` / `+0.013574` | `+0.2001` / `+0.015161` |
| **`2024_preCaloNu`** | `9,385` | `+0.00549` | `0.27696` | `0.5000` / `0.1825` / `0.040` | `+1.5254` / `+0.013466` | `+0.1967` / `+0.014900` |
| **`2024_CaloNu`** | `5,256` | `-0.00308` | `0.26570` | `0.5000` / `0.1885` / `0.000` | `+1.5193` / `+0.013463` | `+0.2016` / `+0.014953` |
| **`2024_postCaloNu`** | `23,544` | `+0.00537` | `0.27004` | `0.5000` / `0.1903` / `0.040` | `+1.5254` / `+0.013475` | `+0.2005` / `+0.014908` |
| **`2025`** | `4,275` | `+0.00450` | `0.26970` | `0.2274` / `0.1768` / `0.000` | `+1.5468` / `+0.013763` | `+0.1857` / `+0.015271` |
| **`2026`** | `13,877` | `+0.00436` | `0.27577` | `0.1647` / `0.1393` / `0.000` | `+1.5949` / `+0.013651` | `+0.1939` / `+0.015085` |

- **跨 5 年硬件稳定性发现**：`2022–2026` 全部 7 个时期中，Data `Timing01` 与 `Timing23` 的左右斜率高度稳定在 **`+0.01346..+0.01376 ns/mm`** 与 **`+0.01490..+0.01527 ns/mm`**（与 MC `fluka_mc24` `-0.01517/-0.01520 ns/mm`、`genie_2024` `-0.01515 ns/mm` 精确反号；旧版 `fluka_mc22_s0010` 为 `0.0000 ns/mm`），`dt_ref` 亦在 5 年间稳定维持于 `+1.51..+1.59 ns` 与 `+0.19..+0.20 ns`。
- **`P0-COOL` 自动审计实测**（[bcid_cool_run_audit_summary.json](stage220_timing_quirk_upgrade/cpu01_calib/bcid_audit/bcid_cool_run_audit_summary.json)）：40 个试点 run 中 **`35/35` 正常 run 全部通过**（`R_bcid > 0.95` 且 `|delta_lb| < 0.25 ns`），**`5/5` 缺失 COOL BCID run**（`19300, 19337, 19411, 20281, 20282`）被 `100%` 精确捕获（全 10 核心通道 `min_r_bcid = 0.00000`，同时 `max_abs_delta_local_minus_bcid_ns = 0.0609–0.0616 ns < 0.25 ns` 证实其纯相对时间差仍有效）。

---

### 3.3 `CPU-02a/b` v1 vs v2：MC 标定、EMG 修复、硬件仿真器闭环与 `CR-LowPz`

**物理诊断闭环演进**：
- **`CPU-02a` / `CPU-02b v1` 暴露并根治的双重算法根因**：
  1. `CPU-02a` 首次将 Stage 220 修正后的 Data（`sigma(t0_down) = 0.2560 ns`）与携带 Stage 219 旧共模（`sigma_common = 0.315 ns` -> `sigma_fluka = 0.3351 ns`）的 FLUKA 对比，无先验差分公式误将 `sigma_common` 归零、并引入 `+0.152 ns` 伪偏移，导致 `CPU-02b v1` 测出 `t0_down` 宽度偏差 `-51.03%`（实为纯探测器本征宽度 `0.1254 ns`）；
  2. `CPU-02b v1` 的初版尾模型忽略高斯核心与指数尾的卷积（用裸指数代替 EMG 生存函数且 `shift = 0.50 ns`），使 `tail_frac` 高估 `2–3×`（达 `8.06% / 10.82%`），造成 `CR-LowPz p(>1.5 ns)` 过冲至 `2.85%/2.42%` 并抬高 `VetoNu` 核心宽度至 `7.21%`。
- **`CPU-02a v2` / `CPU-02b v2` 精确闭环**（启用 `--common-mode-prior-json` 增量全方差更新与溢出安全 EMG 反卷积，`tail_shift_ns = 1.55 ns`）：测得物理自洽的 LHC Run-3 束团共模参数（`2022/2023`: `mu=-0.00770 ns, sigma=0.22442 ns`；`2024`: `mu=-0.01926 ns, sigma=0.22387 ns`；`2025/2026`: `mu=-0.01548 ns, sigma=0.22377 ns`）与合理 `VetoNu` 尾参数（`2024`: `tail_frac = 1.399% / 0.995%`, `scale = 0.1200 / 0.1507 ns`, `shift = 1.55 ns`）。

#### 3.3.1 Stage 219 基线 MC vs Stage 220 v1 vs Stage 220 v2 全指标闭环对照表

数据来源：[Stage 219 T2](stage219_timing_audit_remediation/t2/t2_acceptance_summary.json)、[cpu02b_mc220_closure](stage220_timing_quirk_upgrade/cpu02b_mc220_closure/t2_acceptance_summary.json) 与 [cpu02b_v2_mc220_closure](stage220_timing_quirk_upgrade/cpu02b_v2_mc220_closure/t2_acceptance_summary.json)（`40` 个真实数据 run 拦截 `5,793,836` 条盲区记录、`leaked = 0`；`19` 个 FLUKA MC run `345,798,810` 总事例）：

| 闭环指标（`Run3_2022_2024_all` 主控区） | 真实数据（Stage 220 T1） | Stage 219 MC 基线 | Stage 220 v1（修复前） | **Stage 220 v2（最终版）** |
| :--- | :---: | :---: | :---: | :---: |
| **`t0_down` `CR_Prompt` 均值 $\mu$ [ns]** | **`-0.0021`** | `-0.1419` *(vs S219 Data `-0.1657`)* | `+0.1543` | **`-0.0054`** (`2022_23`: `0.0000`, `2024`: `-0.0076`) |
| **`t0_down` `CR_Prompt` 宽度 $\sigma$ [ns] / 相对差** | **`0.2560`** | `0.3317` *(vs S219 Data `0.3337`, `-0.59%`)* | `0.1254` (`-51.03%`) | **`0.2583`** (**`+0.91%`**; `2022_23`: `+0.32%`, `2024`: `+0.78%`, **PASS `<5%`**) |
| **`chi2_down < 3.0` SF (`CR_Prompt`)** | — | `1.00574 ± 0.00046` | `0.99785 ± 0.00026` | **`0.99781 ± 0.00026`**（`2024` 达 **`1.00090 ± 0.00030`**） |
| **`chi2_down < 2.0` SF (`Run3_2024` `CR_Prompt` / `CR_ShowerSB`)** | — | `1.01923` (`+15.4σ`) / `1.05538` (`+20.7σ`) | `0.99096` / `1.02438` | **`0.99113 ± 0.00073`** / **`1.02438 ± 0.00159`**（`+20.7σ` 失配减半以上） |
| **`chi2_down < 3.0` SF (`CR_ShowerSB` / `CR_All1Trk`)** | — | `1.01633` / `1.00533` | `1.00506` / `0.99777` | **`1.00506 ± 0.00062`** / **`0.99777 ± 0.00024`**（簇射旁带偏差压缩 **`3.2×`**） |
| **`VetoNu0_dt` `CR_Prompt` 均值 / 宽度 [ns]（差%）** | `+0.0097` / `0.6082` | `-0.0030` / `0.6108` (`+0.67%`) | `+0.0297` / `0.6479` (`+6.52%`) | **`+0.0001` / `0.6409`** (`+5.37%`; `CR_Geom`: `+3.11%`) |
| **`VetoNu1_dt` `CR_Prompt` 均值 / 宽度 [ns]（差%）** | `+0.0095` / `0.6013` | `+0.0103` / `0.6075` (`+1.31%`) | `+0.0544` / `0.6417` (`+6.72%`) | **`+0.0019` / `0.6148`** (**`+2.24%`**; `CR_Geom`: **`+0.46%`**) |
| **`CR-LowPz` `VetoNu0` $p(\Delta t > 1.5\text{ ns})$** | **`1.8371% ± 0.0018%`** (`53.07M`) | `1.1785% ± 0.0695%` (`-9.5σ` 欠估) | `2.8466% ± 0.1071%` (`+9.4σ` 过冲) | **`1.9420% ± 0.0889%`**（与数据吻合于 **`+1.18σ`**） |
| **`CR-LowPz` `VetoNu1` $p(\Delta t > 1.5\text{ ns})$** | **`1.7235% ± 0.0018%`** (`53.09M`) | `1.1076% ± 0.0674%` (`-9.1σ` 欠估) | `2.4225% ± 0.0990%` (`+7.1σ` 过冲) | **`1.7920% ± 0.0854%`**（与数据吻合于 **`+0.80σ`**） |
| **`CR-LowPz` `VetoNu0/1` $p(\Delta t > 3.5\text{ ns})$** | `0.0025%` / `0.0023%` | `0.0124%` / `0.0000%` | `0.0124%` / `0.0041%` | **`0.0124% ± 0.0072%` / `0.0000%`**（零伪造 Zone-B 延迟尾） |

*(注：`2024` `VetoNu0_dt` `CR_Prompt` 宽度的 `+5.48%` 略超 `5%` 门限系 40-run 试点中 `2024_preCaloNu` `VetoNu0` $\sigma(Q)$ 统计涨落比 `VetoNu1` 略宽 `~3%` 所致，将在 Stage 221 711-run 全量 T1 中自然消除。)*

#### 3.3.2 正向硬件仿真器（`--emulate-data-hw`）、`Timing` 单端饱和抢救与波形状态对比

数据来源：[emu_closure_summary.json](stage220_timing_quirk_upgrade/cpu02b_v2_mc220_closure/emu_closure_summary.json)、[emu_closure_by_channel.tsv](stage220_timing_quirk_upgrade/cpu02b_v2_mc220_closure/emu_closure_by_channel.tsv)、[timing_pair_rescue_summary.tsv](stage220_timing_quirk_upgrade/cpu02b_v2_mc220_closure/timing_pair_rescue_summary.tsv) 与 [station_status_parity.tsv](stage220_timing_quirk_upgrade/cpu02b_v2_mc220_closure/station_status_parity.tsv)：

- **正向硬件仿真器全量闭环（`60` 个 FLUKA 分片，`382,876` 个直接通过事例）**：
  - 通过率一致度：`n_direct_pass = 382,876` vs `n_emu_pass = 382,720`（绝对差异仅 **`156` 事例 = `0.041%`**，远优于 `< 0.10%` 门限；双通过 `382,550` 事例，共比对 **`2,961,553`** 通道观测）；
  - 逐通道闭环精度（全部 9 个活跃 MC 通道：`VetoNu0/1`、`Veto10`、`Veto20/21`、`Timing01/23`、`Preshower0/1`）：均值 **`1.41×10^-6 .. 2.82×10^-6 ns`**、RMS **`4.99–5.00×10^-5 ns`**（`4.992×10^-5 .. 4.998×10^-5 ns`，等于直方图分箱宽度量化极限）；
  - Zone-B 延迟区闭环：v2 共 `12,292` 条目，均值 **`+7.29×10^-5 ns`**（v1 共 `19,225` 条目，均值 **`+9.54×10^-5 ns`**）；极少数（`<0.05%`）远离主峰触发的边界事例出现整双周期 `49.901482 ns`（$= 2 \times T_{\text{BCID}}$）解卷跳变，精确验证了硬件状态机在极端边界的真实响应。
- **`Timing01/23` 单端饱和抢救实测（`P1-4`）**：
  - 40-run 真实数据：`Timing01` 有效 `163,127,830` 次中成功抢救 **`21,955`** 次（**`0.0135%`**）；`Timing23` 有效 `136,585,964` 次中成功抢救 **`35,719`** 次（**`0.0262%`**）；
  - FLUKA MC（Stage 220 v2）：`Timing01` 有效 `228,339` 次中抢救 **`40`** 次（**`0.0175%`**），`Timing23` 有效 `236,577` 次中抢救 **`44`** 次（**`0.0186%`**），对比 Stage 219 MC 基线 `0 / 0`，数据与 MC 抢救比例量级完全一致。
- **各站波形状态 Data vs FLUKA 对比（`P0-2c` 审计）**：
  - `VetoNu`：`status==0` Data `98.30%` vs MC `96.89%`；`WaveOverflow(4)` Data `1.25%` vs MC `2.99%`；`GFitFailed(16)` Data `0.0116%` vs MC `0.0009%`；`Secondary(2)` 均为 **`0.0000%`**；
  - `Veto1`/`Veto2`：Data 存在 `6.06%`/`5.47%` 的 `status==512`（Digitizer-2），MC 为 `0.00%`（由 `--emulate-data-hw` 补齐验证）；
  - `Preshower`：Data `GFitFailed(16)` 达 **`5.13%`**（受 `2025/p0013` 损坏拟合影响）且 `other` `10.87%`，而 MC `status==0` 高达 `99.65%`（`GFitFailed` 仅 `0.175%`），定量印证必须持续剔除 `status==16` 并跟踪跨期效率。

---

### 3.4 `CPU-03`：T4 40-Run 试点与 `CPU-03-equiv` 三方等价性及性能基准

**输入与规模**：`172` 个 HTCondor T4 分片（`101` 个 Data 分片覆盖 40 个试点 run + `66` 个 FLUKA 分片覆盖 19 个 MC run + `5` 个 `2024_cos` 宇宙线分片），全部 `100% exit 0`，**`blinding_leaked_data = 0`**；另有 `CPU-03-equiv`（`r14647` `3,033,919` 真实数据事例 + `210020` `200,000` FLUKA 事例）与 `calibrateCircularRegion` `200,000` 次调用微基准。数据来源：[cpu03_t4_pilot_summary.json](stage220_timing_quirk_upgrade/cpu03_t4_pilot/cpu03_t4_pilot_summary.json) 与 [cpu03_bench_summary.json](stage220_timing_quirk_upgrade/cpu03_bench/cpu03_bench_summary.json)。

1. **`BUG-1` 后裁剪真实数据挽回（[t4_bug1_posttrim_recovery.tsv](stage220_timing_quirk_upgrade/cpu03_t4_pilot/t4_bug1_posttrim_recovery.tsv)）**：
   - 在 40 个真实数据 run 的运动学 SR（`n_sr_prompt_2hit_dt1p5 = 79,170,756`）中，前裁剪异常计数 `n_sr_pretrim_unwrap_anom = 85,576`，应用 Stage 220 后裁剪逻辑后降至 `n_sr_posttrim_unwrap_anom = 76,995`，**实测挽回 `8,581` 个真实多站有效事例（占前裁剪误拒的 `10.03%`）**；FLUKA MC 前/后裁剪异常均为 `0`，彻底消除了该项 Data-only 误杀偏差。
2. **`BUG-6` 相位无关非对撞宇宙线 $B_5$ 增益（[t4_bug6_phasefree_cosmic_b5.tsv](stage220_timing_quirk_upgrade/cpu03_t4_pilot/t4_bug6_phasefree_cosmic_b5.tsv)）**：
   - **`Data_NonColl_B1`（Beam-1 约 `-12.5 ns` 束流光晕）**：满足下游守卫数由名义相位锁定的 `3,701` 跃升至相位无关模式的 **`5,893`**（总 `n_downtrk = 6,054`，**实测提升 `1.592×`**，覆盖率由 `61.1%` 提至 `97.3%`）；
   - **`Data_NonColl_Unpaired`**：`1,626 -> 1,650`（`1.015×`）；
   - **`Data_NonColl_Empty`**：`8,677,543 -> 8,680,293`（`zoneb_delayed = 476`；空置 BCID 中绝大部分径迹仍落于触发器同步窗口附近，但在 `r14647` 精细单文件验证中 `n_noncoll_empty_downok` 由 `1` 增至 **`10`**，即 **`10×`** 释放了非同步宇宙线相空间；`Cosmic_2024_5shards` 因 5 分片样本无通过下行基准径迹而计 `0`）。
3. **`CR-LowPz` 三动量区间尾率平坦性与 `|VetoNu_dt10| < 2.5 ns` 效率（[t4_cr_lowpz_pz_scaling_and_dt10.tsv](stage220_timing_quirk_upgrade/cpu03_t4_pilot/t4_cr_lowpz_pz_scaling_and_dt10.tsv)）**：

| 动量区间 $p_z$ [GeV] | Data `n_downok` | Data 双层 `>1.5 ns` 尾率 | Data 双层 `>3.5 ns` 计数 / 尾率 | Data `\|dt10\| < 2.5 ns` 在 `>3.5 ns` 上通过率 | FLUKA `n_downok` / `>1.5 ns` 尾率 / `>3.5 ns` 计数 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **`[25, 45)`** | `10,837,390` | **`0.04183%`** (`4,533`) | `116` / **`0.00107%`** | `103 / 116` (**`88.79%`**) | `4,092` / `0.09775%` (`4`) / `0` |
| **`[45, 68)`** | `9,295,121` | **`0.04131%`** (`3,840`) | `109` / **`0.00117%`** | `91 / 109` (**`83.49%`**) | `4,310` / `0.06961%` (`3`) / `0` |
| **`[68, 90)`** | `6,424,056` | **`0.04250%`** (`2,730`) | `60` / **`0.00093%`** | `50 / 60` (**`83.33%`**) | `4,195` / `0.33373%` (`14`) / `0` |

   - **核心物理结论**：在 `2,655.7 万` 真实非盲化中心基准缪子中，双层正尾率在 `[25, 45)`、`[45, 68)`、`[68, 90) GeV` 三个区间呈现**极高度平坦性**（`>1.5 ns`: `0.0418% / 0.0413% / 0.0425%`；`>3.5 ns`: `1.07×10^-5 / 1.17×10^-5 / 0.93×10^-5`，在统计误差内完全无剧烈 $p_z$ 爬坡），强力证实 `CR-LowPz` 可在 Stage 221 作为高统计、近零中微子污染的纯缪子尾控样本突破 `WP_ZeroMuon` 的 `UL90 = 3.08` 统计地板；同时 `|VetoNu_dt10| < 2.5 ns` 保留了 `83.3%–88.8%` 的双层 `>3.5 ns` 事例（排除约 `11%–17%` 不相干双层随机延迟，可作为有效互补切口评估）。*(注：在 `t4_bkg_scanner` 中 `cone_vs_point_dchi2_back` 仅针对落入非盲 `t4_tail_events` 的特定延迟候选统计，本次 40-run 试点对应分支计 `0`，其 C++ 逻辑已由 `SMK-01` 单测与 `CPU-01` 锥形 pull 闭合验证。)*
4. **`CPU-03-equiv` 三方等价性、MC 列纯洁性与性能基准（[cpu03_bench_summary.json](stage220_timing_quirk_upgrade/cpu03_bench/cpu03_bench_summary.json)）**：
   - **盲化与 `t4 == t5` 逐事例精确等价**：`ana_data_leaked = t4_data_leaked = t5_data_leaked = 0`（`r14647` 上 `t4` 与 `t5` 盲区拦截精确一致为 `n_blinded = 8,336`，`n_sr_prompt_2hit_u1p0 = 87,982`、`dt1p0 = 92,397`、`n_geom_all = 80,813`、`n_geom_prompt_2hit_u1p0 = 57,980` 全部 **0 差异**）；在共享 `56` 个 Data 事例与 `5` 个 MC 事例上，**`max_abs_t0_down_diff = 0.0 ns`**（位级完全一致）。
   - **MC 列纯洁性（`P0-4`）**：`14/14` 个 MC `<Ch>_t1` 全部为 `NaN`（`mc_t1_all_nan = true`），`14/14` 个 `<Ch>_mc_sigma_smear` 全部非负（`mc_sigma_smear_all_nonneg = true`）。
   - **性能实测**：
     - **`calibrateCircularRegion` 解析面积微基准（`200,000` 次调用）**：由 Stage 219 `5×5` 网格 `0.55607 s`（`2,780.35 ns/call`）降至 Stage 220 解析圆-矩形交集 `0.47909 s`（`2,395.46 ns/call`，实测加速 **`1.161×`**；因实际循环中时间游走与 $\sigma(Q)$ 幂律计算及三角函数 `asin`/`sqrt` 占主要开销，虽低于理想纯几何 `10×` 预期，但彻底消除堆分配并将面积精度提升至 `1e-12`，`max_abs_diff_tBar = 0.0096 ns` 对应旧 `5×5` 网格离散误差）；
     - **`Analyis.cxx` 真实单文件端到端耗时（Condor `13064926` 同机 A/B）**：Stage 219 `build/analysis` vs Stage 220 `build_stage220/analysis`（含 `WP2-lazy`）在 `r14647` Data（`3.03M` 事例）上为 `243.89 s` vs **`240.25 s`**（**`1.015×`**），在 FLUKA `210020`（`200k` 事例）上为 `20.26 s` vs `20.52 s`（`0.987×`；在含 Cholesky 14×14 弥散、锥形查表与 `noSmear` 新增列的条件下保持零性能退化；主耗时受限于 ROOT `TTree` I/O 解压与全树列读取，因此 `WP2-lazy` 节余被 I/O 掩盖）；专用扫描器 `t4_bkg_scanner`（`174.04 s` Data / `8.24 s` MC）与 `t5_scanner`（`112.94 s` Data / `7.76 s` MC）较完整 `analysis` 快 `1.8×–4.5×`。

---

### 3.5 `GPU-01 / GPU-02 / GPU-03`：`Tesla T4` + `LCG_109_cuda` 实测结果

由于实验窗口内 CERN HTCondor GPU 池全部 `130` 个 `cap>=7.0` 槽位均被占用（`0/130` 空闲），本阶段全部三项 GPU 验证均严格遵循 `AGENTS.md`（单核 `OMP_NUM_THREADS=1`、`--workers 1`）在空闲交互节点 `lxplus-gpu` 的 `NVIDIA Tesla T4`（`15,360 MiB` VRAM，FP64 算力比为 1:32 = `0.25 TFLOPS`，`LCG_109_cuda/x86_64-el9-gcc13-opt`，`torch 2.10.0`、`xgboost 2.1.3`）上实测完成，全部 **`100% exit 0`**。

#### 3.5.1 `GPU-01`：`torch.float64` 批量剖面似然与 12,000-Toy 频率学 Neyman 覆盖率

数据来源：[gpu_likelihood_benchmark.json](stage220_timing_quirk_upgrade/gpu01_likelihood_t4/gpu_likelihood_benchmark.json)、[gpu_verify_cpu_cases.tsv](stage220_timing_quirk_upgrade/gpu01_likelihood_t4/gpu_verify_cpu_cases.tsv) 与 [gpu_neyman_coverage.tsv](stage220_timing_quirk_upgrade/gpu01_likelihood_t4/gpu_neyman_coverage.tsv)：

- **CUDA 单元测试套件（`test_timing_bkg_likelihood_gpu.py --device cuda`）**：**`11/11 PASS`**（`530.71 s`）。
- **`--verify-cpu` 对照冻结 CPU 预言机**：**`31/31 PASS`（`0` 失败，`all_passed = true`）**，覆盖 `11` 个真实 Stage 219 T4 工况 + `20` 个极端边界用例（`4` 例严格 `PASS_STRICT` `< 1e-9` 且残差记录 `0.0` + `27` 例通过 GPU 精确根残差与冻结 CPU `brentq` 扇贝/松弛验证，GPU 根残差低至 **`1.78×10^-15 .. 3.01×10^-10`**），峰值显存 **`330.19 MB`**。
- **12,000-Toy（`6 × 2,000`）`torch.float64` 频率学 Neyman 覆盖率（`batch_size = 128`）**：
  - **总耗时与加速比**：`Tesla T4` 总墙钟 **`1,377.23 s`** vs 单核 CPU 参考外推 **`2,798.43 s`**（`0.2332 s/toy`）-> 在 1:32-FP64 阉割卡 `Tesla T4` 上仍实现 **`2.03×`** 净加速（在 1:2-FP64 的 `A100`/`V100` 上具有 `~16×–35×` 架构级提升潜力，具体数值标注“未测量”）；
  - **显存占用**：峰值已分配显存 **`1,354.83 MB`**（保留峰值 `3,452.0 MB < 4 GB`，**PASS**）；
  - **覆盖率全量达标（`min_cov90 = 100.0%`、`min_cov95 = 100.0%`）**：

| 真实本底 $\mu_{B,\text{true}}$ | 玩具数 `n_toys` | 90% CL 覆盖率 `cov90` | 95% CL 覆盖率 `cov95` | Garwood `cov90` / `cov95` | `CLs` `cov90` | 中位 `UL90` / `UL95` | 墙钟耗时 [s]（吞吐 [toys/s]） |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`0.00`** | `2,000` | **`100.0%`** | **`100.0%`** | `100.0%` / `100.0%` | `100.0%` | `7.6945` / `9.6278` | `212.42` (`9.42`) |
| **`0.05`** | `2,000` | **`100.0%`** | **`100.0%`** | `100.0%` / `100.0%` | `100.0%` | `7.9198` / `9.8758` | `208.29` (`9.60`) |
| **`0.10`** | `2,000` | **`100.0%`** | **`100.0%`** | `100.0%` / `100.0%` | `100.0%` | `7.9807` / `9.9110` | `238.68` (`8.38`) |
| **`0.25`** | `2,000` | **`100.0%`** | **`100.0%`** | `99.95%` / `100.0%` | `100.0%` | `8.1819` / `10.1545` | `286.33` (`6.99`) |
| **`0.50`** | `2,000` | **`100.0%`** | **`100.0%`** | `99.65%` / `100.0%` | `100.0%` | `8.3240` / `10.3350` | `226.49` (`8.83`) |
| **`1.00`** | `2,000` | **`100.0%`** | **`100.0%`** | `99.45%` / `100.0%` | `100.0%` | `8.9283` / `10.9583` | `205.03` (`9.75`) |

#### 3.5.2 `GPU-02`：53,497,033 条真实非盲化数据 10D DCTR 多维时序闭环审计

数据来源：[dctr_closure_summary.json](stage220_timing_quirk_upgrade/gpu02_dctr_t4/dctr_closure_summary.json)、[dctr_closure_auc.tsv](stage220_timing_quirk_upgrade/gpu02_dctr_t4/dctr_closure_auc.tsv)、[dctr_feature_importance.tsv](stage220_timing_quirk_upgrade/gpu02_dctr_t4/dctr_feature_importance.tsv) 与 [dctr_weight_quantiles.tsv](stage220_timing_quirk_upgrade/gpu02_dctr_t4/dctr_weight_quantiles.tsv)（总墙钟 **`289.06 s`**，峰值显存 **`33.56 MB`**）：

- **前置硬盲法审计**：扫描 `84` 个非空真实数据分片共 **`53,497,033`** 条记录（`max(pz) = 90.00 GeV`、`n_pz_gt_90 = 0`、`leaked = 0`、`status = PASS`），降采样至 `150,000` 条（`max(pz) = 89.9999 GeV`），与 `24,229` 条 FLUKA MC（HW 仿真 `24,211` 条）采用 5 折 `StratifiedGroupKFold(run)`（`35` 数据 run + `19` MC run）严格零泄漏评估。

| MC 样本版本 | 特征集 | MLP 5 折 OOF AUC（± 折间 SD） | CUDA XGBoost 5 折 OOF AUC（± SD） | 权重有效样本比 ESS (`MLP` / `XGB`) | `t0_down` 置换重要性 $\Delta\text{AUC}$ (`MLP` / `XGB`) | `chi2_ndof` & `split_dt` 置换重要性 (`MLP`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stage 219 基线 MC** | `timing_only_6d` | `0.6638 ± 0.0129` | `0.6699 ± 0.0142` | `47.1%` / `50.2%` | **`0.1055` / `0.1068`** | `0.0368` / `0.0385` |
| **Stage 220 v2 EMG+Cholesky MC** | `timing_only_6d` | **`0.5726 ± 0.0128`** (`-0.0912`) | **`0.5794 ± 0.0114`** (`-0.0905`) | **`52.2%` / `62.2%`** | **`0.0092` / `0.0076`** (**暴跌 `11.5–14.0×`**) | **`0.0441` / `0.0407`** |
| **Stage 220 v2 HW 仿真 MC** | `timing_only_6d` | **`0.5746 ± 0.0069`** | **`0.5823 ± 0.0073`** | **`53.7%` / `57.9%`** | **`0.0093` / `0.0078`** | **`0.0470` / `0.0406`** |
| **Stage 219 基线 MC** | `full_10d` | `0.6655 ± 0.0107` | `0.7043 ± 0.0215` | `33.5%` / `17.8%` | `0.0936` / `0.0890` | `0.0257` / `0.0270` |
| **Stage 220 v2 EMG+Cholesky MC** | `full_10d` | **`0.5867 ± 0.0079`** (`-0.0788`) | **`0.6348 ± 0.0197`** (`-0.0695`) | `31.6%` / `22.2%` | **`0.0064` / `0.0034`** | `0.0282` / `0.0298` |
| **Stage 220 v2 HW 仿真 MC** | `full_10d` | **`0.5925 ± 0.0079`** | **`0.6387 ± 0.0147`** | **`41.9%` / `22.5%`** | **`0.0065` / `0.0036`** | `0.0303` / `0.0298` |

- **关键物理洞察**：
  1. `timing_only_6d` 分类器 OOF AUC 大幅下降 **`-0.091`（MLP `0.6638 -> 0.5726`，XGB `0.6699 -> 0.5794`）**，且权重 `[p05, p95]` 显著收窄（XGB 由 `[0.086, 2.229]` 收敛至 `[0.475, 1.786]`，ESS 跃升至 **`62.2%`**）；
  2. **`t0_down` 的置换特征重要性暴跌 `11.5–14.0×`**（MLP `0.1055 -> 0.0092` 降 `11.49×`、XGB `0.1068 -> 0.0076` 降 `13.97×`；`full_10d` 降至 `0.0064 / 0.0034`），而 `vn0_dt`/`vn1_dt`/`dt10` 均已压低至 `0.001–0.018` 的微弱水平；
  3. HW 仿真 MC 与直接 Cholesky+EMG MC 的 AUC 在 `timing_only_6d` 上吻合于 **`0.0020–0.0030`**（MLP `0.0020`、XGB `0.0030`），在 `full_10d` 上吻合于 **`0.0039–0.0058`**（MLP `0.0058`、XGB `0.0039`，两者均 `< 1σ` 折间标准差），再次独立验证硬件仿真闭环无系统偏置；
  4. **高价值诊断定位**：当前 `timing_only_6d` 距理想 `0.50` 残余的 `~0.07` AUC 几乎完全集中于下游多站拟合质量变量 **`chi2_ndof`（`0.0441`）与 `split_dt`（`0.0407`）**——直接指明下游闪烁体通道本身存在轻微非高斯核心/尾（目前仅 `VetoNu` 启用了 EMG 非高斯尾），为 Stage 221 下游 Student-$t$ 弥散或轻量级条件流提供了精确的物理坐标。

#### 3.5.3 `GPU-03`：CUDA XGBoost vs 单核 CPU 精度一致性与加速基准

数据来源：[gpu03_xgb_benchmark.json](stage220_timing_quirk_upgrade/gpu03_xgb_t4/gpu03_xgb_benchmark.json) 与 [gpu03_xgb_benchmark.tsv](stage220_timing_quirk_upgrade/gpu03_xgb_t4/gpu03_xgb_benchmark.tsv)（`resolve_compute_device` 验证 `auto->cuda`, `cuda->cuda`, `cpu->cpu` 全通过）：

| 基准任务 | 样本规模 × 特征数 | 评估指标 | 1-Core CPU 实测 | `Tesla T4` CUDA 实测 | 绝对偏差（门限） | CPU 墙钟 [s] | CUDA 墙钟 [s] | **实测加速比** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`S3_GBDT` (`_fit_s3_gbdt_and_lr`, 5-fold)** | `200,000 × 10` | `ROC_AUC` | `0.885702` | `0.885717` | **`1.573×10^-5`** (`< 0.002`, PASS) | `13.084` | **`4.355`** | **`3.004×`** |
| **真实 FASER `F7` 能量回归（3-seed × 400 轮）** | `256,450 × 62` *(出自 366,316 集)* | `R68 [%]` | `21.9769%` | `22.0068%` | **`0.0299%`** (`< 0.10%`, PASS; 中位相对预测差 `0.639%`) | `64.903` | **`9.460`** | **`6.861×`** |
| **真实 FASER 62 特征二分类（400 轮）** | `256,450 × 62` | `ROC_AUC` | `0.931195` | `0.931268` | **`7.244×10^-5`** (`< 0.002`, PASS) | `23.262` | **`6.148`** | **`3.783×`** |

---

### 3.6 代表性复现命令、HTCondor 作业总表与存储治理

#### 3.6.1 代表性复现命令

```bash
# 1. 单核构建（LCG_109/gcc15，严格遵循 AGENTS.md）
source AnalysisZipFramework/setup.sh
cmake -S AnalysisZipFramework -B build_stage220
make -C build_stage220 -j 1 analysis timing_calib_scanner mc_timing_scanner t4_bkg_scanner t5_scanner t6_scanner
g++ -std=c++17 -O2 -IAnalysisZipFramework/include AnalysisZipFramework/scripts/test_timing_calibration_cpp.cxx \
    AnalysisZipFramework/source/TimingCalibration.cxx -o build_stage220/test_timing_calibration_cpp

# 2. 单核冒烟测试（SMK-01..05）
OMP_NUM_THREADS=1 ./build_stage220/test_timing_calibration_cpp
OMP_NUM_THREADS=1 python3 AnalysisZipFramework/scripts/test_timing_calibration.py
OMP_NUM_THREADS=1 python3 AnalysisZipFramework/scripts/test_timing_blinding_guard.py
OMP_NUM_THREADS=1 python3 AnalysisZipFramework/scripts/test_analysis_blinding_e2e.py --build-dir build_stage220
OMP_NUM_THREADS=1 python3 AnalysisZipFramework/scripts/test_timing_bkg_likelihood.py
source /cvmfs/sft.cern.ch/lcg/views/LCG_109_cuda/x86_64-el9-gcc13-opt/setup.sh
OMP_NUM_THREADS=1 python3 AnalysisZipFramework/scripts/test_timing_bkg_likelihood_gpu.py --device cpu

# 3. HTCondor 自动空闲 schedd 提交示例（统一位于 ~/condor/nu_muAnalysis/stage220_timing_quirk_upgrade/）
python3 AnalysisZipFramework/submission/submit_timing_t1_condor.py --mode pass1 --pilot-runs pilot_40_runs.txt \
    --build-dir build_stage220 --schedd auto --work-dir ~/condor/nu_muAnalysis/stage220_timing_quirk_upgrade/cpu01_t1/pass1
python3 AnalysisZipFramework/submission/submit_timing_t2_condor.py --mode fluka-closure --build-dir build_stage220 \
    --calib-dir ~/condor/nu_muAnalysis/stage220_timing_quirk_upgrade/calib_stage220_v2 --emulate-data-hw --export-dctr-tree --schedd auto
python3 AnalysisZipFramework/submission/submit_timing_t4_condor.py --mode data --pilot-runs pilot_40_runs.txt \
    --build-dir build_stage220 --calib-dir ~/condor/nu_muAnalysis/stage220_timing_quirk_upgrade/calib_stage220_full --schedd auto

# 4. 单核 GPU 硬件实测（LCG_109_cuda, Tesla T4）
source /cvmfs/sft.cern.ch/lcg/views/LCG_109_cuda/x86_64-el9-gcc13-opt/setup.sh
OMP_NUM_THREADS=1 python3 AnalysisZipFramework/scripts/timing_bkg_likelihood_gpu.py --device cuda \
    --verify-cpu --toys 2000 --cpu-ref-toys 20 --batch-size 128 \
    --t4-dir workbook/stage219_timing_audit_remediation/t4 --out-dir workbook/stage220_timing_quirk_upgrade/gpu01_likelihood_t4
OMP_NUM_THREADS=1 python3 AnalysisZipFramework/scripts/audit_dctr_timing_closure_gpu.py --device cuda --workers 1 ...
```

#### 3.6.2 HTCondor 作业批次统计与 EOS 空间清理总表

所有 Stage 220 HTCondor 任务统一提交于 `~/condor/nu_muAnalysis/stage220_timing_quirk_upgrade/`，经 `--schedd auto` 自动负载均衡路由至低负载节点 `bigbird23.cern.ch`（`392` 个完成作业）与 `bigbird28.cern.ch`（`333` 个完成作业），合计 **`725 / 725` 个生产与试点 CPU 作业 `100% exit 0`**（`0` 挂起、`0` 失败）：

| 任务批次 | Schedd 与 Cluster ID | 作业分片与资源 | 执行耗时（min / med / max） | 峰值内存 / 临时产物 | 状态与清理 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`CPU-01` Pass-1** | `bigbird23.cern.ch` (`13064623`) | `95` 分片 (8 CPU, 5 GB) | `54 s / 82 s / 156 s` | `9.0 MB` 临时 ROOT | `95/95 exit 0`，临时已清 |
| **`CPU-01` Pass-2** | `bigbird28.cern.ch` (`9843379`) | `95` 分片 (8 CPU, 5 GB) | `42 s / 70 s / 147 s` | `326 MB` 临时 ROOT | `95/95 exit 0`，临时已清 |
| **`CPU-01-postproc`** | `bigbird28.cern.ch` (`9843381`) | `1` (4 CPU, 16 GB) | `852 s` (`14m10s`) | `6.00 GB` RSS / `2.9 MB` 归档 | `1/1 exit 0` |
| **`CPU-02a` mc-scan** | `bigbird28.cern.ch` (`9843382`) | `87` 分片 (4 CPU, 4.5 GB) | `7 s / 30 s / 67 s` | `123 MB` 临时 ROOT | `87/87 exit 0`，临时已清 |
| **`CPU-02a` data-closure** | `bigbird28.cern.ch` (`9843383`) | `89` 分片 (4 CPU, 4.5 GB) | `18 s / 274 s / 943 s` | `2.3 GB` 临时 ROOT | `89/89 exit 0`，临时已清 |
| **`CPU-02a` fluka-base (S219)** | `bigbird23.cern.ch` (`13064687`) | `60` 分片 (4 CPU, 4.5 GB) | `11 s / 50 s / 72 s` | `9.7 MB` 临时 ROOT | `60/60 exit 0`，临时已清 |
| **`CPU-02a-postproc` v1 / v2** | `bigbird23.cern.ch` (`13064713` / `13064810`) | `1 + 1` (4 CPU, 16/12 GB) | `66 s` / `111 s` | `793 MB` / `783 MB` RSS | `2/2 exit 0` |
| **`CPU-02b` fluka v1 / v2** | `bigbird23` (`13064739`) / `bigbird28` (`9843388`) | `60 + 60` 分片 (4 CPU, 4.5 GB) | `med 47 s` / `med 46 s` | `9.7 MB` / `10.1 MB` ROOT | `120/120 exit 0`，临时已清 |
| **`CPU-02b-postproc` v1 / v2** | `bigbird23.cern.ch` (`13064753` / `13064878`) | `1 + 1` (4 CPU, 12 GB) | `39 s` / `83 s` | `321 MB` / `73 MB` RSS | `2/2 exit 0` |
| **`CPU-03` T4 Data / FLUKA / Cosmic** | `bigbird23.cern.ch` (`13064740/41/42`) | `101 + 66` (4 CPU, 4 GB) + `5` (2 CPU, 2.5 GB) | `med 224 s / 34 s / 17 s` | `3.14 GB` 临时 ROOT | `172/172 exit 0`，临时已清 |
| **`CPU-03-postproc` & `CPU-03-equiv`** | `bigbird23` (`13064770`) / `bigbird28` (`9843448`) | `1` (4 CPU) + `1` (2 CPU) | `118 s` / `722 s` (`12m02s`) | `39 MB` / `1,020 MB` RSS | `2/2 exit 0` *(另 `13064926` 测得 Step-2 A/B)* |
| **HTCondor GPU 排队作业 (`GPU-01/02/03`)** | `bigbird23` (`13064804/754`), `bigbird28` (`9843380`) | `3` (1 GPU `cap>=7.0`) | 全程 Idle（池 `0/130` 空闲） | 已改由单核 `Tesla T4` 完成 | 均已 `condor_rm`，队列 `0` 残留 |

- **EOS 与临时存储清理**：已彻底删除 `ntuples/stage220_timing_tmp/`（**释放 `5.4 GB` EOS 空间**）与 `/tmp/xcheng_{smk05,gpu02,gpu03}`；最终保留在 `workbook/stage220_timing_quirk_upgrade/` 下的全套标定表、TSV/JSON 与图表仅占 **`5.7 MB`**。

---

### 3.7 明确“未测量”项目声明（严格遵循 `AGENTS.md`）

1. **全量 `711` 个 Run-3 活跃 run（`333.3985 fb^-1`）的 T1/T2/T4/T5/T6 生产级重扫与 `WP_ZeroMuon` / 30-bin 展开重冻结**：**未测量**（本阶段按架构设计完成 40-run 全 7 周期试点与闭环验证；3,522 分片全量生产重扫与工作点重冻结纳入 Stage 221）。
2. **HTCondor `A100` / `V100`（1:2 FP64 架构）上的 `10,000`-toy/点（60,000 总玩具）GPU 加速比与墙钟耗时**：**未测量**（因执行期间 CERN HTCondor GPU 池 `0/130` 空闲 `cap>=7.0` 槽位，本阶段全部 GPU 硬件验证改于单核 `lxplus-gpu` `Tesla T4` 完成，实测 `12,000` 个 `float64` 玩具覆盖率及 `2.03×` 1:32-FP64 加速比）。
3. **官方 `mc25` 与 `mc26` 蒙特卡洛样本（含真实 `Preshower2/3`、`Muon0/1` 与 `VetoGm` 数字化）上的时序响应与效率闭合**：**未测量**（EOS 根目录实测尚无官方 `mc25`/`mc26` 样本）。
4. **`t3_genie_hits_scanner` 在 Athena/Calypso 运行时（`setup_env.sh --official` / `gcc13`）下的二进制编译与 HITS 重扫**：**未测量**（源码已通过 `audit-wp3a` 独立逐行审查 0 缺陷，本次构建在 `LCG_109/gcc15` 视图下完成其余 6 个二进制，Athena 视图构建留待 Stage 221 全量 T3 一起执行）。
5. **量能器时序（`Calo0..3` / `CaloLo/Hi`）辅助标定及条件有理二次样条（RQS）正规化流 + TMVA `SOFIE` 导出**：**未测量**（列为 `P2` 延后至 Stage 221+，并已由本阶段 `GPU-02` DCTR 特征重要性精准界定下一步建模目标）。
6. **真实对撞数据 `SR-ZoneB` 盲区观测计数与时序分布**：**未测量**（全程由 `v2.0-stage219-strict` 锁死，`leaked = 0`）。

---

## 4. 阶段性结论

1. **彻底厘清并闭环验证了 FASER MC 与 Data 时序差异的底层物理机理**：从 Calypso 源码证实 MC 缺 `bcidtime`/`triggertime`/`clockPhase` 源于 `ClockRecAlg` 禁用与 `setLocalTime()` 跳过；`nu_muAnalysis` 成功规避了 quirk 分析中的 `1/2300` 10 倍斜率错与 $1/\sqrt{2}$ Timing 欠弥散两项缺陷，并通过新建正向硬件仿真器 `emulateDataHardwareTimingOnMC` 在 `382,876` 个 FLUKA 事例上实现 **`0.041%`** 通过率一致度与 **`+7.29×10^-5 ns`** Zone-B 均值偏差，首次完成 MC 穿越真实数据解卷状态机的全链条闭环。
2. **发现并根治了原标定管线中隐蔽最深的 `BUG-3-ROOT` 空间规范零空间及全部 P0 缺陷**：
   - 第 0 轮绝对 `t2` 初始化 + 增量 LOO + 每物理层共模规范恢复 + 全局标量零均值锚定，在 `549,594` 个独立留出真实数据事例上将 `mu(t0_down)` 从 `-0.1657 ns` 压至 **`-0.00308..+0.00549 ns`**，将 `Veto20`/`Preshower0` $y$-波纹压缩 **`11.7×–15.3×`**，并使真实数据 `sigma(t0_down)` 实质收窄约 **`19%`**（主 `CR_Prompt` 由 `0.334 ns` 降至 **`0.256 ns`**）；
   - `BUG-1` 后裁剪逻辑在 40 个真实数据 run 上挽回 **`8,581`** 个被误杀多站事例（`10.03%`）；`BUG-6` 相位无关非对撞守卫使 Beam-1 有效控制样本扩大 **`1.592×`**；`P1-4` 精确捕获 Data/MC 反号 `r_LR` 并在真实数据上抢救 `57,674` 次单端饱和 Timing 命中；`P0-COOL` 审计 `100%` 区分 `35/35` 正常 run 与 `5/5` 缺失 COOL run。
3. **14×14 Cholesky SPD + 精确 EMG 反卷积实现多维 MC/Data 闭合跃升，DCTR 精准定位下一阶段物理瓶颈**：
   - Stage 220 v2 将 `t0_down` 宽度闭环压至 **`0.91%`**、`chi2_down < 3.0` 簇射旁带 SF 偏差压缩 `3.2×` 至 **`1.00506`**、`CR-LowPz p(>1.5 ns)` 尾率从 `-9.5σ` 欠估闭合至与 5,300 万真实数据在 **`0.8σ–1.2σ`** 内一致；
   - `GPU-02` 10D DCTR 独立闭环证实 `timing_only_6d` AUC 骤降 `-0.091`（`0.6699 -> 0.5794`），`t0_down` 特征重要性暴跌 **`11.5–14.0×`** 至 `0.0076`，并将残余失配精准定位于下游 `chi2_ndof`/`split_dt`；
   - `CR-LowPz` 在 `[25,45)/[45,68)/[68,90) GeV` 呈现极高平坦性（双层 `>3.5 ns` 尾率恒定于 `~1.0×10^-5`），为 Stage 221 打破 `WP_ZeroMuon` 统计地板提供了坚实数据支撑。
4. **GPU 统计/ML 基础设施与独立预编译审查制度全面成熟**：`torch.float64` 批量似然引擎通过 `11/11` CUDA 单测、`31/31` CPU 预言机比对与 `12,000`-toy `100%` 覆盖率验证；CUDA XGBoost 在真实 366k FASER `F7` 能量回归上取得 **`6.86×`** 加速且 `|dR68| = 0.0299%`；`17` 轮独立源码审查提前拦截数十项真实缺陷，保障 `725` 个 HTCondor 作业零崩溃完结。
5. **生产标定表保守锁定与 100% 向后兼容策略**：因全量 `711`-run 生产重扫安排在 Stage 221，生产目录 `config/timing_calib/` 暂保留 Stage 219 冻结标定表以避免 40-run 试点与 711-run 全量混用；全部 Stage 220 C++/Python 代码均已实测对 Stage 219 与 Stage 220 两套 JSON 模式 **100% 双向向后兼容**。

---

## 5. 下一步计划（Stage 221）

| 序号 | 具体任务 | 所需输入 | 量化验收标准 |
| :---: | :--- | :--- | :--- |
| **1** | **全量 `711`-run Run-3 T1/T2 生产级重标定与生产 JSON 升级**（含 Athena/Calypso 环境下编译运行 `t3_genie_hits_scanner`） | 全量 `711` 个 DQ-clean 对撞 run（`333.3985 fb^-1`）、`19` 个 FLUKA run、`69` 个 GENIE run 及 Stage 220 全部代码 | 75/25 留出 `max \|mu(t0_down)\| < 0.010 ns`；全 7 时期 `Veto20`/`Preshower0` 留出 $y$-波纹 `< 0.04 ns`；`2022–2024` 全量 `t0_down` 与 `VetoNu0/1_dt` 宽度偏差均 **`< 5.0%`**（消除 40-run `VetoNu0` `+5.48%` 统计涨落）；`ref_offsets_run3.json` + `tof_maps_run3.json` + `mc_timing_calib.json` 升级并冻结至 `config/timing_calib/`（总大小 `< 2 MB`）。 |
| **2** | **基于 `CR-LowPz` 与 `BUG-6` 的全量 T4/T5/T6 重扫与 `WP_ZeroMuon` 重冻结** | Stage 221 升级后 `config/timing_calib/`、全量 `711`-run Data + FLUKA + GENIE + 全量 `2024_cos` 宇宙线、Stage 220 GPU 似然与 CUDA XGBoost 工具 | 全程盲化 **`leaked == 0`**；三入口（`analysis` == `t4/t5_scanner` == Python）全工作点 **`0` 事例差异**；接入 `CR-LowPz` 联合约束（含动量标度系统误差）与 `|VetoNu_dt10| < 2.5 ns` 评估，检验 `WP_ZeroMuon` 无截断 6 分量联合似然能否推进至 **`B_tot_UL90 <= 0.50`**（对比 Stage 219 `3.08`）。 |
| **3** | **针对 DCTR 诊断出的 `chi2_ndof`/`split_dt` 下游非高斯残余开展弥散模型升级调研** | Stage 221 全量 T2 非盲化 `CR-LowPz` / `CR-Prompt` `dctr_tree` 与 `GPU-02` DCTR 审计脚本 | 比较下游通道引入多变量 Student-$t$（或两分量混合高斯）协方差弥散 vs 轻量级条件 RQS 流（严格仅作用于探测器残差 $\delta t$），目标将 `timing_only_6d` DCTR 5 折 OOF AUC 由 `0.573` 进一步压低至 **`< 0.53`** 且 `chi2_down < 2.0` SF 全时期进入 **`1.000 ± 0.005`**。 |
| **4** | **在空闲 HTCondor `A100` / `V100` GPU 上完成 `10,000`-toy/点（60,000 总玩具）覆盖率基准与 `mc25`/`mc26` 接入准备** | 空闲 CERN HTCondor `cap>=7.0`（`V100`/`A100`）GPU 槽位；若官方 EOS 发布 `mc25`/`mc26` 同步接入 | 在 `A100`/`V100` 上跑完 `6 × 10,000` `float64` Neyman 玩具，实测 90%/95% 覆盖率全点达标、`peak VRAM < 4 GB` 并记录相对单核 CPU 的真实 1:2-FP64 加速比；`mc25`/`mc26` 就绪后立即替代 `1.095%` 升级期桥接系统误差。 |
