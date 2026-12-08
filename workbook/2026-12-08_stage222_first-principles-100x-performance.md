# Stage 222：第一性原理全链路百倍级性能优化架构设计与全量 Run-3 实测验证报告

- **日期**：2026-12-08
- **阶段编号**：Stage 222
- **关联黄金基线与前序阶段**：
  - 黄金生产基线提交：`a1077e2`（`feat(timing): promote stage 221 full run-3 timing calibration and rescan validation`）
  - [2026-12-05_stage221_full-run3-timing-recalibration-and-rescan.md](2026-12-05_stage221_full-run3-timing-recalibration-and-rescan.md)（全量 Run-3 Stage 221 端到端重标定与 T1–T6 / GPU 生产基线）
  - [2026-12-05_stage220_timing-quirk-upgrade-and-gpu.md](2026-12-05_stage220_timing-quirk-upgrade-and-gpu.md)（Stage 220 算法/物理升级与 GPU 试点）
- **改动规模与候选提交清单（实测 `git diff --numstat` & `git ls-files`）**：
  - **修改既有受控文件（`21` 个，`+8,367 / -2,858` 行）**：`.gitignore`（`+8/-0`）、[CMakeLists.txt](../AnalysisZipFramework/CMakeLists.txt)、[analysis.cxx](../AnalysisZipFramework/analysis.cxx)、[Analysis.h](../AnalysisZipFramework/include/Analysis.h)、[Analyis.cxx](../AnalysisZipFramework/source/Analyis.cxx)、[TimingCalibration.h](../AnalysisZipFramework/include/TimingCalibration.h)、[TimingCalibration.cxx](../AnalysisZipFramework/source/TimingCalibration.cxx)、[timing_calib_scanner.cxx](../AnalysisZipFramework/timing_calib_scanner.cxx)、[mc_timing_scanner.cxx](../AnalysisZipFramework/mc_timing_scanner.cxx)、[t4_bkg_scanner.cxx](../AnalysisZipFramework/t4_bkg_scanner.cxx)、[t5_scanner.cxx](../AnalysisZipFramework/t5_scanner.cxx)、[t6_scanner.cxx](../AnalysisZipFramework/t6_scanner.cxx)、[test_timing_calibration_cpp.cxx](../AnalysisZipFramework/scripts/test_timing_calibration_cpp.cxx)、[timing_bkg_likelihood_gpu.py](../AnalysisZipFramework/scripts/timing_bkg_likelihood_gpu.py)、[test_timing_bkg_likelihood_gpu.py](../AnalysisZipFramework/scripts/test_timing_bkg_likelihood_gpu.py)、[calibrate_scint_timing.py](../AnalysisZipFramework/scripts/calibrate_scint_timing.py)、[validate_timing_closure.py](../AnalysisZipFramework/scripts/validate_timing_closure.py)、[estimate_timing_bkg_abcd.py](../AnalysisZipFramework/scripts/estimate_timing_bkg_abcd.py)、[optimize_freeze_t5.py](../AnalysisZipFramework/scripts/optimize_freeze_t5.py)、[submit_timing_postproc_condor.py](../AnalysisZipFramework/scripts/submit_timing_postproc_condor.py) 与 [test_t5_syst_ml_t3.py](../AnalysisZipFramework/scripts/test_t5_syst_ml_t3.py)。
  - **新增代码 / 测试 / 提交器文件（`17` 个，`20,876` 行）**：`6` 个公共头文件（[ScannerIoUtils.h](../AnalysisZipFramework/include/ScannerIoUtils.h)、[AuxReducedChargeLoader.h](../AnalysisZipFramework/include/AuxReducedChargeLoader.h)、[TimingBkgLikelihoodCore.hpp](../AnalysisZipFramework/include/TimingBkgLikelihoodCore.hpp)、[TwoStagePhysReader.h](../AnalysisZipFramework/include/TwoStagePhysReader.h)、[PhysicsVaultSchema.h](../AnalysisZipFramework/include/PhysicsVaultSchema.h)、[UnifiedConsumers.h](../AnalysisZipFramework/include/UnifiedConsumers.h)）、`6` 个 C++17 核心实现（[timing_bkg_likelihood_native.cxx](../AnalysisZipFramework/source/timing_bkg_likelihood_native.cxx)、[timing_calib_fit_native.cxx](../AnalysisZipFramework/source/timing_calib_fit_native.cxx)、[UnifiedEngineCore.cxx](../AnalysisZipFramework/source/UnifiedEngineCore.cxx)、[ConsumerT1T2.cxx](../AnalysisZipFramework/source/ConsumerT1T2.cxx)、[ConsumerT4T5T6.cxx](../AnalysisZipFramework/source/ConsumerT4T5T6.cxx)、[ConsumerVaultAndS0.cxx](../AnalysisZipFramework/source/ConsumerVaultAndS0.cxx)）、`1` 个统一引擎入口（[unified_timing_engine.cxx](../AnalysisZipFramework/unified_timing_engine.cxx)）、`1` 个 HTCondor 打包提交器（[submit_unified_timing_condor.py](../AnalysisZipFramework/submission/submit_unified_timing_condor.py)）与 `3` 个 Python 桥接/回归测试脚本（[timing_bkg_likelihood_fast.py](../AnalysisZipFramework/scripts/timing_bkg_likelihood_fast.py)、[test_timing_calib_fit_fast.py](../AnalysisZipFramework/scripts/test_timing_calib_fit_fast.py)、[test_unified_timing_engine.py](../AnalysisZipFramework/scripts/test_unified_timing_engine.py)）。
  - **紧凑归档产物与报告（`160` 个受控产物 + `1` 份阶段报告 = 总计 `199` 个候选提交文件）**：`workbook/stage222_perf_100x/` 磁盘共 `210` 文件（`54,260,833 B` / `51.75 MiB`），经 `.gitignore` 排除 `36` 个 F7 `.ubj` 模型（`38,249,496 B` / `36.48 MiB`）与 `14` 个 `.npz` 矩阵包（`1,532,513 B` / `1.46 MiB`），纳入 Git 跟踪的紧凑产物共 **`160` 个文件（`14,478,824 B` / `13.81 MiB`：`34` JSON `1.69 MiB`、`78` TSV `2.19 MiB`、`48` PNG `9.93 MiB`）**。
- **盲法、冻结契约、独立预审与计算纪律核验**：
  - **冻结契约 0 行改动**：`git diff` 实测确认 [TimingBlindingGuard.h](../AnalysisZipFramework/include/TimingBlindingGuard.h)（`v2.0-stage219-strict`）、[timing_blinding_guard.py](../AnalysisZipFramework/scripts/timing_blinding_guard.py)、[timing_bkg_likelihood.py](../AnalysisZipFramework/scripts/timing_bkg_likelihood.py) 以及全部 `5` 份 `AnalysisZipFramework/config/cuts_timing*.yaml`（[cuts_timing.yaml](../AnalysisZipFramework/config/cuts_timing.yaml)、[cuts_timing_s1.yaml](../AnalysisZipFramework/config/cuts_timing_s1.yaml)、[cuts_timing_s2.yaml](../AnalysisZipFramework/config/cuts_timing_s2.yaml)、[cuts_timing_strict.yaml](../AnalysisZipFramework/config/cuts_timing_strict.yaml)、[cuts_timing_zero_muon.yaml](../AnalysisZipFramework/config/cuts_timing_zero_muon.yaml)）改动严格为 **`0` 行**。
  - **全程零盲化泄漏**：全部 `327/327` 冷扫描分片、`18/18` 全量 Warm Vault 回放（C2）、`18/18` Warm Vault T4 回放（C3）、全部后处理产物（`B1/B2/B3/D/E/F`）与对抗测试均验证 **`blinding_leaked_data == 0`**（`SR-ZoneB` 真实对撞数据零泄漏，`S0` 默认保持冻结）。
  - **先独立全源码预审、后编译执行**：WP1–WP5 全部代码改动及全量生产期间的 4 次热修复均经未参与编写的全新独立 `Neon XHigh` 审查者逐行复核，共计执行 **`17` 轮独立审查**（覆盖 11 个阶段里程碑），在编译/提交前拦截并根治多起数值、ABI、盲化与回放权重缺陷，全部达成 `[AUDIT-PASS]`。
  - **严格单核本地 + HTCondor 批处理纪律**：所有 `lxplus-gpu` 本地编译、微基准、测试与 `Tesla T4` `GPU-01` 均严格遵守 `OMP_NUM_THREADS=1` / `-j 1` / `--threads 1` / `--workers 1`；全部多核扫描与后处理均经 HTCondor 提交至 `~/condor/nu_muAnalysis/stage222_perf_100x/`（`bigbird11.cern.ch` / `bigbird10.cern.ch`），当前队列 **`0` 活跃作业**，全部临时 EOS 分片已归零至 **`0 B`**，持久化 `Run3PhysicsVault` 仅占 **`29.33 GiB`（`31.49 GB`）**，EOS 剩余可用 **`490.27 GB`**，AFS 占用 **`64%`**。

---

## 1. 阶段目标与硬性约束

本阶段（Stage 222）响应“从第一性原理出发，在不牺牲任何物理功能、数值精度、盲法安全、运行稳定性与代码可维护性，且不增加额外硬件或配额资源的前提下，追求 `~100×` 级端到端性能跃升”的深度工程与算法重构目标。所有设计与验收均受以下五条刚性约束支配：

1. **零额外资源约束**：沿用现有 CERN HTCondor 公共份额、同一块本地共享 `lxplus-gpu` `NVIDIA Tesla T4`（`15 GiB` VRAM，受功耗封顶与多用户共享）、同一 `1.00 TB` EOS 用户配额（Stage 222 前可用 `~527 GB`）与 `10 GiB` AFS 配额（`~63–64%` 已用）；拒绝引入不在 CVMFS `LCG_109` / `LCG_109_cuda` 中的非标外部依赖或脆弱运行时劫持。
2. **零功能与精度损失（Strict IEEE-754 FP64）**：完整保留全量 Run-3（`717` 配置 Data runs / `711` 有效 DQ-clean runs、`333.3985 fb^-1` 有效亮度、`19,666,814,300` 对撞事例 + `19` FLUKA runs `345.8M` + `69` GENIE runs `32.66M` + `2,217` Cosmic 文件）反散射强子抢救与 30-bin `(y_nu, -L/E_nu)` 微分 $\nu_\mu$ 截面测量的全部物理流程与产物格式；所有 C++17 / CUDA 核心严守 `-O3 -DNDEBUG -march=x86-64-v3 -fno-math-errno -fno-trapping-math`，**严禁 `-ffast-math`**，全量采用 IEEE-754 双精度 FP64。
3. **绝对盲法与冻结契约不变性**：`TimingBlindingGuard v2.0-stage219-strict`、冻结参考似然预言机 `timing_bkg_likelihood.py` 与全部 5 份 `cuts_timing*.yaml` 保持 **0 diff**；任何真实对撞数据 `SR-ZoneB` 事例绝不允许以未脱敏形式写入任意磁盘文件（包括 `nt`、`eventID_pass`、`t1..t6` 分片及持久化 `Run3PhysicsVault` 的所有分区 `V1..V7`）。
4. **独立预编译全源码审查制度**：任何 C++/CUDA/Python 源码修改在编译或执行之前，必须先由独立 `Neon XHigh` 审查者逐行核验数学公式、内存安全、线程安全、盲化屏障与接口兼容性，通过 `[AUDIT-PASS]` 后方可编译或提交。
5. **端到端全量 Run-3 实测举证（拒绝外推）**：不仅完成组件微基准，还必须在真实全量 `30.83 TB` Run-3 数据上通过 HTCondor 跑通冷扫描（Cold Unified Pass）、后处理（`B1/B2/B3`）、本地 `Tesla T4` `GPU-01`（12,000 玩具）、持久化 `Run3PhysicsVault` 全量温回放（`C1/C2/C3/E/F`）与解耦 30-bin 截面迭代（`D`），逐项与 Stage 221 黄金基线 `a1077e2` 实测对拍。

---

## 2. 第一性原理性能极限剖析（基于真实代码与 Stage 221 实测数据）

### 2.1 Stage 221（`a1077e2`）全量 Run-3 资源与墙钟帕累托分解

直接解析 `~/condor/nu_muAnalysis/stage221_timing_full_rescan/` 全部 `28` 份成功集群日志（另含 `1` 个按设计闭故障退出的初版 `t3` 作业 `1590613`，总计 `29` 集群 / `5,775` Condor 作业 + `3` 项本地 `Tesla T4` GPU 作业 = `5,777` 有效执行项），揭示了**集群算力消耗与人类关键路径墙钟之间的剧烈结构性倒置**：

| 工作负载大类 | 实测真实 CPU [`CPU-h`] | 占真实 CPU 比例 | 实测分配核时 [`core-h`] | 占分配核时比例 | 波次墙钟之和 [`s`] | 活跃并集墙钟 [`s`] | 占关键路径比例 | 标称 EOS `PHYS` 扫描量 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **(a) C++ EOS 扫描器（`5,765` 作业）** | **`710.96`** (`677.55` usr + `33.41` sys) | **`98.47%`** | **`1,029.90`** | **`97.70%`** | `13,135` | `5,709` (`95.2 min`) | `37.8%` | **`158.473 TB`** (`100%`) |
| &nbsp;&nbsp;↳ *5× 全量 Run-3 Data 重扫（`T1p1/p2, T4, T5, T6`）* | *`675.04`* | *`93.49%`* | *`962.26`* | *`91.29%`* | *`5,566`* | *—* | *—* | *`154.155 TB` (`97.3%`)* |
| **(b) Python 后处理（`9` 个 Condor 作业）** | **`10.05`** (`9.82` usr + `0.22` sys) | `1.39%` | **`23.19`** | `2.20%` | `6,009` | `5,827` (`97.1 min`) | **`38.5%`** | `0`（读 `~19 GB` 临时分片） |
| &nbsp;&nbsp;↳ *前 3 个串行瓶颈（`t1_pass2`, `t4`, `t5_t6`）* | *`9.78`* | *`1.35%`* | *`22.28`* | *`2.11%`* | *`5,176`* | *`5,012` (`83.5 min`)* | *`33.2%`* | *—* |
| **(c) 本地 `Tesla T4` GPU 验证（`GPU-01/02/03`）** | **`1.03`** (`1` CPU + `1` T4) | `0.14%` | **`1.03`** (+`1.03` GPU-h) | `0.10%` | `3,696` | `3,580` (`59.7 min`) | **`23.7%`** | `0` |
| &nbsp;&nbsp;↳ *`GPU-01`（`31` 对拍 + `12,000` FP64 玩具）* | *`0.89`* | *`0.12%`* | *`0.89`* | *`0.08%`* | *`3,213`* | *`3,213` (`53.6 min`)* | *`21.3%`* | *—* |
| **(d) HTCondor 空闲 / I/O 等待损耗** | *（内嵌于上）* | — | **`332.09` idle** | `31.5%` Condor | `5,470` `firstQ` | `~750 s` 后处理排队 | — | — |
| **Stage 221 端到端总计（`4.40 h` 日历跨度）** | **`722.04`** | **`100.0%`** | **`1,054.12`** | **`100.0%`** | **`22,840 s`** | **`15,116 s`**（并集 `~13,500 s`） | **`100.0%`** | **`158.473 TB`** |

核心诊断结论：
1. **集群 CPU-h 的 `93.49%`（`675.04 / 722.04 CPU-h`）纯粹耗费在把完全相同的 `30.83 TB` 真实对撞数据反复冷扫 `5` 遍**（`T1 Pass-1` `103.52 h` + `T1 Pass-2` `105.59 h` + `T4` `213.76 h` + `T5` `145.91 h` + `T6` `106.26 h`），另加 `7` 遍 FLUKA（`1.37 TB`）与 `6+` 遍 GENIE；
2. **人类等待墙钟的 `62.2%` 被 `4` 个串行后处理与 GPU 单作业卡死**：`t1_pass2_fit`（`40.0 min`、`47.45 GB` RSS、`13.1%` CPU 效率）+ `t4`（`22.8 min`）+ `t5_t6`（`20.7 min`）+ `GPU-01`（`53.6 min`，在 `Tesla T4` 上因 **`3.25×10^8` 次 eager PyTorch CUDA launch 与 `3.7×10^6` 次 `.item()` 主机同步**而比单核 CPU 还慢，`0.87×`！）= **`137.1 min`（`2.29 h`）**，超过全部 `5,765` 个并行 C++ 扫描作业总墙钟（`95.2 min`）。

---

### 2.2 篮子粒度定理（Basket-Granularity Theorem）与冷/温两态物理天花板证明

解剖真实上游 `Data r14647` 大分块（`4,446.24 MB` zip / `14,007.77 MB` raw，`3,033,919` 事例，`516` 分支，`ZLIB-1`，`AutoFlush = -30 MB`）发现：上游 `PHYS` `TTree` 将标量分支打包在 **`837,120 B` 的巨型单流 `ZLIB-1` 篮子**中，每个篮子包含 **$N_b \approx 75{,}848$ 个事例**（`40` 个标量篮子）。由于 ROOT 按篮子整块压缩，读取篮子内哪怕 1 字节也必须传输并 `inflate()` 整个篮子。对通过率为 $p$ 的非聚簇物理筛选，期望解压篮子比例为：

$$f_{\text{basket}}(p, N_b) = 1 - (1 - p)^{N_b} \approx 1 - e^{-p N_b}$$

- 即使要跳过 $50\%$ 标量篮子，筛选通过率也必须低于 $p < \frac{\ln 2}{75{,}848} = 9.14 \times 10^{-6}$（`0.00091%`）。实测 `r14647` 上所有真实筛选均远高于此阈值：`T6 _keep_pre`（`isColl && trig && longTracks >= 1`，`p = 13.49%`）命中 `40/40` 篮子（`100%`）；`CR-LowPz`（`p = 2.53%`）命中 `40/40` 篮子；连 `NonColl && longTracks >= 1`（`p = 5.44×10^-5`）也命中 `39/40` 篮子（`97.5%`）。
- **冷扫描（Cold Raw-EOS）不可逾越的物理下界**：对 `30.83 TB` 只读上游 `PHYS` 文件，仅读取 `T1+T2+T4+T5+T6+S0` 所需并集约 `120/516` 有效分支（丢弃 `76.8%` 无用分支），并配合 `64 MB TTreeCache` 消除默认 `30 MB` 缓存的 **`2.00×` XRootD 读放大**（实测 `r14647 500k`：`426.45 MB → 213.06 MB`，墙钟提速 `1.49×`），最小网络传输量为 **$V_{\text{cold,min}} = 7.205\text{ TB zip}$**（Data `7.153 TB` + Aux `0.0165 TB` + MC `0.0357 TB`，较 Stage 221 标称 `158.47 TB` 减少 **`22.0×`**）。在 Cascade Lake Xeon (`2.10 GHz`) 上使用 CVMFS 标准 `/lib64/libz.so.1` 解压 `7.205 TB` `ZLIB-1`（约 `6.5 µs/ev`）叠加两阶段延迟反序列化（`~1.33 µs/ev`）与 WP1 优化后的物理计算（`~0.25 µs/ev` = 全量仅 **`1.37 CPU-h`**），冷扫描的硬件算力极限被严格钉死在：

$$\text{CPU}_{\text{cold,min}} \approx \mathbf{44.2\text{ CPU-h}} \quad (\text{纯 CVMFS }\texttt{libz}\text{，相对 }722.04\text{ CPU-h 理论上限 }\mathbf{16.3\times})$$

- **突破 `100×–10,000×` 的第一性原理破局之道**：在唯一一次冷融合扫描（Single-Pass Cold Unified Engine）中，在严格通过未改动 `TimingBlindingGuard` 屏障之后，将全量 `19.67B` 对撞 + `345.8M` FLUKA + `32.66M` GENIE + Cosmic 中**所有能参与下游标定、反散射本底、工作点优化与 30-bin 截面提取的充分统计量与原始未标定事例**，以 **`TTree(kZSTD-3)`** 紧凑格式持久化为一个仅 **`29.33 GiB`（`31.49 GB`，比原始 `30.83 TB` 缩小 `979×`，仅占原空闲 EOS `527 GB` 的 `6.0%`）** 的盲化安全 **`Run3PhysicsVault`**。此后一切重标定、本底建模、反散射抢救迭代、工作点冻结与 30-bin 微分截面提取均直接从 `Run3PhysicsVault` 温回放，彻底绕开 `30.83 TB` `ZLIB-1` 墙，实现 **`100×–10,315×`** 的端到端跃升！

---

### 2.3 编码前现场捕获的 5 大硬核工程 / 数学 / 硬件陷阱（Trap C1–C5）

在编写第一行生产代码之前，通过对源码、数学公式及实时 `LCG_109` / `LCG_109_cuda` 环境的逐项实证测试，成功拦截了 5 个足以导致静默物理偏差或崩溃的重大陷阱：

| 编号 | 预设方案 / 潜在隐患 | 现场实证发现 | Stage 222 强制架构修正 |
| :---: | :--- | :--- | :--- |
| **Trap C1** | 初版提案 WP1 LOO pull 公式 $\|g_c\| / \sqrt{P_{cc} - u_c^2/W}$ | **在相关 $m \ge 3$ 协方差矩阵上偏差高达 `3.33 σ`！** 该式给出的是条件 Kriging 残差而非 `a1077e2` [TimingCalibration.cxx](../AnalysisZipFramework/source/TimingCalibration.cxx) (`L2113–2118`) 的无条件差 $(t_c - \hat{t}_{0,(-c)})/\sqrt{\operatorname{Var}(t_c - \hat{t}_{0,(-c)})}$（且裁剪阈值为 `3.5` 而非 `3.0`）。 | 推导并数值验证严格等价的 **$O(1)$ Schur 补 LOO 恒等式**：$\Delta_c = W P_{cc} - u_c^2$，$\hat{t}_{0,(-c)} = \hat{t}_0 - \frac{u_c g_c}{\Delta_c}$，$\operatorname{Var}(t_c - \hat{t}_{0,(-c)}) = \max\!\left(10^{-12},\, C_{cc} + \frac{2u_c - P_{cc}}{\Delta_c}\right)$（500 组随机 SPD 验证 `max|Δt|=6.18e-15`）。 |
| **Trap C2** | 以 `ROOT 6.38 RNTuple` 存储 Vault/分片并由 `uproot 5.6.0` 读取 | **`LCG_109` 现场直接崩溃！** `ROOT 6.38.00` 写入的 `RNTuple` v1.0.0.0 尾部 xxhash 校验在 `uproot 5.6.0` (`uproot/models/RNTuple.py:424`) 抛出 `AssertionError`。 | 全部 Vault 与分片统一采用 **`TTree(kZSTD-3)`（压缩码 `503`）**，现场验证 C++ `ROOT 6.38` 与 `uproot 5.6.0` 100% 互通且 ZSTD 解码 `>500 MB/s`。 |
| **Trap C3** | 误判 `t5_scanner` 读 GENIE `SpacePoint_x/y`（占 `63.6%` zip）仅用于 `vetoCaloNuPmt` | 源码核查 `a1077e2` [t5_scanner.cxx](../AnalysisZipFramework/t5_scanner.cxx) (`L2201–2216`) 证实 `vetoCaloNuPmt` 使用 `truth_dec_z`，而 `SpacePoint_x/y` 用于计算 **4 个 `F7` 能量 ML 特征 `x[42..45]`**（`sp_mean/rms_{x,y}`），但仅对通过 `passDownScintRelax && passLeadTrkRelax` 的 `~3%` 重建事例需要。 | 将 `SpacePoint_x/y` 移出 GENIE `TTreeCache`，并在 Stage-3 按 `longTracks > 0 && passDownScintRelax && passLeadTrkRelax` 门控读取，跳过 **`73.7%`** 的 10-事例小篮子同时 100% 保留 `F7` 特征（`max_abs = 0.0`）。 |
| **Trap C4** | 盲目套用 `T6` 预过滤（`isColl && lt>0`）到 `T4` 或默认关闭 `./analysis` 的 `eventID_pass` | 会破坏 `T4` 的 `B5` 偶然符合计数（依赖 `isNonColl && lt==0`）并触发 `test_analysis_blinding_e2e.py:676` 与 `export_ml_dataset.py:119` 对 `len(eventID_pass)` 的断言失败。 | 在 `T4/T5`/统一引擎实施**三路 Stage-1/2 门控**（`Coll && lt==0` 秒拒、`NonColl && lt==0` 仅读 `VetoNu`、`lt>=1` 全读）；`./analysis` 保持 `--eventid-pass full` 默认兼容，新增 `cascading` 与 `off` 模式。 |
| **Trap C5** | `GPU-01` 混精度 / `LD_PRELOAD zlib-ng` / `--gpu-min-capability 7.0` / `JAX` / `numba.cuda` | 现场实测 `LCG_109_cuda` 中 `JAX 0.9.0` GPU 因 `cuDNN 9.3 vs 9.8` 崩溃、`numba.cuda 0.62` `SIGSEGV (139)`、`PyTorch 2.10` 已放弃 `sm_70`（CERN 集群有 `83` 块 V100 `sm_70` 槽位）；而纯 FP64 `CuPy 13.4.1 RawKernel`（`-std=c++17`）在 `Tesla T4` 上稳定工作且零精度风险。 | 全部似然采用**单源纯 FP64 `TimingBkgLikelihoodCore.hpp`** 编译至 `CuPy RawKernel` + `C++17/OpenMP`；弃用脆弱 `LD_PRELOAD`；将 `--gpu-min-capability` 默认值修正为 **`7.5`**。 |

---

### 2.4 全量 Run-3 真实生产中现场捕获并根治的 3 起深层系统与物理问题

在全量 `30.83 TB` Run-3 HTCondor 实战执行中，监控体系实时捕获了 3 起仅在全量规模下才会暴露的深层根因，并均在无额外全量冷重扫的情况下闭环根治：

1. **上游 `XRootD 5.9.1` 多 Poller 线程 AB-BA 死锁（现场 `eu-stack` 实证定位）**：
   - **现象**：全量 Data 集群 `21843721` 完成 `262/274` 作业后，剩余 `11` 个 `2025` 作业（含 `58–117` 文件 × `XRD_SUBSTREAMSPERCHANNEL=4` = `160+` 并发 socket）在 `RemoteUserCpu` 冻结逾 17 分钟。
   - **现场 `eu-stack` 铁证（`21843721.236`）**：Poller 线程 A 持有 `XrdCl::PostMaster::rwlock` 写锁并在 `ForceDisconnect -> PollE::Exclude -> Poller::SendCmd` 上等待 Poller B 信号量；同时 Poller B/C/D 在 `OnReadTimeout -> PostMaster::ForceDisconnect` 上等待同一 `rwlock` 写锁——构成经典跨 Poller AB-BA 死锁。
   - **数学级根治**：在 [submit_unified_timing_condor.py](../AnalysisZipFramework/submission/submit_unified_timing_condor.py) 与 [submit_timing_postproc_condor.py](../AnalysisZipFramework/scripts/submit_timing_postproc_condor.py) 中强制导出 **`XRD_PARALLELEVTLOOP=1`**（将 `XrdCl` Poller 线程由默认 `10` 降为 `1`，`PollE::Exclude` 内联执行，**数学上彻底消除跨 Poller 死锁**）、`XRD_SUBSTREAMSPERCHANNEL=1` 与 `XRD_STREAMTIMEOUT=600`。后续全部 `33/33` 尾作业（`13304681`）及所有回放与后处理作业 **100% 零死锁 `exit 0`**。
2. **早期 2025 `distanceToCollidingBCID == -3564` 哨兵与 4 个死 `VetoNu` HV run 的 Vault `V3` 内存膨胀**：
   - **现象**：`21843721.230`（早期 2025 `p0013` runs `19116..19330`）因 `cgroup` 达到 `42,467 MB > 24,000 MB` 被 HOLD。
   - **根因**：这批早期 2025 run 在 `PHYS` 中缺失对撞 BCID 图，100% 事例填充哨兵值 `distanceToCollidingBCID == -3564`，触发 `isNonColl == true` 导致数千万未筛选 `lt>=1` 事例涌入 `Vault V3`；此外 `data_0249` 包含全部 4 个死 `VetoNu` HV runs（`20667, 20668, 20675, 20677`），100% 满足 `q < 30`（伪 `Zone-A`）。
   - **精准修复**：在 [ConsumerVaultAndS0.cxx](../AnalysisZipFramework/source/ConsumerVaultAndS0.cxx) 中对 `V3` 的 `isNonColl` 施加与 `T4/T5` 完全一致的 `passCaloNuClean && passDownScintT456 && passLeadTrkT456 && finiteGeomT456` 门控（并将 `lt>=1` NonColl 命中补充记录至 `V1` `accB5` 以保证 `B5` 零丢数），同时对 `V3` `Zone-A` 施加 `!ctx.isDeadVetoNuHv` 守卫；仅对上述 12 个未完成 Data 作业以精确双射拆分为 `33` 个回收作业（`13304681`），峰值内存骤降至 `9,159 MB`（`condor.log`），33/33 `exit 0`。
3. **`ConsumerT4` `q0_red/q1_red` 负基线 `-1.0001f` 编码与 Vault Aux 标志回放修复（零原始 EOS 重扫！）**：
   - **现象**：首次全量 `B2 (t4)` 对拍立即捕捉到 `S1_mip_tight B_tot = 229.41`（Stage 221 为 `24.19`）与 `S_rec = 65.76`（Stage 221 为 `66.04`）。
   - **根因**：[ConsumerT4T5T6.cxx](../AnalysisZipFramework/source/ConsumerT4T5T6.cxx) 写入 `effectiveRedQ` 时将有效微负基线噪声 `[-5.0, 0.0)` 钳位至 `0.0f`，触发 `estimate_timing_bkg_abcd.py:257` 的 `zero_bug` 分支，精准导致 Data `CR-Geom` 1-hit 由 `41` 飙升至 `187`（`+146` 例，其中 `has_reduced_charge==1` 分片内 `147` 例命中 `zero_bug`）、GENIE 损坏 `32,508` 行。
   - **零冷重扫即时修复验证**：由于已持久化的 `29.33 GiB` `Run3PhysicsVault` 完整保存了未钳位的原始 `vn{0,1}_red_q_in` 与 Aux 元标志，仅在 `ConsumerT4T5T6.cxx` 应用 10 行 `-1.0001f` 负基线保留 + Aux 回放标志对齐（经 `audit-wp5-t4qred` 复审通过），直接从 `Run3PhysicsVault` 执行全量 `T4` 温回放（`C3`，仅耗时 `~2 min` / `0.419 CPU-h`，**0 字节原始 EOS 重扫！**），即刻实现 GENIE `0/16` 行逐位一致（`S_rec = 66.04 / 57.87` 精确复现）与干净的 Aux 支撑 Data `T4` 输出（`F`）——成为 `Run3PhysicsVault` 工程价值的最直接现场实证！

---

## 3. 工作内容（WP1–WP5 架构实现、17 轮独立 `Neon XHigh` 预编译审查台账与文献调研）

### 3.1 WP1–WP5 模块化架构实现总览

```mermaid
flowchart TB
    subgraph cold["WP5 单遍融合冷扫描引擎 (unified_timing_engine --mode cold-scan, 327 作业)"]
        R["TwoStagePhysReader (零 Cling JIT, 64 MB TTreeCache, XRD_PARALLELEVTLOOP=1)<br/>Stage1 标量 -> Stage1b NonColl VetoNu -> Stage2 径迹/闪烁体 -> Stage3 GENIE SpacePoint (~3%)"]
        A["AuxReducedChargeLoader (扁平排序表, 1次加载)"]
        C["WP1 TimingCalibration (零 exp OU 缓存 + EventCovCache + 精确 Schur 补 LOO GLS)"]
        G["冻结 TimingBlindingGuard v2.0-stage219-strict<br/>结构化屏障: Data SR-ZoneB 立即丢弃 (leaked == 0)"]
        R --> C
        A --> C
        C --> G
        G --> OUT1["一次性产出 T1/T2/T4/T5/T6/S0 标准分片 (TTree kZSTD-3)"]
        G --> VAULT["持久化盲化安全 Run3PhysicsVault (29.33 GiB, V1..V7, kZSTD-3)"]
    end

    subgraph warm["WP2 / WP3 / WP4 / WP6 极速后处理、GPU 与温回放闭环"]
        VAULT --> REP["unified_timing_engine --mode replay-vault<br/>全量 Run-3 回放 0.506 CPU-h (1,428x CPU) / 全量 FLUKA 4模式 17.8 s"]
        OUT1 --> B1["WP3 t1_pass2_fit: 流式分时期 + 8面 CSR + C++17 OpenMP libtiming_calib_fit.so + prebuilt_verified 留出"]
        OUT1 --> B2["WP2/WP4B t4 & t5_t6: 单源纯 FP64 C++17 OpenMP libtiming_bkg_likelihood.so + Numba 30x30x66 雅可比 + 矢量化 GLS 玩具"]
        REP --> B2
        B2 --> D["解耦 30-bin 截面迭代 (--skip-wp-scan --load-f7-dir): 73.46 s / 0.070 CPU-h (10,315x CPU!)"]
        B2 --> GPU["WP2 GPU-01: 融合双启动纯 FP64 CuPy RawKernel (Tesla T4: 31.15 s, 101.29x, 2.36 MB VRAM)"]
    end
```

各工作包核心交付物与精确改动范围：

- **WP1（精确 Schur 补 LOO GLS 与零 `exp()` 协方差表）**：修改 [TimingCalibration.h](../AnalysisZipFramework/include/TimingCalibration.h)（`+109` 行）、[TimingCalibration.cxx](../AnalysisZipFramework/source/TimingCalibration.cxx)（`+1,481/-299` 行）与 [test_timing_calibration_cpp.cxx](../AnalysisZipFramework/scripts/test_timing_calibration_cpp.cxx)（`+677/-1` 行）。引入 `thread_local` `14×14` 静态 OU 查表（`1.57 KB` 驻留 L1D，彻底消除每事例 ~6,000 次 `std::exp()`）、每事例共享一次的 `EventCovCache`、解析 $2\times 2$ 站点 GLS、Trap-C1 精确 Schur 补 LOO 恒等式与秩-1 精密矩阵降维、临界 `|pull - 3.5| < 1e-9` 零成本精确回退守卫，以及面向 `T2` 的 `fitAllLeaveOneOutPullsCached`；同时内置 10,000 事例随机化 Schur vs 直接 `exp` 暴力 Cholesky A/B 回归测试。
- **WP2（单源纯 FP64 剖面似然加速：`C++17/OpenMP` + 融合 `CuPy RawKernel`）**：保持冻结 [timing_bkg_likelihood.py](../AnalysisZipFramework/scripts/timing_bkg_likelihood.py) **0 diff**，新增单源纯 FP64 核心头文件 [TimingBkgLikelihoodCore.hpp](../AnalysisZipFramework/include/TimingBkgLikelihoodCore.hpp)（`3,370` 行，涵盖 Sterbenz 精确 `unit_pois_dev_d`、`gammainc_p/q`、`gammaincinv`、`ndtri`、包络定理一/二阶解析导数 Newton-Brent、无限分层 CSR `B1`、`B5` 扇贝最右交点守卫与 `121`-点共享内存 `min-plus` 卷积）、C ABI OpenMP 共享库封装 [timing_bkg_likelihood_native.cxx](../AnalysisZipFramework/source/timing_bkg_likelihood_native.cxx)（`175` 行）与 Python 调度桥接 [timing_bkg_likelihood_fast.py](../AnalysisZipFramework/scripts/timing_bkg_likelihood_fast.py)（`1,059` 行）；更新 [timing_bkg_likelihood_gpu.py](../AnalysisZipFramework/scripts/timing_bkg_likelihood_gpu.py)（默认 `--backend auto -> cupy` on CUDA / `native` on CPU，保留 `--backend torch` 回归）与 [test_timing_bkg_likelihood_gpu.py](../AnalysisZipFramework/scripts/test_timing_bkg_likelihood_gpu.py)。
- **WP3（`t1_pass2_fit` 流式分时期原生高斯核拟合与零泄漏留出闭环）**：新增 [timing_calib_fit_native.cxx](../AnalysisZipFramework/source/timing_calib_fit_native.cxx)（`822` 行，3 路加权快速选择 + 2 遍截断矩 + 34-bin 解析雅可比有界 Levenberg-Marquardt OpenMP 批量核）与 [test_timing_calib_fit_fast.py](../AnalysisZipFramework/scripts/test_timing_calib_fit_fast.py)（`813` 行）；升级 [calibrate_scint_timing.py](../AnalysisZipFramework/scripts/calibrate_scint_timing.py)（`_PeriodEventSpooler` 流式分时期磁盘溢出与 8 面静态 CSR 索引、`--also-fit-holdout` 单遍同时生成 100% 与 75% 标定图、`kZSTD-3` 250k 分块写出）与 [validate_timing_closure.py](../AnalysisZipFramework/scripts/validate_timing_closure.py)（`validate_prebuilt_holdout_tof_maps` 闭故障逐 run 校验，彻底消除 `1,072 s` 串行重复拟合）。
- **WP4A / WP4B（共享 C++ I/O 与 Aux 库、`./analysis`、既有扫描器、30-bin 截面矢量化与 Condor 打包）**：
  - WP4A 新增 [ScannerIoUtils.h](../AnalysisZipFramework/include/ScannerIoUtils.h)（`238` 行：`TFile.AsyncPrefetching=1`、XRootD URL 规范化、`64 MB TTreeCache`、零 JIT `probeSchemaFast`、`kZSTD-3` 写出）与 [AuxReducedChargeLoader.h](../AnalysisZipFramework/include/AuxReducedChargeLoader.h)（`363` 行：通配符展开 + 多线程扁平排序二分查找，统一替换 3 处重复实现）；更新 [CMakeLists.txt](../AnalysisZipFramework/CMakeLists.txt)（严格 IEEE-754 `-march=x86-64-v3` + 2 个 OpenMP `.so` + `unified_timing_engine`）、[analysis.cxx](../AnalysisZipFramework/analysis.cxx) / [Analysis.h](../AnalysisZipFramework/include/Analysis.h) / [Analyis.cxx](../AnalysisZipFramework/source/Analyis.cxx)（新增 `--eventid-pass {full,cascading,off}` 默认 `full` + `SlotTimingCache` 消除盲化双重标定）及 5 个既有扫描器（三路预过滤 + `SpacePoint` Stage-3 门控 + WP1 `EventCovCache`）。
  - WP4B 更新 [estimate_timing_bkg_abcd.py](../AnalysisZipFramework/scripts/estimate_timing_bkg_abcd.py)（消除重复 GENIE 掩码 + 批量原生似然 + `ev_w` Horvitz-Thompson 回放支持）、[optimize_freeze_t5.py](../AnalysisZipFramework/scripts/optimize_freeze_t5.py)（批量原生似然、Numba `@njit` 单遍 `30×30×66` 雅可比、矢量化 300 配对自助法与 400 Asimov GLS 玩具、解耦 `--skip-wp-scan --frozen-wps-json` 与 `--load-f7-dir`）、[submit_timing_postproc_condor.py](../AnalysisZipFramework/scripts/submit_timing_postproc_condor.py)（自动打包 `.so` 与 `<150 KB` JIT 源码、新增 `--stage t1_pass2_fit`、`--gpu-min-capability 7.5`、`XRD_PARALLELEVTLOOP=1`）及 [test_t5_syst_ml_t3.py](../AnalysisZipFramework/scripts/test_t5_syst_ml_t3.py)（新增 `test_07`）。
- **WP5（单遍融合多消费者 C++17 引擎与盲化安全 `Run3PhysicsVault`）**：新增 `10` 个全新文件共 `14,036` 行（[TwoStagePhysReader.h](../AnalysisZipFramework/include/TwoStagePhysReader.h)、[PhysicsVaultSchema.h](../AnalysisZipFramework/include/PhysicsVaultSchema.h)、[UnifiedConsumers.h](../AnalysisZipFramework/include/UnifiedConsumers.h)、[UnifiedEngineCore.cxx](../AnalysisZipFramework/source/UnifiedEngineCore.cxx)、[ConsumerT1T2.cxx](../AnalysisZipFramework/source/ConsumerT1T2.cxx)、[ConsumerT4T5T6.cxx](../AnalysisZipFramework/source/ConsumerT4T5T6.cxx)、[ConsumerVaultAndS0.cxx](../AnalysisZipFramework/source/ConsumerVaultAndS0.cxx)、[unified_timing_engine.cxx](../AnalysisZipFramework/unified_timing_engine.cxx)、[submit_unified_timing_condor.py](../AnalysisZipFramework/submission/submit_unified_timing_condor.py)、[test_unified_timing_engine.py](../AnalysisZipFramework/scripts/test_unified_timing_engine.py)），原生支持 `--mode cold-scan`、`--mode replay-vault` 与 `--replay-fluka-all-modes`，100% 兼容下游全部既有 Python 分析脚本。

---

### 3.2 17 轮独立 `Neon XHigh` 预编译 / 预执行全源码审查台账

所有修改与新增源码均在编译或提交前接受未参与编写的全新独立 `Neon XHigh` 审查者逐行核验；**无一例跳审直接编译/运行**，审查拦截并在运行前彻底根治了以下全部关键缺陷：

| 序号 | 独立审查代理 | 审查范围（WP / 文件） | 首审 → 终审 | 审查在编译/运行前拦截并根治的关键缺陷 |
| :-: | :--- | :--- | :---: | :--- |
| 1 | **`audit-wp1-222`** | WP1（`TimingCalibration.{h,cxx}`, `test_timing_calibration_cpp.cxx`） | `FAIL → PASS` | (1) 大 `sigmaGlobalCommonNs=5.0` 下稠密 `P*1` 抵消丢 3–5 位精度 → 改由 Cholesky 因子 $L$ 直接求 $W=\|y_1\|^2, u, g$ 与对角 $p_{\text{diag}}$；(2) 收紧 Schur/对角抵消阈值至 `1e-4` 并中心化对角公式；(3) 补齐极端方差比与偏移时间对抗用例。 |
| 2 | **`audit-wp2-222`** | WP2 全量 5 文件（`TimingBkgLikelihoodCore.hpp` 等） | `FAIL → PASS` | (1) 大 $a=10^8$ 下 `r=x/a; d=r-1` 灾难性抵消 → 引入 Sterbenz 精确 `unit_pois_dev_d((x-a)/a)`；(2) `NVRTC` `__CUDACC_RTC__` 宏与 `::isfinite` 移植风险；(3) 放宽 `gammaincinv` Halley 阻尼上限并扩至 32 步；(4) 补齐特殊函数 `op==6` 及 Candidate-3 测试容差。 |
| 3 | **`audit-wp2-k2-222`** | WP2 CUDA 12.5 NVRTC PTX 栈槽别名结构修复（`DoublePair`） | **`PASS`** | 首审 0 缺陷通过：逐一核验全部 5 个 `TBL_NOINLINE` 改按值返回 `DoublePair`、29 处 CPU/CUDA 调用零 `.first/.second` 颠倒、Kernel 1 `m_prod` 复用零状态泄漏及 128 线程 `__syncthreads()` 零竞态。 |
| 4 | **`audit-wp2-gamm-222`** | WP2 `gammaincinv` `<1 ULP` 根翻倍修复 | **`PASS`** | 首审 0 缺陷通过：核验远尾 `ref_scale = min(p, 1-p)`、先判 `|step|` 后判越界避免已收敛根翻倍、`\|t_halley\|<0.8` 局部收敛域约束与 0 除零/NaN。 |
| 5 | **`audit-wp2-micro-222`** | WP2 `2*kDblEps` 一致性 & `B5 direct` 验证器 | `FAIL → PASS` | 统一 `gammaincinv` 4 处终止阈值为 `2*kDblEps*max(1,x)`；修正 `tbl_special_selftest` 1-ULP 量化底；为 `verify_gpu_root_residuals` 加入 NaN-安全 `min` 防止异常掩盖。 |
| 6 | **`audit-wp2-verif`** | WP2 `timing_bkg_likelihood_gpu.py` `B1/B2 err` 校验升级 | **`PASS`** | 首审 0 缺陷通过：核验 `CL_68` 常量、确认 `err = max(0, UL68 - B_hat)` 增量语义并直接独立校验 `B1.err`/`B2.err` 残差后再传给 `B3` 误差。 |
| 7 | **`audit-wp2-verif2`** | WP2 `b1_has_genie` 与 `B2` 零 GENIE 依赖复核 | **`PASS`** | 首审 0 缺陷通过：逐行核验 `B1StratumInput` 4 个 GENIE 字段与 `B2` 零 GENIE 依赖，确保 `zero_genie=True` 路径严格无掩盖。 |
| 8 | **`audit-wp3-222`** | WP3 全量 4 文件（`timing_calib_fit_native.cxx` 等） | `FAIL → PASS` | (1) 修复 LM 活跃集上下界容差锚定与 `bw > 0` 有限性守卫（消除 `y_scale <= 1` 假锁定）；(2) `merged_calib_events.root` 改为 250k 行流式分块写出；(3) 加固留出 JSON 闭故障类型校验与真实磁盘溢出单测。 |
| 9 | **`audit-wp4a-222`** | WP4A 全量 11 个 C++ 文件 | `FAIL → PASS` | (1) **重大拦截**：`AuxReducedChargeLoader` 直接 `TFile::Open` 不展开 `file_config*.yaml` 中的 `*.root` 通配符 → 增加 `TChain` 预展开并闭故障校验；(2) `timing_calib_scanner` `longTracks <= 3` 预滤会漏计 `lt>=4` `n_blinded` → 放宽至 `longTracks >= 1`。 |
| 10 | **`audit-wp4b-222`** | WP4B 全量 4 个 Python 脚本 | `FAIL → PASS` | 核验 T4/T5 批量似然、Numba/NumPy 雅可比、矢量化玩具与 Condor `.so`/JIT 打包全部正确；拦截 `test_07` 新 `L_nuis==0` 用例中 4 处字典键名不匹配并修正。 |
| 11 | **`audit-wp5a-core`** | WP5 Part A（Core、Reader、Schema、Condor、Tests） | `FAIL → PASS` | 拦截并修复 22+3 项关键问题：含无探测分片末尾截断（强制 `slices[-1] = (lo, -1)` 读至 EOF）、`V2` vs `V3..V7` 回放中 `ConsumerT1` 重复计数/盲化污染、`TH2D*` 裸指针泄漏（`unique_ptr`）、`NonColl lt==0` B5 丢失时间行走标定（传 `calib->hasTofMaps()`）。 |
| 12 | **`audit-wp5b-cons`** | WP5 Part B（`ConsumerT1T2`, `ConsumerT4T5T6`, `ConsumerVaultAndS0`） | `FAIL → PASS` | 拦截并修复 8 项重大物理与权重缺陷：含 `ConsumerT6` `h_ndown_with` 双重填充、`ConsumerT5` 回放 20× 提示本底高估（引入条件抽样 `pEff = min(1, pPrompt*w)`）、`T2/T4/T6` 计数器与矩的回放权重缺失、`CR-Geom Zone-A` 路由至 `V3`、以及 `V1` 持久化 `effective_has_reduced_charge`。 |
| 13 | **`audit-cmake-wp5`** | `CMakeLists.txt` WP5 目标接入（`+34/-1`） | **`PASS`** | 首审 0 缺陷通过：确认 4 个 WP5 `.cxx` 从旧目标 `GLOB_RECURSE` 彻底隔离、严格 IEEE-754 标志无 `-ffast-math`、冻结文件 0 diff。 |
| 14 | **`audit-wp5-v4`** | WP5 Vault V4/V5 体积收紧、`T4 ev_w` 与 MC 清单修补 | `FAIL → PASS` | **重大拦截**：捕获 `ConsumerT4T5T6.cxx:806` 在回放 V3 Zone-A / V4 Tier-4A 边缘事例经 T4 二次下采样后未乘 `1/pSub` 导致的 `100×–500×` Horvitz-Thompson 权重偏差，4 行精准修复后复审通过。 |
| 15 | **`audit-condor-wp5`** | `submit_unified_timing_condor.py` EOS 路由与 Condor 指令 | `FAIL → PASS` | **重大拦截**：(1) 缺失 `MY.SendCredential = True`、`AlmaLinux9` 约束与 `transfer_output_files = ""`（会导致 lxbatch 100% 认证失败）；(2) 死代码导致 `jobs_plan.json` 无法复用；(3) bash 引号加固。全量修复后复审通过。 |
| 16 | **`audit-wp5-xrd`** | `XRootD 5.9.1` 死锁修复 + `Vault V3` `-3564` / 死 HV 守卫 | `FAIL → PASS` | **重大拦截**：发现 `passNonCollV3` 门控若不把 `lt>=1` NonColl 命中写入 `V1 accB5` 会在回放时静默丢弃 `T5 B5` 分子；补全 `V1 accB5` 写入并在 `ConsumerT5` 加 `!ctx.isReplay` 防重计后复审通过。 |
| 17 | **`audit-wp5-t4qred`** | `ConsumerT4` `q0_red/q1_red` `-1.0001f` 修复 + Vault Aux 标志 | `FAIL → PASS` | **重大拦截**：核查发现 Data Vault 在 `616` 个带 Aux 的 run 上存储 Aux `q_red` 而 `ConsumerT4` 回放误设 `isAuxSource=false` 丢弃 Aux 标志 → 改为在 `ctx.isReplay && ctx.useAuxForEvent` 时直接复用已验全量 Aux 标志的 `ctx.eval{0,1}` / `ctx.recQ{0,1}Red`，复审 0 缺陷通过。 |

---

### 3.3 高能物理 / 计算机系统 / 数值计算前沿文献与可行性裁定

在方案设计阶段系统检索并实测评估了 2020–2026 年 HEP I/O、列式数据库、数值线性代数与 GPU 内核文献（详录于 Stage 222 调研文档），落地裁定如下：

| 技术方向与关键文献引用 | 核心机制 | 本仓库 (`LCG_109` / `LCG_109_cuda`) 实测可行性与 Stage 222 落地裁定 |
| :--- | :--- | :--- |
| **ROOT 6.38 `RNTuple` vs `TTree(kZSTD)` & XRootD `TTreeCache`**<br>J. Blomer et al., *EPJ Web Conf.* **295**, 06020 (2024); **337**, 01324 (2025); J. Hahnfeld et al., *EPJ Web Conf.* **337** (2025). | 列式页压缩、字节拆分、`AsyncPrefetching` 与显式分支缓存消除远程读放大。 | **部分采用并规避 Trap C2**：上游 `30.83 TB` `PHYS` 为只读 `TTree(ZLIB-1)`，落地 `64 MB TTreeCache` + `StopCacheLearningPhase()` + `TFile.AsyncPrefetching=1`（实测网络读降 `2.00×`）；自产 `Run3PhysicsVault` 与分片采用 **`TTree(kZSTD-3)`**（规避 `ROOT 6.38 RNTuple` 与 `uproot 5.6.0` xxhash 崩溃）。 |
| **列式数据库延迟物化（`PREWHERE` / SLM）**<br>ClickHouse Engineering, *`PREWHERE` & Lazy Materialization*; DuckDB / Tsinghua DB Group (2024–2025), *Selective Late Materialization*. | 先读极少标量谓词列，仅对通过筛选的极少行物化宽载荷列，规避反序列化与堆拷贝。 | **全面落地（WP4A / WP5）**：`TwoStagePhysReader` 将 `516` 分支拆为 4 阶段 `TBranch::GetEntry`，`86.5%` 无径迹事例零反序列化载荷列，GENIE `SpacePoint_x/y` 跳过 `73.7%` 篮子，彻底消除 Cling JIT。 |
| **Schur 补秩-1 降维与精确数值线性代数**<br>N. J. Higham & T. Mary, *Acta Numerica* **31**, 347–414 (2022); P. Amestoy et al., *ACM TOMS* (2023) / *SIMAX* (2024). | 单次 Cholesky 分解 + 精密矩阵 Schur 补恒等式与严格抵消守卫，避免重复分解并保持 FP64 精度。 | **全面落地（WP1）**：以精确无条件 Schur 补 LOO 取代每事例 ~75 次 Cholesky，并按 `audit-wp1-222` 要求从因子 $L$ 直接求 $W, u, g$ 消除大共模抵消误差，`Trimmed3Sigma` LOO 提速 **`~120×`** 且 0 裁剪翻转。 |
| **包络定理（Envelope Theorem）解析导数 + 融合 GPU 内核 (`CuPy RawKernel`)**<br>CuPy *User-Defined Kernels* (`13.4.1`); J. Rembser et al. (*RooFit + Clad*, `arXiv:2304.02650`); L. Heinrich et al. (*pyhf*, JOSS 2021). | 利用包络定理跳过内层极值点求导，将全部循环融合进单/双启动 CUDA 内核与片上 `__shared__` 内存，消灭百万级主机同步。 | **全面落地（WP2）**：由于 `LCG_109_cuda` 中 `JAX`（cuDNN 失配）与 `numba.cuda`（SIGSEGV）不可用、`triton` 未安装，单源纯 FP64 `TimingBkgLikelihoodCore.hpp` 编译至 **`CuPy 13.4.1 RawKernel`** 与 **`C++17/OpenMP`**，实现 **`101.29×`**（T4 共享负载）及 **`745×` 显存削减**，全 `31/31` 用例精确对拍。 |
| **批量微分截面展开与无分箱展开**<br>L. Brenner et al. (*RooFitUnfold*, `arXiv:1910.14654`); A. Andreassen et al. (*OmniFold*, PRL **124**, 182001, 2020; *Profile OmniFold*, 2025). | 矩阵化响应构建、批量 GLS 投影与预训练 ML 推理分离。 | **全面落地（WP4B / WP6）**：Numba `@njit` 单遍 `30×30×66` 雅可比（`80.3×`）+ 批量 `K_proj` GLS 玩具（`16.3×`）+ 解耦 `--skip-wp-scan --load-f7-dir` 将全量 Run-3 30-bin 截面迭代压至 **`73.46 s` / `0.070 CPU-h`**。 |

---

## 4. 详细实测数据（Stage 221 `a1077e2` vs Stage 222 端到端全量 Run-3 实测对比）

### 4.1 端到端性能与资源总对比表（严格区分 5 类实测工作流，全部为磁盘实测值）

| 实测工作流与场景 | Stage 221 黄金基线 (`a1077e2`) | Stage 222 实测结果 | 实测加速 / 削减倍数 | 物理与盲化核验结论 |
| :--- | :---: | :---: | :---: | :--- |
| **① 全量 Run-3 冷融合扫描（Cold Unified Pass）**<br>*`30.83 TB` Data + FLUKA + GENIE + Cosmic → 全部输出 + `Run3PhysicsVault`* | `5,765` 扫描作业（`5,775` 总）<br>真实 CPU：**`722.04 CPU-h`**（扫描 `710.96`）<br>分配核时：**`1,054.12 core-h`**（扫描 `1,029.90`）<br>标称读 EOS：**`158.47 TB`** | **`327`** 扫描作业（`295` Data + `32` MC/Cos）<br>真实 CPU：**`56.26 CPU-h`** (`56.2558`)<br>分配核时：**`135.56 core-h`** (`TimeExecute`; log `140.40`)<br>冷读 **`~7.20 TB`** 有效 zip + 持久化 **`29.33 GiB` Vault** | 作业数 **`17.7×`↓**<br>真实 CPU **`12.83×`↑** *(距 `44.2 h` `libz` 极限仅 `1.27×`!)*<br>分配核时 **`7.78×`↑**<br>有效网络读 **`22.0×`↓** | `19,666,814,300` Data（**`0` 事例差**）；`327/327 exit 0`；`missing_aux = 0`；**`leaked = 0`**；Vault 仅占原始体积 `1/979` |
| **② 本地 `Tesla T4` `GPU-01`（`12,000` FP64 Neyman 玩具）** | 墙钟：**`3,155.55 s`**（`52m35s`）<br>分配显存：`677.31 MB`<br>预留显存：**`1,758.00 MB`** | 墙钟：**`31.15 s`**（共享高载 T4）<br>分配显存：**`2.32 MB`**<br>预留显存：**`2.36 MB`** | 墙钟 **`101.29×`↑**<br>分配显存 **`292×`↓**<br>预留显存 **`745×`↓** | `31/31` `--verify-cpu` PASS；`min_cov90/95 = 100%`；**`max\|ΔUL90/95\| = 0.000e+00`** |
| **③ 核心算法与后处理组件实测** | WP1 `Trimmed3Sigma`：`91.33 µs` (`88.8 µs` LOO)<br>`T4` 似然：`824.9 s`（总 `1,370 s`）<br>`T5` 1,651 WPs：`938.4 s`（`T5+T6` `1,240 s`）<br>`t1_pass2_fit` 峰值 RSS：**`47.45 GB`**<br>`30×30×66` 雅可比：`1,400 ms` | WP1 缓存：`3.33 µs`（LOO `0.74 µs`）<br>`T4` 似然：**`5.45 s`**（总 `255 s`）<br>`T5` 1,651 WPs：**`218.9 s`**（`T5+T6` `465 s`）<br>`t1_pass2_fit` 拟合 RSS：**`3.42 GB`**（总 `11.48 GB`）<br>Numba `@njit` 雅可比：**`17.4 ms`** | WP1 **`27.4×`** / LOO **`~120×`**<br>`T4` 似然 **`151.4×`**（总 `5.37×`）<br>`T5` WPs **`4.29×`**（总 `2.67×`）<br>拟合 RSS **`13.9×`↓**<br>雅可比 **`80.3×`** | WP1 `0` 翻转 `1.87e-13 ns`；`T5/T6` 0 物理差；`B1` `prebuilt_verified` `max\|mu(t0_down)\|=0.00287 ns`；雅可比 `0.00e+00` |
| **④ 全量 Run-3 温回放（Warm Vault Replay `C1 / C2 / C3`）**<br>*直接读取 `29.33 GiB` `Run3PhysicsVault`（0 字节原始 EOS 读）* | `C1` FLUKA `T2` 4 模式：`7.30 CPU-h`（`4` 波次，纯 3 FLUKA `5.59 h`）<br>`C2` 全量 Run-3：`722.04 CPU-h` / `158.47 TB`<br>`C3` 全量 `T4` 扫描：`215.57 CPU-h` / `31.04 TB` | `C1` 单核全 4 模式：**`17.79 s` / `0.0044 CPU-h`**<br>`C2` `18/18` 作业：**`0.5058 CPU-h`**（`4.51` alloc-h）<br>`C3` `18/18` 作业：**`0.4192 CPU-h`**（`3.86` alloc-h） | `C1` **`1,270×–1,659×` CPU**<br>`C2` **`1,427.5×` CPU** / **`5,032×` I/O**<br>`C3` **`514.2×` CPU** | `from_vault/t5_t6`：`S0`/`F7` 30 行/`T6 SR-ZoneA` **0 差**，`WP_Primary UL90 +0.051%`；`from_vault/t4`：GENIE **`0/16` 差**，`S_rec=66.04/57.87` 精确；**`leaked = 0`** |
| **⑤ 全量 Run-3 解耦 30-bin $\nu_\mu$ 截面迭代（Benchmark `D`）**<br>*冻结 WP + 预训练 F7 推理 → 全 30-bin 展开、协方差与 5 图* | 端到端日历：**`4.40 h`（`15,840 s`）**<br>端到端真实 CPU：**`722.04 CPU-h`**<br>原 `t5_t6` 后处理：`1,240 s` / `4.50 CPU-h` | 脚本墙钟：**`73.46 s`**（Condor `89 s`）<br>真实 CPU：**`0.0700 CPU-h`**（`252 s`）<br>分配核时：`0.3956 core-h` | 对比全链路：**`215.6×` 墙钟 / `10,315×` CPU-h！**<br>对比 `t5_t6`：**`16.9×` 墙钟 / `64.3×` CPU-h** | 全部 4 个 WP 30-bin `.npz` & `covariance_30bin_*.json` **`0.000e+00`** 逐位一致；F7 30 行 **0 差** |

---

### 4.2 WP1 实测：`TimingCalibration` 精确 Schur 补 LOO GLS（Gate `G-WP1`）

在 `lxplus-gpu`（`Xeon Silver 4216 @ 2.10 GHz`，`GCC 15.2.0` `LCG_109`，`OMP_NUM_THREADS=1`，`-Wall -Wextra` **0 警告**）执行完整 `11` 项既有单测 + `10,000` 事例随机化 Schur vs 直接 `exp()` 暴力 Cholesky 对拍（含 `3,793/2,464/1,442/865` 次 `0/1/2/3`-trim、`1,000` 临界 `pull ≈ 3.5`、`sigmaGlobalCommonNs=5.0`、极端 `sig=1e-4`、`tTrue=100.0 ns` 及近简并双离群点）：

- **严格零翻转与双精度一致性**：
  - `0` 次裁剪掩码翻转（`trimmedMask` / `usedMask` `10,000/10,000` 完全一致）；
  - `max |Δt0Ns| = 1.874×10^-13 ns`、`max |ΔsigmaT0Ns| = 8.882×10^-16 ns`、`max |Δchi2| = 6.548×10^-11`、`max |Δw| = 3.136×10^-14`；
  - `max |ΔsplitDiffNs| = 3.730×10^-14 ns`、`max |ΔsplitPull| = 2.281×10^-12`、`BackHypo max |Δdchi2| = 6.253×10^-13`、`SpeedFit max |Δ| = 0`、`AllLOO max |Δt0| = 6.111×10^-13 ns` / `max |Δpull| = 1.008×10^-11`。
- **单核微基准实测（10 通道相关 Run-3 事例，`defaultGls`）**：

| 计算核 | 优化前暴力 Cholesky | WP1 实测 | 实测加速比 |
| :--- | ---: | ---: | :---: |
| `Trimmed3Sigma`（`0`-trim，无外部缓存） | `91,333 ns/call` | `3,679 ns/call` | **`24.8×`** |
| `Trimmed3Sigma`（`0`-trim，复用 `EventCovCache`） | `91,333 ns/call` | **`3,333 ns/call`** | **`27.4×`** |
| &nbsp;&nbsp;↳ *纯 Schur LOO 增量开销（扣除 `AllValid 2,550 ns`）* | *`~88,800 ns/call`* | *`740 ns/call`* | ***`~120×`*** |
| `Trimmed3Sigma`（`1`-trim，秩-1 Schur 降维） | `163,850 ns/call` | **`6,461 ns/call`** | **`25.4×`** |
| `T4` 3 次调用共享 `EventCovCache`（`down`/`downA`/`downB`） | `172,279 ns/ev` | **`8,938 ns/ev`** | **`19.3×`** |
| `T2` 12 通道 LOO 循环（`fitAllLeaveOneOutPullsCached`） | `42,419 ns/ev`（已缓存逐通道） | **`2,771 ns/ev`** | **`15.3×`**（较旧暴力 **`~65×`**） |

---

### 4.3 WP2 实测：本地 `Tesla T4` `GPU-01`（`101.29×`）与原生 `C++17/OpenMP` CPU 似然（`151.4×`）

数据来源：[gpu_likelihood_benchmark.json](stage222_perf_100x/gpu01_cupy/gpu_likelihood_benchmark.json)、[gpu_neyman_coverage.tsv](stage222_perf_100x/gpu01_cupy/gpu_neyman_coverage.tsv)、[gpu_verify_cpu_cases.tsv](stage222_perf_100x/gpu01_cupy/gpu_verify_cpu_cases.tsv) 与 Stage 221 基线 [gpu_likelihood_benchmark.json](stage221_timing_full_rescan/gpu_likelihood/gpu_likelihood_benchmark.json)。

执行命令（`LCG_109_cuda`，`OMP_NUM_THREADS=1`，本地共享 `Tesla T4`）：
```bash
OMP_NUM_THREADS=1 python3 AnalysisZipFramework/scripts/timing_bkg_likelihood_gpu.py \
  --device cuda --backend cupy \
  --t4-dir workbook/stage221_timing_full_rescan/t4 \
  --verify-cpu --toys 2000 --seed 20261204 --cpu-ref-toys 20 \
  --out-dir workbook/stage222_perf_100x/gpu01_cupy
```

1. **全套单测与对拍**：`libtiming_bkg_likelihood.so`（`156 KB`，`-Wall -Wextra -Werror` **0 警告**）；冻结预言机套件 `test_timing_bkg_likelihood.py` **`22/22` PASS**（`58.03 s`）；`test_timing_bkg_likelihood_gpu.py --device cuda` **100% PASS**，覆盖全部 **`32/32`** 用例（`11` 个真实 T4 + `20` 个边界 + `t5_175_strata`）`cupy_vs_native < 1e-11`（11 个真实 T4 用例实测 **`max rel = 6.450×10^-15`**）。
2. **`--verify-cpu`（`31/31` 用例）**：Stage 222 `CuPy` 全部 **`31/31` PASS**（`n_strict_passed = 4`, `n_scipy_slack_verified = 27`, `n_failed = 0`），峰值显存由 `330.19 MB` 降至 **`0.038 MB`**（`verify_cpu` 阶段墙钟 `39.15 s` 含 31 次单条小批量启动与首次 NVRTC 编译）。
3. **12,000 个 FP64 Neyman 覆盖率玩具实测逐点对拍（`seed = 20261204`，`6 × 2,000` 玩具）**：

| 真实本底 $\mu_B$ | `cov90` / `cov95` (S221 → S222) | `mean_UL90` (S221 vs S222) | `median_UL90` (S221 vs S222) | `mean_UL95` (S221 vs S222) | S221 Torch 墙钟 [`s`] (`toys/s`) | S222 CuPy 墙钟 [`s`] (`toys/s`) | 单点加速比 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`0.00`** | `1.0 / 1.0` → `1.0 / 1.0` | `8.37603` vs `8.37603` | `7.69452` vs `7.69452` | `10.30154` vs `10.30154` | `470.1156` (`4.25`) | **`4.9937`** (`400.50`) | **`94.14×`** |
| **`0.05`** | `1.0 / 1.0` → `1.0 / 1.0` | `8.66482` vs `8.66482` | `7.91982` vs `7.91982` | `10.61384` vs `10.61384` | `545.6619` (`3.67`) | **`4.9756`** (`401.96`) | **`109.67×`** |
| **`0.10`** | `1.0 / 1.0` → `1.0 / 1.0` | `8.66819` vs `8.66819` | `7.98071` vs `7.98071` | `10.61593` vs `10.61593` | `529.7848` (`3.78`) | **`5.4375`** (`367.82`) | **`97.43×`** |
| **`0.25`** | `1.0 / 1.0` → `1.0 / 1.0` | `8.74366` vs `8.74366` | `8.18185` vs `8.18185` | `10.69213` vs `10.69213` | `543.6424` (`3.68`) | **`5.2833`** (`378.55`) | **`102.90×`** |
| **`0.50`** | `1.0 / 1.0` → `1.0 / 1.0` | `9.04160` vs `9.04160` | `8.32404` vs `8.32404` | `11.00756` vs `11.00756` | `527.1778` (`3.79`) | **`5.5450`** (`360.69`) | **`95.07×`** |
| **`1.00`** | `1.0 / 1.0` → `1.0 / 1.0` | `9.51853` vs `9.51853` | `8.92830` vs `8.92830` | `11.51712` vs `11.51712` | `539.1701` (`3.71`) | **`4.9185`** (`406.63`) | **`109.62×`** |
| **合计 (`12,000` 玩具)** | **`min_cov90/95 = 100.0%`** | **`max\|Δ\| = 0.000e+00`** | **`max\|Δ\| = 0.000e+00`** | **`max\|Δ\| = 0.000e+00`** | **`3,155.5526 s`**<br>*(`677.31 / 1,758.0 MB` VRAM)* | **`31.1536 s`**<br>*(**`2.32 / 2.36 MB`** VRAM)* | **`101.29×`**<br>*(VRAM **`745×`↓**)* |

4. **原生 `C++17/OpenMP` CPU 似然实测**：
   - 本地单核（`11` 个真实 Stage 221 T4 用例，`zg=True`）：冻结 SciPy `944.40 ms/case` → 原生 C++17 **`36.30 ms/case`**（**`26.01×`** 单核加速；`zg=False` 为 `27.23 ms/case`）；
   - 全量 Run-3 16 核 Condor `B2 (t4, 13304683)`：全部 `396` 标称 + `396` HiTheta 似然求解由 Stage 221 的 **`824.9 s`** 骤降至 **`5.45 s`**（**`151.4×`** 实测加速！`T4` 后处理总墙钟由 `1,370 s` 降至 `255 s`，其中 `209.82 s` 为读取 `13.8 GB` `t4_tail_events` 分片）；
   - 全量 Run-3 16 核 Condor `B3 (t5_t6, 13304684)`：`Task 5.1` 全部 `1,651` 工作点（含 `M=175` 分层 × `zg=False/True`）似然求解由 Stage 221 的 **`938.4 s`** 降至 **`218.94 s`**（**`4.29×`**），`T5+T6` 总墙钟由 `1,240 s` 降至 **`465 s`**（**`2.67×`**）。

---

### 4.4 WP3 实测：`t1_pass2_fit` 原生核、单遍留出与内存削减（Gate `G-WP3` & Full Run-3 `B1`）

数据来源：[closure_acceptance_checks.json](stage222_perf_100x/t1_pass2_fit/closure_holdout25/closure_acceptance_checks.json)、[tof_maps_run3.json](stage222_perf_100x/t1_pass2_fit/tof_maps_run3.json)、[tof_maps_run3_holdout75.json](stage222_perf_100x/t1_pass2_fit/tof_maps_run3_holdout75.json) 与 Condor `13304682`。

1. **单核单元与组件门禁 `G-WP3`（`libtiming_calib_fit.so`, `38 KB`, `0` 警告）**：
   - `5,000` 个合成单元格对拍高精度归一化 SciPy `curve_fit`（`ftol=xtol=gtol=1e-13`）：**`max |Δmu| = 1.122×10^-7 ns`**、`max |Δsig| = 3.288×10^-7 ns`、`0/5,000` 失败；单格单核提速 **`69.2×`**（`57.5 µs` vs `~3.98 ms`），144 格 CSR 批量单核提速 **`82.3×`**（`7.44 ms` vs `612.6 ms`）；
   - 8 平面 CSR 索引与旧版 `mergesort` 逐位一致；单核端到端 `_calibrate_one_period`（`16,000` 事例、`1,440` 格）提速 **`21.3×`**（`1.33 s` vs `28.35 s`），`max |Δt_bar| = 0.000e+00 ns`；
   - `6/6` 篡改留出 JSON 全部闭故障拒绝；`_PeriodEventSpooler` 磁盘溢出与异常清理实测通过。
2. **全量 Run-3 16 核 Condor 实测（`B1`, `13304682`, `bigbird10.cern.ch`）**：
   - **标定精度与物理闭环 100% PASS**：总输入 `19,666,814,300` 事例（`0` 差），经更严格的标定+保守双重盲化屏障排除 `65,199,922` 事例（`leaked = 0`）后保留 `16,679,106` 分层标定缪子（较 Stage 221 `16,768,147` 减少 `-0.53%` 边界事例）。全 `7` 时期共 `76` 活跃通道（最多 `14` 通道/时期）`10,944` 个 2D 网格单元与 Stage 221 黄金图对拍：`t_bar` 中位差仅 **`0.30 ps`**（`p95 = 3.4 ps`）、`sigma_2d` 中位差 **`0.20 ps`**（`p95 = 2.7 ps`）、时间行走中位差 **`0.10 ps`**；`holdout_maps_source = "prebuilt_verified"`（0 重复拟合），未见 25% 留出集（`521` 训练 / `173` 留出 runs、`4,320,477` 留出事例）实测 **`max |mu(t0_down)| = 0.00287 ns`**（优于 Stage 221 的 `0.00377 ns`！）、`max |primary LOO mu| = 0.00867 ns`、`max P2V = 0.11301 ns`（Stage 221 `0.12727 ns`）、JSON 总大小 `959,440 B < 2 MB`。
   - **内存大幅削减与诚实耗时剖析**：
     - **内存**：295 分片流式载入仅耗时 **`22.75 s`**，`fit-pass2` 拟合阶段峰值 RSS 由 Stage 221 的 **`47.45 GB` 骤降至 `3.03–3.42 GB`（`13.9×`↓）**；全作业含 `validate_timing_closure` 峰值 Max RSS 为 **`11.48 GB`**（`10,029 MB` `condor.log`，整体降 **`4.13×`**）。
     - **剩余瓶颈诚实剖析**：`B1` 总执行时间实测 `2,291 s`（Stage 221 为 `2,402 s`）：虽然 `295` 分片读取缩至 `22.75 s`、冗余串行复拟合已彻底归零（`prebuilt_verified`），但实测日志显示 7 时期 100% 拟合仍占 `827.73 s` + 7 时期 75% 留出拟合 `604.11 s`（合计 **`1,431.84 s`**）+ `2,695.2 MB` `kZSTD-3` 合并树写出 `96.74 s` + `validate_timing_closure` `~740 s`——原因是 `_calibrate_one_period` 中位于 `_weighted_core_gauss` 之外的 Python/NumPy 外层时间行走、掩码构建与残差迭代循环仍为串行单时期执行。此实测解剖已直接列入 §6 下一步计划首要工程项。

---

### 4.5 WP4 实测：`./analysis`、既有扫描器 `t1..t6`、`optimize_freeze_t5.py` 与 `G-BLIND`

所有本地门禁严格单核执行（`OMP_NUM_THREADS=1`, `-j 1`, `--threads 1`, `build_stage222/` 全部 10 目标 `0` 警告）：

- **盲化与回归门禁 `G-BLIND` 100% PASS**：`test_timing_blinding_guard.py` **`36/36` PASS**；`test_timing_calibration_cpp` 全套 + 10k Schur parity PASS；`test_analysis_blinding_e2e.py --build-dir build_stage222` 全套 E2E（含 `cuts_timing*.yaml`, `p0013 r19415`, `--isMC`, `--isAsimov`, `BUG-1`）100% PASS，`leaked == 0`；`test_t5_syst_ml_t3.py` **`7/7` PASS**（`31.905 s`，含新增 `test_07`）。
- **单核头对头实测（`build_stage220` vs `build_stage222`）**：

| 目标程序与代表样本（单核 `--threads 1`） | 墙钟 `S220 → S222`（加速） | CPU `S220 → S222`（加速） | 输出体积 / 压缩 | 逐事例对拍与盲化 |
| :--- | :---: | :---: | :---: | :--- |
| **`./analysis` Data `r14647` (`3.03M`) `--eventid-pass off`** | `~248 s → 103.2 s` (**`2.40×`**) | — | `13.5 MB → 27.4 KB` (**`492×`↓**, `kZSTD-3`) | **0 差**（`nt`, `cutflow` 19 行, `meta`, 3 直方图；`leaked=0`） |
| **`./analysis` Data `r14647` (`3.03M`) `--eventid-pass full`** | `~248 s → 188.6 s` (**`1.31×`**) | — | `13.5 → 14.0 MB` (`503`) | **0 差**（含 `eventID_pass` `3,025,595` 行 × 21 列精确和） |
| **`./analysis` Data `r14647` (`1k`) Aux 通配符 `014647/*.root`** | `12.55 s` (`6.70M` Aux 键) | 1 核 | `503` | **PASS**（`AuxLookupSuccess 35/35 = 100%`） |
| **独立 `t1_pass1` Data `r14647` (`500k`)** | `9.87 s → 5.07 s` (**`1.95×`**) | `9.16 s → 4.60 s` (**`1.99×`**) | `53.4 → 44.2 KB` (`503`) | **0 差**（`51` 直方图，`n_blinded = 528`） |
| **独立 `t4_bkg_scanner` Data `r14647` (`500k`)** | `18.25 s → 6.50 s` (**`2.81×`**) | `16.87 s → 5.53 s` (**`3.05×`**) | `253.8 → 241.7 KB` (`503`) | **0 差**（`1,691` 尾行，`49` 直方图，`n_acc=124,051`） |
| **独立 `t5_scanner` Data `r14647` (`500k`)** | `19.06 s → 12.08 s` (**`1.58×`**) | `15.28 s → 7.82 s` (**`1.95×`**) | `87.5 → 72.1 KB` (`503`) | **0 差**（`80` 网格，`9` bkg 行，`n_blinded=1,167`） |
| **独立 `t6_scanner` Data `r14647` (`500k`)** | `13.74 s → 10.08 s` (**`1.36×`**) | `10.88 s → 7.58 s` (**`1.44×`**) | `21.4 → 18.0 KB` (`503`) | **0 差**（`max_abs = 1.8×10^-12`，`n_blinded=1,167`） |
| **独立 `t2`/`t4`/`t5`/`t6` FLUKA `210020` (`200k`)** | `1.21× – 2.36×` | **`1.55× – 2.76×`** | `kZSTD-3` (`503`) | **0 差**（含 `t2` WP1 LOO pull 150 直方图） |
| **独立 `t5_scanner` GENIE `200094` (`100k`, 10 文件)** | `17.78 s → 7.51 s` (**`2.37×`**) | `12.45 s → 5.36 s` (**`2.32×`**) | `503` | **0 差**（`7,077` MC 行，**`SpacePoint x_ml[42..45]` `max_abs = 0.0`**） |
| **`optimize_freeze_t5.py` `30×30×66` 雅可比 (`N=100k`)** | `1,400.0 ms → 17.4 ms` (**`80.3×`**) | 单核 Numba `@njit` | — | **`max_diff = 0.00e+00`**（稀疏分 run CSR `24.1 ms`, `5.68e-14`） |
| **`optimize_freeze_t5.py` `400` Asimov GLS 玩具** | `3.933 ms → 0.242 ms` (**`16.3×`**) | 单核矩阵投影 | — | **`max_rel_diff = 3.92×10^-16`** |

---

### 4.6 WP5 实测：全量 Run-3 冷融合单遍扫描与 `29.33 GiB` `Run3PhysicsVault`

先完成 `Data r14647` 1-run Condor 冒烟测试（`21843718@bigbird11.cern.ch`，`6,400,368` 事例，`TimeExecute = 32 s`，`0.0161 CPU-h`，`0.231 MEvt/s`，`8/8` EOS 产物齐备，`blinding_leaked_data = 0`）及合成 `11/11` 对抗盲化验证（`test_unified_timing_engine.py --run-blinding`，含 `Event 108` `dt=+1.35 ns` 偏移动态复盲与 `Event 911` `downNoPS23` 超集盲化，全部 `0` 泄漏），随后正式执行全量 Run-3 冷融合扫描：

- **全量覆盖与完整性（`327/327` 分片 100% `exit 0`）**：
  - **Data（`295` 作业 = `21843721` `262` + `13304681` `33`）**：扫描 **`19,666,814,300`** 对撞事例（与 Stage 221 **0 事例差**），`TimeExecute` `15 / 202.0 / 352 s`（最小/中位/最大），真实 CPU **`55.6130 CPU-h`**，分配核时 `131.5978 core-h`（`condor.log` 墙钟口径 `136.3934 core-h`），峰值 `condor.log` 内存 `9,969 MB`（`/usr/bin/time -v` Max RSS `11,614.6 MB`）；
  - **FLUKA（`21843722`, `10/10`）**：`345,798,810` 事例，`TimeExecute` `46 / 54.5 / 78 s`，**`0.1142 CPU-h`**；
  - **GENIE（`21843724`, `10/10`）**：`32,656,934` 事例，`TimeExecute` `81 / 106.5 / 123 s`，**`0.5153 CPU-h`**；
  - **Cosmic（`21843727`, `12/12`）**：`87,772` 事例（`2,217` 文件），`TimeExecute` `10 / 11.0 / 19 s`，**`0.0133 CPU-h`**；
  - **全量汇总（`327/327`）**：共扫描 **`20,045,357,816`** 事例，真实 CPU **`56.2558 CPU-h`**（较 Stage 221 `722.04 CPU-h` 提速 **`12.83×`**，距 `44.2 CPU-h` `ZLIB-1` 物理下界仅 **`1.27×`**！），`total_missing_aux = 0`，**`blinding_leaked_data = 0`**！
- **持久化盲化安全 `Run3PhysicsVault` 实测磁盘占用（`ntuples/run3_physics_vault_v1/`）**：
  - `data`（`295` 文件）：`29,917,335,000 B`（**`27.863 GiB`**）
  - `genie`（`10` 文件）：`1,485,216,912 B`（**`1.383 GiB`**）
  - `fluka`（`10` 文件）：`87,987,877 B`（**`0.082 GiB`**）
  - `cosmic`（`12` 文件）：`190,936 B`（**`0.0002 GiB`**）
  - **总计**：**`31,490,730,725 B` = `29.328 GiB`（`31.491 GB`）**，压缩为原始 `30.83 TB` `PHYS` 的 **`1/979`**，仅占原空闲 EOS（`527 GB`）的 **`6.0%`**。
- **冷融合扫描下游 `B3 (t5_t6)` 对拍 Stage 221 黄金基线（[t5_summary.json](stage222_perf_100x/t5/t5_summary.json)、[t6_summary.json](stage222_perf_100x/t6/t6_summary.json)）**：
  - **`T5` `S0_baseline`**：全部字段 **0 差**（`S = 1317.74`，`rel_xsec_tot = 6.242%`，`cov_total/stat/syst` 30-bin 矩阵最大差 **`0.000e+00`**）；
  - **`T5` `WP_Primary` / `WP_Strict` / `WP_S2`**：`S_zb = 59.60 / 53.33 / 56.95` **0 差**，`B_tot_UL90 = 9.9457 / 10.7922 / 9.8070`（与 Stage 221 差 `<= 1e-4` 末位舍入）；
  - **`T5` `F7` 能量 ML（全部 30 行消融表 [energy_ml_f7_ablation.tsv](stage222_perf_100x/t5/energy_ml_f7_ablation.tsv)）**：**0 差**；
  - **`T6` 全量 715/717 非空运行稳定性（[t6_summary.json](stage222_perf_100x/t6/t6_summary.json)）**：全部物理稳定性指标（`SR-ZoneA = 3.593298 /fb`, `chi2 = 76.4688`, `clean5 = 4.490400 /fb`, `PS2/3` 增益与 `VetoGm` 地图）**0 差**，`blinding.sr_zoneb_leaked = 0`。

---

### 4.7 WP6 实测：全量 Run-3 温回放（`C1/C2/C3/E/F`）与解耦 30-bin 截面迭代（`D`）

1. **Benchmark `C1` — 100% Run-3 FLUKA 4 模式单遍本地单核温回放**：
   - 输入：全部 `10` 个 FLUKA `V6` Vault 分片（`83.91 MiB`、`424,330` 条 `lt>=1` 事例 = 100% 原始 `345.8M` FLUKA MC），单核 `--threads 1` 执行 `--replay-fluka-all-modes` 一次性生成全部 4 套 `T2` 输出（`t2_fluka_mc_scan.root` `380,975` 行、`t2_fluka_s219.root`、`t2_fluka_bare.root`、`t2_fluka_final_emu.root` `24,231` 行）；
   - **实测性能**：引擎墙钟 **`17.787 s`**（进程 `19.134 s`），真实 CPU **`15.891 s` = `0.0044 CPU-h`**，峰值 RSS `762.2 MB`，`leaked = 0`——较 Stage 221 4 波次 FLUKA `T2` 扫描（`5.59–7.30 CPU-h`）实现 **`1,270×–1,659×`** 真实 CPU-h 加速！
2. **Benchmark `C2` — 100% 全量 Run-3 温回放（`13304685..13304688`, `18/18 exit 0`）**：
   - 全量读取 `29.33 GiB` `Run3PhysicsVault`（Data `15` 作业 `62,063,390` 行，中位 `51.0 s` + FLUKA `1` 作业 `15 s` + GENIE `1` 作业 `127 s` + Cosmic `1` 作业 `3 s`），一次性再生全套 `T2/T4/T5/T6/S0` 分片；
   - **实测总算力**：真实 CPU **`0.5058 CPU-h`**（`1,821 s`），分配核时 `4.5111 core-h`（`condor.log` `4.5356 core-h`），`missing_aux = 0`，**`blinding_leaked_data = 0`**——较 Stage 221 `722.04 CPU-h` 实现 **`1,427.5×`** 真实 CPU-h 加速！
3. **Benchmark `D` — 100% 全量 Run-3 解耦 30-bin 中微子截面迭代（`13304696`, [t5_xsec_iter/t5_summary.json](stage222_perf_100x/t5_xsec_iter/t5_summary.json)）**：
   - 使用 `--skip-wp-scan --frozen-wps-json ... --load-f7-dir ...` 在 16 核 `espresso` 槽位上完成全量 30-bin 展开、66 讨厌参数协方差、400 配对玩具、F7 推理与 5 张论文级图表：
   - **实测性能**：`optimize_freeze_t5.py` 总墙钟 **`73.464 s`**（载入 315 分片 `22.47 s` + 4 个冻结 WP `22.08 s` + 矢量化 30-bin 展开与协方差 **`7.70 s`** + 预训练 F7 推理 **`3.94 s`**；Condor `TimeExecute = 89 s`），真实 CPU **`0.0700 CPU-h`**（`252 s`），分配核时 `0.3956 core-h`——较 Stage 221 端到端实现 **`215.6×` 墙钟 / `10,315×` 真实 CPU-h** 加速！
   - **逐位对拍**：4 个 WP 的 `covariance_30bin_*.json` 与 `.npz` 矩阵包与 `B3` 差异严格为 **`0.000e+00`**，与 Stage 221 `S0` 矩阵差 **`0.000e+00`**，全部 30 行 `F7` 消融表 **0 差**。
4. **Benchmark `E` — 温回放端到端 `from_vault/t5_t6`（`13304697`, [from_vault/t5/t5_summary.json](stage222_perf_100x/from_vault/t5/t5_summary.json), [from_vault/t6/t6_summary.json](stage222_perf_100x/from_vault/t6/t6_summary.json)）**：
   - `TimeExecute = 594 s`（`T5 520.44 s` + `T6 ~74 s`），`1.8667 CPU-h`，`blinding_leaked = 0`；
   - **对拍 Stage 221 黄金基线**：`S0_baseline` **0 差**（`1317.74`, `6.242%`, 30-bin 矩阵 **`0.000e+00`**）；`F7` 全部 **30 行 0 差**（在零 `SpacePoint` I/O 下完全复现）；`T6` 全部未抽样 `SR-ZoneA` 稳定性指标 **`0.000000e+00` 逐位一致**（`global = 3.593297758225812 /fb`, `clean5 = 4.49039970402823 /fb`, `p = 0.562312`）；冻结工作点 `S_zb` 严格 **0 差**（`59.60 / 53.33 / 56.95`），`WP_Primary B_tot_UL90 = 9.9509` vs `9.9458`（仅 **`+0.051%`**，源于 Tier-4B `1:100` 提示锚点抽样统计涨落）。
5. **Benchmark `C3` + `F` — 温回放端到端 `from_vault/t4`（`13304692..13304695` + `13304698`, [from_vault/t4/t4_summary.json](stage222_perf_100x/from_vault/t4/t4_summary.json)）**：
   - `C3` 温回放仅耗 **`0.4192 CPU-h`**（`18/18 exit 0`），`F` 后处理 `TimeExecute = 496 s`（`0.2333 CPU-h`，`leaked = 0`）；
   - **GENIE 100% 逐位一致**：[from_vault/t4/t4_genie_cr_contamination.tsv](stage222_perf_100x/from_vault/t4/t4_genie_cr_contamination.tsv) 与 Stage 221 **`0/16` 行差异**，全部 5 个基准工作点信号抢救产额 **`S_rec = 122.73 / 68.04 / 66.04 / 57.87 / 72.59` 精确一致（`0.00` 差）**！
   - **干净的 Aux 支撑 Data `T4` 对比**（因 Vault 对 2022–2024 Data 统一应用与 `T5` 一致的 Aux 约化电荷 `q_red < 30`，而 Stage 221 独立 `t4_bkg_scanner` 在 2022–2024 未加载 Aux 而用 `raw40`）：`cr_geom_obs_1hit` 由冷扫描编码缺陷时的 `187` 干净恢复至 **`43`**（Stage 221 `41`）；`S1_mip_tight_3p0_3p0_w12_Qlt180` 给出 `B_tot = 22.72 [UL90 = 39.995, UL95 = 45.89]`（Stage 221 `24.19 [38.749, 44.97]`）；`S1_1hit_only_3p0_w12` 给出 `B_tot = 0.0004 [UL90 = 15.95]`（Stage 221 `0.0004 [13.47]`）；`B4_UL90` 由 `4.578` 变为 `12.270` 精确归因于 `edge_vn_obs_zb = 0`（0 差）下 `edge_vn_zoneA_mu` 在 Aux `q_red < 30` 下由 `14.4` 变为 `5.4`。

---

### 4.8 完整 HTCondor 集群执行总账、存储清理核验与产物索引

全部多核扫描与后处理均提交至 `~/condor/nu_muAnalysis/stage222_perf_100x/`（`bigbird11.cern.ch` / `bigbird10.cern.ch`），**除 `21843721` 经现场诊断主动 `condor_rm` 移除 12 个受 `XRootD 5.9.1` 死锁/早 2025 `-3564` 影响的尾作业并由 `13304681` 100% 双射回收外，其余所有生产与验证集群 100% 一次性 `exit 0`**：

| 波次 / 基准 | 集群 ID (`schedd`) | 完成 / 总作业 | 核数 | `TimeExecute` 最小/中位/最大 [`s`] | 真实 CPU [`CPU-h`] | 分配核时 [`core-h`] (`condor.log` 口径) | 峰值 `MemoryUsage` [`MB`] (`condor.log`) | 核心产物 / 备注 |
| :--- | :--- | :---: | :-: | :---: | ---: | ---: | ---: | :--- |
| **Smoke `r14647`** | `21843718` (`bigbird11`) | `1/1` | `8` | `32 / 32 / 32` | `0.0161` | `0.0711` | `2,001` (`2,198` hist) | 1-run 冒烟（已清理） |
| **Cold `data` 主波** | `21843721` (`bigbird11`) | `262/274`* | `8` | `44 / 209 / 365`† | `51.4058` | `126.3956` | `9,969` (完成作业) | 12 尾作业由 `13304681` 回收 |
| **Cold `data_tail`** | `13304681` (`bigbird10`) | `33/33` | `8` | `15 / 88 / 352` | `4.2072` | `9.9978` (`9.9778` TE) | `9,159` | `XRD_PARALLELEVTLOOP=1` 0 死锁 |
| **Cold `fluka`** | `21843722` (`bigbird11`) | `10/10` | `8` | `46 / 54.5 / 78` | `0.1142` | `1.2556` (`1.2378` TE) | `71` | `V6` Vault `87.99 MB` |
| **Cold `genie`** | `21843724` (`bigbird11`) | `10/10` | `8` | `81 / 106.5 / 123` | `0.5153` | `2.3978` (`2.3844` TE) | `69` | `V7` Vault `1.485 GB` |
| **Cold `cosmic`** | `21843727` (`bigbird11`) | `12/12` | `8` | `10 / 11.0 / 19` | `0.0133` | `0.3578` (`0.3400` TE) | `70` | `2,217` 文件 |
| **B1 `t1_pass2_fit`** | `13304682` (`bigbird10`) | `1/1` | `16` | `2,291` | `0.8078` | `10.1867` (`10.1822` TE) | `10,029` (拟合 `3,418`) | [t1_pass2_fit/](stage222_perf_100x/t1_pass2_fit/closure_holdout25/closure_acceptance_checks.json) |
| **B2 `t4` (冷分片)** | `13304683` (`bigbird10`) | `1/1` | `16` | `255` | `0.3419` | `1.1333` | `3,359` | [t4/t4_summary.json](stage222_perf_100x/t4/t4_summary.json) |
| **B3 `t5_t6` (冷分片)** | `13304684` (`bigbird10`) | `1/1` | `16` | `465` | `1.5467` | `2.0711` (`2.0667` TE) | `2,629` | [t5/](stage222_perf_100x/t5/t5_summary.json), [t6/](stage222_perf_100x/t6/t6_summary.json) |
| **C2 `replay_data`** | `13304685` (`bigbird10`) | `15/15` | `8` | `40 / 51.0 / 622` | `0.4703` | `4.2111` (`4.1889` TE) | `5,872` | 295 Vault 分片温回放 |
| **C2 `replay_fluka/genie/cos`** | `13304686/87/88` (`bigbird10`) | `3/3` | `8` | `15` / `127` / `3` | `0.0356` | `0.3245` (`0.3222` TE) | `119` / `332` / `3` | 全 MC+Cos 温回放 |
| **C3 `replay_t4` (4 样)** | `13304692..95` (`bigbird10`) | `18/18` | `8` | `47/69/403` (Data), `15/61/7` | `0.4192` | `3.8756` (`3.8600` TE) | `5,874` (Data) | 修复 `q0/1_red` 后 T4 温回放 |
| **D `t5_xsec_iter`** | `13304696` (`bigbird10`) | `1/1` | `16` | `89` (脚本 `73.46 s`) | **`0.0700`** | `0.3956` | `123` (`4,153` MaxRSS) | [t5_xsec_iter/](stage222_perf_100x/t5_xsec_iter/t5_summary.json) |
| **E `from_vault/t5_t6`** | `13304697` (`bigbird10`) | `1/1` | `16` | `594` | `1.8667` | `2.6533` (`2.6400` TE) | `1,871` | [from_vault/t5/](stage222_perf_100x/from_vault/t5/t5_summary.json), [from_vault/t6/](stage222_perf_100x/from_vault/t6/t6_summary.json) |
| **F `from_vault/t4`** | `13304698` (`bigbird10`) | `1/1` | `16` | `496` | `0.2333` | `2.2089` (`2.2044` TE) | `7,677` | [from_vault/t4/](stage222_perf_100x/from_vault/t4/t4_summary.json) |

*\*注：`21843721` 12 个被 `condor_rm` 移除的尾作业由 `13304681` 33 个作业完整双射接替；†`21843721` 括号外时间为 `condor.log` 执行区间，合并 `262+33=295` 个完成 Data 作业的 `TimeExecute` 为 `15 / 202.0 / 352 s`、真实 CPU `55.6130 h`、`TimeExecute` 分配核时 `131.5978 core-h`。*

**存储与队列清洁核验（磁盘实测）**：
- **临时 EOS 分片**：`ntuples/stage222_unified_tmp`、`ntuples/stage222_unified_replay_tmp`、`ntuples/stage222_replay_t4_tmp` 与 `ntuples/stage222_smoke_*` 均已彻底清除（**`0 B`**）；
- **持久化 Vault 与 EOS 配额**：仅保留 `ntuples/run3_physics_vault_v1`（**`29.33 GiB` / `31.49 GB`**），EOS 逻辑已用 `509.73 GB / 1.00 TB`（`50.97%`），剩余可用 **`490.27 GB`**；
- **AFS 与 HTCondor**：清理所有已完成 `bundle.tar.gz` 与 `logs/*.{out,err}`（保留紧凑审计记录 `.sub/.sh/jobs_plan*.json/condor*.log`），`fs lq ~` = **`64%`**（`6,674,195 / 10,485,760 KB`），`bigbird10` / `bigbird11` / `bigbird15` 当前活跃作业数均为 **`0`**。

**核心图表与归档目录索引（`workbook/stage222_perf_100x/`，`160` 份紧凑受控文件）**：
- `gpu01_cupy/`（`3` 文件）：[gpu_likelihood_benchmark.json](stage222_perf_100x/gpu01_cupy/gpu_likelihood_benchmark.json)、[gpu_neyman_coverage.tsv](stage222_perf_100x/gpu01_cupy/gpu_neyman_coverage.tsv)、[gpu_verify_cpu_cases.tsv](stage222_perf_100x/gpu01_cupy/gpu_verify_cpu_cases.tsv)；
- `t1_pass2_fit/`（`18` 文件，含 7 张留出闭环图）：[closure_acceptance_checks.json](stage222_perf_100x/t1_pass2_fit/closure_holdout25/closure_acceptance_checks.json)、[fig4_tof_and_sigma_2d_maps.png](stage222_perf_100x/t1_pass2_fit/closure_holdout25/fig4_tof_and_sigma_2d_maps.png)、[fig7_speed_chi2_cone_and_back_closure.png](stage222_perf_100x/t1_pass2_fit/closure_holdout25/fig7_speed_chi2_cone_and_back_closure.png)；
- `t4/` & `from_vault/t4/`（各 `15` 文件，含 6 张五分量本底图）：[from_vault/t4/t4_summary.json](stage222_perf_100x/from_vault/t4/t4_summary.json)、[from_vault/t4/fig5_five_component_bkg_vs_threshold.png](stage222_perf_100x/from_vault/t4/fig5_five_component_bkg_vs_threshold.png)；
- `t5/`, `t5_xsec_iter/` & `from_vault/t5/`（受控各 `29 / 23 / 29` 文件，含 5–6 张 WP/30-bin 展开/F7 图）：[t5_xsec_iter/fig3_30bin_2d_unfolding_precision.png](stage222_perf_100x/t5_xsec_iter/fig3_30bin_2d_unfolding_precision.png)、[from_vault/t5/fig1_wp_optimization_plane.png](stage222_perf_100x/from_vault/t5/fig1_wp_optimization_plane.png)、[from_vault/t5/fig6_energy_ml_f7_vetonu_ablation.png](stage222_perf_100x/from_vault/t5/fig6_energy_ml_f7_vetonu_ablation.png)；
- `t6/` & `from_vault/t6/`（各 `14` 文件，含 6 张 Run-3 稳定性与 `VetoGm` 图）：[from_vault/t6/fig1_run3_lumi_normalized_yield_stability.png](stage222_perf_100x/from_vault/t6/fig1_run3_lumi_normalized_yield_stability.png)、[from_vault/t6/fig5_vetogm_2d_aperture_and_timing.png](stage222_perf_100x/from_vault/t6/fig5_vetogm_2d_aperture_and_timing.png)。

---

### 4.9 未测量项与已知边界显式声明

依据 `AGENTS.md` 严格实证规范，以下边界项明确标注为**未测量**或**已知设计边界**，绝不以推测替代实测：

1. **真实对撞数据 `SR-ZoneB`**：全程处于 `v2.0-stage219-strict` 严格盲化保护下（**未解盲、未测量**），`S0` 继续维持冻结默认；
2. **全 295 Data 作业在 `XRD_PARALLELEVTLOOP=1` 下的单次一次性日历墙钟**：**未重新全量重跑已完成的 262 个 Data 作业**（避免浪费约 `51 CPU-h` 公共集群资源）；单波并行墙钟参考实测 295 作业 `TimeExecute` 中位 `202 s` / 最大 `352 s` 与 33 尾作业 `13304681` 实测 `631 s` 总跨度；
3. **`zlib-ng` / `libdeflate` `LD_PRELOAD` 提速**：因 Condor 多机 ABI 可维护性考量**有意未部署、未测量**，冷扫描保持 100% 纯 CVMFS 原生环境；
4. **`t1_pass2_fit` 剩余 `1,432 s` 串行外层 Python 拟合循环**：已实测定位（见 §4.4），尚未移植至 C++17 OpenMP（纳入 §6 第一优先任务）；
5. **`T3` Athena HITS 冷重扫**：由于现有 `18 MB` HITS 匹配真值静态表仅依赖 `(run, eventID)`、与时序标定无关，且上游 `mc25`/`mc26` HITS 尚未到达 EOS，本阶段**未重跑 `T3` 冷扫描**；
6. **远端推送**：本阶段仅准备本地提交，**未执行 `git push`**。

---

## 5. 阶段性结论

1. **对“第一性原理 100× 性能优化”的诚实物理与工程回答**：
   - **冷读原始 `30.83 TB` `ZLIB-1` EOS 存在硬物理极限**：由篮子粒度定理（$N_b \approx 75{,}848$）与 CVMFS `libz` 解压带宽决定，冷扫描算力极限为 **`44.2 CPU-h`（`16.3×`）**。Stage 222 单遍融合冷扫描实测 **`56.26 CPU-h`（`12.83×` 提速，作业数 `17.7×`↓）**，已逼近理论硬件极限的 **`1.27×`**，证明底层 C++17 引擎几乎无冗余开销。
   - **核心算法、GPU 与持久化 `Run3PhysicsVault` 全面突破 `100×–10,315×`**：在同一张共享 `Tesla T4` 上，`GPU-01` 实测 **`101.29×`** 加速且预留显存骤降 **`745×`**（`1,758 → 2.36 MB`），12,000 玩具统计量 **`max|Δ| = 0.000e+00`**；`T4` 剖面似然加速 **`151.4×`**；凭借仅占 `29.33 GiB`（`31.49 GB`，原空闲 EOS 的 `6.0%`）的盲化安全 `Run3PhysicsVault`，全量 Run-3 温回放达 **`1,427.5×`** 真实 CPU-h 加速（`0.5058 CPU-h`），100% FLUKA 4 模式本地单核仅需 **`17.79 s`**（`1,270×–1,659×`），全量 Run-3 解耦 30-bin 中微子截面迭代仅需 **`73.46 s` / `0.070 CPU-h`**（**`215.6×` 墙钟 / `10,315×` 真实 CPU-h**），且 30-bin 矩阵 **`0.000e+00`** 逐位一致！
2. **零妥协的工程治理与物理保真度**：零额外资源、冻结盲化与似然契约 `0` 行改动、`blinding_leaked_data = 0` 全链路验证、`17` 轮独立 `Neon XHigh` 预编译全源码审查构成了可复制的高可靠 HEP 软件工程范式；全量实战同时解决了上游 `XRootD 5.9.1` 多 Poller 死锁（`XRD_PARALLELEVTLOOP=1`）与早 2025 `-3564` 哨兵内存陷阱，并通过 `Run3PhysicsVault` 在 2 分钟内无冷重扫闭环修复 `T4` 负基线编码，充分验证了新架构的长期演化价值。

---

## 6. 下一步计划

| 优先级 | 具体任务 | 所需输入 | 量化验收标准 |
| :-: | :--- | :--- | :--- |
| **P0** | **将 `t1_pass2_fit` 外层 `_calibrate_one_period` 与 `validate_timing_closure` 周期循环移植至 C++17 OpenMP** | `ntuples/run3_physics_vault_v1/data/` (`V2`)、[timing_calib_fit_native.cxx](../AnalysisZipFramework/source/timing_calib_fit_native.cxx)、[calibrate_scint_timing.py](../AnalysisZipFramework/scripts/calibrate_scint_timing.py) | 16 核全量 Run-3 `B1` 墙钟由 `2,291 s` 压降至 **`< 45 s`**（`>50×`），峰值整体 RSS `< 4.0 GB`，`tof_maps_run3.json` 与 `a1077e2` 中位差 `< 0.5 ps` 且 `prebuilt_verified` 全部门禁 PASS。 |
| **P1** | **流式化与压缩 `estimate_timing_bkg_abcd.py` 的 `t4_tail_events` 载入路径** | `ntuples/run3_physics_vault_v1/`、`from_vault/t4/`、[estimate_timing_bkg_abcd.py](../AnalysisZipFramework/scripts/estimate_timing_bkg_abcd.py) | 将 `t4` 后处理分片载入时间由 `209.8 s`（冷）/ `360.9 s`（温回放）压降至 **`< 15 s`**，总 `t4` 后处理墙钟 **`< 30 s`**，全部 396 点 `B_tot_UL90` 逐位一致且 `leaked == 0`。 |
| **P2** | **物理深化：利用 `Run3PhysicsVault` 秒级回放诊断 `B3_1hit` 单层 `VetoNu` 尾本底瓶颈** | `ntuples/run3_physics_vault_v1/`、`t3/` HITS 真值表、`from_vault/t4/`、`from_vault/t5/` | 利用 `< 2 min` 温回放快速扫描单层 `VetoNu` 电荷/脉宽/入射角/反冲锥组合判据，明确能否在不牺牲信号效率下将全 Run-3 `WP_Primary B_tot_UL90`（当前 `9.95`）进一步压低至解除盲化目标带，并给出数据驱动闭环证明。 |
| **P3** | **面向未来 `mc25`/`mc26` 与 Vault v2 演进（按需）** | 上游新到 EOS `mc25`/`mc26` `PHYS`+`HITS` 及 [PhysicsVaultSchema.h](../AnalysisZipFramework/include/PhysicsVaultSchema.h) | 若后续需要同时复现 Stage 221 原生-only（无 Aux）与 Aux-backed 双口径 Data `T4`，在 Vault v2 中增加 `float vn{0,1}_native_red_q`（预计增幅 `< 0.4 GiB`）；新 `mc25/26` 仅需单遍冷扫描并入 Vault 即可秒级更新全套 30-bin 截面。 |
