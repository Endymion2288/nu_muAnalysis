# Stage 224 阶段报告：逐事例条件 4D 空间 TOF 概率模型、零 `reduced_charge` 全局无分区选择（BDT/TreeSHAP）与严格 FP64 `>100×` 30-Bin $\nu_\mu$ 截面引擎

- **日期**：2026-12-12
- **阶段编号**：Stage 224
- **研究主题**：在严格维持全部 12 项冻结契约 `0-diff` 与全量真实数据 `SR-ZoneB` 零泄漏（`blinding_leaked_data = 0`）的前提下，协同完成三大支柱突破：（1）**WP1** 基于 VetoNu 逐事例条件 4D 空间概率分布 $p(\mathbf{r}_0, \mathbf{r}_1 \mid \mathbf{x}_{\text{obs}})$ 与双态 `{coinc, async}` 镜像 WLS 卡尔曼更新的条件飞行时间模型；（2）**WP3** 彻底取消 Zone-A/Zone-B 人工分界与 `reduced_charge` 依赖的全局 Timing + Ntuple 选择、GPU 单调 BDT/TreeSHAP 物理挖掘与 30-bin $\nu_\mu$ 微分截面精度突破；（3）**WP2** 严格 IEEE-754 FP64 的 C++17 列式 SoA 缓存 + CUDA `CuPy` 批量 30-bin 截面与 Pareto 引擎。
- **相关代码与产物索引**：
  - [s224_fast_soa_builder.cxx](../AnalysisZipFramework/s224_fast_soa_builder.cxx)（1,300 行）
  - [s224_cond_spatial_tof.py](../AnalysisZipFramework/scripts/s224_cond_spatial_tof.py)（4,153 行）
  - [s224_fast_xsec_engine.py](../AnalysisZipFramework/scripts/s224_fast_xsec_engine.py)（3,712 行）
  - [s224_global_noredq_bdt_xsec.py](../AnalysisZipFramework/scripts/s224_global_noredq_bdt_xsec.py)（5,055 行）
  - [test_s224_fast_xsec_engine.py](../AnalysisZipFramework/scripts/test_s224_fast_xsec_engine.py)（469 行）
  - [.gitignore](../.gitignore)（`+11 / -0` 行）
  - 产物目录：`workbook/stage224_study/` 下 [cond_spatial_tof/summary.json](stage224_study/cond_spatial_tof/summary.json)、[fast_xsec_bench/benchmark_summary.json](stage224_study/fast_xsec_bench/benchmark_summary.json)、[global_noredq_xsec/summary.json](stage224_study/global_noredq_xsec/summary.json) 及 16 张 300 dpi 图表与 10 份结构化 TSV/YAML 数据表（共 29 个产物文件：16 PNG + 3 JSON + 9 TSV + 1 YAML）。

---

## 0. 核心成果摘要（Headline Results）

1. **零 `reduced_charge` 全局无分区选择首次在 30-bin 微分截面总不确定度上同时击败所有历史基准**：
   - 在完全移除 `VetoNu_total_reduced_charge` 与 Zone-A/Zone-B 硬分区后，经 GPU 单调 BDT/TreeSHAP 蒸馏冻结的解析工作点 **`WP_Global_BDTDistilled`** 达到 **30-bin 总相对截面不确定度 `6.217%`**（`WP_Global_MonotonicBDT` 为 **`6.218%`**），**同时优于**：
     - 传统无反散射恢复基线 `S0`（`6.242%`，改善 **`-0.025%`**，且在 **`30 / 30`** 个 2D $(y_\mu, q/p)$ 区间全面改善，单区间均值 `-0.410%`，最大 `-1.313%`）；
     - Stage 222 含 `reduced_charge` 主工作点 `WP_Primary`（`6.266%`，改善 **`-0.048%`**，`B_UL90` 从 `9.95` 降至 **`7.74`**，`ZoneB_Bkg` 系统误差从 `0.744%` 压低至 **`0.253%`**）；
     - Stage 223 首个无 `reduced_charge` 工作点 `WP_NoRedQ_BDTDistilled`（`6.270%`，改善 **`-0.053%`**，信号事例数 `S_tot` 由 `1314.43` 提升至 **`1357.69`**，即 **`+43.3`** 事例；`Geant4_Albedo` 系统误差由 `1.072%` 压缩 **`-42.1%`** 至 **`0.621%`**；高非弹性度区间 $y_{\text{inel}} \in [0.40, 0.55) / [0.55, 0.75) / [0.75, 1.00)$ 效率分别提升 **`+5.1%` / `+7.8%` / `+6.1%`**）。
2. **逐事例条件 4D 空间 TOF 与双态 `{coinc, async}` 镜像 WLS 卡尔曼更新经 OOF 交叉验证与真实数据在位层析双重实证**：
   - 55 个 GENIE HITS run 实现 `413,549 / 413,549`（`100.0000%`）无重复键精确拼接，`VetoNuTofSurface` NumPy/PyTorch FP64 代数误差 `4.441e-16 ns`。
   - 严格按 run 分组 5-fold OOF 验证中，`M1b_nontime_prior`（`M=4` 4D 边界切空间 MDN）将 `99.8%` 单脉冲核心 `dt_comb` RMSE 由 Stage 223 `M0b` 的 `207.7 ps` 压缩 **`-9.8 ps`** 至 **`197.8 ps`**，PIT KS 由 `0.0556` 锐化 **`3.4×`** 至 **`0.0165`**，1D `50/68.3/90/95%` 覆盖率达 `48.0 / 65.8 / 89.6 / 95.1%`；在真实双板符合子集 `2H_coinc_absd10_lt2`（`N = 24,649`）上，双态 `{coinc, async}` 卡尔曼更新 `M1b_nontime_post` 进一步将 `dt10` RMSE 锐化 **`-9.0 ps`**（`417.3 -> 408.2 ps`），同时消除异步双粒子反散射引起的无界卡尔曼发散，且真实数据提示核心展宽严格为 **`0.000 ps`**。
   - 未盲化真实数据（`region != 1`，`N = 7,830` 延迟双板事例）首次在位观测到对面边界 WLS 电荷不对称度 $A_Q$ 三分位间 **`695 ps` 峰-峰值**水平 X-层析信号（`+0.306 -> -0.001 -> -0.389 ns`），斜率 `slope(d10 vs x_trk) = -5.197 ± 0.255 ps/mm`。
3. **严格 IEEE-754 FP64 `>100×` 30-bin 截面与批量 Pareto 引擎达成 `0.00e+00%` 历史逐位对齐**：
   - `S0`（`6.242007%`）与 `WP_Primary`（`6.265511%`）相对 Stage 222 `optimize_freeze_t5` 偏差严格为 **`0.00e+00%`**；GPU vs CPU FP64 雅可比最大绝对差 **`1.42e-14`**；`WP_Primary` 400-toy GLS 闭合偏差 **`-0.13%`**。
   - 温启动 10-WP 全 30-bin + 400-toy 套件耗时 **`63.59 s`**（`0.0170 CPU-h`），相较 Stage 221 端到端基线（`15,840 s / 722.04 CPU-h`）实现 **`249.1×` 温墙钟**（`46.6×` 冷墙钟 `340.17 s`）、**`42,431×` 温 CPU-h** 与 **`7,694×` 冷 CPU-h**（`0.0938 CPU-h`）加速；相较 Stage 221 `t5_t6`（`1,240 s / 4.50 CPU-h`）实现 **`264.4×` 温 CPU-h** 加速；在 WP3 Gate 4 实测生产中于 **`14.92 s`** 内完成 **`320`** 条无分区候选轮廓的 GPU 30-bin 展开。

---

## 1. 阶段目标、冻结契约、盲化核验与独立 `Neon XHigh` 预编/预审台账

### 1.1 阶段目标与三大工作包架构

Stage 224 聚焦解决 Stage 222–223 留下的三个核心物理与计算瓶颈：
- **WP1（条件 4D 空间 TOF）**：Stage 223 `M0b` 仅给出反散射到达时间的点估计与静态协方差，无法刻画单事例非高斯空间多模态（如不同电磁簇射泄漏方向或 1-hit 边际几何）与双板相反边界 WLS 读出提供的水平位置层析信息。本阶段构建 $p(\mathbf{r}_0, \mathbf{r}_1 \mid \mathbf{x}_{\text{obs}})$ 4D 混合密度网络（`M=4`），经严格正权 9 点容积积分传播过 `VetoNuTofSurface` 几何曲面，并推导双态 `{coinc, async}` 闭式镜像 WLS 卡尔曼更新。
- **WP2（`>100×` FP64 30-bin 引擎）**：原有 ROOT + Python 串行解卷积链路使多维工作点 Pareto 扫描受限于小时级耗时。本阶段构建独立 C++17 列式 64B 对齐 SoA 打包器与原生 CUDA FP64 `CuPy` 似然/雅可比/协方差引擎，以严格 IEEE-754 双精度实现 `>100×` CPU-h/墙钟提速。
- **WP3（全局无分区零 `reduced_charge` 选择）**：Stage 223 虽首次移除 `reduced_charge`，但因保留 Zone-A/Zone-B 分界（`40 pC` 硬切换）、存在 `<19.5 / >=19.5 ns` 窗口断层及对双板反散射施加了过严同步切口，导致 `S_tot = 1314.43` 与 `Geant4_Albedo = 1.072%` 拖累总精度至 `6.270%`（略逊于 `S0 = 6.242%`）。本阶段彻底取消 Zone-A/Zone-B 与 `reduced_charge`，在统一连续 $(Q_{\text{raw}}, \Delta t_{\text{cond}})$ 空间上结合 WP1 条件 TOF、GPU 单调 BDT/TreeSHAP 与 WP2 30-bin 直接优化，探索并冻结超越 `S0` 与 `WP_Primary` 的全局工作点，同时开展 Track 2B 下游特征与外沿放宽盒三路消融。

### 1.2 代码改动清单与 12 项冻结契约 `0-diff` 核验

| 文件路径 | 状态 | 精确行数 / 改动 | 职责 |
|---|---|---:|---|
| [s224_fast_soa_builder.cxx](../AnalysisZipFramework/s224_fast_soa_builder.cxx) | 新增 | `1,300` 行 | C++17 独立 64B 对齐列式 SoA 打包器与全量原始 Data 闭环盲化门 |
| [s224_cond_spatial_tof.py](../AnalysisZipFramework/scripts/s224_cond_spatial_tof.py) | 新增 | `4,153` 行 | WP1 4D 条件空间 MDN、9 点容积积分、双态卡尔曼、5-fold OOF 与在位层析 |
| [s224_fast_xsec_engine.py](../AnalysisZipFramework/scripts/s224_fast_xsec_engine.py) | 新增 | `3,712` 行 | WP2 零拷贝 `np.memmap` 读取与 strict-FP64 CUDA `CuPy` 30-bin / Pareto 引擎 |
| [s224_global_noredq_bdt_xsec.py](../AnalysisZipFramework/scripts/s224_global_noredq_bdt_xsec.py) | 新增 | `5,055` 行 | WP3 五门全局无分区零 `reduced_charge`、GPU BDT/TreeSHAP、Pareto 与 30-bin 验证 |
| [test_s224_fast_xsec_engine.py](../AnalysisZipFramework/scripts/test_s224_fast_xsec_engine.py) | 新增 | `469` 行 | WP2 单元测试套件（C++/Python 盲化熔断、FP64 精度、Stage 222 对齐、400-toy 闭合） |
| [.gitignore](../.gitignore) | 修改 | `+11 / -0` 行 | 忽略 `build_s224/`、`ntuples/stage224_*_tmp/` 及 Stage 224 二进制中间文件，保留 `.png` |

**全部 12 项冻结路径 `git diff` 实测核验（严格 `0` 行改动）**：
- `AnalysisZipFramework/include/TimingBlindingGuard.h`
- `AnalysisZipFramework/scripts/timing_blinding_guard.py`
- `AnalysisZipFramework/scripts/timing_bkg_likelihood.py`
- 全部 5 份 `AnalysisZipFramework/config/cuts_timing*.yaml`（`cuts_timing.yaml`, `cuts_timing_s1.yaml`, `cuts_timing_s2.yaml`, `cuts_timing_strict.yaml`, `cuts_timing_zero_muon.yaml`）
- `AnalysisZipFramework/t3_genie_hits_scanner.cxx`
- `AnalysisZipFramework/source/TimingCalibration.cxx`
- `AnalysisZipFramework/source/ConsumerT4T5T6.cxx`
- `AnalysisZipFramework/config/timing_calib/`

实测验证命令 `git diff -- <12 frozen paths> | wc -l` 返回 **`0`**，`git status -s -- <12 frozen paths>` 为空。

### 1.3 全链路盲化防线核验

| 验证环节 | 守卫实现 | 校验真实 Data 事例数 | `blinding_leaked_data` | 附加盲化/防泄漏核验 |
|---|---|---:|---:|---|
| Wave 1 Vault 提取（34 Condor 分片） | `s223_vault_noredq_extractor` + `TimingBlindingGuard.h` | `50,339,985` | **`0`** | 34/34 分片独立校验为 0 |
| WP2 C++17 SoA 打包器 | 未修改 `TimingBlinding::isBlindedSRZoneB`（双检 `(rawQ, redQ)` 与 `(rawQ, -1.0f)`） | `50,339,985` | **`0`** | 单测确认合成盲盒 ROOT 触发 `BLINDING VIOLATION` 非零退出 |
| WP1 在位 X-层析与提示控制 | `TimingBlindingGuard` + 强断言 `region != 1` | `50,339,985` | **`0`** | `tomography_kin_sr_rows = 0` |
| WP3 Gate 1 合成盲化扩展 | `timing_blinding_guard.py` (`v2.0-stage219-strict`) | `16,619,279`（保留全集） | **`0`** | `syn_blind_sr_12_30 = 167`，`syn_blind_track2b_annulus = 676,558` |

### 1.4 独立 `Neon XHigh` 预编/预审台账（共 8 轮严格门控，覆盖全部 7 项指定审查与 `physfix` 物理修正审查）

本阶段在每次编译或 GPU 执行前均引入独立只读 `Neon XHigh` 审查代理进行逐行代码、物理公式与盲化不变式核验；未通过审查一律禁止执行，合计拦截并闭环修复 **31 项实质缺陷**：

| 轮次 | 审查代理 | 审查对象 | 结论轨迹 | 拦截的关键缺陷与闭环修复摘要 |
|---|---|---|---|---|
| 1 | `audit-s224-wp1` | `s224_cond_spatial_tof.py` | `FAIL -> PASS` | 拦截 5 项高危缺陷 + 4 项卫生项：（1）`2024->2025` 迁移因 `pid_u==5` 无 HITS run 被静默跳过，改为严格按 run 划分留出 2024 run 并重投影至 Period 5 曲面；（2）5-fold CV 早停泄漏至外折 `te`，改为内折 `va_in=(fold+1)%5`；（3）`M0b` iso-B ROC 混用后验与先验，改为统一先验 GLS；（4）`M1b_causal` Lipschitz 惩罚补齐均匀离支采样 `U(0,1)` 与 `-5 ns` 扫描；（5）层析 `rms_z10` 与分位数改为 `vault_weight` 加权并防 `NaN`。 |
| 2 | `audit-s224-wp1-r2` | WP1 3 项贝叶斯物理补丁 | `PASS` | 逐行核验双态 `{coinc, async}` `logaddexp` 边际权与全协方差定律严格 SPD、`p_async/sigma_async` 严格内折无 OOF 泄漏、去除 `C_bs_prior` 中误加的 `2.60 ns` 膨胀以修正 `dchi2_NP_cond` 与 Occam 对数行列式符号、以及 `0.003 * N(0, 15^2)` 峰值跳变污染项在 1D/2D 下的精确归一化常数。 |
| 3 | `audit-s224-wp2` | WP2 全部 4 份文件 | `FAIL -> PASS` | 拦截 3 项阻断缺陷 + 5 项卫生项：（1）独立 C++ 缺失 `TruthDenomRow` 定义（改为匹配 `UnifiedConsumers.h` 的本地 POD 并兼容 `vault_v7_truth_denoms`）；（2）Data 过滤策略使 `kRegNonCollEmp` 偏置 `B5` 电荷比且在 `u in (1.8, 2.4]` 与 NegMirror `-2.4` 丢失尾部，改为对称保留并输出原始 `noncoll_charge_counts`，下调阈值至 `1.75 / -1.9 ns`；（3）`eval_s222_wp_mask` `>=` 与 `optimize_freeze_t5` 严格 `>` 不一致；（4）258 个 `memmap` 句柄合并为单 `.bin` 单 FD、`x_ml[62]` 禁用缓存、诚实计时口径及 C++ 盲化报错字符串断言。 |
| 4 | `audit-s224-wp3` | `s224_global_noredq_bdt_xsec.py` | `FAIL -> PASS` | 拦截 20 项缺陷（`C1–C6`, `H1–H7`, `M1–M7`）：修复 Track 2B(iii) 引擎属性名崩溃（`C1`）、`B5_glob` 直方图键名不匹配导致 `acc=0`（`C2`）、`B1_glob` `r_VN` 分箱与 `kRvnFineEdges` 错位（`C3`）、`eta_2D` 在冻结似然 `B1_CR` 中抵消问题改为双边同除 `eta_s`（`C4`）、`B1` 单层尾部 `~is_prompt_sub` 防重压与直方图下界（`C5`）、`CR-Geom` 对称掩码（`C6`）、`H1–H7` 含 BDT 时移重打分/非限幅 `Q2hit` 系统误差/`S223` 精确 `D2` 还原，以及 `M1–M7` 尾事例全保留与 `R_trans` 实测。 |
| 5 | `audit-s224-wp3-perf` | WP3 无损预切片与记忆化补丁 1 | `PASS` | 核验 `self._dev_del`、`self._gev_cr`、`self._dev_nm`（显式保留 Region D `|u0|<1 & |u1|<1`）100% 无损覆盖所有候选工作点；核验三组缓存键无跨 WP 串值；核验预求和 `h_acc_*` 代数恒等。 |
| 6 | `audit-s224-wp3-perf2` | WP3 候选精简与相对容差补丁 2 | `PASS` | 核验 `~104k` 延迟候选 `self._dev_del` 与 10 列 C5 守护 `_b1_u_cols` / `_b1_tail_cache` 无损覆盖全部 2H/1H/S223/Track2B 分支；核验似然对齐采用与 WP2 一致的相对容差 `abs(fast-ref)/max(1,|ref|) < 1e-6`。 |
| 7 | `audit-s224-wp3-physfix` | WP3 `B0` 标探、异步 `2H` 与 `k=1..6` RF | `FAIL -> PASS` | 核验纯缪子标探 `B0_quiet` 机制与单调 Garwood 下界的同时，拦截 3 项关键 `B1/B5` 漏计：（1）名义 `eval_global_wp_mask` 沿用 Vault 仅含 `k=1..4` 的 RF 梳距，漏掉 `k=5,6`（`124.75 / 149.70 ns`）；（2）`periodic_b5_hits_from_v1_grid` 循环仅至 `k=4`，漏掉 `[124.75, 140.0] ns`；（3）`B1_glob` 与 `_estimate_eta_2d_stratum` 缺少 `q_lo/q_ramp_hi`、`q_band_lo >= q_cap_m`、`t_env <= t_ovf` 及 `min(rf_notch_2h, rf_notch_ovf)`。全部修复后复审通过。 |
| 8 | `audit-s224-wp3-crfar` | Track 2B(iii) `CR-Geom-Far` 径向合并 | `PASS` | 核验仅在 `use_cr_geom_far=True` 时对空内环 `r_VN < 90 mm` 实施 6 电荷带径向合并（解决 `den_cr=0` 引发的 `B1_UL90 = 2.38e8` 病态矩阵），确认名义 `use_cr_geom_far=False`（30 分层）路径 100% 逐位一致且保持 `C4` 不变式。 |

---

## 2. 议题一（WP1）：逐事例条件 4D 空间概率分布 $p(\mathbf{r}_0, \mathbf{r}_1 \mid \mathbf{x}_{\text{obs}})$、双态 `{coinc, async}` 镜像 WLS 卡尔曼更新与实测验证

### 2.1 输入数据完整性、几何曲面代数对齐与 Trap S224-1 正向折叠校验

WP1 利用 Condor 143 分片提取的 55 个 GENIE HITS run 反散射真实击中坐标（`bs_hits_xy_55runs.root`），与 Tier-1 GENIE Vault 逐事例拼接，并通过 `VetoNuTofSurface` 将 4D 空间分布 $p(x_0, y_0, x_1, y_1 \mid \mathbf{x}_{\text{obs}})$ 经正权 9 点容积积分（$\lambda=1, W_0=0.2, W_j=0.1>0$）前向传播至 2D 飞行时间先验与后验。核心完整性实测结果如下（来源：[cond_spatial_tof/summary.json](stage224_study/cond_spatial_tof/summary.json)）：

- **HITS 顶点匹配率**：55 个 HITS run 共 `743,307` 条 Kin-SR 事例，成功匹配真实 HITS 顶点 `743,235` 条（**`99.9903%`**）。
- **精确拼接（Zero-Drop Join）**：`413,549 / 413,549`（**`100.0000%`**），`n_duplicate_keys_bs = 0`，`n_duplicate_keys_vault = 0`。其中延迟反散射有效训练/评估集共 **`N = 219,139`** 事例：**`101,562`** 双板事例（`2H`）、**`51,827`** 仅 VN0 单板事例（`1H_VN0`）、**`65,750`** 仅 VN1 单板事例（`1H_VN1`）。
- **`VetoNuTofSurface` 精确对齐**：跨 `2,010` 个测试点/曲面，NumPy 与 PyTorch FP64 实现相对 C++ 校准曲面的最大绝对差均为 **`4.441e-16 ns`**（达到 IEEE-754 机器精度上限）。
- **Trap S224-1 正向折叠闭环控制**：在 **`150,000`** 个 FLUKA V6 提示缪子事例上，由于仿真数字化时间未包含 WLS 传输延迟（`dtime = 0`），原始时间差斜率 `slope(d10 vs x_trk) = -0.017 ± 0.028 ps/mm`（与零一致）；经 `VetoNuTofSurface` 正向折叠后斜率恢复为 **`-5.897 ± 0.028 ps/mm`**，与未盲化真实数据 `CR-LowPz` 提示控制样本（`N = 1,158,889`）实测值 **`-5.842 ± 0.013 ps/mm`** 高度吻合，验证了符号与量纲完全正确。

### 2.2 物理诊断推动的三大精确贝叶斯机制

WP1 首次全量试运行后的物理剖析揭示了三项关键探测器物理效应，随后经 `audit-s224-wp1-r2` 审查固化入最终模型：
1. **双态 `{coinc, async}` 镜像 WLS 卡尔曼更新**：GENIE 延迟双板反散射中约 `67%` 属于异步双次级粒子击中（两板真实时间差 $|dt_{1,\text{MC}} - dt_{0,\text{MC}}|$ 宽达数十纳秒）。若直接采用线性高斯卡尔曼更新 $\tau + K\nu$，异步事例的大新息 $\nu = d_{10} - h_m$ 会将估计值拉出 VetoNu 几何支撑域 $\Omega_{\text{VN}}$。改用双态边际似然 $(1 - p_{\text{async}})\mathcal{N}(d_{10} \mid h_m, S_{\text{sync},m}) + p_{\text{async}}\mathcal{N}(d_{10} \mid 0, \sigma_{\text{async}}^2)$（生产拟合参数严格取自内折训练：`sigma_sync_inter = 150 ps`, `p_async = 0.6703`, `sigma_async = 25.81 ns`）与全均值/全协方差定律后，符合事例获得完整镜像 WLS 锐化增益，异步事例后验权重 $w_{\text{sync},m} \to 0$ 平滑退回先验且协方差矩阵严格正定。
2. **精确先验协方差 $C_{\text{bs,prior}} = C_{\text{det}} + \Sigma_{\text{spat,prior}}$**：移除早期在 $S_{\text{sync,prior}}$ 中人为加入的 `2.60 ns` 异步膨胀项，避免给单层提示故障（如 `dt0 = 0, dt1 = 10 ns`）带来虚假 Occam 奖励，同时保持 `d10` 零双用。
3. **离散多脉冲峰值跳变混合项（`0.003 * N(0, 15^2)`）**：约 `0.22%` 延迟事例受波形多脉冲峰值跳变影响（`|w| = 2..60 ns`），在 1D/2D `gmm_2d_tof_nll` 中引入 `p_peak_flip = 0.003, sigma_peak_flip = 15.0 ns` 污染分支后，保留 100% 事例训练的同时防止尾部拖宽核心 `sig_wf`，并同步报告全样本与 **`99.8%` 单脉冲核心**（`|t_true| < 2 ns`，`2H_core_99p8` 占比 `99.36%`, `N = 100,910`）两套指标。

### 2.3 5-Fold 严格按 Run 分组 OOF 对拍总表

下表摘自 [model_comparison.tsv](stage224_study/cond_spatial_tof/model_comparison.tsv) 与 [calibration_strata.tsv](stage224_study/cond_spatial_tof/calibration_strata.tsv)（`N = 219,139` 延迟全集，外折测试集严禁参与任何归一化、早停或超参选择）：

| 模型 | 全量 RMSE `dt0/dt1/comb/d10` (ps) | 核心 `99.8%` RMSE `dt0/dt1/comb/d10` (ps) | 全量 / 核心 CRPS (ps) | PIT KS | 1D 覆盖 `50 / 68.3 / 90 / 95%` | 2D $\chi^2_2$ `68.3 / 90%` | 提示展宽 (ps) |
|---|---|---|---:|---:|---|---|---:|
| `M0a`（Point A 基线） | `560.2 / 662.0 / 410.2 / 842.9` | `292.7 / 341.6 / 208.2 / 451.8` | `193.5 / 176.9` | `0.0281` | `51.1 / 68.7 / 88.7 / 93.4%` | `69.7 / 88.9%` | `0.000` |
| `M0b`（Stage 223 F+E2） | `555.4 / 656.8 / 408.3 / 830.5` | `285.4 / 333.2 / 207.7 / 429.4` | `188.8 / 172.2` | `0.0556` | `50.1 / 68.2 / 88.5 / 92.8%` | `69.6 / 88.0%` | `0.000` |
| `M1a_prior`（`M=1` 4D 高斯） | `552.3 / 654.5 / 403.4 / 830.0` | `277.3 / 326.7 / 197.9 / 428.8` | `185.4 / 168.7` | `0.0396` | `49.7 / 68.3 / 91.1 / 95.0%` | `70.6 / 89.9%` | `0.000` |
| **`M1b_nontime_prior`**（`M=4` 4D MDN） | `552.2 / 654.4 / 402.7 / 830.0` | **`277.2 / 326.6 / 197.8 / 428.8`** | **`184.4 / 167.6`** | **`0.0165`** | **`48.0 / 65.8 / 89.6 / 95.1%`** | **`68.2 / 88.9%`** | **`0.000`** |
| **`M1b_nontime_post`**（双态卡尔曼） | `552.6 / 654.9 / 403.0 / 832.0` | `278.1 / 327.6 / 197.8 / 433.0` | `184.9 / 168.2` | `0.0171` | `47.8 / 65.6 / 89.4 / 94.9%` | `67.7 / 88.5%` | `0.000` |
| `M1b_causal_prior`（因果 Lipschitz） | `552.0 / 654.2 / 401.4 / 829.9` | `277.0 / 326.5 / 197.7 / 428.5` | `184.2 / 167.4` | `0.0160` | `48.2 / 66.1 / 89.7 / 95.1%` | `68.6 / 89.0%` | `0.000` |
| `M1b_causal_post`（因果+双态卡尔曼） | `552.4 / 654.6 / 401.7 / 831.8` | `277.9 / 327.5 / 197.7 / 432.6` | `184.7 / 168.0` | `0.0167` | `48.0 / 65.9 / 89.5 / 94.9%` | `68.2 / 88.6%` | `0.000` |
| `M2a_prior`（直接 2D TOF MDN） | `552.4 / 654.6 / 403.9 / 830.1` | `277.0 / 326.7 / 197.6 / 428.8` | `184.3 / 167.5` | `0.0062` | `50.4 / 68.0 / 89.5 / 95.0%` | `69.8 / 90.1%` | `0.000` |
| `M2b_prior`（CUDA 分布型 XGBoost） | `552.4 / 654.6 / 402.3 / 830.1` | `277.3 / 327.0 / 197.8 / 429.1` | `185.7 / 169.0` | `0.0382` | `49.3 / 67.5 / 90.8 / 94.9%` | `70.3 / 90.0%` | `0.000` |

**分层精度、符合卡尔曼锐化与 `2024 -> 2025` 几何迁移压测**：
- **双板符合子集卡尔曼锐化（`2H_coinc_absd10_lt2`, `N = 24,649`）**：`M1b_nontime_prior`（`256.9 / 296.8 / 182.0 / 417.3 ps`，CRPS `152.3 ps`，NLL `0.168`）经双态镜像 WLS 卡尔曼更新为 **`M1b_nontime_post`** 后，RMSE 锐化至 **`254.4 / 292.4 / 181.6 / 408.2 ps`**（**`dt10` 改善 `-9.0 ps`**，`dt1` 改善 `-4.4 ps`，CRPS 降至 **`150.6 ps`**，NLL 降至 `0.166`，1D `68/90/95%` 覆盖 `66.8 / 89.9 / 95.2%`）；`M1b_causal_post` 进一步达 `253.9 / 291.7 / 181.2 / 407.6 ps`（CRPS **`150.2 ps`**，NLL `0.154`）。
- **`2024 -> 2025` 零样本几何曲面迁移（`N = 20,689` 留出 2024 run 重投影至 Period 5 `2025` 曲面）**：`M1b_nontime_prior` 无需重新训练即可通过物理几何曲面替换自动适应新时期，`99.8%` 核心 RMSE 达 **`279.2 / 306.4 / 191.3 / 408.8 ps`**（`dt_comb` 较 `M0b = 201.1 ps` 改善 **`-9.9 ps`**），全量 CRPS 为 **`180.16 ps`**，优于无曲面直测模型 `M2a_prior`（`180.19 ps`）、`M0b`（`185.09 ps`）与 `M0a`（`189.95 ps`），PIT KS 达 **`0.0231`**（较 `M0b = 0.0703` 锐化 `3.0×`），1D `50/68/90/95%` 覆盖 `49.3 / 67.8 / 90.6 / 95.6%`。
- **因果单调性与提示零展宽核验**：`M1b_causal` 满足 `max_prompt_shift(dt <= 3 ns) = 0.000 ns` 且全局 `max |dT_hat/d(dt_raw)| = 0.01055 < 0.02`；真实数据 `CR-LowPz`（基线核心 $\sigma = 635.3\text{ ps}$）与 `SR-Prompt`（$576.6\text{ ps}$）的提示核心展宽严格为 **`0.000 ps`**；在 `CR-LowPz` 参考假阳性率 `2.906e-5` 处，`SR-Prompt` 假阳性率全线为 **`0.0000`**，双板 iso-B 信号效率为 `M0a = 0.8799`, `M0b = 0.8913`, `M1b_dchi2_back = 0.8863`, `M1b_dchi2_NP_Occam = 0.8715`（后者在后续 WP3 中作为正交特征与 `dt_comb_cond` 联合使用，成为 TreeSHAP 排名第三的核心特征）。

### 2.4 真实数据未盲化控制区在位 X-层析实证

在全部未盲化真实数据控制区（`region != 1`，`tomography_kin_sr_rows = 0`）中，提取到 **`7,830`** 个延迟双板事例（`CR-Geom` `6,477` + `CR-LowPz` `1,353`），实测双板时间差 $d_{10} = t_1 - t_0$ 与对面读出 WLS 几何先验及电荷不对称度 $A_Q = (Q_0 - Q_1)/(Q_0 + Q_1)$ 的响应（来源：[data_tomography.tsv](stage224_study/cond_spatial_tof/data_tomography.tsv)）：

| 真实数据控制分层（均满足 `region != 1`） | 事例数 $N$ | $\text{slope}(d_{10}\text{ vs }h_{\text{prior}})$ | 截距 (ns) | Pearson $r$ | $\text{slope}(d_{10}\text{ vs }x_{\text{trk}})$ (ps/mm) | `RMS(z10)` (`M0b` / `M1b`) |
|---|---:|---:|---:|---:|---:|---:|
| `All_Unblinded_CR_Delayed2H` | `7,830` | `1.992 ± 0.096` | `-0.029` | `0.227` | **`-5.197 ± 0.255`** | `2.047 / 2.123` |
| `CR_Geom_Delayed2H` | `6,477` | `1.981 ± 0.097` | `-0.037` | `0.246` | `-5.208 ± 0.258` | `1.988 / 2.063` |
| `CR_LowPz_Delayed2H` | `1,353` | `2.189 ± 0.405` | `+0.014` | `0.146` | `-5.122 ± 1.014` | `2.311 / 2.390` |
| `A_Q_T1_neg`（负 $A_Q$ 三分位） | `2,610` | `2.098 ± 0.156` | **`+0.306`** | `0.255` | `-5.413 ± 0.410` | `1.952 / 2.026` |
| `A_Q_T2_mid`（中 $A_Q$ 三分位） | `2,610` | `2.043 ± 0.176` | **`-0.001`** | `0.222` | `-5.420 ± 0.468` | `2.121 / 2.199` |
| `A_Q_T3_pos`（正 $A_Q$ 三分位） | `2,610` | `1.967 ± 0.161` | **`-0.389`** | `0.232` | `-5.236 ± 0.427` | `2.065 / 2.140` |
| `CR_LowPz_Prompt_Control`（提示对照） | `1,158,889` | `2.321 ± 0.005` | `+0.047` | `0.380` | `-5.842 ± 0.013` | `0.745 / 0.772` |

`A_Q` 三分位截距单调跨越 **`+0.306 -> -0.001 -> -0.389 ns`**，给出高达 **`695 ps`** 的在位水平 X-层析信号，与对面边界 WLS 光传输几何物理方向完全一致，为 WP1 4D 条件空间模型提供了直接的真实数据物理背书。

### 2.5 WP1 可视化图集（全部 6 张 PNG）

![WP1 模型 RMSE 与 CRPS OOF 对比](stage224_study/cond_spatial_tof/fig01_model_rmse_crps.png)
![WP1 PIT 均匀性与 1D/2D 覆盖率校准](stage224_study/cond_spatial_tof/fig02_pit_coverage.png)
![WP1 逐事例空间异方差与 R_leak / A_Q 依赖](stage224_study/cond_spatial_tof/fig03_spatial_heteroscedasticity_rleak_aq.png)
![WP1 真实数据 d10 镜像 WLS 卡尔曼在位 X-层析](stage224_study/cond_spatial_tof/fig04_d10_kalman_tomography_data.png)
![WP1 提示零展宽控制与 iso-B Occam ROC](stage224_study/cond_spatial_tof/fig05_prompt_occam_roc.png)
![WP1 2024 到 2025 几何曲面零样本迁移压测](stage224_study/cond_spatial_tof/fig06_period2024_to_2025_transfer.png)

*数据表链接*：[model_comparison.tsv](stage224_study/cond_spatial_tof/model_comparison.tsv)、[calibration_strata.tsv](stage224_study/cond_spatial_tof/calibration_strata.tsv)、[data_tomography.tsv](stage224_study/cond_spatial_tof/data_tomography.tsv)、[summary.json](stage224_study/cond_spatial_tof/summary.json)。

---

## 3. 议题二（WP3）：全面取消 Zone-A/Zone-B 与 `reduced_charge` 的全局 Timing + Ntuple 选择、GPU BDT/TreeSHAP 探索与 30-Bin $\nu_\mu$ 截面精度突破

WP3 挂载 WP1 导出的条件空间 TOF 推理包与 WP2 零拷贝 SoA/CUDA 引擎，在 `Tesla T4` GPU（单 CPU 核）上于 `1,541.67 s` 内顺序执行五大刚性门控（来源：[global_noredq_xsec/summary.json](stage224_study/global_noredq_xsec/summary.json)）。

### 3.1 Gate 1（合成盲化扩展与零 `reduced_charge`）与 Gate 2（`33.1×` 宽度域偏移隔离）

- **Gate 1（盲化与分时代 MIP 电荷校准）**：对保留全集 `16,619,279` 条 Data 事例通过冻结 `timing_blinding_guard.py` (`v2.0-stage219-strict`) 复核 `blinding_leaked_data = 0`，并新增合成盲化带 `syn_blind_sr_12_30 = 167`（保护 `[12, 30) pC` 与跨层混合事例，与 Vault 物理盲化的 `[30, inf) pC` 无缝衔接）及 Track 2B 外沿环带 `syn_blind_track2b_annulus = 676,558`；构造严格互斥的远场控制区 `CR-Geom-Far`（`3,814,903` 事例）。在全局零 `reduced_charge` 约束（`zero_reduced_charge_global_enforced = true`）下，利用 `CR-LowPz` 穿透缪子标定各时期 VetoNu MIP 电荷刻度（全局 Data `VN0 = 99.72 pC, VN1 = 101.24 pC`，MC `99.69 / 99.74 pC`，覆盖 `2022` `93.95 / 95.78 pC` 至 `2025` `101.08 / 103.06 pC` 的增益漂移）。
- **Gate 2（`CR-LowPz` 域偏移审计与特征隔离）**：在 `CR-LowPz`（Data `1,435,636` vs FLUKA `10,594`）上实测脉冲宽度 `w > 10 ns` 尾部 Data/FLUKA 失配高达 **`33.14×`**。对抗性 XGBoost 分类器在包含宽度与数字化脆弱特征时达到 **`Adv AUC = 0.99996`（`1.0000`）**。Gate 2 自动隔离 **9 项 Track 2A 脆弱特征**：
  - 宽度类（`33.1×` 数字化失配）：`w0`（`AUC1D=0.789, p99=77.8×`）、`w1`（`0.801, 79.1×`）、`w_max`（`0.954, 95.0×`）、`w_min`（`0.638, 62.5×`）；
  - 堆积/状态/径迹质量类：`dq_pileup_max_mip`（`AUC1D=0.988, p99=79.8×`）、`chi2_ndof_down`（`0.564`）、`max_station_spread`（`p99=5.11×`）、`n_down_extra_pulse_0p45`（`p95=0.061×`）、`vn_status_cat`（`p95=0.081×`）。
  - 隔离后，剩余 **13 项干净 Track 2A 特征**（`dt_comb_cond, dt_active_min, dchi2_NP_cond, pull_min, rf_comb_dist_min, chi2_sync_cond, q_max_mip, q_min_mip, A_Q, sigma_comb_cond, bcid_phase_min, t0_down_abs, is_2hit_glob`）的对抗 AUC 骤降至 **`0.6075`**。
  - 对 7 项 Track 2B 下游候选变量执行 `|R_trans - 1| < 0.03` 传输稳定性门控：6 项被拒（`v2_q_mip` `0.939`, `ps_q_eff_sum` `0.566`, `tim_q_match` `0.721`, `lead_chi2_ndf` `0.841`, `p0_over_pz0` `0.795`, `long_tracks` `0.238`），仅 **`v1_q_mip`**（`R_trans = 0.9947`）通过（14 特征对抗 AUC `0.6323`）。

### 3.2 Gate 3：全局单调 GPU XGBoost 与原生 TreeSHAP 特征挖掘

GENIE Kin-SR 信号中天然有 **`68.38%`** 落入双板安静区（`< 0.12 MIP`），其余活跃反散射事例（`N_sig_active = 32,316`，Track 2B(iii) 放宽盒 `34,868`）与 `90,000` 个全保留尾部的活跃本底事例构成严格按 run 互斥的 2 类分组嵌套交叉验证集（全部 6 组 GPU BDT 结果如下）：

| GPU BDT 实验组 | 单调约束 | 特征数 | OOF ROC-AUC | PR-AUC | 活跃区 `S_eff @99% / 99.9% / 99.99%` | 全 Kin-SR `S_eff @99.9%` | 单组耗时 (s) |
|---|---:|---:|---:|---:|---|---:|---:|
| `Track2A_ModelA_MC_Mono` | 是 | 13 | **`0.99887`** | `0.99914` | `99.67% / 99.10% / 75.90%` | `99.72%` | `29.67` |
| `Track2A_ModelA_MC_Uncon` | 否 | 13 | `0.99916` | `0.99933` | `99.67% / 99.13% / 77.30%` | `99.73%` | `28.65` |
| **`Track2A_ModelB_Data_Mono`** | **是** | **13** | **`0.99683`** | **`0.99724`** | **`99.03% / 62.91% / 59.65%`** | **`88.27%`** | `31.09` |
| `Track2A_ModelB_Data_Uncon` | 否 | 13 | `0.99855` | `0.99863` | `99.09% / 79.73% / 49.72%` | `93.59%` | `28.89` |
| `Track2B_ii_DirectDown_Data_Mono` | 是 | 14 | `0.99665` | `0.99704` | `99.01% / 62.89% / 44.90%` | `88.27%` | `29.93` |
| `Track2B_iii_RelaxedFid_CRFar_Mono` | 是 | 14 | `0.99759` | `0.99781` | `99.14% / 70.19% / 30.23%` | `90.57%` | `31.92` |

**原生 TreeSHAP 排序与交互作用发现**：
- 在数据驱动单调模型 `Track2A_ModelB_Data_Mono` 中，平均绝对 SHAP 值排名前六为：**`dt_comb_cond`（`2.011`, gain `0.575`, mono `+1`）**、**`dt_active_min`（`0.667`, gain `0.227`, mono `+1`）**、**`dchi2_NP_cond`（`0.418`, gain `0.093`, mono `+1`）**、**`pull_min`（`0.287`, gain `0.097`, mono `+1`）**、`q_min_mip`（`0.076`）、`q_max_mip`（`0.071`）。在 MC 模型 `ModelA_MC_Mono` 中前四名顺序完全一致（`dt_comb_cond 2.338 > dt_active_min 1.182 > dchi2_NP_cond 0.347 > pull_min 0.154`）。
- **Top 交互张量**：数据驱动 `ModelB_Data_Mono` 中最强交互为 **`dt_comb_cond × q_max_mip`（`0.0556`）**、**`dt_active_min × dchi2_NP_cond`（`0.0325`）**、**`dchi2_NP_cond × chi2_sync_cond`（`0.0224`）** 与 **`dchi2_NP_cond × q_min_mip`（`0.0208`）**；MC 模型 `ModelA_MC_Mono` 中最强交互为 **`dt_comb_cond × dchi2_NP_cond`（`0.00379`）**。这一结构直接指导了 Gate 4 连续电荷-时间轮廓与溢出抢救边界的参数化形式。

### 3.3 三大核心探测器物理发现

WP3 在连续无分区扫描与控制区闭合剖析中定位出三项具有直接物理意义的探测器效应：
1. **纯缪子 Tag-and-Probe 安静区本底（`B0_quiet_UL90 = 0.00219`）**：直接统计 `CR-LowPz` 双板低电荷事例（`q0, q1 < q_hit`）会混入 1 个重压权重 `w = 200` 的真实低 $p_z$ 中微子事例，使 `B0_quiet_UL90` 被误放大 `10^6×` 至 `2027.7` 事例。改用纯缪子对板标探（Tag 对面闪烁体板 `q >= 60 pC & |dt| < 1.5 ns`，Probe 另一板 `< q_hit`）后，在最高至 `q < 40 pC` 的全部扫描阈值下，**双板漏检数均为 `0 / 243M`（加权）/ `0 / 1.4M`（原始）**，按保守 Garwood 乘积 $\epsilon_{0,\text{UL90}} \cdot \epsilon_{1,\text{UL90}} \cdot N_{\text{SR,prompt}}$ 给出精确上限 **`B0_quiet_UL90 = 0.00219` 事例**，证明取消 Zone-A `reduced_charge` 切口在双板安静区几乎零本底泄漏。
2. **双板反散射的异步物理本质**：GENIE 中微子相互作用产生的延迟双板反散射并非共时单粒子，而是高度异步的多散射次级粒子（实测 `median |dt1 - dt0| = 7.2 ns`，`70%` 分位 `18.4 ns`，`50%` 超过 `17.5 ns`）。此前 Stage 223 施加的 `|dt1 - dt0| < 2.8 ns` 硬同步切口与 `<19.5 ns` vs `>=19.5 ns` 窗口断层直接损失了 **`+80–90`** 个 `2H` 信号事例；取消该破坏性切口并在连续延迟窗口（`tmax_2h_late = 140 ns`）采用 `k = 1..6` RF 谐波陷波后，大量高 $y_{\text{inel}}$ 强子簇射反散射被无损回收。
3. **`2H q >= 180 pC` 提示缪子峰值劫持（Peak Hijacking）vs `1H` 完全免疫**：在 `2H` 区域开放 `q >= 180 pC` 时，控制区观察事例暴增至 `CR_obs = 7,339`，即便在 `dt = 50..150 ns` 其 `q0_red` 中位数仍高达 `88.6 pC`——物理原因是滞后大能量堆积/后脉冲（`>180 pC`）幅值压倒 `~90 pC` 提示缪子主峰，劫持了 Calypso 波形寻峰时间戳；相反，`1H`（仅单板活跃，`n_act = 1`）因另一板无大电荷提示缪子，对峰值劫持 **100% 免疫**（将 `1H` 上限从 `q < 140 pC` 完全放开至 `q < inf` 仅增加 `+1` 个 CR 事例）。据此建立非对称物理保护：`2H` 保留 `q_cap_mip = 1.6` 主窗加高阈值溢出抢救（`t_ovf >= 6.0 ns`, `rf_notch_ovf = 3.0 ns`），同时将 `1H` 彻底放开至 `q < inf` 与 `WAVE_OVERFLOW`/`GFIT_FAILED` 抢救。

### 3.4 完整 9-WP 30-Bin 对拍总表、本底闭合与高 $y_{\text{inel}}$ 增益

经 Gate 4 在 **`14.92 s`** 内对 **`320`** 条候选轮廓执行 GPU 30-bin 展开（全流程含计数准备 `650.66 s`，与冻结似然最大绝对差 `3.62e-09`），冻结 6 个全局无分区工作点（详见 [frozen_global_wps.yaml](stage224_study/global_noredq_xsec/frozen_global_wps.yaml)），并与 3 个历史基准共同执行 Gate 5 全 30-bin 解卷积对拍（总耗时 `159.74 s`，`fast_vs_frozen_max_diff = 7.89e-09`，来源：[wp_master_30bin.tsv](stage224_study/global_noredq_xsec/wp_master_30bin.tsv)、[bkg_b0_to_b5_closure.tsv](stage224_study/global_noredq_xsec/bkg_b0_to_b5_closure.tsv) 与 `summary.json`）：

| 工作点（WP） | `RedQ` | `S_tot` (`eps_VN`) | `B0_UL90` | `B1` (`B_tot`) | `B_UL90` (`B_UL95`) | `G4_syst` | `CaloNu_syst` | `ZoneB_Bkg` | `Det_Sel` | `rel_stat` | **`rel_xsec_tot`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `S0`（Stage 222 基线） | 1 | `1317.74` (`88.86%`) | `0` | `0.00` (`0.00`) | `0.00` (`0.00`) | `0.499%` | `0.414%` | `0.000%` | `4.352%` | `3.178%` | `6.242%` |
| `WP_Primary`（Stage 222 主点） | 1 | `1377.34` (`92.88%`) | `0` | `0.16` (`0.16`) | `9.95` (`14.27`) | `0.486%` | `0.338%` | `0.744%` | `4.359%` | `3.130%` | `6.266%` |
| `WP_NoRedQ_BDTDistilled`（S223） | 0 | `1314.43` (`88.64%`) | `0` | `3.63` (`3.63`) | `7.18` (`10.26`) | `1.072%` | `0.076%` | `0.252%` | `4.322%` | `3.172%` | `6.270%` |
| `WP_Global_BaselineNoRedQ` | 0 | `1331.92` (`89.82%`) | `0.0022` | `0.08` (`0.08`) | `7.11` (`11.08`) | `0.808%` | `0.162%` | `0.512%` | `4.318%` | `3.153%` | **`6.234%`** |
| `WP_Global_CondTOF_LLR` | 0 | `1335.35` (`90.05%`) | `0.0022` | `0.01` (`0.01`) | `6.26` (`9.74`) | `0.767%` | `0.155%` | `0.459%` | `4.321%` | `3.153%` | **`6.229%`** |
| `WP_Global_NoWall_Overflow` | 0 | `1333.87` (`89.95%`) | `0.0022` | `0.04` (`0.04`) | `7.00` (`10.90`) | `0.690%` | `0.183%` | `0.501%` | `4.310%` | `3.153%` | **`6.218%`** |
| **`WP_Global_BDTDistilled`**（推荐主点） | **0** | **`1357.69` (`91.55%`)** | **`0.0022`** | **`4.19` (`4.19`)** | **`7.74` (`11.11`)** | **`0.621%`** | **`0.201%`** | **`0.253%`** | **`4.327%`** | **`3.145%`** | **`6.217%`** |
| **`WP_Global_MonotonicBDT`**（单调 BDT） | **0** | **`1359.70` (`91.69%`)** | **`0.0022`** | **`0.91` (`0.91`)** | **`6.99` (`10.95`)** | **`0.648%`** | **`0.193%`** | **`0.430%`** | **`4.328%`** | **`3.137%`** | **`6.218%`** |
| `WP_Global_Expanded2B`（含 `v1_q_mip`） | 0 | `1360.48` (`91.74%`) | `0.0022` | `0.91` (`0.91`) | `6.99` (`10.95`) | `0.643%` | `0.196%` | `0.430%` | `5.096%` | `3.137%` | `6.777%` |

*注*：上表所有全局工作点均满足 `B2 = B3_2h = B3_1h = B4 = B5 = 0.0`（其中 `B5_12_30_scale = 1.0011`），背景主要由 `B1_glob` 双板随机偶发项主导；`WP_Global_BDTDistilled` 的 `dCorr_u0u1 = 0.02742`、`kappa_negmirror = 40,664`、`CR_LowPz_rej = 5.01e7`、`zero_genie_UL90 = 142.25`、`Timing_Calib = 0.092%`、`Timing_Era_Offsets = 0.044%`。其核心优势来自统计误差压低（`3.145%` vs `S0 3.178%`）、`CaloNu_Geom_Emulsion` 系统误差减半（`0.201%` vs `S0 0.414%`）、`Geant4_Albedo` 较 Stage 223 压缩 **`-42.1%`**（`1.072% -> 0.621%`），以及 `ZoneB_Bkg` 仅为 `WP_Primary` 的三分之一（`0.253%` vs `0.744%`）。在 30 个微分截面区间中（[per_bin30_precision.tsv](stage224_study/global_noredq_xsec/per_bin30_precision.tsv)），`WP_Global_BDTDistilled` 在 **`30 / 30`** 个区间全部优于 `S0`（均值 `-0.410%`，14 个高 $y$ 区间均值 `-0.402%`）。

**按非弹性度 $y_{\text{inel}}$ 分层的信号效率对比**（总基准上限 `S_fid_ceiling = 1482.95`）：

| $y_{\text{inel}}$ 区间 | 基准上限 `S_ceiling` | `S0` 效率 | `WP_Primary` 效率 | Stage 223 `NoRedQ` | **`WP_Global_BDTDistilled`** | **`WP_Global_MonotonicBDT`** | vs S223 提升 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `[0.00, 0.20)` | `779.88` | `92.88%` | `95.94%` | `94.18%` | **`95.53%`** | `95.66%` | `+1.35%` |
| `[0.20, 0.40)` | `395.51` | `86.86%` | `91.54%` | `86.81%` | **`90.29%`** | `90.46%` | `+3.48%` |
| `[0.40, 0.55)` | `154.93` | `82.76%` | `88.43%` | `80.12%` | **`85.21%`** | `85.34%` | **`+5.09%`** |
| `[0.55, 0.75)` | `105.79` | `78.44%` | `84.34%` | `72.51%` | **`80.33%`** | `80.34%` | **`+7.82%`**（并反超 `S0` `+1.89%`） |
| `[0.75, 1.00)` | `46.85` | `82.52%` | `87.20%` | `76.30%` | **`82.35%`** | `82.55%` | **`+6.05%`** |

### 3.5 Track 2B 三路消融实验与诚实边界披露

为了严格检验下游探测器和运动学基准盒放宽能否带来净截面收益，WP3 开展了三路受控消融（来源：[track2b_ablation.tsv](stage224_study/global_noredq_xsec/track2b_ablation.tsv)）：

| 消融分支 | 工作点 | 运动学基准盒与控制区 | `S_tot` | `B_tot` / `B_UL90` | `R_trans` | `Det_Sel` | `rel_stat` | `rel_xsec_tot` | 结论 |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `Track2B(i)` | `WP_Global_BDTDistilled` | 名义 Kin-SR + 名义 `CR-Geom` | `1357.69` | `4.19 / 7.74` | `1.0000` | `4.327%` | `3.145%` | **`6.217%`** | **`BASELINE_HEADLINE`（净胜者）** |
| `Track2B(ii)` | `WP_Global_Expanded2B` | 名义 Kin-SR + `v1_q_mip` 下游 BDT | `1360.48` | `0.91 / 6.99` | `1.0252` | `5.096%` | `3.137%` | `6.777%` (`+0.560%`) | **`NO_NET_GAIN_AFTER_SYST`** |
| `Track2B(iii)` | `WP_Track2B_iii_RelaxedFiducial` | 放宽 Kin-SR (`r_max<98, theta<27, pz0>80`) + 互斥 `CR-Geom-Far` | `1473.27` | `2.83 / 9.05` | `1.0000` | `2.483%*` | `3.010%` | `5.139%*` (`-1.078%`) | **`IMPROVES_OVER_2A`（需注意代理系统误差口径）** |

> **诚实口径披露**：
> 1. `Track 2B(ii)` 将 `v1_q_mip` 引入 BDT 虽带来 `+2.8` 个信号事例，但 `R_trans = 1.0252` 产生的传输不确定度使 `Detector_Selection` 从 `4.327%` 膨胀至 `5.096%`，净截面精度反而恶化 `+0.560%`，证伪了在名义 Kin-SR 内直接耦合下游电荷变量的收益假设。
> 2. `Track 2B(iii)` 放宽外沿基准盒后信号统计量确凿增长 `+115.6` 事例、统计不确定度确凿由 `3.145%` 降至 **`3.010%`**（`-0.135%`），但表中的 `Detector_Selection = 2.483%` 与总精度 `5.139%` 使用的是显式 **`10% × annulus` 边界代理系统误差**，尚未经过完整的移位运动学模板（`kin_var_specs`）重构；因此 `5.139%` 不作为本阶段对外宣称的正式精度，仅作为 Stage 225 评估放宽基准盒潜力的定量依据。本阶段正式冻结主结论为 **`WP_Global_BDTDistilled`（`6.217%`）** 与 **`WP_Global_MonotonicBDT`（`6.218%`）**。

### 3.6 WP3 可视化图集（全部 7 张 PNG）

![WP3 Gate 2 CR-LowPz 宽度域偏移与对抗 AUC 隔离](stage224_study/global_noredq_xsec/fig01_gate2_domain_shift_cr_lowpz.png)
![WP3 Gate 3 全局单调 BDT TreeSHAP 排序与交互张量](stage224_study/global_noredq_xsec/fig02_treeshap_global_interactions.png)
![WP3 无分区连续 Q_raw vs dt_cond 选择轮廓](stage224_study/global_noredq_xsec/fig03_zonefree_q_vs_dt_contour.png)
![WP3 Gate 4 320 候选 GPU Pareto 前沿](stage224_study/global_noredq_xsec/fig04_pareto_stot_bul90_xsec.png)
![WP3 30-Bin 微分截面逐区间精度与高 y_inel 效率提升](stage224_study/global_noredq_xsec/fig05_30bin_precision_and_highy_gain.png)
![WP3 系统误差拆解与 Geant4_Albedo -42% 压缩](stage224_study/global_noredq_xsec/fig06_syst_breakdown_g4_compression.png)
![WP3 Track 2B 三路消融与 B0..B5 本底闭合](stage224_study/global_noredq_xsec/fig07_track2b_ablation_and_closure.png)

*数据表与冻结配置链接*：[frozen_global_wps.yaml](stage224_study/global_noredq_xsec/frozen_global_wps.yaml)、[wp_master_30bin.tsv](stage224_study/global_noredq_xsec/wp_master_30bin.tsv)、[per_bin30_precision.tsv](stage224_study/global_noredq_xsec/per_bin30_precision.tsv)、[bkg_b0_to_b5_closure.tsv](stage224_study/global_noredq_xsec/bkg_b0_to_b5_closure.tsv)、[track2b_ablation.tsv](stage224_study/global_noredq_xsec/track2b_ablation.tsv)、[summary.json](stage224_study/global_noredq_xsec/summary.json)。

---

## 4. 议题三（WP2）：严格 IEEE-754 FP64 `>100×` C++17 + CUDA `CuPy` 30-Bin 截面与批量 Pareto 引擎实测验证

### 4.1 架构设计与严格 FP64 对齐验证

WP2 通过两级架构消除 ROOT I/O 与 Python 逐工作点循环开销：
1. **独立 C++17 64B 对齐列式 SoA 打包器（[s224_fast_soa_builder.cxx](../AnalysisZipFramework/s224_fast_soa_builder.cxx)）**：使用严格 IEEE-754 编译选项 `-std=c++17 -O3 -DNDEBUG -march=x86-64-v3 -fno-math-errno -fno-trapping-math`（严禁 `-ffast-math`），零错误零警告编译；全量读取 `50,339,985` 条原始 Data 事例并经未修改 `TimingBlinding::isBlindedSRZoneB` 执行闭环盲化检查（`blinding_leaked_data = 0`），将保留后的 `data`（`16,619,279` 行，`5,293.69 MB`，`259.30 s`）、`fluka`（`285,546` 行，`90.96 MB`，`1.87 s`）、`genie`（`2,032,670` 行，`752.14 MB`，`14.91 s`）及元数据（`14.63 MB` + `847 KB` manifest）写入 64B 对齐二进制列文件（冷打包总耗时 **`276.58 s`** / **`0.0768 CPU-h`**）。
2. **单 FD 零拷贝 `np.memmap` + 原生 CUDA FP64 `CuPy` 引擎（[s224_fast_xsec_engine.py](../AnalysisZipFramework/scripts/s224_fast_xsec_engine.py)）**：每个 `.bin` 仅打开 1 个文件描述符并以 `np.frombuffer` 零拷贝切片（温加载 **`0.0603 s`**）；在 `Tesla T4` 上以严格双精度执行 `TimingBkgLikelihoodCore.hpp` 批量似然求解、全部 10 组解耦系统误差、匹配几何 `Geant4_Albedo` SVD、相关 `MC_Stat`、可辨识子空间求逆及 400-toy GLS 闭合。

**Stage 222 逐位对齐与 400-Toy GLS 闭合实测**（来源：[parity_table.tsv](stage224_study/fast_xsec_bench/parity_table.tsv) 与 [benchmark_summary.json](stage224_study/fast_xsec_bench/benchmark_summary.json)）：

| 锚点工作点 | `S_tot`（参考） | `S_rec` | `B_UL90` | `rel_yield_stat` | WP2 `rel_xsec_tot` | `optimize_freeze_t5` | **`abs_diff_vs_t5`** | `toy400_rms` vs Fisher `rel_yield_tot` | 单点耗时 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `S0` | `1317.7389` (`1317.739`) | `0.0` | `0.0` | `3.17834%` | `6.242007%` | `6.242007%` | **`0.00e+00%`** | `5.8205%` vs `5.6946%` (`+2.21%`) | `664.88` |
| `WP_Primary` | `1377.3365` (`1377.336`) | `59.5976` | `9.95093` | `3.13019%` | `6.265511%` | `6.265511%` | **`0.00e+00%`** | `5.7127%` vs `5.7203%` (**`-0.13%`**) | `4,604.69` |

- **GPU vs CPU FP64 一致性**：雅可比矩阵 $Y_{ik}$ 最大绝对差 **`1.42e-14`**，总截面协方差矩阵 $V_{\sigma,\text{tot}}$ 最大绝对差 **`2.27e-12`**，400-toy GLS 解最大绝对差 `8.88e-16`。
- **Fast CUDA vs 冻结 `timing_bkg_likelihood.py`**：最大相对误差 **`1.17e-7`**（最大绝对差 `1.61e-6`，出现在数值为 `71.0345` 的 `zero_genie_UL90` 上），全部单元测试（[test_s224_fast_xsec_engine.py](../AnalysisZipFramework/scripts/test_s224_fast_xsec_engine.py)）`100% PASS`。

### 4.2 诚实冷/温墙钟与 CPU-h 性能基准对照

下表汇总严格单 CPU 核 + 本地 `Tesla T4` 实测数据（来源：[timing_breakdown.tsv](stage224_study/fast_xsec_bench/timing_breakdown.tsv) 与 WP3 `timing_summary`）：

| 基准项目 | 实测墙钟 (s) | 实测 CPU-h | 相对 S221 `t5_t6` (`1,240 s / 4.50 h`) | 相对 S221 E2E (`15,840 s / 722.04 h`) | 相对 S223 (`3,469.4 s`) |
|---|---:|---:|---:|---:|---:|
| Stage 221 E2E 基线（含提取） | `15,840.0` | `722.04` | `0.078×` 墙钟 | `1.0×` | — |
| Stage 223 `NoRedQ` BDT | `3,469.4` | `0.9637` | `0.357×` 墙钟 | `4.57×` 墙钟 | `1.0×` |
| Stage 221 `t5_t6` 截面基线 | `1,240.0` | `4.50` | `1.0×` | `12.77×` 墙钟 | — |
| Stage 222 D（从 Vault 出发） | `73.46` | `0.02041` | `16.88×` 墙钟 | `215.6×` 墙钟 | `47.2×` |
| `S224_Cxx17_SoA_Pack_Cold`（一次性打包） | `276.58` | `0.07683` | `4.48×` 墙钟 | `57.3×` 墙钟 | — |
| `S224_Warm_mmap_Load`（零拷贝加载） | **`0.0603`** | **`1.30e-5`** | **`20,578×` 墙钟** | — | — |
| `S224_Engine_Init_Full`（引擎初始化） | `7.24` | `0.00154` | `171.3×` 墙钟 | — | — |
| `S224_10WP_EngineOnly_400Toy`（纯引擎） | `44.13` | `0.01211` | **`28.1×` 墙钟** / `371.7×` CPU-h | `359.0×` 墙钟 | `78.6×` |
| **`S224_10WP_Full30Bin_400Toy_Warm`**（温完整 10-WP） | **`63.59`** | **`0.01702`** | **`19.5×` 墙钟 / `264.4×` CPU-h** | **`249.1×` 墙钟 / `42,431×` CPU-h** | **`54.6×` 墙钟** |
| **`S224_10WP_Full30Bin_400Toy_Cold`**（冷含打包） | **`340.17`** | **`0.09385`** | **`3.65×` 墙钟 / `48.0×` CPU-h** | **`46.6×` 墙钟 / `7,694×` CPU-h** | `10.2×` 墙钟 |
| `S224_Pareto_512WP_Batch`（512-WP 批量） | `68.72` | `0.01883` | `18.0×` 墙钟（稳态 `~65 ms/WP`） | `230.5×` 墙钟 | `50.5×` |
| WP3 Gate 4 实际生产 `320` 轮廓 GPU 展开 | **`14.92`** | `~0.0041` | **`46.6 ms/WP`**（纯 GPU 展开） | — | — |
| WP3 Gate 5 实际生产 9-WP 全 30-bin 套件 | `159.74` | `~0.0444` | `7.8×` 墙钟 / **`101.4×` CPU-h** | `99.2×` 墙钟 | `21.7×` |

*注*：512-WP 批处理 `68.72 s` 包含一次性的 `35.4 s` CuPy NVRTC 编译耗时（其中 512 组 30×30 协方差求解仅耗时 `2.10 s`），缓存生效后稳态单点仅 **`~47–65 ms/WP`**。

### 4.3 WP2 可视化图集（全部 3 张 PNG）

![WP2 墙钟与 CPU-h 加速比全景对比](stage224_study/fast_xsec_bench/fig01_speedup_wall_cpuh.png)
![WP2 Stage 222 逐位对齐与 GPU/CPU FP64 残差](stage224_study/fast_xsec_bench/fig02_parity_residuals.png)
![WP2 400-Toy GLS 解卷积闭合验证](stage224_study/fast_xsec_bench/fig03_400toy_gls_closure.png)

*数据表链接*：[benchmark_summary.json](stage224_study/fast_xsec_bench/benchmark_summary.json)、[parity_table.tsv](stage224_study/fast_xsec_bench/parity_table.tsv)、[timing_breakdown.tsv](stage224_study/fast_xsec_bench/timing_breakdown.tsv)。

---

## 5. 资源消耗、执行命令、存储清理与产物清单

### 5.1 HTCondor 批处理作业资源统计（直接解析自 Condor 日志）

全部大批量提取作业均按规范在 `~/condor/nu_muAnalysis/stage224_study/` 下通过 HTCondor 单核槽（`request_cpus = 1`, `request_memory = 2500 MB`, `+JobFlavour = "microcentury"`）提交，未在交互节点运行任何多核批处理：

| 批处理阶段 / 样本 | Schedd | 集群 ID | 提交 / 成功 / 退回 | `Usr` CPU-h | `Sys` CPU-h | **`Usr+Sys` CPU-h** | 最大单作业墙钟 (s) | 累计槽墙钟 (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Wave 1 Vault 提取：`data` | `bigbird13` | `15528419` | `30 / 30 / 0` | `0.4181` | `0.0339` | **`0.4519`** | `517` | `2,243` |
| Wave 1 Vault 提取：`fluka` | `bigbird13` | `15528420` | `1 / 1 / 0` | `0.0031` | `0.0006` | **`0.0036`** | `28` | `28` |
| Wave 1 Vault 提取：`genie` | `bigbird13` | `15528421` | `2 / 2 / 0` | `0.0267` | `0.0022` | **`0.0289`** | `72` | `121` |
| Wave 1 Vault 提取：`cosmic` | `bigbird13` | `15528422` | `1 / 1 / 0` | `0.0003` | `0.0003` | **`0.0006`** | `8` | `8` |
| Wave 2 BS-HITS 主批次（55 run） | `bigbird13` | `15528557` | `143 / 141 / 2*` | `4.2539` | `0.4467` | **`4.7006`** | `1,453` | `81,637`（含救援） |
| Wave 2 BS-HITS 救援批次（2 尾分片） | `bigbird11` | `21914661` | `2 / 2 / 0` | `0.0897` | `0.0078` | **`0.0975`** | — | — |
| **HTCondor 合计** | — | 6 个集群 | **`177 / 177` 有效产出** | **`4.7918`** | **`0.4914`** | **`5.2831`** | — | `84,037` |

*注*：主批次 `15528557.53`（`run_200114_p03`）与 `15528557.80`（`run_200147_p01`）在同一慢 I/O 节点 `b9p22p2432.cern.ch` 卡滞 24 min 后被主动 `condor_rm`，随后由 `bigbird11` 集群 `21914661` 补跑完成，最终 `143 / 143` 分片全部 `return value 0`。

### 5.2 本地单核 + `Tesla T4` GPU 执行耗时与代表性命令

所有本地交互 GPU 运行严格锁定单核环境变量 `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMBA_NUM_THREADS=1`（`LCG_109_cuda` 环境）：

- **WP2 编译与基准**：
  - `g++ -std=c++17 -O3 -DNDEBUG -march=x86-64-v3 -fno-math-errno -fno-trapping-math AnalysisZipFramework/s224_fast_soa_builder.cxx ... -o build_s224/s224_fast_soa_builder`
  - `./build_s224/s224_fast_soa_builder ...`（冷打包 `276.58 s` / `0.0768 CPU-h`）
  - `python3 AnalysisZipFramework/scripts/test_s224_fast_xsec_engine.py --soa-dir /tmp/xcheng_s224_cache`（亦支持 `--synthetic-only` 合成单测；实测 `all_passed: true`）
  - `python3 AnalysisZipFramework/scripts/s224_fast_xsec_engine.py --soa-dir /tmp/xcheng_s224_cache --benchmark --out-dir workbook/stage224_study/fast_xsec_bench`（温 10-WP `63.59 s` + 512-WP Pareto `68.72 s`）
- **WP1 条件 4D 空间 TOF**：
  - `python3 AnalysisZipFramework/scripts/s224_cond_spatial_tof.py ... --out-dir workbook/stage224_study/cond_spatial_tof`（最终洁净 R2 全量运行 **`837.92 s`**；先前首轮诊断性全跑耗时 `1,957.6 s`，正是该轮物理剖析揭示了双态 `{coinc, async}` 与峰值跳变效应）
- **WP3 全局无分区 BDT 与 30-bin 截面**：
  - `python3 AnalysisZipFramework/scripts/s224_global_noredq_bdt_xsec.py ... --out-dir workbook/stage224_study/global_noredq_xsec`（最终洁净全量运行 **`1,541.67 s`**，分项：`soa_load 4.47 s`、`gate1_blinding 2.61 s`、`pillar1_gpu_inference 107.22 s`、`feature_attach 179.59 s`、`gate2_domain_shift 73.64 s`、`gate3_bdt_treeshap 253.54 s`、`gate4_pareto 701.06 s` [含 GPU 320-WP 展开 `14.92 s`]、`gate5_total 294.55 s` [含 9-WP 30-bin 套件 `159.74 s`]）

### 5.3 存储清理与系统健康实测状态（清理后直接盘面核验）

| 检查项目 | 实测路径 / 命令 | 清理后实测结果 | 状态 |
|---|---|---|---|
| Stage 224 临时 EOS 分片目录 | `ntuples/stage224_vault_tmp`, `ntuples/stage224_bshits_tmp` | 均不存在（`0 B`） | 已彻底清理 |
| 核心主线物理金库（严禁触碰） | `ntuples/run3_physics_vault_v1/` | `31,490,751,205 B` = **`29.33 GiB`**（`cosmic/data/fluka/genie` 完好） | 完好无损 |
| 本地 `/tmp` 缓存 | `/tmp/xcheng_s224_cache` 与 `/tmp/xcheng_s224*` | 已删除（`0 B`） | 已彻底清理 |
| AFS Condor 提交目录 | `~/condor/nu_muAnalysis/stage224_study/` | 已删除全部 `bundle.tar.gz` 与 `keys_*.root`，保留紧凑 `.sub`/manifests/JSON/logs，总计 **`15 MB`** | 紧凑留档 |
| 个人 EOS 配额 | `XrdSecPROTOCOL=krb5 eos root://eoshome-x.cern.ch quota` | `/eos/user/x/xcheng/` 逻辑已用 **`520.26 GB / 1.00 TB`（`52.03%`）**，物理 `1.04 TB / 2.00 TB`，文件数 `1.11 M / 5.00 M`，`vol-status: ok`, `ino-status: ok` | 健康充裕 |
| 个人 AFS 配额 | `fs lq ~` | `user.xcheng`: **`6,715,587 / 10,485,760 KB`（`64%`）** | 健康充裕 |
| HTCondor 队列状态 | `condor_q -name bigbird13.cern.ch` / `bigbird11.cern.ch` | `xcheng@cern.ch`: **`0` 活跃作业**（两台 schedd 均为 0） | 队列清零 |

---

## 6. 阶段性物理结论、未测量项与下一步计划

### 6.1 阶段性物理结论

1. **移除 `reduced_charge` 与 Zone-A/Zone-B 分区不仅可行，而且在物理精度上更优**：在连续无分区选择框架下，借助逐事例条件 4D 空间 TOF、纯缪子标探 `B0_quiet_UL90 = 0.0022` 确认安静区零泄漏、解除异步 `2H` 反散射同步切口与窗口断层，以及区分 `2H` 峰值劫持与 `1H` 免疫性，`WP_Global_BDTDistilled`（`6.217%`）与 `WP_Global_MonotonicBDT`（`6.218%`）在**完全零 `reduced_charge`** 下同时超越 `S0`（`6.242%`）、`WP_Primary`（`6.266%`）与 Stage 223（`6.270%`），且在全部 `30 / 30` 个微分截面区间全面优于 `S0`，高 $y_{\text{inel}}$ 区间效率较 Stage 223 提升 `+5.1%..+7.8%`，`Geant4_Albedo` 系统误差大幅压缩 `-42.1%`。
2. **条件空间概率分布 + 几何物理曲面具备真实数据可观测性与跨时期泛化优势**：在未盲化真实数据控制区中直接观测到 `695 ps` 的对面 WLS 电荷不对称度 $A_Q$ X-层析信号，证明空间不确定度建模并非 MC 过拟合；在 `2024 -> 2025` 零样本几何曲面迁移测试中，基于显式物理曲面的 `M1b_nontime_prior`（CRPS `180.16 ps`）优于端到端直测时间模型 `M2a_prior` 与静态基线 `M0b`，并保持 `0.000 ps` 提示核心展宽。
3. **计算基础设施跨越两个数量级门槛**：严格 IEEE-754 FP64 C++17 SoA + CUDA `CuPy` 引擎以 `0.00e+00%` 历史逐位对齐实现 `249.1×` 温墙钟与 `42,431×` 温 CPU-h 加速（相对 Stage 221 E2E），使 300+ 维全局 Pareto 截面直接优化从“数天批处理”变为“15 秒级交互闭环”。
4. **下游特征耦合与基准盒放宽的清晰边界**：Track 2B 消融表明在名义 Kin-SR 内直接加入下游电荷变量（`v1_q_mip`）会因 `R_trans` 传输系统误差导致净精度恶化（`6.777%`）；而外沿放宽基准盒（`Track 2B(iii)`）带来确凿的 `+115.6` 事例统计增益（统计误差 `3.145% -> 3.010%`），值得在下一阶段补齐完整移位运动学系统误差后做最终裁决。

### 6.2 明确标注的未测量项（Unmeasured Items）

- **真实 Data `SR-ZoneB` 盲盒结果与最终解盲 $\nu_\mu$ 截面中心值**：**未测量**（严格遵守盲化契约，`blinding_leaked_data = 0`，`[12, 30)` 合成盲化带与 `[30, inf)` 物理盲盒及 Track 2B(iii) 外沿环带均保持锁定）。
- **Track 2B(iii) 放宽几何基准盒的完整移位运动学系统误差（`kin_var_specs`）**：**未测量**（本阶段 `5.139%` 仅基于 `10% × annulus` 代理系统误差评估，不作为正式总不确定度）。
- **真实 2025/2026 GENIE HITS MC 样本的条件 TOF 实测迁移**：**未测量**（当前 `run3_timing_manifest.json` 无 `run >= 200200` 的 HITS 样本，本阶段以留出 2024 run 重投影至 Period 5 `2025` 几何曲面完成等效压测）。
- **主线 C++ `ConsumerT4T5T6.cxx` 与冻结 YAML 配置的集成构建与全量 Run 3 回归**：**未测量**（本阶段严守全部 12 项冻结文件 `0-diff`）。

### 6.3 下一步计划（Stage 225）

| 序号 | 具体任务 | 所需输入 | 定量验收标准 |
|---|---|---|---|
| 1 | **冻结主线整合与解盲前预演评审（Pre-Unblinding Review）**：将 `WP_Global_BDTDistilled`（[frozen_global_wps.yaml](stage224_study/global_noredq_xsec/frozen_global_wps.yaml)）与 WP1 轻量级推理表/接口纳入独立候选配置分支，补齐全部控制区（`CR-Geom`, `CR-LowPz`, `CR-EdgeVN`, `NonColl`）逐 run/逐时期稳定性与拉普拉斯残差检查。 | `ntuples/run3_physics_vault_v1/`、`frozen_global_wps.yaml`、WP1 生产参数 | 全部控制区 Data/预测闭合 $\chi^2/\text{ndf} < 1.5$；仍满足 `blinding_leaked_data = 0`；30-bin `rel_xsec_tot` 复现 `6.217% ± 0.005%`。 |
| 2 | **Track 2B(iii) 放宽外沿基准盒完整移位运动学系统误差评估**：通过 HTCondor 补跑外沿环带（`r_max < 98, theta < 27, pz0 > 80`）的完整 `kin_var_specs` 移位模板，替代 `10% × annulus` 代理误差，确认放宽基准盒是否带来真实净截面收益。 | `ntuples/run3_physics_vault_v1/` 与径迹/对准移位 MC 样本 | 输出完整 10 组解耦系统误差表（非代理口径）；仅当净 `rel_xsec_tot < 6.15%` 且 `CR-Geom-Far` 各时代闭合通过时纳入候选。 |
| 3 | **2025/2026 GENIE HITS MC 条件 TOF 实地校验**：在 `2025+` HITS MC 生产到位后，直接评估已冻结 `M1b_nontime_prior/post` 模型在真实 `2025/2026` 几何与数字化条件下的 OOF CRPS、PIT 与覆盖率。 | 2025/2026 GENIE HITS 文件与校准曲面 | 核心 `dt_comb` RMSE `< 200 ps`、PIT KS `< 0.03`、1D 90/95% 覆盖偏差 `< 2%`、提示展宽 `0.000 ps`。 |
| 4 | **内部盲审通过后的解盲执行脚本冻结**：利用 WP2 严格 FP64 引擎准备一键化、可复现的解盲执行与产物校验流程，在获得正式解盲批准后开展 Run 3 $\nu_\mu$ 30-bin 微分截面最终测量。 | 评审批准的冻结配置与只读 Vault | 单次温运行 `< 90 s` 完成解盲提取、30-bin 展开、400-toy GLS 闭合与全套发表级图表输出。 |
