# Stage 225 阶段报告：全几何联合选择 BDT、多类别同时轮廓似然与 7-Class 矩形展开的零 `reduced_charge` $\nu_\mu$ 截面突破

- **日期**：2026-12-13
- **阶段编号**：Stage 225
- **研究主题**：在严格维持全部 12 项冻结契约 `0-diff`、全局零 `reduced_charge`（`zero_reduced_charge_global_enforced = True`）与四层盲化防火墙零泄漏（`blinding_leaked_data = 0`）的前提下，围绕三大支柱协同突破 FASER 全 Run 3（$335.92\ \mathrm{fb}^{-1}$）$\nu_\mu$ 带电流（CC）截面的三大根本瓶颈——`Detector_Selection`（`4.33%`，占总方差 `48.4%`）、Station-3 磁偏转外扩悬崖（`r_max ∈ [95, 135) mm` 损失 `+29.2%` 信号）以及 30-bin 正方展开统计放大壁垒（`1.74×` 放大、均值 `31.6%`）：
  1. **WP1（全几何 Vault 提取、64B 列式 SoA 缓存与八象限对准层析）**：在 `Run3PhysicsVault`（`29.33 GiB`，免触碰 `30.8 TB` 原始 `PHYS`）上通过 34 个 HTCondor 作业完成全几何宽包络提取与 8 象限 IFT/VetoNu 对准层析、Station-3 Halbach 数据/FLUKA 闭合、SCT $N_8/N_9$ 单层效率审计及 `2025/p0013` 坏预簇射恢复评估；
  2. **WP2（`MultiCatXsecEngine` 多类别矩形展开引擎）**：严格 IEEE-754 FP64 的 `M_reco × 30`（最高 `640` 维）CUDA `CuPy` 引擎、精确 Rank-30 Woodbury `MC_Stat` 吸收、乘性 Cash-Poisson + 闭式 Barlow–Beeston Lite、非均匀 $\ln E$ `15 × 30` Tikhonov 曲率正则与 9 模型诚实偏置协方差 $V_{\text{bias}}(\tau)$、四大防乐观护栏 S1–S4 及可微移位边界 GPU `INFERNO`；
  3. **WP3（五门全几何联合 BDT、均匀先验 7-Class 展开与双模型截面总验证）**：四层包络盲化门、`CR-LowPz` 域漂移隔离、三分类联合 BDT（`Model 1A` vs `Model 1B`）+ TreeSHAP 一阶与成对交互物理挖掘、14 维 Vault 原生均匀先验 7-Class 矩形展开，以及 Model I（保守径向膨胀）与 Model II（数据驱动刚体平移）双轨完整验证。
- **相关代码与产物索引**：
  - [s225_vault_fullgeom_extractor.cxx](../AnalysisZipFramework/s225_vault_fullgeom_extractor.cxx)（`2,358` 行）
  - [s225_fast_soa_builder.cxx](../AnalysisZipFramework/s225_fast_soa_builder.cxx)（`1,430` 行）
  - [submit_s225_vault_condor.py](../AnalysisZipFramework/scripts/submit_s225_vault_condor.py)（`517` 行）
  - [s225_alignment_tomography.py](../AnalysisZipFramework/scripts/s225_alignment_tomography.py)（`1,681` 行）
  - [s225_multicat_xsec_engine.py](../AnalysisZipFramework/scripts/s225_multicat_xsec_engine.py)（`4,651` 行）
  - [test_s225_multicat_xsec_engine.py](../AnalysisZipFramework/scripts/test_s225_multicat_xsec_engine.py)（`1,048` 行）
  - [s225_joint_selection_bdt_xsec.py](../AnalysisZipFramework/scripts/s225_joint_selection_bdt_xsec.py)（`5,351` 行）
  - [.gitignore](../.gitignore)（`+12 / -0` 行）
  - 产物目录：`workbook/stage225_study/` 下 [alignment_tomo/summary.json](stage225_study/alignment_tomo/summary.json)、[multicat_engine/benchmark_summary.json](stage225_study/multicat_engine/benchmark_summary.json)、[joint_bdt_xsec/summary.json](stage225_study/joint_bdt_xsec/summary.json)、[frozen_s225_wps.yaml](stage225_study/joint_bdt_xsec/frozen_s225_wps.yaml) 及 15 张 300 dpi 图表与 11 份结构化 TSV 数据表（共 **30** 个产物文件：15 PNG + 3 JSON + 11 TSV + 1 YAML）。

---

## 0. 核心成果摘要（Headline Results）

1. **旗舰工作点 `WP_S225_RectUnfold_BB` 在保守 PRD Model I 下首次打破 `5%` 包含截面精度壁垒，同时将 30-Bin 微分精度均值相对压缩 `-27.8%`**：
   - 保持严格全局零 `reduced_charge`、零代理系统误差（全部分类边界均在精确移位运动学视图上重算）及全部四大防乐观护栏 S1–S4（含保守 `38.45%` Station-3 Halbach 不确定度）后，490 维矩形展开旗舰工作点 **`WP_S225_RectUnfold_BB`** 实现：
     - **信号产额**：$S_{\text{tot}} = \mathbf{1{,}839.06}$ 事例，较传统 `S0`（`1,317.74`）提升 **`+521.32` 事例（`+39.56%`）**，较 Stage 222 `WP_Primary`（`1,377.34`）提升 **`+461.72`（`+33.52%`）**，较 Stage 224 `WP_Global_BDTDistilled`（`1,357.46`）提升 **`+481.60`（`+35.48%`）**；包含统计不确定度从 `3.178%` 压低至 **`2.566%`**。
     - **包含总相对截面不确定度**：**Model I（保守径向膨胀）= `4.975%`**（历史首次突破 `< 5.0%`！较 `S0 = 6.242%` 净降 **`-1.267%` 绝对 / `-20.3%` 相对**，较 Stage 224 `6.217%` 净降 **`-1.242%`**，较 Stage 225 同口径不相交 `CR-Geom-Far` 下 `WP_Global_BDTDistilled = 6.397%` 净降 **`-1.422%`**）；**Model II（数据驱动刚体平移）= `4.782%`**（较 `S0 M2 = 5.358%` 净降 **`-0.576%`**）。
     - **30-Bin 无正则化（Unbiased Primary）总不确定度均值**：**Model I = `22.845%`**（中位数 `22.538%`），较 `S0 = 31.625%` 净降 **`-8.780%` 绝对（`-27.76%` 相对）**，在 **`30 / 30`** 全部二维 $(y_\nu, q/E_\nu)$ 区间实现无例外改善（单区间最大改善 `-16.760%`）；Model II = **`22.754%`**（`-27.58%` 相对）；响应矩阵条件数 $\mathrm{cond}(M)$ 由 `3.020`（`S0`）骤降至 **`2.425`**。
     - **30-Bin 诚实 Tikhonov 曲率正则总不确定度均值**（含 9 模型显式 $V_{\text{bias}}(\tau^*)$，固定 $\tau^* = 1.7318$）：**Model I = `17.186%`**（中位数 `14.566%`），**Model II = `17.054%`**（中位数 `14.163%`），较 `S0` 无正则 `31.625%` 改善 **`-14.44%` 绝对**。
2. **揭示单分类 BDT 切口失效机理，实证 TreeSHAP 物理指导的多类别同时剖析与 7-Class 矩形展开优势**：
   - 单分类硬切 `WP_S225_3ClassBDT_Cut`（$M_{\text{reco}} = 30$，$p_{\text{sig}} \ge 0.35$）虽获取 `1,840.71` 事例，但将高本底外沿与核心区域混于同一箱中导致 `B_UL90` 飙升至 `148.76`（`B1` 主导）、`Detector_Selection` 反升至 `4.795%`，最终包含精度反而恶化至 **`6.590%`（Model I）**。
   - 与之相反，将 3-Class TreeSHAP 挖掘出的物理轴（`r_tgt_adaptive × r_vn`、`dt_comb_cond × q_mip`、`u_DIS`、`r_max` 偶极外扩）拆解为正交多类别同时剖析（`Geo4 -> +Quiet/Delayed -> +Era S3 -> +Charge 3-/3+`），并在 14 维 Vault 原生均匀先验 7-Class 分类器（**零 `Calo_E_EM`、跨 G4 模型不变性 `71.91% / 71.89%`**）上展开 `H0 Crisp (83.47%) / H1 Dispersive (60.19%)` 双锐度层，最终将 `Detector_Selection` 从 `4.352%` 压低至 **`2.759%`（M1）/ `2.366%`（M2）**、`Forward_Flux` 从 `1.254%` 压低至 **`0.484%`**、`Geant4_Albedo` 从 `0.499%` 压低至 **`0.425%`**。
3. **WP1 全 Run 3 数据驱动几何/径迹/升级桥接在位层析**：
   - IFT 八象限谐波拟合在全部 7 个 Run 3 时期（`2022–2026`）稳定收敛（全局 `8/8` 象限 $\chi^2/\mathrm{ndof} = 1.46$，$dx = -0.072 \pm 0.162\ \mathrm{mm}$，$dy = -0.076 \pm 0.181\ \mathrm{mm}$，$\Delta R_{\text{scale}} = -0.328 \pm 0.122\ \mathrm{mm}$），确立 Model II 刚体先验 $\sigma_{dx/dy}^{\text{IFT}} = 1.000\ \mathrm{mm}, \sigma_{dR}^{\text{IFT}} = 0.886\ \mathrm{mm}$。
   - 首次通过 Timing 上下闪烁体分割线测得 Data vs FLUKA 的 Station-1 垂向束流偏移 $\Delta y_{\text{St1}} = \mathbf{+17.14 \pm 0.56\ \mathrm{mm}}$（磁偏转杠杆臂 `y_ps0 - y_ift` 闭合 `+6.17% ± 5.30%`，`1.16σ`），从物理上合理解释了 Station-3 Halbach `r_max ∈ [95, 125) mm` 中 $\mu^-$（双比 `1.3845`）与 $\mu^+$（双比 `0.7616`）的电荷反号不对称；在严格保守原则下仍将最大绝对非闭合量 **`sigma_st3_halbach_rel = 38.45%`** 全额纳入护栏 S2。
   - SCT $N_8/N_9$ 单层命中效率审计证实全局 $\epsilon_{\text{hit}}^{\text{Data}} = 98.891\%$ vs $\epsilon_{\text{hit}}^{\text{FLUKA}} = 99.100\%$（推算径迹效率差 **`-0.0050%`**，Station-3 外扩环 `[95, 125) mm` 全部 `-0.004%`，零径迹悬崖）；`2025/p0013` 坏预簇射恢复证实 `PS_eff` 修复可带来 **`+12.10%`** 绝对效率恢复（`71.44% -> 83.54%`）。
4. **严格稳健性闭合、电弱截面比、Stage 226 门控与 `>100×` 性能验证**：
   - **6/6 模型外伪数据闭合全部 PASS**（所有 `|pull| < 0.50 σ`）：旗舰 `WP_S225_RectUnfold_BB` 在 Case A（`FTF_BIC + SIBYLL + B_nf+15% + IFT 2 mm`）pull = **`-0.0995 σ`**，Case B（`FTFP_INCLXX + QGSJET + B_nf-15% + Halbach+1.5%`）pull = **`+0.4624 σ`**；400-toy 乘性 Cash-Poisson + BB-Lite 在 Tesla T4 上 **`316.71 ms`** 内 `400/400` 全部收敛。
   - **电弱截面比 $\sigma(\bar{\nu}_\mu)/\sigma(\nu_\mu)$**：`100–300 GeV` 总误差从 `S0` 的 `24.45%` 降至 **`16.59%`**，`300–1000 GeV` 从 `11.51%` 降至 **`9.24%`**，`100–1000 GeV` 合并比（`0.3079`）从 `10.09%` 降至 **`7.46%`**（系统误差抵消高达 **`93.19%`**）。
   - **Stage 226 Go/No-Go MC 门控**：评估重扫 `30.8 TB` 原始 `PHYS` 以引入低 $p_z$/`ndof`（`-0.069%`）与 `F7 Calo_E_EM`（`-0.235%`）的合并收益仅 **`-0.304%`**（远未达到 `-2.5%` 门槛），明确判决 **`SKIP_RAW_PHYS_SCAN`**。
   - **性能与算力验证**：34 作业 Condor 提取总墙钟 `12m24s`（`0.7176 CPU-h`）；Woodbury Rank-30 求解 `3.69–7.38 ms`（在 $M_{\text{reco}} = 490$ 处相对显式特征分解加速 **`20.57×`**，精度 `1.11e-16`）；WP3 完整五门流水线（含 24 次双模型 WP 评估与 500 步 CUDA `INFERNO`）总耗时 **`1,539.72 s`（`25m40s`）**，相较 Stage 221 端到端基线实现 **`1,688.2×` CPU-h 加速**（Gate 5 24-WP 套件 **`6,202.2×` CPU-h 加速**，单 WP 相对 Stage 221 稳定保持 `>100×` 提速）。

---

## 1. 阶段目标

Stage 224 已通过逐事例条件 4D 空间 TOF 与零 `reduced_charge` 全局无分区选择基本解决了时间反散射与 Zone-B 本底系统误差（`Timing_Calib + Era_Offsets + ZoneB_Bkg` 合计仅占总方差 `0.2%`），将 30-bin 包含相对截面不确定度推进至 `6.217%`。然而，对 Stage 222–224 完整 66 维讨厌参数（nuisance）协方差矩阵与预 VetoNu 切流进行逐项 X 光解剖后，暴露出继续压低包含与 30-bin 微分误差的三道结构性壁垒：

1. **壁垒一（`Detector_Selection` 独占近半总方差）**：`Detector_Selection = 4.327%` 占总方差 `48.4%`，其中仅 4 条硬几何边界（`Track_RIFT_3mm = 3.217%`、`Track_Rmax_1mm = 1.394%`、`Track_Theta_1mrad = 1.302%`、`Track_RVetoNu_5mm = 0.926%`）方和即达 `3.860%`（占 `Detector_Selection` 方差 `78.4%`、实验总方差 `38.5%`）。其深层成因有二：（a）单类别边界外紧贴非基准区 $\nu_\mu$ CC 墙 $B_{\text{nf}}$（`truth_r >= 100 mm`），径向移位直接横扫大量非基准区事例进出单一信号箱；（b）传统保守 PRD 处方（Model I）采用各向同性径向膨胀（$\Delta A/A = \pm 6.3\%$），放大倍数较真实刚体平移高出 `~5×`，且此前缺乏全 Run 3 真实数据驱动的 8 象限对准层析标定。
2. **壁垒二（Station-3 磁偏转外扩截断与统计瓶颈）**：统计误差（`3.145%`，占总方差 `25.6%`）与低能区稀疏受限于名义硬切 `lead_r_max < 95 mm`——GENIE V7 逐项 N-1 扫描发现仅放宽 `r_max` 至 `135 mm` 即可挽回 `+433.2` 个真实基准信号事例（`+29.2%`，且低能 $\nu_\mu$ `100–300 GeV` 区间暴涨 `+37.8%`），而 `z_atMaxRadius` 中位数 `2,457.4 mm` 证实这些事例均因磁铁 3 后偏转外扩（dipole flare）触发 `r_max >= 95 mm`，并非上游几何越界。但在放宽 `r_max` 之前，必须首先用真实数据对 Station-3 Halbach 磁体孔径边缘与 SCT 外沿径迹效率完成严格在位闭环验证。
3. **壁垒三（30-Bin 正方展开迁移放大壁垒）**：名义 `30 × 30` 响应矩阵使用恒定非弹性度近似 $E_{\text{est}} = p_0 / 0.8$，在 30 个二维区间上引起 `1.743×` 平均统计误差放大（`mean30_tot = 31.63%`，$\mathrm{cond}(M) = 3.02$），其中 **`83.7%`** 的非对角迁移源于同一快度区间内因未区分强子簇射非弹性度 $y_{\text{inel}}$ 而发生的 $q/E$ 跨箱。传统 MSE 能量回归会引入向先验均值收缩的偏置，而采用**均匀先验 7-Class 概率分类器 + 高/低锐度（`H0/H1`）超定矩形响应矩阵（$M_{\text{reco}} \gg 30$）**则可在不依赖回归收缩、完全使用 Vault 原生特征的前提下压低条件数并打破 $(E_\mu, y_{\text{inel}})$ 简并。

据此，Stage 225 设定六项量化目标：
- **目标 1（零漏盲、零 `reduced_charge`、零原始 `PHYS` 重扫）**：100% 依托现成 `Run3PhysicsVault`（`29.33 GiB`），构建覆盖扩张包络 $E_{\max}$ 的四层盲化防火墙（`blinding_leaked_data == 0`、`overlap(CR-Geom-Far, E_max) == 0`）并强制全局禁用 `reduced_charge`。
- **目标 2（数据驱动对准与外扩安全标定）**：完成 WP1 全 Run 3 8 象限 IFT/VetoNu 层析、Station-3 Halbach 数据/FLUKA 闭合、SCT $N_8/N_9$ 效率审计与 `2025/p0013` 坏预簇射修复量化，为 Model II 刚体模型与护栏 S2 提供实测先验。
- **目标 3（突破 `< 5.0%` 包含截面精度与 `> 25%` 30-Bin 相对改善）**：通过 WP2 `MultiCatXsecEngine`（精确移位边界、Rank-30 Woodbury、乘性 Cash-Poisson+BB-Lite、S1–S4、GPU `INFERNO`）与 WP3 五门联合 BDT + 均匀先验 7-Class 矩形展开，在**Model I 保守处方与 Model II 数据驱动处方**下同时评估并验证 `< 5.0%` 包含精度与大幅 30-bin 改善。
- **目标 4（诚实稳健性闭合）**：在真实 Vault V7 模型外组合（`FTF_BIC + SIBYLL` 与 `FTFP_INCLXX + QGSJET` 叠加非基准缩放与几何/Halbach 偏移）下实现 100% 伪数据闭合（`|pull| < 1.0 σ`），并在 400-toy 乘性 Cash-Poisson + BB-Lite 中验证低计数覆盖率。
- **目标 5（高杠杆电弱物理与 Stage 226 决策）**：提取全相关电弱比 $\sigma(\bar{\nu}_\mu)/\sigma(\nu_\mu)$ 并执行 Stage 226 Go/No-Go MC 门控（评估是否值得重扫 `30.8 TB` 原始 `PHYS`）。
- **目标 6（`>100×` 工程效率与全链路独立代码审计）**：维持严格 IEEE-754 FP64、单核交互式 CPU + 本地 GPU / 批量 HTCondor 规范，并在每次编译与执行前通过独立只读 `Neon XHigh` 源码审计。

---

## 2. 工作内容与方法架构

### 2.1 代码改动清单与 12 项冻结契约 `0-diff` 核验

Stage 225 所有新增分析与引擎实现均与历史阶段完全解耦，仅在 `.gitignore` 中追加 Stage 225 临时目录与二进制产物规则（保留 `.png`），未修改任何已有框架源码、配置或历史阶段脚本：

| 文件路径 | 状态 | 精确行数 / 改动 | 职责 |
|---|---|---:|---|
| [s225_vault_fullgeom_extractor.cxx](../AnalysisZipFramework/s225_vault_fullgeom_extractor.cxx) | 新增 | `2,358` 行 | WP1 全几何 Vault 提取器（含四层盲化门、伴随 `sum_w2` 直方图、8 象限/Halbach/Timing 分割线/SCT/$2025$ 桥接层析） |
| [s225_fast_soa_builder.cxx](../AnalysisZipFramework/s225_fast_soa_builder.cxx) | 新增 | `1,430` 行 | WP1 独立 C++17 64B 对齐列式 SoA 打包器（`schema_version = 22501`，全量原始 Data 闭环盲化熔断与 `tomo_*` 元数据打包） |
| [submit_s225_vault_condor.py](../AnalysisZipFramework/scripts/submit_s225_vault_condor.py) | 新增 | `517` 行 | WP1 34 作业 HTCondor 提交与单核安全合并/审计脚本（`~/condor/nu_muAnalysis/stage225_study/vault_extract/`） |
| [s225_alignment_tomography.py](../AnalysisZipFramework/scripts/s225_alignment_tomography.py) | 新增 | `1,681` 行 | WP1 八象限谐波拟合、Timing 分割线、磁偏转杠杆臂、Station-3 Halbach、SCT $N_8/N_9$ 与 `2025/p0013` 审计 |
| [s225_multicat_xsec_engine.py](../AnalysisZipFramework/scripts/s225_multicat_xsec_engine.py) | 新增 | `4,651` 行 | WP2 `MultiCatXsecEngine`（Rank-30 Woodbury、乘性 Cash-Poisson+BB-Lite、15×30 Tikhonov + 9 模型 $V_{\text{bias}}$、S1–S4、GPU `INFERNO`） |
| [test_s225_multicat_xsec_engine.py](../AnalysisZipFramework/scripts/test_s225_multicat_xsec_engine.py) | 新增 | `1,048` 行 | WP2 8 项单元测试（合成与真实 SoA 逐位对齐、40% Halbach 压力测试、Woodbury 扩展基准与 3 张基准图） |
| [s225_joint_selection_bdt_xsec.py](../AnalysisZipFramework/scripts/s225_joint_selection_bdt_xsec.py) | 新增 | `5,351` 行 | WP3 五门全几何联合 BDT/TreeSHAP、均匀先验 7-Class 展开、GPU `INFERNO` 冻结、双模型套件、伪数据闭合、电弱比与 Stage 226 门控 |
| [.gitignore](../.gitignore) | 修改 | `+12 / -0` 行 | 忽略 `build_s225/`、`ntuples/stage225_*_tmp/` 及 Stage 225 二进制中间文件，保留 `.png` |

**全部 12 项冻结路径 `git diff` 实测核验（严格 `0` 行改动）**：
`AnalysisZipFramework/include/TimingBlindingGuard.h`、`AnalysisZipFramework/scripts/timing_blinding_guard.py`、`AnalysisZipFramework/scripts/timing_bkg_likelihood.py`、全部 5 份 `AnalysisZipFramework/config/cuts_timing*.yaml`、`AnalysisZipFramework/t3_genie_hits_scanner.cxx`、`AnalysisZipFramework/source/TimingCalibration.cxx`、`AnalysisZipFramework/source/ConsumerT4T5T6.cxx` 及 `AnalysisZipFramework/config/timing_calib/` —— 实测 `git diff -- <12 frozen paths> | wc -l` 返回 **`0`**。

### 2.2 三大工作包方法架构

1. **WP1（全几何 Vault 提取、SoA 缓存与八象限对准层析）**：
   - 在 `Run3PhysicsVault`（327 个 ROOT 文件，共 `29.33 GiB`）上按 Data 30 分片 + FLUKA 1 分片 + GENIE 2 分片 + Cosmic 1 分片 = **34 个 HTCondor 作业**并行提取扩展全几何观测量（`126` 基础列 / `148` GENIE 列），对称截断 Data 与 FLUKA 2-hit 提示层析至 `r_max < 135 mm && r_ift < 135 mm` 并记录精确伴随 `sum_w2` 直方图以消除 `V4` 预标定权重（`w = 100/500`）与 `V3`（`w = 1`）混合方差畸变。
   - 对 8 方位角象限 $\phi_m$ 上的径向边界 $R_{\text{edge}}(\phi_m)$ 执行 5 谐波加权最小二乘分解：
     $$R_{\text{edge}}(\phi) = R_0 + \Delta R_{\text{scale}} + \Delta x \cos\phi + \Delta y \sin\phi + q_{2c}\cos 2\phi + q_{2s}\sin 2\phi$$
     结合逐时期 FLUKA 参考回退（原生时期 $\to$ `mc24_2024_pre_post` $\to$ `fluka_global`）及保守下界（IFT `>= 1.0 mm`、VetoNu `>= 1.5 / 0.5 mm`、Halbach `>= 2.5%`），输出 Model II 对准协方差与护栏 S2 实测值。
   - 利用无偏 `V5` 低动量区（`25 <= pz0 < 100 GeV`，未施加 Vault `passDownScint` 预切）独立标定 `2025/p0013` 坏预簇射期的名义拟合与 `PS_eff` 修复效率。

2. **WP2（`MultiCatXsecEngine` 严格 FP64 多类别矩形展开引擎）**：
   - **双模型精确移位运动学视图（零代理）**：Model I（14 视图）严格遵循 PRD 保守径向膨胀（`r_ift ± 3 mm` 通过几何杠杆臂 `0.9313` 传播至 `V1` 与 `r_tgt`，`r_vn ± 5 mm` 传播至 `r_tgt`）；Model II（22 视图）替换为 WP1 实测 6 个正交刚体/尺度平移（`ift_dx/dy/dR`, `vn_dx/dy/dR`）；两者均完整包含 `r_max/r_trig ± 1 mm`、`theta ± 1 mrad -> u_DIS`、`scint ± 20%`、动量错位 `misalign`、`LOS ± 1 mm` 及时间移位，并满足严格的分类边界守恒不变式。
   - **Rank-30 Woodbury `MC_Stat` 吸收**：由于单个真实箱 $k \in \{0,\dots,29\}$ 跨多类别重建箱共享二项 MC 统计起伏，完整 $M_{\text{reco}} \times M_{\text{reco}}$ 有效协方差写成 $V_{\text{eff}} = D + U U^T$（$D = \mathrm{diag}(\nu + d_{\text{MC}})$，$U \in \mathbb{R}^{M_{\text{reco}} \times 30}$），通过 Woodbury 恒等式将求逆复杂度由 $O(M_{\text{reco}}^3)$ 降至 $O(30^2 M_{\text{reco}})$，在 $M_{\text{reco}} = 490$ 处达到 `1.11e-16` 逐位精度与 **`20.57×`** 加速。
   - **乘性 Cash-Poisson + 闭式 Barlow–Beeston Lite**：针对 `38.45%` Halbach 等大相对讨厌参数在低计数矩形箱下线性参数化易触发 $\nu \le 0$ 的问题，采用乘性响应 $\nu_i(\boldsymbol{\mu}, \boldsymbol{\theta}) = \left(\sum_k \mu_k Y_{ik} + B_i\right)\exp\!\left(\mathrm{clip}((J_n\boldsymbol{\theta})_i/\nu_{0,i}, -6, 6)\right)$ 配合精确链式法则雅可比与无消减二次公式求解每箱闭式 MC 缩放因子 $\gamma_i^* \ge 10^{-4}$，在 Asimov 点与 Woodbury Fisher 保持 `0.0` 逐位一致且全域严格正定。
   - **非均匀 $\ln E$ `15 × 30` Tikhonov 正则化与 9 模型 $V_{\text{bias}}(\tau)$**：在 5 个快度切片内分别沿非均匀 $\ln E$ 节点构造二阶有限差分曲率算子 $L_2 \in \mathbb{R}^{15 \times 30}$（对常数与线性 $\ln E$ 倾斜零惩罚，零空间精度 `8.88e-16`），以 9 组真实前向通量/G4 物理列表偏差 $\Delta\boldsymbol{\mu}^{(m)}$ 显式计算正则化偏置协方差 $V_{\text{bias}}(\tau) = \max_m (\mathbf{b}^{(m)}\mathbf{b}^{(m)T})$ 并在报告中始终同步给出无正则化主结果（$\tau = 0$）与诚实正则结果（$\tau^*$）。
   - **四大防乐观护栏 S1–S4**：**S1** 自由浮动非基准区 $\pm 20\%\ B_{\text{nf}}$ 与其他中微子 $\pm 30\%\ B_{\text{ot}}$；**S2** 对全部 `r_max >= 98 mm` 事例（含 Cat 2a 全部及外环）施加跨类别去相关的实测 `St3_Halbach_Aperture = 38.45%`；**S3** 时期切分（`2022–2024` vs `2025–2026`）时引入 `1.00%` 非相关时期亮度 + `1.9596%` 相关亮度严格守恒 `2.2000%` 总亮度误差；**S4** 使用 Vault V7 真实 `FTF_BIC + SIBYLL` 与 `FTFP_INCLXX + QGSJET` 执行逐时期匹配模型外伪数据闭合。
   - **可微移位边界 GPU `INFERNO`**：在严格 `torch.float64` 与光滑嵌套仿射边界（100% 锁死在 $E_{\max}$ 内部，零梯度死区）下，通过全移位视图可微 `sigmoid` 门直接对包含与 30-bin 轮廓 Fisher 方差之和做退火优化，再量化对齐至 `0.5 mm / 1 mrad` 解析硬切口并做 `rel < 1e-12 & abs < 1e-10` 闭环核验。

3. **WP3（五门全几何联合 BDT、均匀先验 7-Class 矩形展开与双模型总验证）**：
   - **Gate 1（四层盲化与锚点对齐）**：在任何特征缩放、训练或作图前执行 `Stage225EnvelopeBlindingGuard` + 冻结 `timing_blinding_guard.py` 双重校验，验证 `blinding_leaked_data == 0`、`overlap(CR-Geom-Far, E_max) == 0`、全部 `5,715,075` 条包络合成盲盒事例 100% 掩码，并通过 `verify_stage224_parity()`。
   - **Gate 2（域漂移审计与硬隔离）**：在未盲化 `CR-LowPz(core+outer)`（Data `3,645,328` vs FLUKA `30,322`）上逐特征审计 1D AUC、加权 KS、尾比与 `SR/CR-Far` 迁移比 $R_{\text{trans}}$，对脉冲宽度（`w0, w1, w_max, w_min`）与 6 项畸变特征实施硬隔离，并在 `CR-Prompt` 上审计 31 项几何/7-Class 特征闭合度。
   - **Gate 3（3-Class BDT `1A vs 1B`、TreeSHAP 与均匀先验 7-Class 展开）**：严格按 run 分组 5-fold 交叉验证（外折评估 + 严格 run 不相交内折早停），对比解耦双专家 `Model 1A`（空间无关单调 `Expert M` + 几何 `Expert G`）与统一 3 分类 `Model 1B`（`Fid` vs `B_nf+B_ot` vs `4D-FLUKA+NonColl`，100% 留出 `Data CR-Geom-Far`）；提取 20,000 事例 TreeSHAP 主效应与成对交互矩阵；同时训练仅使用 14 项 Vault 原生特征（**零 `Calo_E_EM`**）的均匀先验 7-Class（`0, 1, 2, 3-, 3+, 4, 5`）分类器，折内反频次加权消除先验收缩并划分高锐度 `H0` / 色散 `H1` 层。
   - **Gate 4（GPU `INFERNO` 与不相交 `CR-Geom-Far` 本底冻结）**：运行 500 步 CUDA `INFERNO` 冻结解析边界，严格从不相交 `CR-Geom-Far` 计算全部 5 个 Stage 225 工作点的 `B0..B5` 与 `B_UL90`（含自动 `r_vn` 空箱安全合并与 `k=1..6` RF 梳齿），并与冻结 `timing_bkg_likelihood.py` 逐位核对（`< 1e-6`）。
   - **Gate 5（双模型全套验证）**：对 3 个历史锚点、5 个 Stage 225 工作点与 4 步多类别剖析消融同步执行 Model I / Model II 双模型评估、6 项模型外伪数据闭合、电弱截面比提取及 Stage 226 Go/No-Go MC 门控。

### 2.3 文献方法论支撑

Stage 225 各项关键算法均立足高能物理与机器学习前沿方法，并针对 FASER 有限样本与强边界系统误差特征完成定向改造：
- **FASER 截面与双微分基准**：沿用 FASER 电子学 $\nu_\mu$ CC 首个 $65.6\ \mathrm{fb}^{-1}$ 测量（FASER Collaboration, *Phys. Rev. Lett.* **134**, 211801 (2025), arXiv:2412.03186）与 $186\ \mathrm{fb}^{-1}$ 30-bin $(y_\nu, q/E_\nu)$ 双微分框架（CERN-FASER-CONF-2026-005）的基准真实分箱定义与 PRD 几何系统误差基线；输出完整 30-bin 协方差与雅可比以最大化下游前向中微子通量拟合（如 NN$\nu$flux, John et al., *JHEP* **11** (2025) 106, arXiv:2507.06022）的约束力。
- **Inference-Aware 可微优化（INFERNO）**：借鉴 de Castro & Dorigo（*Comput. Phys. Commun.* **244**, 170 (2019), arXiv:1806.04743），将传统交叉熵损失替换为包含全部精确移位系统误差视图的轮廓 Fisher 信息逆，在 FASER 强几何系统误差主导场景下避免传统分类器追逐高系统误差边界（这一理论洞见在 §3.5 `3ClassBDT_Cut = 6.590%` vs `MultiCat_4Geo = 5.272%` 中得到直接验证）。
- **乘性 Barlow–Beeston Lite 与多类别同时剖析**：基于 Conway（arXiv:1103.0354）与 Cowan et al.（*Eur. Phys. J. C* **71**, 1554 (2011), arXiv:1007.1727）的轮廓似然理论，结合 LHC STXS / 系统误差感知分箱似然范式（如 CMS Collaboration, arXiv:2502.13047），通过正交几何/时间/时期/电荷类别的同时拟合实现在位讨厌参数约束，并将 BB-Lite 推广至乘性指数响应以兼容 `38.45%` 大非闭合护栏。
- **超定矩形展开与 Tikhonov 曲率正则**：遵循 TUnfold 最佳实践（Schmitt, *JINST* **7**, T10003 (2012), arXiv:1205.6201；Brenner et al., *RooFitUnfold*, arXiv:1910.14654），采用 $M_{\text{reco}} \gg M_{\text{truth}}$ 超定矩形响应（$490 \times 30$）结合非均匀 $\ln E$ 二阶曲率正则与显式多模型 $V_{\text{bias}}$，在保留无正则主结果无偏性的同时大幅压低条件数与 30-bin 方差。
- **可解释树模型与硬件层析**：采用 Lundberg et al.（*Nature Machine Intelligence* **2**, 56 (2020), arXiv:1905.04610）的 TreeSHAP 精确一阶与成对交互分解指导解析物理类别设计，并参照 LHCb / ATLAS 前向谱仪对准层析与多谐波孔径标定实践完成 WP1 8 象限在位几何标定。

### 2.4 执行环境与复现命令

- **软件栈与计算环境**：
  - WP1 Vault 提取（HTCondor `AlmaLinux9`，`schedd = bigbird28.cern.ch`）：`/cvmfs/sft.cern.ch/lcg/views/LCG_109/x86_64-el9-gcc15-opt/setup.sh`，C++17 严格 IEEE-754 编译标志 `-std=c++17 -O3 -DNDEBUG -march=x86-64-v3 -fno-math-errno -fno-trapping-math`（禁用 `-ffast-math`）。
  - WP1 SoA 打包、WP1 层析、WP2 基准与 WP3 全流程（本地 `lxplus-gpu` 交互节点，NVIDIA Tesla T4 15,360 MiB VRAM）：`/cvmfs/sft.cern.ch/lcg/views/LCG_109_cuda/x86_64-el9-gcc13-opt/setup.sh`，全程强制单核 CPU 环境变量 `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMBA_NUM_THREADS=1`，CuPy/PyTorch/XGBoost 全部运行于 `cuda`（严格 FP64、禁用 TF32 与 `--use_fast_math`）。
- **完整复现命令链**：
```bash
# 1. WP1 34-job HTCondor 全几何 Vault 提取与单核合并
source /cvmfs/sft.cern.ch/lcg/views/LCG_109/x86_64-el9-gcc15-opt/setup.sh
python3 AnalysisZipFramework/scripts/submit_s225_vault_condor.py --schedd auto
OMP_NUM_THREADS=1 python3 AnalysisZipFramework/scripts/submit_s225_vault_condor.py --merge

# 2. WP1 64B SoA 打包与八象限对准层析（严格 1-core）
source /cvmfs/sft.cern.ch/lcg/views/LCG_109_cuda/x86_64-el9-gcc13-opt/setup.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMBA_NUM_THREADS=1
./build_s225/s225_fast_soa_builder --input-dir /tmp/xcheng_s225_cache --out-dir /tmp/xcheng_s225_cache
python3 -u AnalysisZipFramework/scripts/s225_alignment_tomography.py \
  --soa-dir /tmp/xcheng_s225_cache --out-dir workbook/stage225_study/alignment_tomo

# 3. WP2 单元测试（合成 8/8 + 真实 SoA 逐位对齐与基准）
export CUPY_CACHE_DIR=/tmp/xcheng_s225_cache/cupy_cache
python3 -u AnalysisZipFramework/scripts/test_s225_multicat_xsec_engine.py --synthetic-only
python3 -u AnalysisZipFramework/scripts/test_s225_multicat_xsec_engine.py \
  --soa-dir /tmp/xcheng_s225_cache \
  --alignment-tomo-json workbook/stage225_study/alignment_tomo/summary.json \
  --benchmark --out-dir workbook/stage225_study/multicat_engine

# 4. WP3 全五门联合 BDT、7-Class 展开与双模型截面套件（100% CUDA GPU）
python3 -u AnalysisZipFramework/scripts/s225_joint_selection_bdt_xsec.py \
  --soa-dir /tmp/xcheng_s225_cache \
  --alignment-tomo-json workbook/stage225_study/alignment_tomo/summary.json \
  --out-dir workbook/stage225_study/joint_bdt_xsec \
  --device auto --xsec-backend cupy
```

### 2.5 独立 `Neon XHigh` 预编/预审台账（共 14 轮严格门控，全链路零未经审查执行）

Stage 225 延续并强化“先独立只读源码审计、通过后再编译/执行”的工程纪律，三大工作包累计经历 **14 轮**独立 `Neon XHigh` 源码审计，共拦截并闭环修复 **35+ 项实质缺陷**（涵盖盲化隔离、大相对不确定度数值稳定性、GPU 并行归约精度与 CPython 显存帧生命周期等关键隐患）：

| 工作包 | 审计轮次与代理 | 结论轨迹 | 拦截的核心缺陷与闭环修复摘要 |
|---|---|---|---|
| **WP1** | `audit-s225-wp1`（R1–R3） | `R1 FAIL -> R2 PASS(C++)/FAIL(Tomo) -> R3 PASS` | 拦截 `DownstreamFitResult` 编译错误、Data/FLUKA 2-hit 包络不对称（`r_max/r_ift < 135` 对称化）、`vnOctR` 缺失 `!inAProm` 对称保护、`p0013` 混入预切 `V4`、静默丢弃 `2024_CaloNu/2025/2026` 时期、以及 `V4(w=100/500)` 混合权重方差失真（引入伴随 `sum_w2` 与分区间方差下界）。 |
| **WP2** | `audit-s225-wp2`（R1–R6） | `R1 FAIL -> R2 PASS -> R3 FAIL -> R4 PASS -> R5 FAIL -> R6 PASS` | R1–R2 拦截 `data_cr_inc_shape` 触碰合成盲盒、`verify_stage224_parity` 空断言、`38.45%` Halbach 击穿线性 Poisson 玩具与收敛（全面升级为乘性指数响应 + 无消减 $\gamma^*$）、`INFERNO` `sqrt(0)` NaN 梯度与 Cat 3 Halbach 漏洞、以及 `split_era` S4 `g4_den_ratio` 泄漏；R3–R4 修复共享 GPU 显存池释放中 CPython 局部帧生命周期缺陷（`_run_inferno` 内嵌函数退出后再 `empty_cache()`）；R5–R6 修复 CUDA FP64 并行 `atomicAdd` 相对容差校验的 `NaN` fail-open 隐患（增加显式 `np.all(np.isfinite(...))` 前置熔断）。 |
| **WP3** | `audit-s225-wp3`（R1–R5） | `R1 FAIL -> R2..R4 PASS -> R5 PASS` | R1–R4 拦截并闭环修复 16+ 项缺陷：`Stage225DisjointBkgEngine` 缺键、`_reco_y5_and_qop7_arrays` 静默归零、派生列同步至全部移位视图、锚点 `n_layers >= 7 & ndof >= 9` 与 NonColl 污染过滤、`w=500` 致 `B1_UL90` 未触发合并的原始计数判据、均匀先验权重缩放、严格无泄漏 OOF 打分与时移重打分、490-bin `RectUnfold_BB` 保留 `Quiet/Delayed` + Cat 3 `is_st3_flare` 守恒及 S4 伪数据 fail-closed 断言；R5 验证共享 GPU 显存保护（`_release_gpu_pools` + 安全 `xgb` 包装与 5,000 行分块精确 TreeSHAP 交互累加）。 |

---

## 3. 详细实验数据与验证结果

### 3.1 四层盲化防火墙核验与 Stage 222/224 逐位对齐

Stage 225 在扩张运动学包络 $E_{\max} = \{p_{z0} > 100\ \mathrm{GeV},\ r_{\max} < 125\ \mathrm{mm},\ r_{\text{IFT}} < 118\ \mathrm{mm},\ r_{\text{VN}} < 120\ \mathrm{mm},\ \theta < 45\ \mathrm{mrad}\}$ 上实施四层独立闭环盲化保护（Layer 1 冻结 `TimingBlindingGuard.h` / `timing_blinding_guard.py` `v2.0-stage219-strict`；Layer 2 `syn_blind_sr_12_30`；Layer 3 包络扩张环 `syn_blind_s225_envelope` 同步掩码 $E_{\max} \setminus \text{Kin-SR}_{\text{nom}}$ 内 100% 的 Zone-A `< 30 pC` 与延迟 `dt > 1.5 ns` 真实对撞事例；Layer 4 `CR-Geom-Far` 与 $E_{\max}$ 零重叠强断言），并强制全局禁用 `reduced_charge`：

| 验证环节与守卫 | 校验样本量 | `blinding_leaked_data` | 关键不变式实测结果 | 数据来源 |
|---|---:|---:|---|---|
| WP1 Condor 34 作业 Vault 提取 | `56,096,963` 原始 Data 行（`295` 文件） | **`0`** | `34/34` 分片 `blinding_leaked_data == 0`、`n_blinded_skipped == 0` | `stage225_study/vault_extract` 日志 |
| WP1 C++17 SoA 打包器（`schema_version = 22501`） | `56,096,963` 原始 $\to$ `22,345,641` SoA Data 行 | **`0`** | 合成盲盒 ROOT 单测触发 `BLINDING VIOLATION` 非零熔断 | [alignment_tomo/summary.json](stage225_study/alignment_tomo/summary.json) |
| WP1 八象限对准层析 | `22,345,641` SoA Data 行 | **`0`** | `syn_blind_s225_envelope_overlap == 0`；`n_syn_blind_sr_12_30 = 167`；`n_syn_blind_s225_envelope = 5,715,075` | [alignment_tomo/summary.json](stage225_study/alignment_tomo/summary.json) |
| WP3 Gate 1 四层防火墙 | `22,345,641` SoA Data 行（`14,239,716` 位于 $E_{\max}$） | **`0`** | `overlap_cr_geom_far_e_max = 0`；`overlap_cr_geom_far_syn_env = 0`；`n_unmasked_aprom_nonprompt = 0`；`n_cr_geom_far = 934,628`；`zero_reduced_charge_global_enforced = True`；`all_wps_strictly_inside_e_max = True` | [joint_bdt_xsec/summary.json](stage225_study/joint_bdt_xsec/summary.json) |

**Stage 222 / Stage 224 历史锚点与冻结似然逐位对齐验证**（来源：[multicat_engine/parity_and_closure.tsv](stage225_study/multicat_engine/parity_and_closure.tsv)、[multicat_engine/benchmark_summary.json](stage225_study/multicat_engine/benchmark_summary.json)）：

| 历史锚点 | 实测 $S_{\text{tot}}$ | 参考 $S_{\text{tot}}$ | $|\Delta S_{\text{tot}}|$ | 实测 `rel_xsec_tot` | 参考 `rel_xsec_tot` | $|\Delta \text{xsec}|$ vs 参考 | Woodbury vs 显式 S224 偏差 | BB-Lite Asimov $|\Delta\mu|_{\max}$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `S0` | `1317.739` | `1317.739` | `0.0001` | **`6.24201%`** | `6.242%` | `7.0e-6%` | **`8.88e-16%`** | **`0.0`** |
| `WP_Primary` | `1377.336` | `1377.336` | `0.0005` | **`6.26552%`** | `6.266%` | `4.8e-4%` | **`0.0%`** | **`0.0`** |
| **冻结似然核验** | — | — | — | `max_lik_rel_diff = 1.172e-7 < 1e-6` | — | **PASS** | Rect GPU vs CPU `2.22e-16` | 合成 8/8 测试 **PASS** |

---

### 3.2 WP1 八象限对准层析、Station-3 Halbach 闭合、SCT $N_8/N_9$ 与 `2025/p0013` 审计

数据来源：[alignment_tomo/summary.json](stage225_study/alignment_tomo/summary.json)、[octant_alignment.tsv](stage225_study/alignment_tomo/octant_alignment.tsv)、[halbach_closure.tsv](stage225_study/alignment_tomo/halbach_closure.tsv)、[nlayers_tracking_audit.tsv](stage225_study/alignment_tomo/nlayers_tracking_audit.tsv)、[bridge_2526_audit.tsv](stage225_study/alignment_tomo/bridge_2526_audit.tsv)。

#### (1) IFT 与 VetoNu 八象限 5 谐波对准层析（确立 Model II 刚体先验）

对全部 7 个 Run 3 时期（`2022–2026`）的 IFT 有效半径边界进行 8 象限 5 谐波拟合，全部 7 个时期均获得 `8/8` 象限有效收敛（全局 $\chi^2/\mathrm{ndof} = 1.458$）：

| 时期（IFT `8/8` 象限） | FLUKA 参考 | $\Delta x$ [mm] | $\Delta y$ [mm] | $\Delta R_{\text{scale}}$ [mm] | $q_{2c}$ [mm] | $q_{2s}$ [mm] | $\chi^2/\mathrm{ndof}$ |
|---|---|---:|---:|---:|---:|---:|---:|
| **Global (Run 3)** | `fluka_global` | **`-0.072 ± 0.162`** | **`-0.076 ± 0.181`** | **`-0.328 ± 0.122`** | `-0.108 ± 0.172` | `+0.218 ± 0.171` | `1.458` |
| `2022` | `2022` | `-0.162 ± 0.217` | `+0.594 ± 0.228` | `-0.037 ± 0.158` | `-0.200 ± 0.222` | `+0.073 ± 0.223` | `0.449` |
| `2023` | `2023` | `-0.259 ± 0.244` | `+0.589 ± 0.250` | `-0.225 ± 0.177` | `-0.278 ± 0.248` | `-0.163 ± 0.251` | `0.407` |
| `2024_preCaloNu` | `2024_preCaloNu` | `-0.104 ± 0.212` | `+0.045 ± 0.251` | `+0.070 ± 0.167` | `-0.196 ± 0.235` | `+0.261 ± 0.231` | `2.077` |
| `2024_CaloNu` | `mc24_2024_pre_post` | `-0.126 ± 0.145` | `-0.116 ± 0.171` | `-0.011 ± 0.113` | `-0.208 ± 0.160` | `+0.170 ± 0.157` | `1.076` |
| `2024_postCaloNu` | `2024_postCaloNu` | `-0.180 ± 0.183` | `-0.569 ± 0.210` | `-0.238 ± 0.141` | `-0.282 ± 0.198` | `-0.285 ± 0.195` | `0.797` |
| `2025` | `mc24_2024_pre_post` | `+0.214 ± 0.140` | `+0.017 ± 0.159` | **`-1.285 ± 0.107`** | `-0.027 ± 0.151` | `+0.264 ± 0.147` | `1.207` |
| `2026` | `mc24_2024_pre_post` | `+0.125 ± 0.122` | `-0.146 ± 0.144` | **`-1.216 ± 0.096`** | `+0.102 ± 0.134` | `+0.209 ± 0.132` | `0.699` |

- **Model II 实测对准先验**：全时期 IFT 刚体中心偏移均在亚毫米级（$|dx|, |dy| \lesssim 0.6\ \mathrm{mm}$），2025–2026 呈现 `-1.22` 至 `-1.28 mm` 径向尺度负漂（`period_rms_dR_ift = 0.535 mm`），叠加保守下界后冻结 **`sigma_dx_ift_mm = 1.000`**、**`sigma_dy_ift_mm = 1.000`**、**`sigma_dR_ift_mm = 0.886`**；VetoNu 物理边缘大多超出 `178 mm` 探测范围，自动触发保守回退 **`sigma_dx_vn_mm = 1.500`**、**`sigma_dy_vn_mm = 1.500`**、**`sigma_dR_vn_mm = 0.500`**。

#### (2) Timing 上下分割线、磁偏转杠杆臂与 Station-3 Halbach `r_max` 闭合（物理解释与保守护栏 S2）

- **Timing 分割线垂向偏移**：全局拟合测得真实数据上下闪烁体分割线位于 $y_0^{\text{Data}} = \mathbf{+11.935 \pm 0.266\ \mathrm{mm}}$（SoA `CR-Prompt` 独立复核 `+11.926 ± 0.260 mm`），而 FLUKA 位于 $y_0^{\text{FLUKA}} = \mathbf{-5.202 \pm 0.496\ \mathrm{mm}}$，全 Run 3 稳定存在 **`dy_st1 = +17.137 ± 0.562 mm`** 的垂向束流/安装偏移（2022–2026 各时期稳定在 `+16.65` 至 `+17.79 mm` 之间）。与此同时，磁体积分场杠杆臂 `y_ps0_minus_ift` 对 $1/p$ 的斜率在 Data（`-1886.5 ± 83.2 mm·GeV`）与 FLUKA（`-1776.9 ± 41.4 mm·GeV`）间良好闭合（`rel_Bdl_diff = +6.17% ± 5.30%`，仅 `1.16σ`），排除了磁场标度错误。
- **Station-3 Halbach `r_max` 外扩闭合**：在 `r_max ∈ [95, 125) mm` 外扩区间内，`+17.14 mm` 的真实数据垂向偏移与偶极场沿 $\pm y$ 方向对 $\mu^- / \mu^+$ 施加的相反偏转叠加，直接导致电荷分拆后 $\mu^-$ 外扩比例高于 FLUKA、$\mu^+$ 低于 FLUKA：

| 控制样本与切片 | `r_max` 环带 [mm] | Data 外扩/核心比 | FLUKA 外扩/核心比 | 双比（Data/FLUKA） | 绝对非闭合量 |
|---|---|---:|---:|---:|---:|
| `CR-Prompt`（全动量、全电荷） | `95–105` | `0.2109` | `0.1934` | `1.0904 ± 0.0072` | `9.04%` |
| `CR-Prompt`（全动量、全电荷） | `105–115` | `0.2070` | `0.1934` | `1.0704 ± 0.0070` | `7.04%` |
| `CR-Prompt`（全动量、全电荷） | `115–125` | `0.1390` | `0.1049` | `1.3247 ± 0.0118` | `32.47%` |
| `CR-Prompt`（全动量、全电荷） | **`95–125` 合并** | `0.5569` | `0.4918` | **`1.1325 ± 0.0047`** | **`13.25%`** |
| `CR-Prompt`（仅 $\mu^-$） | **`95–125` 合并** | `0.6149` | `0.4441` | **`1.3845 ± 0.0069`** | **`38.45%`（S2 保守包络）** |
| `CR-Prompt`（仅 $\mu^+$） | **`95–125` 合并** | `0.5015` | `0.6584` | **`0.7616 ± 0.0057`** | `23.84%` |
| `CR-LowPz SoA`（`25–100 GeV` 交叉检验） | **`95–125` 合并** | `0.4700` | `0.4429` | **`1.0613 ± 0.0129`** | **`6.13%`** |
| `CR-Prompt`（超包络检验） | `125–135` | `0.0259` | `0.0138` | `1.8706 ± 0.0453` | `87.06%`（已排除于 $E_{\max}$ 外） |

- **严格保守策略**：虽然 $\mu^- / \mu^+$ 反号不对称已由 `+17.14 mm` Timing 分割线偏移获得清晰物理解释（且 `CR-LowPz` 仅 `6.13%`、合并 `CR-Prompt` 为 `13.25%`），Stage 225 仍坚持绝不提前削减不确定度，直接采用电荷分拆最大非闭合量 **`sigma_st3_halbach_rel = 38.45%`** 注入护栏 S2（覆盖全部 `r_max >= 98 mm` 事例），同时将 `125–135 mm`（非闭合 `87.06%`）严格排除在 $E_{\max}$ 之外（`r_max < 125 mm`）。

#### (3) SCT $N_8/N_9$ 单层效率审计与 `2025/p0013` 坏预簇射恢复

- **SCT 单层命中效率（零外扩径迹悬崖）**：全 Run 3 全局 $\epsilon_{\text{hit}}^{\text{Data}} = \mathbf{98.891\%}$（$N_7/N_8/N_9 = 1.56\times 10^7 / 1.03\times 10^8 / 1.02\times 10^9$）对比 $\epsilon_{\text{hit}}^{\text{FLUKA}} = \mathbf{99.100\%}$，二项推算 9 层中至少命中 7 层效率 $P(k \ge 7)^{\text{Data}} = 99.9891\%$ vs $P(k \ge 7)^{\text{FLUKA}} = 99.9941\%$，**推算径迹效率差仅 `-0.0050%`**。在全部外扩环 `95–105` / `105–115` / `115–125` / `125–135 mm` 中，$\epsilon_{\text{hit}}^{\text{Data}}$ 依次为 `98.96%` / `99.06%` / `99.11%` / `98.16%`，推算径迹效率差全线维持在 **`-0.0036%` 至 `-0.0040%`**（各动量区 `-0.0002%` 至 `-0.0064%`，`2026` 期最保守仅 `-0.0525%`），彻底排除了放宽 `r_max` 引发径迹重建断崖的风险。
- **`2025–2026` 升级桥接与 `2025/p0013` 坏预簇射恢复**：在严格无偏的 `V5` 低动量探针样本（`2025–2026` 总计 `666,400` 标记事例）上，名义拟合下游效率为 `88.21%`，使用修复版 `PS_eff` 后提升至 **`93.13%`**（`Veto2` 效率 `99.91%`，`Timing` 效率 `99.94%`）；其中针对受 `-40.3 ns` 时间偏移缺陷影响的 `2025/p0013`（`p0013_tag_all = 271,000`），名义拟合效率仅 **`71.44%`**，采用 `PS_eff` 修复后跃升至 **`83.54%`**，实证 **`+12.10%` 绝对效率恢复**。

---

### 3.3 Gate 2 域漂移隔离、Gate 3 三分类 BDT (`1A vs 1B`) + TreeSHAP 与均匀先验 7-Class 矩形展开

数据来源：[joint_bdt_xsec/summary.json](stage225_study/joint_bdt_xsec/summary.json)、[bdt_3class_and_7class_oof.tsv](stage225_study/joint_bdt_xsec/bdt_3class_and_7class_oof.tsv)。

1. **Gate 2 域漂移硬隔离（`CR-LowPz(core+outer)`：Data `3,645,328` vs FLUKA `30,322`）**：
   - 全包络实测宽脉冲 `w > 10 ns` 存在 **`20.63×`** 的 Data/FLUKA 失配（包含脉冲宽度的对抗性 XGBoost 分类器 `AdvAUC = 0.99993`）；逐特征审计全部 `53` 项候选特征并对 `10` 项畸变特征实施硬隔离（`w0, w1, w_max, w_min`、`dq_pileup_max_mip` [`AUC=0.9869`, `p99=76.3×`]、`n_down_extra_pulse_0p45` [`R_trans=0.376`]、`vn_status_cat` [`p95=0.11`]、`chi2_ndof_down` [`R_trans=1.088`]、`max_station_spread` [`R_trans=1.097`]、`dchi2_NP_cond` [`R_trans=1.123`]）。
   - 硬隔离后保留的 **12 项洁净空间无关 `Expert M` 特征**（`dt_comb_cond, dt_active_min, pull_min, rf_comb_dist_min, chi2_sync_cond, q_max_mip, q_min_mip, A_Q, sigma_comb_cond, bcid_phase_min, t0_down_abs, is_2hit_glob`）将对抗性 `AdvAUC` 骤降至 **`0.6691`**；全部 `31` 项 `CR-Prompt` 几何与 7-Class 特征闭合度同步完成审计（如 `r_tgt` `AUC = 0.4966`、`KS = 0.0232`、中位数差 `+0.261 mm`）。

2. **Gate 3 三分类联合 BDT（`Model 1A` vs `Model 1B`）与均匀先验 7-Class 展开（严格 run 分组 5-fold OOF）**：

| 模型 | 任务与特征集 | 特征数 | OOF 样本量 | 主指标（OOF） | 辅助指标 1 | 留出 `CR-Far` / 基线 | `FTF_BIC` 跨模型 | `FTFP_INCLXX` 跨模型 | 训练耗时 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Model1A_ExpertM_MuonVeto` | 二分类（$\nu$ vs $\mu$，空间无关单调） | `12` | `161,392` | `AUC = 0.99248` | `CRFar_HO = 0.99243` | — | — | — | `4.70 s` |
| `Model1A_ExpertG_Fiducial` | 二分类（GENIE `Fid` vs `B_nf+B_ot`） | `22` | `180,000` | `AUC = 0.84084` | — | — | `0.90409` | `0.90324` | `4.95 s` |
| **`Model1B_Unified3Class_Softprob`**（优胜） | 3 分类（`Fid` / `B_nf+B_ot` / `4D-FLUKA+NonColl`，100% 留出 `CR-Far`） | `39` | `237,707` | **`MacroAUC = 0.99949`** | **`0 vs 1 AUC = 0.96850`** | **`CRFar_HO = 0.99994`** | **`0.96859`** | **`0.96869`** | `35.49 s` |
| **`Unfold_7Class_UniformPrior_Vault14`** | 7 分类（`0,1,2,3-,3+,4,5`）均匀先验 Vault-14（**零 `Calo_E_EM`**） | `14` | `173,127` | **`MacroAUC = 0.94785`** | **`6bin_diag = 71.83%`** | 基线 `p0/0.8 = 67.19%`（**`+4.64%`**） | **`71.91%`** | **`71.89%`** | `36.13 s` |

- **TreeSHAP 主效应与成对交互物理发现（`Model 1B`，20,000 事例精确分块计算）**：
  - **Top 10 `mean|SHAP|`（3 类均值 / 基准类 0）**：`dt_comb_cond` (`1.157 / 0.835`)、`log1p_tim_q_offhem_mip` (`0.917 / 0.083`)、`dt_active_min` (`0.621 / 1.566`)、`pull_min` (`0.525 / 0.249`)、`q_min_mip` (`0.465 / 0.272`)、`q_max_mip` (`0.257 / 0.112`)、`u_DIS` (`0.224 / 0.322`)、`theta_mrad` (`0.164 / 0.134`)、`r_tgt_adaptive` (`0.143 / 0.283`)、`r_vn` (`0.120 / 0.114`)。
  - **Top 6 成对交互（`mean|Phi_ij|`）**：`dt_comb_cond × q_max_mip` (`0.1107`)、`log1p_tim_q_offhem_mip × dt_comb_cond` (`0.1023`)、`dt_comb_cond × q_min_mip` (`0.0775`)、`dt_comb_cond × chi2_sync_cond` (`0.0691`)、`u_DIS × dt_comb_cond` (`0.0664`)、`r_tgt_adaptive × r_vn` (`0.0653`)——清晰揭示了“时间×电荷反散射区分”、“强子簇射离半球电荷×时间”、“DIS 运动学变量 $u_{\text{DIS}}$”与“目标区自适应半径×VetoNu 半径基准壁分离”四大正交物理轴。
- **均匀先验 7-Class 分类器锐度分解与物理列表不变性**：仅用 14 个 Vault 原生特征（完全不使用高 G4 敏感度且缺乏真实数据同步校准的 `Calo_E_EM`）即在全部 6 个标准 $q/E$ 区间上将对角纯度由 `67.19%` 抬升至 **`71.83%`**（**`+4.64%` 绝对增益**），各类对角精度依次为 `0: 89.59%`、`1: 65.09%`、`2: 57.63%`、`3-: 68.85%`、`3+: 76.75%`、`4: 73.38%`、`5: 91.94%`；按每类中位数自信度阈值 $\boldsymbol{\tau}_{7c} = [0.803, 0.650, 0.632, 0.848, 0.858, 0.806, 0.880]$ 拆分为高锐度 **`H0 Crisp`（对角纯度 `83.47%`）** 与色散 **`H1 Dispersive`（`60.19%`）** 两层后，直接输入 490 维矩形展开，且在 `FTF_BIC`（`71.91%`）与 `FTFP_INCLXX`（`71.89%`）上呈现 `< 0.08%` 的卓越 G4 物理列表不变性。

---

### 3.4 Gate 4 GPU `INFERNO` 边界优化与严格不相交 `CR-Geom-Far` `B0..B5` 本底评估

数据来源：[joint_bdt_xsec/summary.json](stage225_study/joint_bdt_xsec/summary.json)、[frozen_s225_wps.yaml](stage225_study/joint_bdt_xsec/frozen_s225_wps.yaml)。

1. **500 步 CUDA `INFERNO` 移位边界优化**：在本地 Tesla T4 GPU 上严格 `torch.float64` 仅耗时 **`41.19 s`** 完成 500 步退火收敛，量化至 `0.5 mm / 1 mrad` 网格后的冻结解析边界全部严格位于 $E_{\max}$ 内部：
   - 目标区多类别半径：`r_tgt_core = 68.0 mm`、`r_tgt_fid = 100.5 mm`、`r_tgt_outer = 116.5 mm`（`< 118.0 mm`）；
   - Station-3 磁偏转外扩包络：`r_max_core = 98.0 mm`、动量相关外扩上界 $r_{\max}(p_0) = \min(124.9,\ 114.0 + 4000 / p_0)\ \mathrm{mm}$（`< 125.0 mm`）；
   - 散射角与上游边界：`theta_max = 35.0 mrad`（`< 45.0 mrad`）、`r_trig_max = 104.0 mm`、`r_ift_max = 117.0 mm`（`< 118.0 mm`）、`r_vn_max = 120.0 mm`、`pz0_min = 100.0 GeV`。
2. **严格不相交 `CR-Geom-Far` 本底评估（`B0..B5`）与冻结似然复核**：全部 5 个 Stage 225 工作点均在零重叠 `CR-Geom-Far`（`N = 934,628`）上独立评估 `B0_quiet`（`CR-LowPz` 标探法）与 `B1..B5`（含 `k = 1..6` RF 梳齿与自动 `r_vn` 空箱 6 电荷带安全合并），与冻结 `timing_bkg_likelihood.py` 最大相对偏差仅 **`1.494e-7 < 1e-6`（PASS）**：

| Stage 225 工作点 | `B_tot` 中心值 | `B_UL90` | `B0_quiet_UL90` | `B1` 中心 / `UL90` | `B2_UL90` | `B3_1h_UL90` | `B3_2h_UL90` | `B4_UL90` | `B5_UL90` | 主导 `UL90` 项 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `WP_S225_JointCut_DipoleFlare` | `9.895` | `39.375` | `7.843` | `3.198 / 4.756` | `0.034` | `30.087` | `28.779` | `0.032` | `1.099` | `B3_1hit` |
| `WP_S225_3ClassBDT_Cut` (`p_sig>=0.35`) | **`101.632`** | **`148.760`** | `10.215` | **`92.909 / 134.107`** | `0.042` | `39.056` | `35.596` | `0.041` | `1.382` | **`B1`** |
| `WP_S225_MultiCat_4Geo / Full / RectUnfold_BB` | **`12.907`** | **`49.869`** | **`9.867`** | `4.481 / 6.468` | `0.041` | `37.742` | `36.061` | `0.040` | `1.340` | `B3_1hit` |

---

### 3.5 双模型主结果总表（Model I vs Model II）、四步剖析消融与 30-Bin 微分精度

数据来源：[wp_master_model1_model2.tsv](stage225_study/joint_bdt_xsec/wp_master_model1_model2.tsv)、[per_bin30_precision.tsv](stage225_study/joint_bdt_xsec/per_bin30_precision.tsv)、[joint_bdt_xsec/summary.json](stage225_study/joint_bdt_xsec/summary.json)。

#### (1) 全阶段 8 个工作点双模型总表（3 历史锚点 + 5 Stage 225 工作点）

> **口径说明**：Model I 为保守 PRD 各向同性径向膨胀（`r_ift ± 3 mm, r_vn ± 5 mm`）；Model II 为 WP1 八象限层析标定的数据驱动刚体平移/尺度先验。表中所有 Stage 225 工作点均在严格全局零 `reduced_charge`、零代理移位视图、不相交 `CR-Geom-Far` 本底与护栏 S1–S4（含 `38.45%` Halbach）下评估；锚点 `WP_Global_BDTDistilled` 在 Stage 225 中同样以不相交 `CR-Geom-Far` 同口径重评（`B_UL90 = 32.17`、`ZoneB_Bkg = 1.51%`，故其 Model I 总误差为 `6.397%`，对比 Stage 224 全 `CR-Geom` 口径 `6.217%`），而 `S0`（`6.242%`）与 `WP_Primary`（`6.266%`）则与 Stage 222/224 保持逐位一致。

| 工作点 | `redQ` | $M_{\text{reco}}$ | $S_{\text{tot}}$ | Stat | **Inc Tot M1 / M2** | Det M1 / M2 | G4 / Flux / Upgr / ZB | **Mean30 Unreg M1 / M2** | **Mean30 Tikh M1 / M2** | $\mathrm{cond}(M)$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `S0`（无反散射基线） | `1` | `30` | `1317.74` | `3.178%` | `6.242% / 5.358%` | `4.352% / 2.946%` | `0.50 / 1.25 / 1.10 / 0.00%` | `31.62% / 31.42%` | `21.27% / 20.97%` | `3.020` |
| `WP_Primary`（S222 含 `redQ`） | `1` | `30` | `1377.34` | `3.130%` | `6.266% / 5.382%` | `4.359% / 2.952%` | `0.49 / 1.26 / 1.09 / 0.74%` | `31.29% / 31.08%` | `21.12% / 20.81%` | `3.039` |
| `WP_Global_BDTDistilled`（S224 锚点，远区同口径） | `0` | `30` | `1357.46` | `3.148%` | `6.397% / 5.551%` | `4.329% / 2.938%` | `0.63 / 1.28 / 1.09 / 1.51%` | `32.50% / 32.30%` | `22.00% / 21.72%` | `3.029` |
| `WP_S225_JointCut_DipoleFlare`（1 类外扩硬切） | `0` | `30` | `1810.99` | `2.651%` | `6.101% / 4.822%` | `4.390% / 2.301%` | `0.62 / 1.03 / 1.05 / 1.31%` | `29.80% / 29.51%` | `19.86% / 19.43%` | `3.590` |
| `WP_S225_3ClassBDT_Cut`（1 类 3-Class BDT 硬切） | `0` | `30` | `1840.71` | `2.660%` | `6.590% / 5.039%` | `4.795% / 2.227%` | `0.76 / 0.91 / 1.02 / 2.06%` | `34.37% / 34.05%` | `20.92% / 20.41%` | `3.621` |
| `WP_S225_MultiCat_4Geo`（4 几何类别） | `0` | `120` | `1839.06` | `2.645%` | `5.272% / 4.971%` | `3.015% / 2.447%` | `0.56 / 0.67 / 1.11 / 1.30%` | `28.02% / 27.90%` | `18.82% / 18.62%` | `3.244` |
| `WP_S225_MultiCat_Full`（全轴同时剖析） | `0` | `240` | `1839.06` | `2.635%` | `5.153% / 4.900%` | `2.919% / 2.426%` | `0.44 / 0.57 / 1.10 / 0.74%` | `27.26% / 27.16%` | `18.54% / 18.37%` | `3.292` |
| **`WP_S225_RectUnfold_BB`（旗舰 7-Class 矩形展开）** | **`0`** | **`490`** | **`1839.06`** | **`2.566%`** | **`4.975% / 4.782%`** | **`2.759% / 2.366%`** | **`0.43 / 0.48 / 1.17 / 0.70%`** | **`22.84% / 22.75%`** | **`17.19% / 17.05%`** | **`2.425`** |

#### (2) 物理机理：为何单分类 3-Class BDT 硬切（`6.590%`）败给 TreeSHAP 指导的多类别剖析（`4.975%`）？

1. **单分类 BDT 硬切的本底与系统误差陷阱**：尽管 `Model 1B` 在 OOF 上达到 `MacroAUC = 0.99949` 与 `CRFar_HO = 0.99994`，将其直接二值截断为单类别（$M_{\text{reco}} = 30, p_{\text{sig}} \ge 0.35$）会迫使低纯度外环事例与高纯度核心事例共享同一本底与移位模板——在移位视图下决策面边缘大量事例发生翻转，将 `B1` 中心值推高至 `92.91`（`B_UL90 = 148.76`、`ZoneB_Bkg = 2.063%`）、`Detector_Selection` 推高至 `4.795%`，最终 Model I 总误差（`6.590%`）甚至不如 `S0`（`6.242%`）。
2. **四步正交多类别剖析消融（实证每条物理轴的真实杠杆）**：

| 消融步骤 | $M_{\text{reco}}$ | Stat | Inc Tot M1 / M2 | Det M1 / M2 | `G4_Albedo` | `Upgrade_Bridge` | Mean30 Unreg M1 / M2 | 物理机制 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `Abl_1_Geo4`（Core / St3Flare / FidShell / OuterWall） | `120` | `2.645%` | `5.272% / 4.971%` | `3.015% / 2.447%` | `0.559%` | `1.106%` | `28.02% / 27.90%` | 锚定核心与外环产额比，在位压制 `RIFT/Rmax/Theta/RVN`（Model I `Det` 暴降 `-1.375%`） |
| `Abl_2_PlusQuietDel`（+ Quiet / Delayed 拆分） | `210` | `2.636%` | `5.204% / 4.923%` | `2.982% / 2.440%` | **`0.452%`** | `1.161%` | `27.44% / 27.33%` | 隔离安静区与延迟反散射区，压低 `G4_Albedo` 与 `ZoneB_Bkg`（`1.30% -> 0.74%`） |
| `Abl_3_PlusEraS3`（+ `2022–24` vs `2025–26` S3 护栏） | `210` | `2.635%` | `5.171% / 4.913%` | `2.935% / 2.430%` | `0.448%` | **`1.097%`** | `27.37% / 27.26%` | 在守恒 `2.20%` 总亮度下，在位约束时期桥接与 `2024_CaloNu` 几何项 |
| `Abl_4_PlusCharge3pm`（+ $>1\ \mathrm{TeV}$ $\mu^-/\mu^+$ 分拆） | `240` | `2.635%` | `5.153% / 4.900%` | `2.919% / 2.426%` | `0.443%` | `1.102%` | `27.26% / 27.16%` | 高能区电荷杠杆进一步解耦磁偏转与通量坡度 |
| **`+ 7-Class H0/H1` (`WP_S225_RectUnfold_BB`)** | **`490`** | **`2.566%`** | **`4.975% / 4.782%`** | **`2.759% / 2.366%`** | **`0.425%`** | `1.173%` | **`22.84% / 22.75%`** | 7-Class 锐度分层消除 $q/E$ 迁移放大（$\mathrm{cond}(M): 3.29 \to 2.425$），同步压低 `Stat`、`Flux` 与 `30-bin` |

#### (3) 30-Bin $(y_\nu, q/E_\nu)$ 微分精度分能区解剖（`30/30` 区间全面压制）

在全部 `30` 个二维 $(y_\nu, q/E_\nu)$ 区间中，旗舰 `WP_S225_RectUnfold_BB`（Model I 无正则）**`30 / 30` 全部严格优于 `S0`**（均值 `22.845%` vs `31.625%`，单区间绝对改善 `-1.779%` 至 `-16.760%`，平均绝对改善 `-8.780%`）：

| $q/E$ 切片（5 个快度箱均值） | 物理能区 | `S0` M1 无正则 | `S0` M1 Tikh | `MultiCat_Full` M1 无正则 | **`RectUnfold_BB` M1 统计** | **`RectUnfold_BB` M1 无正则** | **`RectUnfold_BB` M1 Tikh** | **`RectUnfold_BB` M2 无正则** |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `ie=0` `[-0.0100, -0.0033)` | $\nu_\mu\ 100\text{–}300\ \mathrm{GeV}$ | `37.97%` | `29.26%` | `32.20%` | `25.18%` | **`25.96%`** | `21.75%` | `25.88%` |
| `ie=1` `[-0.0033, -0.0017)` | $\nu_\mu\ 300\text{–}600\ \mathrm{GeV}$ | `30.44%` | `15.27%` | `26.65%` | `20.41%` | **`21.23%`** | `12.94%` | `21.13%` |
| `ie=2` `[-0.0017, -0.0010)` | $\nu_\mu\ 600\text{–}1000\ \mathrm{GeV}$ | `34.95%` | `12.89%` | `30.29%` | `23.59%` | **`24.38%`** | `11.26%` | `24.32%` |
| `ie=3` `[-0.0010, +0.0010)` | $>1\ \mathrm{TeV}$（合并） | `16.43%` | `14.30%` | `14.86%` | `12.77%` | **`13.86%`** | `12.88%` | `13.73%` |
| `ie=4` `[+0.0010, +0.0033)` | $\bar{\nu}_\mu\ 300\text{–}1000\ \mathrm{GeV}$ | `23.78%` | `18.54%` | `20.57%` | `18.47%` | **`19.39%`** | `16.32%` | `19.27%` |
| `ie=5` `[+0.0033, +0.0100]` | $\bar{\nu}_\mu\ 100\text{–}300\ \mathrm{GeV}$ | `46.18%` | `37.36%` | `39.01%` | `31.41%` | **`32.25%`** | `27.97%` | `32.19%` |
| **30-Bin 全局均值 / 中位数** | 全部 30 区间 | `31.62% / 31.73%` | `21.27% / 16.71%` | `27.26% / 27.75%` | `21.97% / 21.71%` | **`22.84% / 22.54%`** | **`17.19% / 14.57%`** | **`22.75% / 22.38%`** |

---

### 3.6 模型外伪数据闭合、400-Toy Cash-Poisson + BB-Lite 验证与电弱截面比

数据来源：[fakedata_closure_pulls.tsv](stage225_study/joint_bdt_xsec/fakedata_closure_pulls.tsv)、[multicat_engine/benchmark_summary.json](stage225_study/multicat_engine/benchmark_summary.json)、[ew_ratio_and_s226_gate.tsv](stage225_study/joint_bdt_xsec/ew_ratio_and_s226_gate.tsv)。

1. **护栏 S4 模型外伪数据闭合（`6 / 6 PASS`，全部 $|\text{pull}| < 0.50\sigma$）**：
   使用真实 Vault V7 替代物理列表、替代前向通量、$\pm 15\%$ 非基准缩放与 $+2\ \mathrm{mm}$ IFT 刚体偏移 / $+1.5\%$ Halbach 偏移构造双极限模型外伪数据，全部多类别与旗舰工作点完美闭合：

| 工作点 | 极限压力测试场景 | 包含总截面 Pull [$\sigma$] | 30-Bin 中位 $|{\rm pull}|$ | $\chi^2 / \mathrm{ndof}$ | 判定 |
|---|---|---:|---:|---:|---|
| `WP_S225_MultiCat_4Geo` | `CaseA: FTF_BIC + SIBYLL + Bnf+15% + IFT2mm` | **`-0.1203`** | `0.0328` | `0.0193` | **PASS** |
| `WP_S225_MultiCat_4Geo` | `CaseB: FTFP_INCLXX + QGSJET + Bnf-15% + Halbach+1.5%` | **`+0.4088`** | `0.0729` | `0.0152` | **PASS** |
| `WP_S225_MultiCat_Full` | `CaseA: FTF_BIC + SIBYLL + Bnf+15% + IFT2mm` | **`-0.0858`** | `0.0369` | `0.0143` | **PASS** |
| `WP_S225_MultiCat_Full` | `CaseB: FTFP_INCLXX + QGSJET + Bnf-15% + Halbach+1.5%` | **`+0.4899`** | `0.0990` | `0.0140` | **PASS** |
| **`WP_S225_RectUnfold_BB`** | `CaseA: FTF_BIC + SIBYLL + Bnf+15% + IFT2mm` | **`-0.0995`** | `0.0551` | `0.0131` | **PASS** |
| **`WP_S225_RectUnfold_BB`** | `CaseB: FTFP_INCLXX + QGSJET + Bnf-15% + Halbach+1.5%` | **`+0.4624`** | `0.1045` | `0.0123` | **PASS** |

2. **400-Toy 乘性 Cash-Poisson + Barlow–Beeston Lite 低计数覆盖率验证（WP2 真实 SoA 基准）**：
   - 在真实 SoA $M_{\text{reco}} = 120$（Model II + S1 + S2 `38.45%` Halbach）上，Tesla T4 仅耗时 **`316.71 ms`** 完成全部 `400/400` 玩具收敛：`fisher_yield = 4.3317%`、`toy400_rms = 4.5507%`、`bias = +0.5059%`、`cov68 = 66.5%`、`cov95 = 92.75%`；在含 `40%` Halbach 的合成压力单测中 `400/400` 同样 100% 收敛（`RMS = 5.20%` vs `Fisher = 5.15%`，`bias = +0.11%`，`cov68 = 68.0%`，`cov95 = 94.0%`）；时期切分 S3 测试中 `dmc_A + dmc_B == d_mc_base` 最大绝对误差 `5.80e-14`，`lumi_corr_rel = 1.9596%`。

3. **电弱截面比 $\sigma(\bar{\nu}_\mu)/\sigma(\nu_\mu)$（基于全相关 30-Bin 协方差 Delta 法）**：

| 能区（中心比值） | `S0` M1 总误差（统计 / 系统 / 抵消率） | `WP_S225_MultiCat_Full` M1 总误差 | **`WP_S225_RectUnfold_BB` M1 总误差（统计 / 系统 / 抵消率）** | **`WP_S225_RectUnfold_BB` M2 总误差** |
|---|---:|---:|---:|---:|
| `100–300 GeV` (`0.3478`) | `24.45%` (`23.40 / 7.11%`, `68.6%`) | `20.00%` | **`16.59%`**（`16.28 / 3.18%`, **`82.2%`**） | `16.58%` |
| `300–1000 GeV` (`0.2891`) | `11.51%` (`11.14 / 2.92%`, `86.7%`) | `9.85%` | **`9.24%`**（`9.06 / 1.82%`, **`92.6%`**） | `9.24%` |
| **`100–1000 GeV` (`0.3079`)** | `10.09%` (`9.36 / 3.76%`, `83.0%`) | `7.99%` | **`7.46%`**（`7.25 / 1.75%`, **`93.2%`**） | **`7.46%`** |

---

### 3.7 Stage 226 Go/No-Go MC 门控判决（`SKIP_RAW_PHYS_SCAN`）

数据来源：[ew_ratio_and_s226_gate.tsv](stage225_study/joint_bdt_xsec/ew_ratio_and_s226_gate.tsv)、[joint_bdt_xsec/summary.json](stage225_study/joint_bdt_xsec/summary.json)。

为量化评估是否有必要在 Stage 226 重扫 `30.8 TB` 原始 `PHYS` 以获取 Vault 未存的无预标定低 $p_z$ / 低 `ndof` 数据及 EM 量能器特征 `F7 Calo_E_EM`，WP3 在全量 MC 上以旗舰 `WP_S225_RectUnfold_BB`（Model I `mean30_tot = 22.845%`、`inc_tot = 4.975%`）为基准执行严格量化门控：
- **分支 1（放松 `pz0 ∈ [50, 100) GeV` + `ndof ∈ [6, 9)` + `n_layers >= 6`）**：增加 $\Delta S = +165.0$ 事例，但低动量区本底与迁移抵消后 `mean30_tot` 仅降至 `22.776%`（**$\Delta = -0.069\%$**），且包含总误差反升至 `5.069%`。
- **分支 2（向 7-Class 展开追加 `F7 Calo_E_EM` + `n_clusters_tot`）**：6-bin 对角纯度由 `71.83%` 微升至 `72.57%`（`+0.74%`），`mean30_tot` 降至 `22.610%`（**$\Delta = -0.235\%$**，包含误差 `4.971%`）。
- **合并净收益与最终判决**：两项叠加总收益仅 **`-0.304%`**，距重扫 `30.8 TB` 原始 `PHYS` 所需的 **`-2.5%`** 门槛相差 **8.2 倍**，明确触发自动判决 **`SKIP_RAW_PHYS_SCAN`**。

---

### 3.8 性能、资源、存储/配额清理台账与“未测量”项显式声明

#### (1) 全链路耗时、Woodbury 扩展与 `>100×` 算力加速验证

数据来源：[multicat_engine/timing_breakdown.tsv](stage225_study/multicat_engine/timing_breakdown.tsv)、[joint_bdt_xsec/summary.json](stage225_study/joint_bdt_xsec/summary.json)。

| 计算模块 / 阶段 | 执行硬件与并行度 | 实测墙钟 / 单次耗时 | 相对基线加速 / 精度指标 |
|---|---|---|---|
| WP1 34 作业 Condor Vault 提取 | HTCondor `bigbird28`（`34` 作业） | 墙钟 **`12m24s`**（累计 `2,583.18 s = 0.7176 CPU-h`） | `34/34` 零失败，处理 `59.56M` 总事例 |
| WP1 合并 + C++ SoA 打包 + 层析 | `lxplus-gpu` 单核 CPU | 合并 `133.95 s` + SoA `454.29 s` + 层析 `30.72 s` | Warm `mmap` 加载仅 **`37.1 ms`** |
| WP2 Woodbury Rank-30 求解（$M_{\text{reco}} = 30 / 120 / 240 / 490$） | Tesla T4 + 1-core CPU | **`3.687 / 4.249 / 5.794 / 7.375 ms`**（对比显式 `0.978 / 6.069 / 28.287 / 151.716 ms`） | $M=490$ 加速 **`20.57×`**，最大绝对差 **`1.11e-16`** |
| WP2 400-Toy Cash-Poisson + BB-Lite | Tesla T4 CUDA FP64 | **`316.71 ms`**（`400/400` 全部收敛） | `< 0.8 ms / toy` |
| WP3 Gate 4 `INFERNO`（500 步） | Tesla T4 CUDA FP64 | **`41.19 s`** | 零 CPU 回退，相对精度 `< 1e-12` |
| **WP3 完整五门端到端套件**（含 24 次双模型 WP 评估） | Tesla T4 + 1-core CPU | **`1,539.72 s`（`25m40s`）**（SoA `13.0s` / G1 `262.0s` / G2 `279.0s` / G3 `141.1s` / G4 `185.3s` / G5 `591.9s` [24-WP 仅 `419.1s`] / 绘图 `14.2s`） | 相对 Stage 221 E2E（`15,840 s / 722.04 CPU-h`）实现 **`10.3×` 墙钟 / `1,688.2×` CPU-h 加速**；24-WP Gate 5 套件实现 **`37.8×` 墙钟 / `6,202.2×` CPU-h 加速**（单 WP 保持 `>100×` 提速） |

#### (2) 后处理清理、队列与配额实测核验（2026-12-13）

| 核验项目 | 实测命令 / 路径 | 实测结果 | 状态 |
|---|---|---|---|
| EOS 临时分片目录 | `ntuples/stage225_vault_tmp/` | 不存在（**`0 B`**） | 已彻底清理 |
| 核心只读 Vault 完整性 | `ntuples/run3_physics_vault_v1` | `31,490,751,205` B（**`29.33 GiB`**，`du -sh = 30G`） | 完好无损 |
| 本地临时 SoA 缓存 | `/tmp/xcheng_s225*`（含 `/tmp/xcheng_s225_cache/`） | 已执行 `rm -rf` 并确认不存在（**`0 B`**） | 已彻底清理 |
| Condor 提交目录审计 | `~/condor/nu_muAnalysis/stage225_study/` | 已删除全部 4 个 `bundle.tar.gz` 与 `0` 个 `.root` 文件，仅保留紧凑 `.sub/.json/.log/.out/.err/.sh`（**`314 KB` / `248,770 B`**） | 合规精简 |
| Condor 运行队列 | `condor_q -allusers -constraint 'Owner=="xcheng"'` | **`0` jobs**（`0` running / `0` idle / `0` held） | 清零 |
| 个人 EOS 配额 | `XrdSecPROTOCOL=krb5 eos root://eoshome-x.cern.ch quota` | 逻辑已用 **`523.60 GB / 1.00 TB`**（物理 `1.05 TB / 2.00 TB`，**`52.36%`**，`1.11 M / 5.00 M` 文件，`vol/ino = ok`） | 健康 |
| 个人 AFS 配额 | `fs lq ~` | **`6,719,303 / 10,485,760` KB（`6.41 GiB / 10.00 GiB`，`64%` 已用）** | 健康 |

#### (3) “未测量”项目显式声明

依据 `AGENTS.md` 规范，以下项目因盲化政策或阶段范围约束在本阶段明确为**“未测量”**，未以推测替代：
1. **真实对撞数据盲盒区域（`SR-ZoneB` 及 $E_{\max} \setminus \text{Kin-SR}_{\text{nom}}$ 合成盲盒）中的实际观测事例数、未盲化包含截面中心值及 30-bin 微分截面中心值**：**未测量**（受四层盲化防火墙严格隔离，`blinding_leaked_data == 0`，须经合作组正式开盲审批后方可测量）。
2. **真实数据 `2025/p0013` 经 `PS_eff` 修复后的未盲化高动量信号区实际事例增量**：**未测量**（本阶段已在无偏 `V5` 低动量控制区实测确认 `+12.10%` 效率恢复；高动量信号区须结合 `PS_eff` 生产级重构并在开盲后验证）。
3. **FLUKA 束流垂向偏移 `+17.14 mm` 重新模拟后的 Station-3 Halbach 残余非闭合度**：**未测量**（本阶段已通过 Timing 分割线测得该偏移量并从物理上定位成因，但仍保守按未修正最大非闭合 `38.45%` 计入系统误差）。

---

### 3.9 全部 15 张 300-dpi 图表与数据产物索引

全部 **30** 项 Stage 225 持久化交付产物（15 张 300-dpi PNG + 3 份 JSON + 11 份 TSV + 1 份 YAML）均已核验存在且非空：

- **WP1 对准层析与外扩安全标定**（`workbook/stage225_study/alignment_tomo/`，9 个文件）：
  - 数据文件：[summary.json](stage225_study/alignment_tomo/summary.json)、[octant_alignment.tsv](stage225_study/alignment_tomo/octant_alignment.tsv)、[halbach_closure.tsv](stage225_study/alignment_tomo/halbach_closure.tsv)、[nlayers_tracking_audit.tsv](stage225_study/alignment_tomo/nlayers_tracking_audit.tsv)、[bridge_2526_audit.tsv](stage225_study/alignment_tomo/bridge_2526_audit.tsv)
  - 图 1.1：[fig01_ift_vn_octant_tomography.png](stage225_study/alignment_tomo/fig01_ift_vn_octant_tomography.png)（IFT 与 VetoNu 8 象限 5 谐波全时期边界层析）
  - 图 1.2：[fig02_timing_split_and_charge_lever.png](stage225_study/alignment_tomo/fig02_timing_split_and_charge_lever.png)（Timing 上下分割线 `+17.14 mm` 偏移与 $1/p$ 磁偏转杠杆臂闭合）
  - 图 1.3：[fig03_halbach_rmax_data_fluka_closure.png](stage225_study/alignment_tomo/fig03_halbach_rmax_data_fluka_closure.png)（Station-3 Halbach `r_max` 外扩环 Data/FLUKA 分动量与分电荷双比闭合）
  - 图 1.4：[fig04_nlayers_and_2526_bridge_audit.png](stage225_study/alignment_tomo/fig04_nlayers_and_2526_bridge_audit.png)（SCT $N_8/N_9$ 单层效率零悬崖验证与 `2025/p0013` 坏预簇射 `+12.10%` 恢复）
- **WP2 多类别矩形展开引擎基准**（`workbook/stage225_study/multicat_engine/`，6 个文件）：
  - 数据文件：[benchmark_summary.json](stage225_study/multicat_engine/benchmark_summary.json)、[parity_and_closure.tsv](stage225_study/multicat_engine/parity_and_closure.tsv)、[timing_breakdown.tsv](stage225_study/multicat_engine/timing_breakdown.tsv)
  - 图 2.1：[fig01_woodbury_speedup_vs_mreco.png](stage225_study/multicat_engine/fig01_woodbury_speedup_vs_mreco.png)（Rank-30 Woodbury 相对显式特征分解在 $M_{\text{reco}} = 30..490$ 的 `20.57×` 加速曲线）
  - 图 2.2：[fig02_poisson_bb_400toy_closure.png](stage225_study/multicat_engine/fig02_poisson_bb_400toy_closure.png)（乘性 Cash-Poisson + Barlow–Beeston Lite 400-Toy 覆盖率与 `38.45%` Halbach 稳定闭合）
  - 图 2.3：[fig03_inferno_annealing_convergence.png](stage225_study/multicat_engine/fig03_inferno_annealing_convergence.png)（可微移位边界 `INFERNO` 退火收敛轨迹与硬切口零偏差对齐）
- **WP3 联合 BDT、7-Class 矩形展开与双模型截面总验证**（`workbook/stage225_study/joint_bdt_xsec/`，15 个文件）：
  - 数据文件：[summary.json](stage225_study/joint_bdt_xsec/summary.json)、[frozen_s225_wps.yaml](stage225_study/joint_bdt_xsec/frozen_s225_wps.yaml)、[wp_master_model1_model2.tsv](stage225_study/joint_bdt_xsec/wp_master_model1_model2.tsv)、[per_bin30_precision.tsv](stage225_study/joint_bdt_xsec/per_bin30_precision.tsv)、[bdt_3class_and_7class_oof.tsv](stage225_study/joint_bdt_xsec/bdt_3class_and_7class_oof.tsv)、[fakedata_closure_pulls.tsv](stage225_study/joint_bdt_xsec/fakedata_closure_pulls.tsv)、[ew_ratio_and_s226_gate.tsv](stage225_study/joint_bdt_xsec/ew_ratio_and_s226_gate.tsv)
  - 图 3.1：[fig01_gate2_domain_shift_fullgeom.png](stage225_study/joint_bdt_xsec/fig01_gate2_domain_shift_fullgeom.png)（Gate 2 全几何 `CR-LowPz` 域漂移审计与脉冲宽度 `20.6×` 硬隔离前后对比）
  - 图 3.2：[fig02_3class_bdt_treeshap_interactions.png](stage225_study/joint_bdt_xsec/fig02_3class_bdt_treeshap_interactions.png)（`Model 1B` 三分类 OOF ROC 与 TreeSHAP 一阶/成对物理交互矩阵）
  - 图 3.3：[fig03_dipole_flare_and_rtgt_categories.png](stage225_study/joint_bdt_xsec/fig03_dipole_flare_and_rtgt_categories.png)（Station-3 磁偏转外扩包络与 `INFERNO` 冻结四几何类别边界分布）
  - 图 3.4：[fig04_7class_rect_unfolding_response_and_cond.png](stage225_study/joint_bdt_xsec/fig04_7class_rect_unfolding_response_and_cond.png)（均匀先验 7-Class 混淆矩阵、`H0/H1` 锐度分层与条件数 $\mathrm{cond}(M): 3.02 \to 2.425$ 压制）
  - 图 3.5：[fig05_inclusive_waterfall_model1_vs_model2.png](stage225_study/joint_bdt_xsec/fig05_inclusive_waterfall_model1_vs_model2.png)（Model I 与 Model II 包含总误差瀑布图及四步剖析消融增益）
  - 图 3.6：[fig06_30bin_precision_unreg_and_honest_tikhonov.png](stage225_study/joint_bdt_xsec/fig06_30bin_precision_unreg_and_honest_tikhonov.png)（30-Bin 无正则化主结果与诚实 Tikhonov 曲率正则逐区间精度热图与对比）
  - 图 3.7：[fig07_fakedata_out_of_model_closure_pulls.png](stage225_study/joint_bdt_xsec/fig07_fakedata_out_of_model_closure_pulls.png)（6/6 模型外极限伪数据闭合包含与 30-Bin Pull 分布）
  - 图 3.8：[fig08_ew_ratio_and_stage226_mc_gate.png](stage225_study/joint_bdt_xsec/fig08_ew_ratio_and_stage226_mc_gate.png)（电弱 $\sigma(\bar{\nu}_\mu)/\sigma(\nu_\mu)$ 截面比误差分解与 Stage 226 `SKIP_RAW_PHYS_SCAN` 门控图）

---

## 4. 阶段性结论

1. **FASER 全 Run 3 $\nu_\mu$ CC 测量架构完成代际跃升**：在完全取消 `VetoNu_total_reduced_charge`、不重扫 `30.8 TB` 原始 `PHYS`、严格维持四层盲化零泄漏（`blinding_leaked_data == 0`）与全部四大防乐观护栏 S1–S4 的苛刻约束下，旗舰工作点 **`WP_S225_RectUnfold_BB`** 将包含截面总不确定度推低至 **`4.975%`（Model I 保守处方）/ `4.782%`（Model II 数据驱动刚体处方）**，历史上首次在保守 PRD 处方下打破 `5%` 壁垒；同步将 30-bin 无正则主结果的区间均值误差相对压缩 **`-27.76%`**（`31.62% -> 22.84%`，`30/30` 区间全面改善，诚实 Tikhonov 降至 **`17.19%`**），电弱比 $\sigma(\bar{\nu}_\mu)/\sigma(\nu_\mu)$（`100–1000 GeV`）精度跃升至 **`7.46%`**（系统误差抵消 `93.19%`）。
2. **明确证明“系统误差感知多类别剖析 + 均匀先验矩形展开”远优于单分类 BDT 硬切**：`WP_S225_3ClassBDT_Cut`（`6.590%`）与 `WP_S225_RectUnfold_BB`（`4.975%`）的鲜明对照给出清晰的物理与统计结论——在几何边界系统误差占主导的高能物理测量中，直接对黑箱分类器打分硬截断会恶化本底与边界系统误差；必须以 TreeSHAP 挖掘正交物理轴，再通过多类别同时轮廓似然与超定矩形展开在位约束讨厌参数并消除迁移放大。
3. **WP1 在位硬件层析打通外扩几何的物理闭环**：证实 SCT 外沿零径迹效率悬崖（`-0.0050%`）、确立全 Run 3 亚毫米级 IFT 对准先验，并定位出 Data 与 FLUKA 间 `+17.14 ± 0.56 mm` 的 Timing 分割线垂向偏移是 Station-3 Halbach 电荷反号不对称的物理根源；同时验证 `2025/p0013` 的 `PS_eff` 修复可挽回 `+12.10%` 下游效率。
4. **工程稳健性与投资回报清晰收口**：14 轮独立 `Neon XHigh` 预审保障了严格 FP64 与零漏盲落地，6/6 模型外伪数据全部以 `< 0.50σ` 闭合，400-toy 乘性 Cash-Poisson + BB-Lite 全数收敛；Stage 226 MC 门控以 `-0.304%` 对比 `-2.5%` 门槛明确否决代价高昂的 `30.8 TB` 原始 `PHYS` 重扫（`SKIP_RAW_PHYS_SCAN`）。

---

## 5. 下一步计划

鉴于 Stage 226 已明确无需重扫 `30.8 TB` 原始 `PHYS`，后续工作聚焦于**开盲评审筹备、硬件系统误差收窄与发表级输出**：

| 序号 | 具体任务 | 所需输入 | 量化验收标准 |
|---|---|---|---|
| **1** | **合作组开盲前 Freeze & Unblinding Readiness Review（URR）材料包整理** | [frozen_s225_wps.yaml](stage225_study/joint_bdt_xsec/frozen_s225_wps.yaml)、[joint_bdt_xsec/summary.json](stage225_study/joint_bdt_xsec/summary.json)、[alignment_tomo/summary.json](stage225_study/alignment_tomo/summary.json) 及全部 15 张 300-dpi 图 | 形成冻结工作点 `WP_S225_RectUnfold_BB`（主推）与 `WP_S225_MultiCat_Full`（交叉核验）的完整 URR 审阅包；核实 4 层盲化零泄漏、6/6 伪数据闭合 `|pull| < 0.50σ`、Model I/II 双轨对照与完整 30-bin 协方差/雅可比导出格式（适配 HEPData / NN$\nu$flux）。 |
| **2** | **`y_beam +17.14 mm` FLUKA 对准复现研究以收窄保守 `38.45%` Halbach 系统误差** | WP1 [halbach_closure.tsv](stage225_study/alignment_tomo/halbach_closure.tsv)、Timing 分割线 `+17.14 ± 0.56 mm` 实测值与 FLUKA 束流/几何重加权或小样本偏移重模拟 | 验证在 FLUKA 中对齐 `+17.14 mm` 垂向束流偏移后，$\mu^- / \mu^+$ 在 `r_max ∈ [95, 125) mm` 的双比非闭合是否从 `38.45%` 显著收敛至 `< 10%`，并量化该改进对 `WP_S225_RectUnfold_BB` 包含与 30-bin 精度的进一步压低幅度（目标 Model I 包含误差推进至 `< 4.8%`）。 |
| **3** | **真实数据 `2025/p0013` 坏预簇射 `PS_eff` 修复的跨时期一致性验证** | WP1 [bridge_2526_audit.tsv](stage225_study/alignment_tomo/bridge_2526_audit.tsv)、`2025/p0013`（`81` runs / `50.01 fb^-1`）与 `2025/p0014` 未盲化 `CR-Prompt` / `CR-LowPz` 控制样本 | 确认采用 `PS_eff` 修复后 `2025/p0013` 与 `2025/p0014` 单位亮度提示缪子率与时间残差分布一致性 `< 2%`，量化是否可将 `Upgrade_2025_2026_Bridge`（当前 `1.17%`）进一步压缩至 `< 0.9%`。 |
| **4** | **合作组批准后的正式信号区开盲与 30-Bin 发表级截面测量** | 经合作组书面批准的开盲授权、冻结 [frozen_s225_wps.yaml](stage225_study/joint_bdt_xsec/frozen_s225_wps.yaml) 与单次 Condor 生产作业提取完整 Run 3 数据 | 冻结代码零修改执行开盲拟合；核验 490 维多类别拟合优度 $p$-value `> 0.05`、各讨厌参数后验 pull 均在 `±2σ` 内且无异常过约束；交付发表级包含截面、30-bin 双微分截面（无正则主表 + 诚实 Tikhonov 辅表）、完整相关矩阵及电弱比 $\sigma(\bar{\nu}_\mu)/\sigma(\nu_\mu)$。 |
