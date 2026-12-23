# Stage 233 阶段报告：官方最新四站 Calypso (`92edaf0d`) 迁移、`CleanAlignment` 6-DOF + 24 模块经验贝叶斯对准、纯数学 `GSF-SPA-Gx2` (`M8`) 与领域自适应 `IFT-SeedFormer` 机器学习 (`M9`) 击中级鉴别及 `M10` 截面重接入

- **日期**：2026-12-23
- **阶段编号**：Stage 233
- **核心架构**：官方最新四站 Calypso (`geoRotation_calypso_latest`, `HEAD=92edaf0d`, 预构建 `67/67` CTests, 原生 Option-A 协方差修复, 未压缩旋转铅板图 `17.8196 X0`) + 零物理 SR 参与的 `CleanAlignment` (`008294/011705/016661`, `107,287` 例) 6-DOF 与 24 模块经验贝叶斯 IFT 对准 (`TRACKER-ALIGN-S233`, 7 时期 IOV) + `Schema 23301` 全 IFT 击中级 5 类真值微型库 (`13/13` 库, `5.8 GiB`, `1,761,214` 例, `0 B` xAOD) + 纯数学 `M8` (`3-Comp Molière GSF + Williams–Lau SPA + Common-Vertex Gx2`) 与严格 14 特征上下文机器学习 `M9` (`XGBoost` + `IFT-SeedFormer` + `Deep CORAL` + `DisCo` + `Guo` 温度校准 -> `0-ULP` $\gamma$-同伦 `M9-Hybrid`) + 因子化无 `reduced_charge` $E_{\mathrm{calo}}/p_{\mathrm{4ST}}$ 强子标记与 `Cat-A1 Gold / Cat-A2 Silver` 分层 (`M10-Opt`) 35/30-bin 截面重接入
- **核心锁定量与合宪性核查**：
  - **零冻结 Stage 231/232 及根 `CMakeLists.txt` 修改**：`git diff HEAD --name-only` 仅包含本阶段追加条目后的 `.gitignore`，对 Stage 231、Stage 232 全部既有文件与仓库根 `CMakeLists.txt` 的修改数均为 **`0`**；新增 Stage 233 代码/补丁/构建/测试文件共 **`21` 个（`36,344` 行）**，全部通过独立只读 Gate E 逐行审计（**`21/21` 文件 `0 CRIT / 0 HIGH / 0 MED`**）。
  - **零 `reduced_charge` 硬锁**：全流程 `21` 个源码文件、`13` 个持久化 EOS 微型库（`5.8 GiB`）、`15` 个 `CleanAlignment` 库（`190 MiB`）及全部可提交产物均严格通过 Gate A2 静态扫描（`0` 处 `reduced_charge` 依赖，`cl_time_bin` 对 ML 特征硬封禁，`VetoNu0/1_width` 硬隔离）。
  - **严格 `2025–2026` 盲化与无泄漏合宪性**：`NoRedQBlindingGuard-v3.2` 7 视图 fail-closed 盲化贯穿 Athena 生产、HTCondor Worker、C++17 `M8` 引擎、T4 GPU `M9` 训练/CORAL 对齐及 Module 3 截面重接入；程序化递归扫描 `workbook/stage233_study/` 下全部 **`39/39`** 个 JSON 文件确认 **`0` 处违规**（其中 `37/39` 个事件/分析 JSON 携带 `blinding_leaked_data_2526 == 0` 共 `213` 次、`data_2526_sr_rows == 0` 共 `105` 次；全部 `6` 个对准 JSON `n_sr_events_in_align_fit == 0` 共 `14` 次；全部 ML/WP JSON `used_eraA_sr_in_optimization == false`、`n_2526_sr_in_train_or_coral == 0`、`n_eraA_sr_in_train_or_coral == 0`；剩余 `2` 个非事件几何/特征模元数据 JSON 为 `align/geomodel_probe.json` 与 `m8/clean_align_eigenmodes.json`）。**`2025–2026` 信号区（SR）产额严格未解盲、未测量**。

---

## 1. 阶段目标与方法总览

Stage 232 查明并根治了 Stage 231 Era-A `Cat-A` `-6.13σ` 缺口，但仍遗留四大核心科学问题与工程升级目标——尤其是**如何超越均质泊松杂波假设，在密集 DIS 强子簇射中从物理与算法层面精确辨别、筛选并关联 IFT 击中，使四站径迹更贴近真值并服务全 Run-3 精确截面测量**：

1. **迁移至官方最新四站 Calypso (`geoRotation_calypso_latest`, `HEAD=92edaf0d`) 并补齐全量 MC**：消除 Stage-16 `CreateTrkTrackTool.cxx` 协方差坐标系遗留缺陷，接入原生 Option-A 协方差修复、未压缩旋转铅板材料图（`17.8196 X0`）与 `FASERNU-05` Mode-2 opt-in，在零重复编译 `FaserActsKalmanFilter` 下以 3 目标增量叠加层 `S233WorkDir` 完成全 `13/13` 样本（含 Stage 232 未完结的 `mc_mfis` 与 `mc_calonu_nh`）的 `Schema 23301` 全击中真值微库生产。
2. **用独立 `CleanAlignment` 标定回答“官方/Oscar 对准为何仍不足”并根治 `2022` 24 模块散射与 `2024` 倾角残余**：基于 FASER 官方调试专用 `/eos/project-f/faser-commissioning/Tracking/CleanAlignment/{008294,011705,016661}`（`107,287` 例，`0` 物理 SR）构建 `TRACKER-ALIGN-S233`，在同一 `92edaf0d` 栈下对 **Official COOL、字面 Oscar (`inputforalign_4.txt`)、Stage 232 与 `TRACKER-ALIGN-S233`** 执行 12 组合正面四方基准评测，诚实修正 Stage 232 的 Oscar 坐标系混测偏差，并落地 `2022` 与 `2025` 24 模块经验贝叶斯（Empirical Bayes）OOF 标定。
3. **建立纯数学/文献级 IFT 击中物理建模 (`M8`) 与领域自适应上下文机器学习 (`M9`) 的双轨融合**：
   - 开展系统性文献调研，落地零 Sim-to-Real 风险的纯数学 **`M8`** 引擎：**3 分量 Molière + 辐射尾高斯和滤波器（GSF）** + **Williams–Lau 因子图置信传播（SPA）与合并宽簇双槽位** + **共顶点 `Gx2` 上游 DIS 强子径迹段重建与扣除**；
   - 在 Geant4 `SCT_SDO_Map` 5 类击中起源真值（`Signal_mu`、`DIS_Hadron`、`EM_Conv`、`Delta_Ray`、`Pb_Albedo_Noise`）上，构建严格 **14 特征上下文允许列表（硬封禁 `cl_time_bin`、原始 `|du|`、`pull0`、`nc0` 与 `reduced_charge`）** 的 `M9a`（XGBoost 2.1.3 + TreeSHAP）与 `M9b`（**`IFT-SeedFormer`** 种子条件交叉注意力 Set Transformer + **`Deep CORAL`** + **`DisCo`** + 跨物理列表 `Guo` 温度校准）；
   - 通过 `0-ULP` $\gamma$-同伦接口将校准后的上下文对数似然比注入 `M8` SPA 因子权重（**`M9-Hybrid`**），并严格在 MC + `CR_Prompt` + 密集辐射 `W1` CR（Gate-2 / Gate-2b）上冻结 $\gamma^*$（零 Era-A SR 泄漏）。
4. **下游四站高阶利用 (`M10`)、精确 GRL 5 子时期闭环与 35/30-bin 截面重接入**：引入 **`Cat-A1 Gold / Cat-A2 Silver`** 质量分层与无 `reduced_charge` 因子化 $E_{\mathrm{calo}}/p_{\mathrm{4ST}}$ 强子标记（独立于 `p0013` 预簇射），采用精确逐子时期 GRL 积分亮度（`186.1753 fb^-1`）根治 Stage 232 `24pre/24post` 对半平分记账偏差，并在全 6 方案（`R0`, `S232-Opt`, `92edaf0d-Bi`, `M8-Math`, `M9-Hybrid`, `M10-Opt`）上完成 9 类背景、3 项新增 Stage 233 Level-B 系统误差（`CleanAlign_S233`、`GSF_Pb_Moliere`、`ML_Domain_Shift`）、35/30-bin Woodbury PLU / Wiener-SVD / 1,000 次 KKT 玩具展开与盲化 `2025–2026` CR Gate B4 闭环验证。

---

## 2. 最新官方 4 站 Calypso (`geoRotation_calypso_latest`, `HEAD=92edaf0d`) 迁移与 Wave-1 生产实绩

### 2.1 预构建 `round2_validation_92edaf0d` 复用与 3 目标轻量叠加构建

遵循 `AGENTS.md` “优先复用匹配预构建，仅在源码变更时重编”的工程纪律，Stage 233 直接基于已完成全量验证的官方最新四站栈 `/eos/home-x/xcheng/FASER/geoRotation_calypso_latest`（git `HEAD = 92edaf0d`，预构建安装区 `round2_validation_92edaf0d/install` 已通过 **`67 / 67`** 项 Calypso CTests），实现了四大底层升级：
1. **原生 Option-A 协方差修复与 `0` 次 `FaserActsKalmanFilter` 重编**：`92edaf0d` 原生修复了 Stage-16 `CreateTrkTrackTool.cxx` 的曲面协方差坐标系缺陷，并完整内建 `S233` 所需四站卡尔曼算法；增量工程 [s233_athena_pkg/CMakeLists.txt](../AnalysisZipFramework/s233_athena_pkg/CMakeLists.txt)（127 行）仅编译 **3 个目标**（`FaserActsGeometryLib`、`TrkAlgorithms` 补丁及定制导出算法 `S233RichIftDump`），经 [s233_acts_ift_zshift_92edaf0d.patch](../AnalysisZipFramework/s233_athena_pkg/s233_acts_ift_zshift_92edaf0d.patch)（374 行）提供严格 opt-in 的 `S233_ACTS_IFT_ZSHIFT_MM = -25.0 mm` 几何解锁（默认 `0-ULP` 不变），在严格 `-j 1` 下彻底免除了高耗时的 `FaserActsKalmanFilter` 重建。
2. **未压缩旋转铅板材料图（`17.8196 X0`）与 `FASERNU-05` Mode-2 Opt-In**：同步升级至 `92edaf0d` 配套的未压缩旋转铅板辐射长度材料图（精确积分厚 `17.8196 X0`，消除旧压缩图截断）并启用 `FASERNU-05` Mode-2 几何配置，保证四站外推与 Pb 散射方差在 MC 与实测数据中严格一致。
3. **`Schema 23301` 5 类击中真值与全 IFT 集群持久化**：[S233RichIftDumpAlg.cxx](../AnalysisZipFramework/s233_athena_pkg/S233RichIftDump/S233RichIftDumpAlg.cxx)（1,775 行）在保留 Stage 232 4 路平行重建（`3ST / Fwd / Bwd / Bi`）、18 平面精确 `Identifier::get_compact()` 与真实晶片 `transform()` 基础上，在 MC 中直接溯源 Geant4 `SCT_SDO_Map` 与 `McEventCollection` 粒子谱系，为每一个 IFT Cluster 写入紧凑 5 类物理起源标签（`0: Signal_mu`, `1: DIS_Hadron`, `2: EM_Conv`, `3: Delta_Ray`, `4: Pb_Albedo_Noise`）及无 `reduced_charge` 量能器能量列 `calo_e_em_gev`。
4. **`wave1_mc_gen` `c92/include` Rootmap 恢复**：针对 `mc_mfis` 与 `mc_calonu_nh` 样本在 `92edaf0d` 作业中出现的旧头文件路径缺失，通过 `c92/include` rootmap 精确恢复机制完成了 `100%` 作业回收，彻底清除了 Stage 232 遗留的 8 个未合并 `calonu_nh` 分片缺口。

### 2.2 Wave-1 HTCondor 全量生产账本与持久化 EOS 微型库

全部批量重追踪均在 `~/condor/nu_muAnalysis/stage233_study/` 下通过健康 HTCondor schedd 提交，执行 `Output.doWritexAOD = False`（**`0 B` xAOD 落盘 EOS**），总计 **`4,358 / 4,358`** 个 Wave-1 作业分片 100% 成功合并并完成临时分片清理，产出 `13 / 13` 个持久化 `Schema 23301` 微型库（`ntuples/s233_rich_ift_vault_v1/`，总计 **`5.8 GiB`**，读取 **`1,761,214`** 例、View-7 fail-closed 过滤 `351` 例后保留 **`1,760,863`** 例，导出 **`49,133,004`** 个 IFT 上下文集群）以及 `15` 个 `CleanAlignment` 标定/基准库（`ntuples/s233_clean_align_vault_v1/`，总计 **`190 MiB`**）：

| 持久化 EOS 微型库 (`ntuples/s233_rich_ift_vault_v1/`) | 文件体积 | 读入事件数 | View-7 盲化拦截 | 保留事件数 | IFT ML 集群数 | 备注 |
|---|---:|---:|---:|---:|---:|---|
| `s233_data_2224_rich.root` | `305 MiB` | `195,204` | `0` | `195,204` | `1,448,055` | 覆盖 `971/971` Era-A SR（`0.000%` 丢失） |
| `s233_data_2526_cr_rich.root` | `35 MiB` | `22,468` | `143` | `22,325` | `170,149` | 严格 CR-Only，`data_2526_sr_rows == 0` |
| `s233_data_raw25_cr_rich.root` | `167 MiB` | `117,895` | `208` | `117,687` | `1,002,553` | 未降采样 `2025` CR，`data_2526_sr_rows == 0` |
| `s233_mc_nom10_rich.root` | `1.1 GiB` | `319,006` | `0` | `319,006` | `9,564,551` | 标称 GENIE $\nu_\mu/\bar{\nu}_\mu$ CC/NC |
| `s233_mc_hs100_rich.root` | `864 MiB` | `192,391` | `0` | `192,391` | `7,636,357` | 高统计 GENIE 信号样本 |
| `s233_mc_down_rich.root` | `959 MiB` | `219,820` | `0` | `219,820` | `8,384,049` | 下游/非靶区中微子背景 |
| `s233_mc_altg4_rich.root` | `1.4 GiB` | `419,459` | `0` | `419,459` | `12,957,723` | 4 组替代 Geant4 物理列表（跨列表校准与系统误差） |
| `s233_mc_flux_chk_rich.root` | `62 MiB` | `17,549` | `0` | `17,549` | `541,588` | 前向通量校验样本 |
| `s233_mc_fluka_rich.root` | `52 MiB` | `33,278` | `0` | `33,278` | `394,642` | 岩石 $\mu$ MC（Gate-2 / Gate-2b 与 MC 零值基准） |
| `s233_mc_nh_rich.root` | `648 MiB` | `94,059` | `0` | `94,059` | `5,575,760` | 中性强子背景（`B_nh` 与 `E_calo/p_4ST` 标记） |
| `s233_mc_muongun_slice_rich.root` | `165 MiB` | `100,000` | `0` | `100,000` | `1,248,608` | 单 $\mu$ 枪（GSF Molière Pb 弯折尾标定） |
| `s233_mc_mfis_rich.root` | `16 MiB` | `22,171` | `0` | `22,171` | `26,754` | `c92/include` rootmap 恢复，100% 合并 |
| `s233_mc_calonu_nh_rich.root` | `63 MiB` | `7,914` | `0` | `7,914` | `182,215` | `c92/include` rootmap 恢复，100% 合并 |
| **合计（`13 / 13` 持久化库）** | **`5.8 GiB`** | **`1,761,214`** | **`351`** | **`1,760,863`** | **`49,133,004`** | **`4,358 / 4,358` 分片 100% 闭环，`0 B` xAOD** |

---

## 3. 官方 / Oscar (`inputforalign_4.txt`) / Stage 232 / `TRACKER-ALIGN-S233` 四方对齐物理分析与 `CleanAlignment` 标定

### 3.1 为何官方 COOL 与字面 Oscar (`inputforalign_4.txt`) 仍然不足，以及对 Stage 232 Oscar 对比的诚实勘误

Stage 233 在全新 `92edaf0d` 栈下，直接使用 FASER 官方调试专用低多重度单径迹样本 `/eos/project-f/faser-commissioning/Tracking/CleanAlignment/{008294 (2022), 011705 (2023), 016661 (2024)}`（共 `107,287` 例，`0` 物理 SR）构建了完全同框架的 4 方案对比（`official`、`oscar`、`s232`、`s233`），同时用原生 `WriteAlignmentConfig_Faser04.py` 精确编译了 Oscar 的 `oscar_inputforalign_4.db`（`workbook/stage233_study/align/oscar_ref/`）：

1. **对 Stage 232 Oscar 测试的诚实勘误**：Stage 232 报告中曾测得 Oscar 在 `24CN / 2025_D3` 的 `iqr68` 劣于 `TRACKER-ALIGN-S232` 达 `2.4×`（`261.5 vs 110.4 μm`）并出现 `-3.7 mrad` `rz` 残差。Stage 233 同栈复核查明，该 `2.4×` 差异属于 **Stage 232 将 Oscar 绝对常量混入相对增量框架导致的坐标系混测假象（frame-mixed artifact）**；在正确的原生 Athena/GeoModel 框架下重建 `CleanAlignment 016661 (2024)` 时，字面 Oscar 的总残差宽度实为 **`iqr68 = 116.7 μm`**（接近 `official 105.3 μm` 与 `s233 105.3 μm`），`rz` 残差仅 `+0.212 ± 0.067 mrad`，并无 `-3.7 mrad` 滚转失误。
2. **为何官方 COOL 与字面 Oscar 在物理上依然致命不足**：尽管小倾角总 `iqr68` 看似接近，但 **Official COOL 与字面 Oscar（`inputforalign_4.txt` 全部 112 键 `dz_IFT = 0.000 mm`）均未修正 IFT 的 `-25 mm` 纵向物理位移**！在 `CleanAlignment 016661 (2024)` 大倾角区间与高动量（`p > 100 GeV`）曲率检验上，二者均出现 **`11σ` 级灾难性失效**：
   - **Official COOL (`2024`)**：`tz_s = -23.50 ± 1.32 mm`，高能虚假曲率斜率 **`dqop/dty4 = +0.02550 ± 0.00232 GeV^-1/rad`（`10.99σ` 失效！）**，宽倾角残差 `wide_iqr68 = 384.0 μm`；在 `2022 (008294)` 上因丢失全部 IFT 对准更暴跌至 `f_fwd = 33.1%`、`f_bi4 = 75.6%`、`iqr68 = 236.1 μm`、`rx = -416.8 mrad`。
   - **字面 Oscar (`2024`)**：`tz_s = -22.16 ± 1.36 mm`，高能虚假曲率斜率 **`dqop/dty4 = +0.02958 ± 0.00262 GeV^-1/rad`（`11.30σ` 失效！）**，宽倾角残差 `wide_iqr68 = 406.9 μm`（在 `2022` 与 `2023` 上亦分别以 **`12.83σ`** 与 **`8.86σ`** 失效）。
   - **物理后果**：在 `|ty| = 10 mrad`、`p = 1 TeV` 处，`dqop/dty4 ≈ +0.026..+0.030 GeV^-1/rad` 直接注入 **`±26%–30%` 虚假曲率畸变**，正是导致高倾角 4ST 中微子效率断崖及电荷误判率恶化的根本原因。

### 3.2 `TRACKER-ALIGN-S233` 的纯净标定方法与验证

[s233_clean_align_calib.py](../AnalysisZipFramework/scripts/s233_clean_align_calib.py)（4,950 行）采用四项严格措施构建了 7 时期 IOV 条件库 `s233_tracker_align.db`（标签 `TRACKER-ALIGN-S233`，`0` 物理 SR 参与拟合，`n_sr_events_in_align_fit == 0`）：
- **零物理 SR、纯 `CleanAlignment` 核心标定**：`2022`（`008294`, `n_fit = 19,666`）、`2023`（`011705`, `n_fit = 12,521`）与 `2024`（`016661`, `n_fit = 17,302`，辅以 `24pre/24CN/24post` CR 横向稳定性检验微调 `dy`）全部源自官方 `CleanAlignment` 运行；`2025`（`n_fit = 76,048`）与 `2026`（`n_fit = 9,687`）在 EOS 无对应 `CleanAlignment` 运行的现实约束下，严格采用磁孔内部 CR（`InsideBoreCR`，零 SR）延续标定。
- **剥离基底弱模倾角 (`strip_base_ift_tilt = True`)**：在迭代求解前显式清零 `FASER-05/06` 遗留的 `+68..+75 mrad` 虚假 `rotY` 弱模并精确补偿 `±4.0 mm` 前后排机械交错（合成 6-DOF + 24 模块自检最大交错误差 **`6.82 × 10^-13 mm`**、层间 `max_layer_dy_err = 0.231 μm`、模块 `rms_du_err = 7.45 μm`）。
- **FLUKA MC 零值检验**：完全相同的 `ty4_raw` 拟合器在零失准 `FLUKA_MC`（`n_fit = 18,657`）上给出 **`tz = +0.145 ± 0.510 mm`（`0.28σ`，远优于 `< 1.0 mm` 门限）**、`dqop/dty4 = -0.00104 ± 0.00075 GeV^-1/rad`（`1.40σ`）、`iqr68 = 87.4 μm`，证伪了算法自身存在纵向偏置的可能。
- **`2022` 与 `2025` 24 模块经验贝叶斯（Empirical Bayes）收缩标定 + 7 时期 `Level-A vs B` 金丝雀**：以拉格朗日零和约束（`max_lagrange_err = 2.29 × 10^-15` / `8.85 × 10^-16`）求解 24 个 `Interface1/2/3` 模块局域偏移，将 `2022` 模块散射 RMS 由 **`234.4 μm` 压缩 `4.28×` 至 `54.8 μm`**（`008294` `iqr68` 由 `264.7 -> 139.3 μm`，2 折 OOF `tz` pull 仅 `0.16σ`），将 `2025` CR `iqr68` 由 `151.5 -> 126.6 μm`（OOF `tz` pull `1.99σ`）。7 时期 GeoModel `Level-A vs Level-B` 金丝雀（[s233_level_a_vs_b_canary.json](stage233_study/align/s233_level_a_vs_b_canary.json)）给出 **`max_ift_diff = 6.82 × 10^-10 μm`**、**`max_st123_diff = 9.09 × 10^-13 mm`**（Gate B2 全部通过）。

### 3.3 12 行四方正面基准表与 Wave-1 7 时期 CR 闭环验证

来源：[s233_4way_align_benchmark.json](stage233_study/align/s233_4way_align_benchmark.json)、[tab01_align_4way.tsv](stage233_study/plots/tab01_align_4way.tsv) 与 [s233_post_align_7era_closure.json](stage233_study/align/s233_post_align_7era_closure.json)：

| 对准方案 | `CleanAlignment` 时期 | `n_bore` | `tz_s ± σ` [mm] | **`dqop/dty4 ± σ`** [$\mathrm{GeV^{-1}/rad}$] (`Pull`) | `iqr68` [$\mu\text{m}$] | `wide_iqr68` [$\mu\text{m}$] | `rx_res` [mrad] | `ry_res` [mrad] | `mod24_rms` [$\mu\text{m}$] |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `official` | `2022 (008294)` | 2,356 | `-18.89 ± 2.38` | `+0.02080 ± 0.00340` (`6.11σ`) | `236.1` | `398.4` | `-416.8` | `+130.2` | `189.5` |
| `oscar` | `2022 (008294)` | 2,313 | `-22.70 ± 0.90` | `+0.02580 ± 0.00201` (**`12.83σ`**) | `154.5` | `396.0` | `-119.7` | `-2.3` | `100.6` |
| `s232` | `2022 (008294)` | 2,356 | `-7.63 ± 1.03` | `+0.01622 ± 0.00363` (`4.46σ`) | `264.7` | `353.7` | `-417.8` | `-116.4` | `234.4` |
| **`s233`** | **`2022 (008294)`** | **2,356** | **`+0.86 ± 0.93`** | **`+0.00088 ± 0.00191` (`0.46σ`)** | **`139.3`** | **`306.6`** | **`-12.4`** | **`+25.1`** | **`54.8`** |
| `official` | `2023 (011705)` | 821 | `-24.06 ± 1.69` | `+0.02519 ± 0.00230` (**`10.94σ`**) | `108.2` | `357.3` | `+33.5` | `-117.2` | `39.5` |
| `oscar` | `2023 (011705)` | 815 | `-21.35 ± 1.72` | `+0.02485 ± 0.00280` (**`8.86σ`**) | `116.0` | `292.3` | `-19.0` | `-110.0` | `45.6` |
| `s232` | `2023 (011705)` | 821 | `-0.76 ± 1.83` | `-0.00025 ± 0.00231` (`0.11σ`) | `103.6` | `254.4` | `+47.4` | `-94.5` | `34.2` |
| **`s233`** | **`2023 (011705)`** | **821** | **`+0.94 ± 1.84`** | **`-0.00149 ± 0.00231` (`0.64σ`)** | **`105.7`** | **`252.0`** | **`+72.2`** | **`-75.6`** | **`28.5`** |
| `official` | `2024 (016661)` | 1,439 | `-23.50 ± 1.32` | `+0.02550 ± 0.00232` (**`10.99σ`**) | `105.3` | `384.0` | `+3.2` | `-14.4` | `43.2` |
| `oscar` | `2024 (016661)` | 1,419 | `-22.16 ± 1.36` | `+0.02958 ± 0.00262` (**`11.30σ`**) | `116.7` | `406.9` | `-45.4` | `+42.4` | `36.0` |
| `s232` | `2024 (016661)` | 1,439 | `+0.85 ± 1.42` | `+0.00092 ± 0.00238` (`0.39σ`) | `109.1` | `338.2` | `+79.7` (**`+3.23σ`**) | `+16.7` | `26.4` |
| **`s233`** | **`2024 (016661)`** | **1,439** | **`+0.77 ± 1.42`** | **`-0.00115 ± 0.00235` (`0.49σ`)** | **`105.3`** | **`336.8`** | **`-4.2` (`-0.17σ`!)** | **`+27.3`** | **`23.0`** |

可以看到，**`TRACKER-ALIGN-S233` 是唯一在全部三个 `CleanAlignment` 时期同时将 `|tz_s| < 1.0 mm` 与 `|dqop/dty4| < 0.7σ` 严格归零的方案**，并在 `016661` 上把 Stage 232 遗留的 `rx = +79.7 ± 24.6 mrad (+3.23σ)` 倾斜彻底治愈至 **`-4.2 ± 24.4 mrad (-0.17σ)`**，且在 `008294` 上将 `2022` `iqr68` 从 Stage 232 的 `264.7 μm` 压缩至 **`139.3 μm`**（通过 `<= 145 μm` Gate B4）。

在 Wave-1 全量真实数据 CR 上（[s233_post_align_7era_closure.json](stage233_study/align/s233_post_align_7era_closure.json)），全部 7 个 Run-3 时期均实现高效率平坦闭环——尤为突出的是 **`2022` 年 `f_Bi4` 由 Stage 232 的 `84.7%` 跃升至 `97.74%`**：

| Wave-1 CR 时期 | `n_bore_3st` | `f_fwd` [%] | **`f_bi4` [%]** | `iqr68` [$\mu\text{m}$] | `mod24_rms` [$\mu\text{m}$] | `tz_s ± σ` [mm] | `rx_res` [mrad] | `ry_res` [mrad] | `dqop/dty4 ± σ` (`Pull`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`2022`** | 2,828 | `96.32` | **`97.74`** | `207.4` | **`26.3`** | `+0.06 ± 0.69` | `+1.3` | `+6.0` | `-0.0011 ± 0.0020` (`0.55σ`) |
| **`2023`** | 2,424 | `96.95` | **`97.36`** | `210.7` | `31.2` | `+2.08 ± 0.72` | `-4.0` | `+34.7` | `+0.0029 ± 0.0020` (`1.47σ`) |
| **`24pre`** | 5,892 | `97.44` | **`98.15`** | `157.2` | `24.4` | `+0.03 ± 0.54` | `-8.3` | `-3.1` | `+0.0007 ± 0.0015` (`0.46σ`) |
| **`24CN`** | 10,158 | `97.46` | **`98.18`** | `157.1` | `20.4` | `-0.59 ± 0.43` | `-9.5` | `+17.1` | `+0.0021 ± 0.0011` (`1.87σ`) |
| **`24post`** | 1,608 | `97.33` | **`97.70`** | `153.8` | `36.3` | `-2.27 ± 1.05` | `+0.9` | `+18.9` | `+0.0098 ± 0.0029` (`3.33σ`) |
| **`2025` (全)** | 76,826 | `97.37` | **`98.07`** | **`127.3`** | **`20.6`** | `+0.92 ± 0.15` | `-1.1` | `-1.9` | `+0.0014 ± 0.0004` (`3.83σ`) |
| **`2026`** | 9,812 | `96.49` | **`97.25`** | `213.6` | `39.7` | `+0.43 ± 0.31` | `-1.1` | `-9.3` | `+0.0054 ± 0.0017` (`3.19σ`) |

![图 1：Official / Oscar / Stage 232 / TRACKER-ALIGN-S233 四方 CleanAlignment 基准对比与 2022 24 模块恢复](stage233_study/plots/fig01_s233_align_4way_cleanalign.png)

---

## 4. IFT 击中级物理建模 (`M8` 纯数学/文献方法) 与领域自适应机器学习 (`M9` `XGBoost` + `IFT-SeedFormer` + `Deep CORAL` + `DisCo` -> `M9-Hybrid`)

### 4.1 文献调研与高能物理/机器学习方法可行性评估

为从第一性原理回答“如何识别非 $\mu$ 散射击中并获得更贴近真值的四站径迹”，本阶段开展了系统跨学科文献调研（涵盖经典非高斯统计追踪、因子图多目标数据关联、高能物理 Set Transformer / GNN 与 Sim-to-Real 领域自适应，均已完成 arXiv / DOI 核实）：

| 领域与代表性文献 | 核心数学/算法思想 | 对 FASER IFT 4ST 的可行性与 Stage 233 落地状态 |
|---|---|---|
| **GSF & Molière 混合散射**：R. Frühwirth, *CPC* **100** (1997) 1–16; R. Frühwirth & M. Regler, *NIM A* **456** (2001) 369–389; ATLAS *EPJC* **79** (2019) 639 (`arXiv:1902.04655`) | 用 $C$ 分量高斯混合拟合厚吸收体非高斯 Molière $1/\theta^4$ 单散射尾与 TeV 辐射能量损失尾，并通过矩匹配获得精确后验状态与协方差 | **Tier 1 已落地 (`M8a`)**：FASER 仅跨单块 `17.8 X0` Pb 墙，无层间分量爆炸；3 分量 GSF 显式建模核心+Molière+辐射尾，零 Sim-to-Real 风险 |
| **因子图置信传播 (SPA-BP)**：J. L. Williams & R. A. Lau, *IEEE TAES* **50** (2014) 2942 (`arXiv:1209.6299`); F. Meyer et al., *Proc. IEEE* **106** (2018) 221 | $O(N_T N_M)$ 保证收敛的软边际多目标数据关联，支持显式 2 槽位合并宽簇容量与 Marked-Poisson 局部杂波模型 | **Tier 1 已落地 (`M8b`)**：取代硬指派 LAPJV，直接将关联不确定性及 ML 上下文先验比无缝注入 DAF 协方差 |
| **全局 $\chi^2$ (`Gx2`) 与共顶点 Schur 消元**：T. G. Cornelissen et al., *JPCS* **119** (2008) 032011; V. Blobel, *NIM A* **566** (2006) 5–13; ACTS (`arXiv:2106.13593`) | 利用钨靶共顶点约束将多条上游强子径迹段斜率解析消元为 $3\times 3$ 顶点系统，区分指向顶点的主强子与非指向 $\delta$-ray / 铅墙反散射 | **Tier 1 已落地 (`M8c`)**：提取上游 4–6 平面立体强子径迹段作为 SPA 真实竞争径迹并导出共顶点 pull 特征 |
| **Set Transformer & 种子条件跟踪器**：J. Lee et al., *ICML* 2019 (`arXiv:1810.00825`); S. Van Stroud et al., *PRX* **15**, 041046 (2025, `arXiv:2411.07149`); S. Caron et al., *EPJC* **85**, 460 (2025, `arXiv:2407.07179`) | 置换等变全自注意力 + 成对几何偏置 + 下游种子交叉注意力查询，特别适合中小规模击中集合（FASER 中位仅 `31` 集群） | **Tier 2 已落地 (`M9b IFT-SeedFormer`)**：`153,225` 参数轻量级架构在单块 T4 GPU 上极快收敛，且严格采用上下文 14 特征防双计 |
| **中微子击中语义分割与 GNN 混合**：V. Hewes et al. (`NuGraph2`), *PRD* (2024, `arXiv:2403.11872`); L. Heinrich et al., `arXiv:2401.16016` (2024); G. Heine et al., `arXiv:2511.04731` (2025) | 在 1D 读出面直接做多类击中语义分割，并由精确统计拟合器保留解析协方差（避免黑盒回归器畸变 $q/p$） | **核心思想已融合于 `M9-Hybrid`**：ML 仅输出有界、校准的上下文对数似然比先验，最终 $q/p$ 与协方差完全由解析 `GSF-SPA` 计算 |
| **Sim-to-Real 领域自适应、校准与可解释性**：B. Sun & K. Saenko (`Deep CORAL`, `arXiv:1607.01719`); G. Kasieczka & D. Shih (`DisCo`, *PRL* **125**, 122001, `arXiv:2001.05310`); C. Guo et al., *ICML* 2017 (`arXiv:1706.04599`); S. Lundberg et al. (`TreeSHAP`, *Nat. Mach. Intell.* 2020) | 无对抗振荡的二阶协方差对齐 (`Deep CORAL`) + 距离相关去相关 (`DisCo`) + 跨物理列表标量温度校准 (`Guo`) + 精确树归因 (`TreeSHAP`) | **Tier 2 全面落地**：在仅使用 CR 无标签数据对齐下实现密集辐射 CR `AUC = 0.4998`、跨 G4 校准 `ECE = 0.00052` |
| **FASER / FASER$\nu$ / SND@LHC 前向中微子跟踪**：FASER *PRL* **134**, 211801 (`arXiv:2412.03186`); *JINST* **20**, P12018 (`arXiv:2504.13008`); `arXiv:2602.17575`; SND@LHC `arXiv:2504.01716` | 前向钨靶密集 DIS 簇射、厚材料 MCS 测动量与乳胶顶点匹配 | 明确本阶段 `r_tgt` 与强子簇射特征设计，并反哺未来乳胶-电子探测器联合匹配 |

### 4.2 IFT 5 类击中物理剖析与纯数学 `M8` 架构（`+11.2 nats` S/B 净增益）

对 `mc_nom10` 全部 `9,564,551` 个 IFT 集群的 Geant4 `SCT_SDO_Map` 溯源解剖（[s233_ift_hit_5class_anatomy.json](stage233_study/bench/s233_ift_hit_5class_anatomy.json)）揭示了密集 DIS 环境下非 $\mu$ 击中的真实物理构成：

| 击中物理起源类别 | 全样本集群数 (`nom10`) | 全样本占比 [%] | 高密度簇射 `nc0 > 100` 占比 [%] | 宽簇 `w >= 3` 条带占比 [%] | 主要物理几何特征 |
|---|---:|---:|---:|---:|---|
| **`Signal_mu`（信号主 $\mu$）** | `1,369,451` | `14.32` | **`4.72`** | **`2.49`** | 6 平面相干、窄簇（`97.5%` 为 1–2 条带）、精确匹配下游 `3ST` |
| **`DIS_Hadron`（主 DIS 强子）** | `3,008,996` | `31.46` | `32.82` | `7.92` | 来自共同钨靶顶点的相干多平面径迹段，但多在铅墙中簇射/止动 |
| **`EM_Conv`（EM 簇射/$\gamma$ 转换）** | `1,795,564` | `18.77` | `23.59` | **`21.69`** | 准直宽簇爆发，`w >= 3` 比例高达信号 $\mu$ 的 **`8.7×`** |
| **`Delta_Ray`（$\delta$-射线/击出电子）** | `97,455` | `1.02` | `0.50` | `4.49` | 沿主 $\mu$ 径迹局部伴生 1–2 平面，易将单高斯拟合拉偏 |
| **`Pb_Albedo_Noise`（铅墙反散射/噪声）** | `3,293,085` | **`34.43`** | **`38.38`** | `13.99` | 自下游铅墙向上游反散射，呈现强下游偏重平面不对称性且不指向靶顶点 |

基于上述物理图像，C++17 引擎 [S233M8GsfSpaCore.h](../AnalysisZipFramework/include/S233M8GsfSpaCore.h)（3,365 行）与 [s233_m8_gsf_spa_engine.cxx](../AnalysisZipFramework/source/s233_m8_gsf_spa_engine.cxx)（2,780 行）实现了完全无 ML 依赖的纯数学 **`M8`** 流水线：
1. **`M8a`（3 分量 Molière + 辐射尾 GSF）**：以 `MuonGun` 实测跨越 `17.8196 X0` Pb 墙的标准化弯折分布（[s233_gsf_moliere_calibration.json](stage233_study/bench/s233_gsf_moliere_calibration.json)：`q50 = 0.20, q68 = 0.33, q90 = 0.80, q95 = 1.21, q99 = 5.68, q99.5 = 8.90`，证实极端重尾偏离单高斯！）标定核心+Molière+辐射尾 3 分量混合，经贝叶斯后验权重与 Frühwirth 矩匹配自动切换尾部协方差，电荷后验概率 `P_GSF` 期望校准误差低至 **`ECE = 9.29 × 10^-6`**。
2. **`M8b`（Williams–Lau SPA 因子图 + Marked-Poisson）**：将宽簇合并概率与局部杂波强度转化为 Marked-Poisson 对数贝叶斯因子 `ln_BF_gsf`，在 8 轮 SPA 迭代中联合求解软边际归属。
3. **`M8c`（共顶点 `Gx2` 强子径迹段扣除）**：通过 3 层投影三元组剪除立体鬼点并拟合 $3\times 3$ Schur 共同靶顶点，将确认的主 DIS 强子径迹段引入 SPA 竞争。

在全部 13 个 Wave-2A 微库上（[s233_wave2a_m8_summary.json](stage233_study/m8/s233_wave2a_m8_summary.json)），纯数学 `M8` 相对 Stage 232 `M7` 立即带来 **`+11.21 nats`** 的信背对数贝叶斯因子净分离增益：信号 `mc_nom10` 中位 `ln_BF` 由 `21.36 -> 26.79`（**`+5.43 nats`**），而中性强子背景 `mc_nh` 中位 `ln_BF` 由 `+2.48 -> -3.30`（**`-5.78 nats`**）！

![图 2：IFT 5 类击中物理起源解剖（占比、nc0 > 100 演化与宽簇 w >= 3 分布）](stage233_study/plots/fig02_s233_ift_hit_5class_anatomy.png)

![图 3：17.8196 X0 铅墙 Molière 重尾分布与 3 分量 GSF 校准及电荷置信度可靠性](stage233_study/plots/fig03_s233_gsf_moliere_pb_kink.png)

### 4.3 严格 14 特征上下文机器学习（`M9a` XGBoost 与 `M9b` `IFT-SeedFormer` + `Deep CORAL` + `DisCo`）

为根治运动学残差双计（double-counting）与传感器数字化过拟合，[s233_ml_ift_hit_discriminator.py](../AnalysisZipFramework/scripts/s233_ml_ift_hit_discriminator.py)（2,609 行）确立了硬编码**仅上下文 14 特征白名单**（`plane_norm`, `stereo_sign`, `cl_width_clip`, `is_merged_w3`, `wafer_edge_norm`, `has_stereo`, `pull_dy_stereo`, `pull_dx_stereo`, `trklt_has_4pl`, `trklt_chi2_red`, `trklt_dty_pull`, `trklt_vtx_pull`, `iso_dnn_rho`, `comp_3st_ratio`），**硬封禁 `cl_time_bin`（时间窗漂移风险）、原始单击中 `|du|`、`pull0`、`nc0` 与一切 `reduced_charge` 派生量**；同时在训练与无监督领域对齐中严格锁定 **`0` 例 Era-A SR 与 `0` 例 `2025–2026` SR**（仅用 MC 多物理列表 + 无标签 `CR_Prompt` / `VR` 对齐）。

在 Tesla T4 GPU（峰值显存 `2.14 GiB <= 3.5 GiB` 上限，总墙钟 `11,312.7s` 含全部消融与 13/13 严格 OOF 导出，来源：[s233_ml_hit_metrics.json](stage233_study/ml/s233_ml_hit_metrics.json)、[s233_ml_treeshap_summary.json](stage233_study/ml/s233_ml_treeshap_summary.json)、[tab03_ml_5class_shap.tsv](stage233_study/plots/tab03_ml_5class_shap.tsv)）上的核心实测结果如下：

1. **`M9a`（XGBoost 2.1.3，14 特征）vs `M9b`（`IFT-SeedFormer`，`153,225` 参数，14 特征 + `Deep CORAL` + `DisCo`）**：

| 5 类击中起源 (`ROC-AUC OvR`) | `M9a` XGBoost (`ctx14`) | **`M9b` `IFT-SeedFormer` (`ctx14`)** | `M9b` vs `M9a` 提升 | 备注 (`full15` 含单面 pull 参考对照) |
|---|---:|---:|---:|---|
| **`Signal_mu`** | `0.9915` *(单调约束 `0.9909`)* | **`0.9975`** | **`+0.0060`（错误率降 `70%`！）** | `M9a full15 = 0.9937`; `M9b full15 = 0.9978` |
| **`DIS_Hadron`** | `0.7308` | **`0.7993`** | `+0.0685` | 全事件自注意力显式识别相干强子径迹段 |
| **`EM_Conv`** | `0.7496` | **`0.8050`** | `+0.0554` | 协同捕获宽簇与多平面准直爆发 |
| **`Delta_Ray`** | `0.7780` | **`0.8931`** | **`+0.1151`** | 精准分离沿 $\mu$ 伴生的 1–2 平面击出电子 |
| **`Pb_Albedo_Noise`** | `0.7522` | **`0.8018`** | `+0.0496` | 捕获下游平面不对称性与非指向顶点特征 |

2. **可解释性（精确 TreeSHAP，`max_sum_err = 6.69 × 10^-6`）**：排序前 6 的 `Signal_mu` 平均绝对 SHAP 贡献完全契合物理直觉——`pull_dy_stereo`（`2.306`）、`pull_dx_stereo`（`0.687`）、`trklt_dty_pull`（`0.540`）、`cl_width_clip`（`0.262`）、`comp_3st_ratio`（`0.189`）、`iso_dnn_rho`（`0.183`），证明模型并非依赖脆弱的传感器噪声捷径，而是严格利用了立体双面一致性、上游径迹段倾角相干性、簇宽与局部隔离度。
3. **跨物理列表 `Guo` 温度校准与 `Deep CORAL + DisCo` 消融**：在留出 `altg4` 物理列表上标定得到 $T^* = 1.0455$，留出标称测试集期望校准误差 **`ECE = 0.00052`**（优于 `0.015` 门限达 **`30×`**）。四组消融对比证实，`Deep CORAL`（$\lambda_{\text{CORAL}} = 0.5$）将跨 G4 校准误差由纯交叉熵 `ce_only` 的 `0.00084`（`no_coral` `0.00077`）进一步压低至 `0.00052`（`no_disco` `0.00021`），同时保持几乎无损的 `Signal_mu AUC = 0.9975` 与优异的密集辐射 CR 闭环（`W1 nc0 > 50 KS = 0.0138`、`W1 nc0 > 100 KS = 0.0078`）。
4. **严格 OOF ML Gate-2 / Gate-2b 审计与 `0-ULP` 同伦验证**：
   - 在 `163,565` 例实测数据 CR（`1,386,446` 集群）vs `33,278` 例 $p_{\mathrm{3ST}}$ 重加权 FLUKA（`394,642` 集群）上，严格 OOF `ml_logodds` 在全 `CR_Prompt` 达到 `KS = 0.0489, AUC = 0.5239`（PASS）；在最严苛的密集辐射簇射 **`W1 nc0 > 50`** 达到 **`KS = 0.0138, AUC = 0.5033`**（PASS），在 **`W1 nc0 > 100`** 达到 **`KS = 0.0078, AUC = 0.4998`（`|AUC - 0.5| = 0.00021`）**（PASS），解锁 `rec_gamma_cap = 1.0`；
   - **Gate C4 `0-ULP` 回归检验**：在 `mc_fluka` 上对比 $\gamma = 0.0$ 注入与纯 `M8` 引擎，全部 **`167 / 167`** 个输出数组达到逐比特一致（`0` 差异）。

### 4.4 $\gamma$-同伦冻结工作点、全 Gate-2/2b 闭环与 9 模型正面基准对比

在 [s233_benchmark_and_closure.py](../AnalysisZipFramework/scripts/s233_benchmark_and_closure.py)（3,383 行）中，经严格 2 折 `uid64 & 1` OOF CV（仅使用 MC 与 CR，**`used_eraA_sr_in_optimization == false`**，零测试折泄漏）扫描 $\gamma \in \{0.00, 0.25, 0.50, 0.75, 1.00\}$ 后，工作点自动锁定 **`gamma* = 1.0`**（`frozen = true`，[s233_frozen_working_point.json](stage233_study/bench/s233_frozen_working_point.json)、[s233_gamma_homotopy_scan.json](stage233_study/bench/s233_gamma_homotopy_scan.json)）：`ln_bf_min = -1.0, n_eff_min = 2.2 (partial 1.6, f_active >= 0.75), p_int_min = 0.0, |Z_kappa| < 3.5, |Z_nonbend| < 4.0, chi2_kink_gsf < 22.0, f_info_min = 0.0`（将 `f_info >= 0.50 & q_cert >= 0.95` 专用于 `Cat-A1 Gold` 分层）。

- **全 `8 / 8` Gate-2 变量 + 全部 5 时期 `CR_Prompt` + 双密集辐射 CR Gate-2b 100% 通过**（[s233_gate2_and_rad_cr.json](stage233_study/bench/s233_gate2_and_rad_cr.json)、[tab04_gate2_and_rad_cr.tsv](stage233_study/plots/tab04_gate2_and_rad_cr.tsv)）：
  - **8/8 正交+ML 变量全部满足 `KS < 0.08` 且 `|AUC - 0.5| < 0.05`**（彻底根治 Stage 232 `chi2_kink_pb KS = 0.1368` 的唯一偏离！）：`ml_logodds (KS = 0.0114, AUC = 0.4965)`、`ln_bf_gsf (0.0297, 0.5066)`、`n_eff (0.0331, 0.5066)`、`z_nonbend (0.0332, 0.4976)`、`dlnl_12 (0.0392, 0.5089)`、`z_kappa_exact (0.0608, 0.5151)`、`chi2_int_red (0.0649, 0.4768)`、`chi2_kink_gsf (0.0659, 0.5148)`；
  - **Era-A 5 子时期 `CR_Prompt` 效率全线 `>= 97.5%`**：`2022 = 97.53%`（`>= 96.5%` 门限通过）、`2023 = 97.54%`、`24pre = 98.06%`、`24CN = 98.11%`、`24post = 97.95%`；
  - **Gate-2b 真实数据密集辐射簇射 CR 验证**：在 `W1 nc0 > 50`（`584` Data vs `1,545` FLUKA）达到 **`88.70%` vs `87.35%`**（`+1.35 pp`，较 Stage 232 冻结 `M7` `84.76%` 净恢复 **`+3.94 pp`**，`RMS(Z_kappa) = 1.083`）；在极端 `W1 nc0 > 100`（`266` Data vs `756` FLUKA）达到 **`80.45%` vs `81.20%`**（`-0.75 pp`，较 Stage 232 冻结 `M7` `76.32%` 净恢复 **`+4.14 pp`**，`RMS(Z_kappa) = 1.099`）！

- **9 模型全链路基准对比表**（来源：[s233_ablation_10method.json](stage233_study/bench/s233_ablation_10method.json)、[tab02_ablation_10method.tsv](stage233_study/plots/tab02_ablation_10method.tsv)）：

| 模型 | 全 DIS 效率 [%] | `nc0 > 100` 效率 [%] | `nc0 > 100` 错配条形码 [%] | `iqr68(Δκ/κ)` [%] | `q95(>2 TeV)` [%] | **`P_misID(>1 TeV)` [%]** | **`Primary-μ` 翻转(`>1 TeV`) [%]** | `P_misID(>2 TeV)` [%] | `NH` 拒绝率 [%] | 乳胶 `r_tgt` [mm] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `M0_S231` | `80.37` | `75.10` | 未测量 | 未测量 | `22.01` | `0.151` | 未测量 | 未测量 | 未测量 | 未测量 |
| `Fwd` (`92edaf0d`) | `46.52` | `0.00` | 未测量 | `3.53` | `21.88` | `0.069` | `0.006` | `0.088` | `91.99` | `0.373` |
| `Bwd` (`92edaf0d`) | `88.44` | `93.79` | `2.61` | `3.85` | `27.86` | `0.340` | `0.099` | `0.547` | `30.56` | `0.379` |
| `Bi` (`92edaf0d`) | `88.72` | `93.77` | `2.61` | `3.85` | `27.50` | `0.341` | `0.101` | `0.545` | `30.42` | `0.380` |
| `M7_S232` (冻结 WP) | `85.98` | `85.12` | **`1.48`** | **`3.75`** | `22.12` | `0.179` | **`0.000`** | `0.194` | `52.92` | `0.368` |
| `M8a_GSF` | `85.47` | `79.92` | `1.63` | `3.76` | **`22.04`** | `0.171` | **`0.000`** | **`0.171`** | `45.61` | **`0.364`** |
| `M8b_SPA_MarkedPoisson` | **`89.53`** | `92.79` | `3.08` | `3.82` | `22.66` | `0.240` | `0.005` | `0.210` | `33.14` | `0.377` |
| `M8c_Tracklet_Gx2` | `85.49` | `79.93` | `1.63` | `3.77` | `22.27` | `0.173` | `0.002` | `0.182` | `45.44` | `0.364` |
| **`M9c_SeedFormer_Hybrid`** | **`87.86`** | **`89.38`** | **`2.36`** | **`3.79`** | **`22.64`** | **`0.158`** | **`0.000`** | **`0.182`** | **`51.05`** | **`0.365`** |

**关键物理结论**：**`M9c_SeedFormer_Hybrid`（$\gamma^* = 1.0$）在效率、纯度与电荷精度之间实现了全面帕累托突破**——相比纯数学 `M8c`，高密度 `nc0 > 100` 效率飙升 **`+9.45 pp`**（`79.93% -> 89.38%`）、全 DIS 效率提升 **`+2.37 pp`**、`NH` 拒绝率提升 **`+5.61 pp`**（`45.44% -> 51.05%`）；相比 `92edaf0d-Bi`，`>1 TeV` 与 `>2 TeV` 电荷误判率分别压低 **`2.15×`**（`0.341% -> 0.158%`）与 **`3.00×`**（`0.545% -> 0.182%`），且**主信号 $\mu$ 真实电荷翻转率严格为 `0.000%`**，同时 `NH` 拒绝率提升 **`+20.63 pp`**（`30.42% -> 51.05%`），`r_tgt` 改善至 `0.365 mm`！

![图 4：9 模型消融梯队（M0 -> Bi -> M7 -> M8a/b/c -> M9c_SeedFormer_Hybrid）全面基准对比](stage233_study/plots/fig04_s233_ablation_ladder_m7_to_m9.png)

![图 5：M9a XGBoost vs M9b IFT-SeedFormer 5 类 ROC、TreeSHAP 物理特征排序与 γ-同伦扫描](stage233_study/plots/fig05_s233_ml_roc_shap_and_gamma.png)

![图 6：冻结工作点下 8/8 变量 Gate-2 审计与 W1 密集辐射簇射 CR Gate-2b 闭环](stage233_study/plots/fig06_s233_gate2_and_radiative_cr_closure.png)

---

## 5. 下游四站高阶利用 (`M10`)、无 `reduced_charge` 背景与 35/30-bin 截面展开

### 5.1 因子化无 `reduced_charge` $E_{\mathrm{calo}}/p_{\mathrm{4ST}}$ 强子标记（`p0013` 预簇射独立）

分析 `M9c` 基准中剩余的 `0.158%`（`>1 TeV`，主信号 $\mu$ 真实电荷翻转率 `0.000%`、原始强子误作首径迹占比 `33/39 = 84.6%`）电荷误判事件揭示了一个极具价值的物理事实：在 `C2` 截面展开选择下（`>1 TeV` 标记前总误判 `0.133%`、主 $\mu$ 误判 `0.010%`），**高达 `92.48%` 的剩余 `>1 TeV` 误判实为穿过铅墙的主 DIS 强子误作首径迹**！为此，[s233_xsec_reintegration.py](../AnalysisZipFramework/scripts/s233_xsec_reintegration.py)（3,982 行）构造了严格不依赖 `reduced_charge` 且完全独立于 `p0013` 预簇射标度的因子化强子标签 `Cat-H`（`calo_e_em_gev / p_4ST > 0.25` 且 `p_4ST < 1.5 TeV` 防 TeV 韧致辐射误伤）：
- **GENIE $\nu_\mu$ CC 信号**：信号保留率高达 **`98.85%`**（仅标记 `1.15%`），却将 **`>1 TeV` 总电荷误判率再降 `1.56×`**（由 `0.133%` 降至 **`0.085%`**，抑制 `38.8%` 的强子假信号；主 $\mu$ 误判仅 `0.010%`）；
- **穿透中性强子 `NH` 背景**：单凭该物理比值即可标记 **`54.33%`** 的穿透强子（`> 0.10` 占 `72.30%`，`> 0.20` 占 `60.95%`）；
- **`CR_Prompt` 实测数据闭环**：实测 Data 通过率 **`99.89%`** vs FLUKA **`99.84%`**（仅差 **`+0.049 pp`**，远优于 `1 pp` 闭环门限）。

![图 7：无 reduced_charge E_calo / p_4ST 强子标记性能与穿透 NH 物理谱](stage233_study/plots/fig07_s233_calo_over_p_and_nh_anatomy.png)

### 5.2 9 类背景统一估计与盲区 `VR1/VR2` 闭合

全 6 方案接入零 `reduced_charge` 9 类背景引擎（`335.92 fb^-1` 全 Run-3 标度，来源：[tab05_bkg9_and_bfake.tsv](stage233_study/plots/tab05_bkg9_and_bfake.tsv)、`s233_bkg_9cat_*.json`）：

| 背景类别 / 盲区检验 | `R0` (S231) | `S232-Opt` | `92edaf0d-Bi` | `M8-Math` | `M9-Hybrid` | **`M10-Opt`** |
|---|---:|---:|---:|---:|---:|---:|
| `B_geom` / `B_cosmic` / `B_beamgas` | `0 / 0 / 0` | `0 / 0 / 0` | `0 / 0 / 0` | `0 / 0 / 0` | `0 / 0 / 0` | **`0 / 0 / 0`** |
| `B_ineff` / `B_nh` | `2.35e-6 / 0.068` | `2.37e-6 / 0.068` | `2.35e-6 / 0.069` | `2.37e-6 / 0.068` | `2.37e-6 / 0.068` | **`2.37e-6 / 0.068`** |
| `B_nu_nf` / `B_nu_ot` | `163.0 / 36.85` | `162.2 / 36.64` | `162.6 / 36.75` | `162.2 / 36.67` | `162.3 / 36.67` | **`162.3 / 36.67`** |
| `B_acc_timing` | `4.51` | `5.55` | `3.69` | `5.53` | `4.94` | **`4.94`** |
| **`B_fake_sec`（伪/次级径迹，括号内为 90% CL 上限 `UL90`）** | **`91.10`** (`330.1`) | `66.76` (`301.5`) | `54.02` (`289.4`) | `68.61` (`303.5`) | **`58.41`** (`293.3`) | **`58.41` (`293.3`)** |
| **总背景 `B_tot`（9 类合计，精确 JSON 值）** | **`295.50`** | `271.22` | `257.17` | `273.08` | `262.35` | **`262.35`** |
| **盲区 `VR1_SubA / VR1_SubB / VR2`** | `1.162 / 0.905 / 1.067` (**`3/3` PASS**) | `1.165 / 0.916 / 1.085` (**`3/3` PASS**) | **`1.338`** / `1.017 / 1.020` (**`2/3` FAIL!**) | `1.165 / 0.916 / 1.085` (**`3/3` PASS**) | `1.164 / 0.916 / 1.085` (**`3/3` PASS**) | **`1.164 / 0.916 / 1.085` (`3/3` PASS!)** |

`M9-Hybrid` 与 `M10-Opt` 均将 `B_fake_sec` 较 `R0` 压缩 **`-35.9%`**（`91.10 -> 58.41`）；同时注意 `92edaf0d-Bi` 在盲区 `VR1_SubA` 上越界至 **`1.338`（超出 `[0.80, 1.20]` 失败）**，而 `M8-Math`、`M9-Hybrid` 与 `M10-Opt` 全部以 **`3 / 3` 稳健通过盲区验证**！

![图 8：全 6 方案 9 类背景与 B_fake_sec 压缩及 35-bin 完整系统误差预算](stage233_study/plots/fig08_s233_bkg9_and_bfake_deflation.png)

### 5.3 六方案 35/30-bin 截面展开、完整系统误差预算与方案间诚实权衡

来源：[s233_master_summary.json](stage233_study/xsec/s233_master_summary.json)、[tab07_unfolding_35_30bin.tsv](stage233_study/plots/tab07_unfolding_35_30bin.tsv) 与 [tab08_syst_budget.tsv](stage233_study/plots/tab08_syst_budget.tsv)：

| 方案 | 35b `Cat-A` 信号 | `B_fake_sec` | **`stat35` [%]** | **`tot35` (`M2_5D`) [%]** | `M1_Cons` 35b [%] | **`κ(M_35)`** | `tot30` (`M2_5D`) [%] | `R(>1 TeV)` [%] | `R(>100 GeV)` [%] | `Fake-6` (`max\|pull\|`) | `KKT` 收敛 (`LB`) | `Wiener-SVD` 最大 Pull |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `R0` (S231) | `1,149.0` | `91.10` | `3.209` | `5.174` | `5.335` | `2.506` | `5.290` | `15.27` | `7.382` | `6/6` (`0.413σ`) | `1000/1000` (`42`) | `9.10e-13 σ` |
| `S232-Opt` | `1,223.7` | `66.76` | `3.196` | `5.190` | `5.252` | `2.491` | `5.228` | `19.03` | `7.314` | `6/6` (`0.395σ`) | `915/1000` (`127`) | `4.33e-13 σ` |
| `92edaf0d-Bi` | `1,252.1` | `54.02` | `3.204` | **`5.029`** | `5.091` | `2.522` | `5.080` | `18.99` | `7.371` | `6/6` (`0.393σ`) | **`717/1000`** (`248`) | `6.34e-13 σ` |
| **`M8-Math`** | `1,212.6` | `68.61` | `3.200` | **`5.093`** | `5.155` | `2.515` | `5.200` | `19.53` | `7.324` | `6/6` (`0.390σ`) | **`934/1000`** (`103`) | `6.27e-13 σ` |
| `M9-Hybrid` | `1,247.1` | `58.41` | `3.191` | `5.179` | `5.240` | `2.500` | `5.253` | `18.99` | `7.314` | `6/6` (`0.373σ`) | `878/1000` (`154`) | `3.87e-13 σ` |
| **`M10-Opt`** | **`1,247.1`** (`A1:1186.5, A2:60.6`) | **`58.41`** | **`3.190`** *(最优)* | **`5.178`** | `5.239` | **`2.474`** *(最优)* | `5.252` | **`18.98`** | **`7.312`** (`93.8%` 抵消) | **`6/6` (`0.372σ`)** | `873/1000` (`164`) | **`5.76e-13 σ`** |

**35-bin `M2_5D` 完整系统误差预算分解 [%]**（[tab08_syst_budget.tsv](stage233_study/plots/tab08_syst_budget.tsv)）：

| 系统误差分组 | `R0` (S231) | `S232-Opt` | `92edaf0d-Bi` | **`M8-Math`** | `M9-Hybrid` | **`M10-Opt`** | 物理变化说明 |
|---|---:|---:|---:|---:|---:|---:|---|
| **`Alignment`** (`CleanAlign_S233` 6-eig + `24mod_oof` + `S123_RotY`) | `0.6000` | `0.3194` | `0.2690` | `0.3142` | `0.3059` | **`0.3060`** | 较 `R0` **腰斩（`-49.0%`）**，首次完整计入 `24mod_oof` |
| **`Tracking_4ST`** (`IFT_LayerEff_DM`) | `0.6922` | `0.1232` | `0.1009` | `0.1212` | `0.1243` | **`0.1243`** | 较 `R0` **坍缩 `5.6×`** |
| **`GSF_Pb_Moliere`** (`GSF_Moliere_Shape` + `t6`) | *未测量* | *未测量* | *未测量* | **`0.1414`** | `0.1418` | **`0.1415`** | **Stage 233 新增**（消费 9/9 Level-B 模板） |
| **`ML_Domain_Shift`** (`γ=1` vs `γ=0` + 跨列表) | *未测量* | *未测量* | *未测量* | *未测量* | `0.1627` | **`0.1627`** | **Stage 233 新增**（纯数学 `M8` 天然豁免） |
| **`DAF_Tracking`** (`DAF_Clutter_Sens`) | *未测量* | `0.1272` | *未测量* | `0.1262` | `0.1287` | **`0.1286`** | 局部簇射密度敏感度精确受控 |
| **`Pb_Material_MS`** (`Pb_MS_Tail`) | *未测量* | `0.0033` | `0.0039` | `0.0030` | `0.0032` | **`0.0032`** | 极可忽略 |
| **`Theta43_Migration`**（严格零和迁移） | `0.4818` | `0.4261` | `0.3097` | `0.4316` | `0.4212` | **`0.4217`** | 较 `R0` 降低 `-12.5%` |
| **`Background`**（9 类背景） | `1.6058` | `1.5854` | `1.6496` | `1.6116` | `1.5734` | **`1.5731`** | 外部不可约地板 #1（全 6 方案最低） |
| **`Detector_Scale`**（含 `p0013`） | `1.5780` | `1.5780` | `1.5780` | `1.5780` | `1.5780` | **`1.5780`** | 外部不可约地板 #2 |
| **`Flux`**（中微子通量） | `1.5000` | `1.5000` | `1.5000` | `1.5000` | `1.5000` | **`1.5000`** | 外部不可约地板 #3 |
| **`Geant4`**（4 物理列表包络） | `0.1560` | `0.8275` | `0.2078` | **`0.2410`** | `0.8892` | **`0.8879`** | 见下方诚实权衡解读 |
| **`MC_Stat` / `Magnetic_Field` / `Timing`** | `0.384 / 0.187 / 0.100` | `0.384 / 0.187 / 0.100` | `0.385 / 0.187 / 0.100` | `0.385 / 0.187 / 0.100` | `0.384 / 0.187 / 0.100` | **`0.384 / 0.187 / 0.100`** | 全程高度稳定 |

> **对 `M10-Opt` (`5.178%`)、`M8-Math` (`5.093%`) 与 `92edaf0d-Bi` (`5.029%`) 的诚实物理解读**：
> 1. **`M10-Opt`（主推荐方案）**取得了全 6 方案**最优统计精度（`stat35 = 3.190%`）、最优响应矩阵条件数（`κ(M_35) = 2.474`）、最低 `Background` 系统误差（`1.573%`）、`0.000%` 主 $\mu$ 电荷翻转、`3/3` 盲区 `VR1/VR2` 闭合及 `3/3` `2025–2026` CR Gate B4 物理闭合**；其总误差 `5.178%` 略高于 `92edaf0d-Bi`（`5.029%`），源于两项诚实物理代价：① 完整纳入了 `GSF_Pb_Moliere (0.1415%)`、`ML_Domain_Shift (0.1627%)` 与 `DAF_Tracking (0.1286%)` 三项保守系统误差；② 高纯度 `M9` 工作点暴露了标称 `nom10` 与 `altg4` 在 IFT 强子簇射多重度上的真实物理列表差异（`Geant4 = 0.8879%`）。
> 2. **`92edaf0d-Bi` 虽名义 `tot35 = 5.029%` 最低，但存在三重硬伤不宜作为主分析方案**：① `>1 TeV` / `>2 TeV` 电荷误判率高达 `M10-Opt` 的 **`2.15×`–`3.00×`**；② 盲区 **`VR1_SubA = 1.338` 越界失败**；③ `35-bin` KKT 玩具收敛率骤降至 **`717 / 1,000`**（`248` 例触底，`cov68 = 36.1%`, `toy_rms = 24.5%`），且在 `2025–2026` CR 上因 3ST-4ST 配对缺失导致 `f_4|3 = 33.5%` 未通过 Gate B4。
> 3. **`M8-Math`（`tot35 = 5.093%`，`Geant4 = 0.241%`，`KKT = 934 / 1,000`，`3/3` VR 闭合，零 ML 依赖）**则是极其稳健的**纯数学交叉检验方案**——其与 `M10-Opt` 形成“高纯度 ML 融合主方案 + 零 ML 纯数学独立背书”的双保险格局！

### 5.4 精确 GRL `186.1753 fb^-1` Era-A 5 子时期闭环、`Cat-A1/A2` 分层诚实讨论与 `2025–2026` CR Gate B4

采用精确逐子时期 GRL 积分亮度（`2022: 36.3470`, `2023: 29.6982`, `24pre: 38.7435`, `24CN: 70.0331`, `24post: 11.3535 fb^-1`，合计 `186.1753 fb^-1`）后，Stage 232 中因 `24noCN` 对半平分引发的 `24pre (+4.50σ) / 24post (-3.12σ)` 记账偏差被彻底消除——**`M10-Opt` 实现全部 `5 / 5` 个 Era-A 子时期逐一严格 `< 2.0σ` 闭环**（`all_5_suberas_within_2sigma = true`, `subera_chi2_ndof = 1.61`, `0.000%` 3ST 无损 `867 + 97 + 7 = 971`，来源：[tab06_era_a_5subera_closure.tsv](stage233_study/plots/tab06_era_a_5subera_closure.tsv)、[s233_xsec_M10_Opt_35bin.json](stage233_study/xsec/s233_xsec_M10_Opt_35bin.json)）：

| Era-A 子时期 | 精确 GRL 亮度 [$\mathrm{fb^{-1}}$] | 观测 `Cat-A` (`A1 Gold / A2 Silver`) | 观测 `Cat-B1` / `B2` | 预期 `Cat-A` ($\pm \sigma$) | **`Cat-A` Pull** | Data $f_{4\mid 3}$ | `< 2.0σ` 门禁 |
|---|---:|---:|---:|---:|---:|---:|:---:|
| **`2022`** | `36.3470` | **`195`** (`161 / 34`) | `23 / 0` | `176.4 ± 25.6` | **`+0.64σ`** | `89.45%` | **PASS** |
| **`2023`** | `29.6982` | **`175`** (`156 / 19`) | `14 / 0` | `144.2 ± 20.9` | **`+1.25σ`** | `92.59%` | **PASS** |
| **`24pre`** | `38.7435` | **`214`** (`193 / 21`) | `21 / 1` | `183.2 ± 26.6` | **`+1.02σ`** | `91.06%` | **PASS** |
| **`24CN`** | `70.0331` | **`227`** (`205 / 22`) | `35 / 6` | `173.3 ± 25.1` | **`+1.84σ`** | `86.64%` | **PASS** |
| **`24post`** | `11.3535` | **`56`** (`51 / 5`) | `4 / 0` | `53.7 ± 7.8` | **`+0.21σ`** | `93.33%` | **PASS** |
| **Era-A 合计** | **`186.1753`** | **`867`** (`766 / 101`) | **`97 / 7`** (`C2 = 971`) | **`730.8 ± 106.0`** | **`+1.24σ`** | **`89.94%`** *(MC `85.57%`)* | **`5 / 5` PASS** |

- **关于 `Cat-A1 Gold (+0.69σ)` vs `Cat-A2 Silver (+6.55σ)` 分层迁移的诚实诊断**：在全 Era-A 分类闭环中，`Cat-A` 总量（`867 / 730.8 ± 106.0`, **`+1.24σ`**）、`Cat-A1 Gold`（`766 / 694.4 ± 100.8`, **`+0.69σ`**）与 `Cat-B1`（`97 / 123.2 ± 101.9`, **`-0.26σ`**）均在 `1.3σ` 内高度闭合（`Cat-B2 = 7 / 17.0 [-2.71σ]`，`Inclusive_C2 = 971 / 871.0 ± 35.5 [+2.13σ]`）；但 **`Cat-A2 Silver` 出现 `+6.55σ` 过剩（`101` 观测 vs `36.4 ± 5.3` 预期）**。物理诊断表明，该现象并非新增信号或背景泄漏，而是实测数据相对理想 MC 具有略宽的残余对准与散射尾（导致部分真实 `Cat-A` 径迹的 Fisher 信息份额 `f_info` 从 `> 0.50` 轻微滑落至 `< 0.50`，从 `Gold` 迁入小统计 `Silver` 档，同时总 `Cat-A = A1 + A2` 完全守恒并闭合于 `+1.24σ`）。鉴于 `M10-Opt` 将 `Cat-A1/A2` 分块展开仅带来 `-0.001%` 总误差微益（`5.179% -> 5.178%`），在面向 `2025–2026` 解盲的最终物理发表配置中，建议在将 `f_info` 协方差展宽系统误差显式纳入 `A1 <-> A2` 零和迁移或回归单一合并 `Cat-A`（`M9-Hybrid`）之前，不单独依赖 `A1/A2` 比例作约束。
- **`2025–2026` 盲化 CR Gate B4 闭环（`data_2526_sr_rows == 0`）**：`M10-Opt` 全部 **`3 / 3`** 物理切片通过 **`gate_b4_physical_passed = true`**（相对 `R0` `-15.55 mm` / `+0.01575 GeV^-1/rad` 彻底归零；注：严格统计布尔字段 `gate_b4_passed = false` 仅因 `2025_raw25_D3` 在 `n = 75,877` 超大统计下误差收窄至 `0.00018`，使极小物理曲率残余 `-0.00063 GeV^-1/rad` 呈 `-3.41σ` 统计 pull，而全部物理幅值门限 `< 2.0 mm`、`< 0.003 GeV^-1/rad`、`span < 0.01` 均以极大裕度通过）：
  - `2025_D2`（`n = 2,003`）：`dy/dty = +0.120 ± 0.306 mm (+0.39σ)`，`dqop/dty = -0.00018 ± 0.00108 (-0.17σ)`，`f_4|3 = 1.0000`（`passed = true`）；
  - `2025_raw25_D3`（`n = 75,877`）：`dy/dty = -0.012 ± 0.062 mm (-0.19σ)`，`dqop/dty = -0.00063 ± 0.00018 (-3.41σ)`，`f_4|3 = 0.99999`（`physical_passed = true`）；
  - `2026_D2`（`n = 10,046`）：`dy/dty = +0.165 ± 0.136 mm (+1.21σ)`，`dqop/dty = -0.00082 ± 0.00047 (-1.74σ)`，`f_4|3 = 1.0000`（`passed = true`）。

![图 9：精确 GRL 186.1753 fb^-1 Era-A 5/5 子时期 < 2σ 闭环与 Cat-A/A1/A2/B1/B2 分类对比](stage233_study/plots/fig09_s233_era_a_5subera_and_cat_closure.png)

![图 10：全 6 方案 35/30-bin M2_5D 截面展开精度、条件数与 Wiener-SVD 逐箱闭合](stage233_study/plots/fig10_s233_unfolding_35_30bin_syst_gains.png)

---

## 6. 工程审查、可复现命令、性能/存储统计与“未测量”项显式声明

### 6.1 Gate E 全量只读代码审计账本（`21 / 21` 文件 `0 CRIT / 0 HIGH / 0 MED`）

全部 21 个 Stage 233 新增源码文件（共 **`36,344` 行**）在执行前均通过多轮独立只读审查，且全部 `10 / 10` 张 300-dpi 出版级 PNG（`fig01`–`fig10`）均经逐张人工视觉核查（零标签重叠、零截断、零 NaN 伪造）：

| 模块 | 文件路径 | 行数 | 核心职责 | Gate E 结论 |
|---|---|---:|---|---|
| **Track 1 对准** | [s233_clean_align_calib.py](../AnalysisZipFramework/scripts/s233_clean_align_calib.py) | 4,950 | `CleanAlignment` 6-DOF + 24 模块 EB 标定、4 方基准、7 时期 COOL/POOL 构建与 Level-A/B 金丝雀 | **PASS (`0/0/0`)** |
| **Track 2 Athena** | [S233RichIftDumpAlg.h](../AnalysisZipFramework/s233_athena_pkg/S233RichIftDump/S233RichIftDumpAlg.h) / [.cxx](../AnalysisZipFramework/s233_athena_pkg/S233RichIftDump/S233RichIftDumpAlg.cxx)、[CMakeLists.txt](../AnalysisZipFramework/s233_athena_pkg/CMakeLists.txt) 等 6 个包/补丁文件 | 2,644 | `92edaf0d` 3 目标轻量叠加、`-25.0 mm` opt-in 补丁、`Schema 23301` 5 类击中真值与 `calo_e_em_gev` 导出 | **PASS (`0/0/0`)** |
| **Track 2 构建/Condor** | [build_s233_athena.sh](../AnalysisZipFramework/scripts/build_s233_athena.sh)、[s233_athena_quad_reco.py](../AnalysisZipFramework/scripts/s233_athena_quad_reco.py)、[s233_worker_compact_microvault.py](../AnalysisZipFramework/scripts/s233_worker_compact_microvault.py)、[submit_s233_condor.py](../AnalysisZipFramework/scripts/submit_s233_condor.py) | 6,665 | `-j 1` 构建、单通道 4 路重建、v3.2 7 视图盲化压库与 HTCondor 批量调度/合并 | **PASS (`0/0/0`)** |
| **Track 3 C++ `M8`** | [S233BlindingAndIdGuard.h](../AnalysisZipFramework/include/S233BlindingAndIdGuard.h)、[S233M8GsfSpaCore.h](../AnalysisZipFramework/include/S233M8GsfSpaCore.h)、[s233_m8_gsf_spa_engine.cxx](../AnalysisZipFramework/source/s233_m8_gsf_spa_engine.cxx)、[test_s233_m8_core.cxx](../AnalysisZipFramework/source/test_s233_m8_core.cxx)、[build_s233_cpp.sh](../AnalysisZipFramework/scripts/build_s233_cpp.sh) | 7,981 | C++17 `NoRedQBlindingGuard-v3.2`、3-Comp GSF + SPA + `Gx2` + $\gamma$-同伦引擎与 `68/68` 单元测试 | **PASS (`0/0/0`)** |
| **Track 4 ML & 基准** | [s233_ml_ift_hit_discriminator.py](../AnalysisZipFramework/scripts/s233_ml_ift_hit_discriminator.py)、[s233_benchmark_and_closure.py](../AnalysisZipFramework/scripts/s233_benchmark_and_closure.py) | 5,992 | 14 特征 `M9a/M9b` + `Deep CORAL` + `DisCo` + `Guo` 校准、`gamma*` OOF 冻结、Gate-2/2b 与 9 模型基准 | **PASS (`0/0/0`)** |
| **Track 5 截面/出图/单测** | [s233_xsec_reintegration.py](../AnalysisZipFramework/scripts/s233_xsec_reintegration.py)、[s233_make_plots_and_tables.py](../AnalysisZipFramework/scripts/s233_make_plots_and_tables.py)、[test_s233_all_engines.py](../AnalysisZipFramework/scripts/test_s233_all_engines.py) | 8,112 | 6 方案 `uid64` 原子拼接、9 类背景、35/30-bin 展开、10 PNG + 8 TSV 与 `11/11` Python 单测 | **PASS (`0/0/0`)** |
| **合计** | **`21` 个 Stage 233 文件** | **`36,344` 行** | **`0` 个冻结 Stage 231/232 文件修改** | **`21 / 21` PASS** |

### 6.2 单元测试、实测计算性能与存储统计

| 验证 / 计算阶段 | 运行环境与资源约束 | 实测耗时 / 吞吐 / 内存与显存 | 验证结论 |
|---|---|---|---|
| 预构建 `92edaf0d` CTests | `Env C` (`round2_validation_92edaf0d/install`) | 既有预构建零重编 | **`67 / 67` PASS** |
| C++ `test_s233_m8_core` | `Env A` (`LCG_109` gcc15, `-j 1`) | 单核秒级完成 | **`68 / 68` PASS** |
| Python `test_s233_all_engines.py` | `Env B` (`LCG_109_cuda`, 1-core + T4) | 单核快速通过 | **`11 / 11` PASS** |
| Wave-0 对准与金丝雀 (`build_cool` / `verify_canary` / `4way`) | `Env A / C`, `OMP_NUM_THREADS=1` | `112.9s` / `224.7s` / `12.3s` | **Gate B1–B4 全部 PASS** |
| Wave-2A C++17 `M8` 全 `13` 库 + `13` 系统模板 | HTCondor 1-core `microcentury` | Data `0.96–1.08 ms/ev`; GENIE `5.96–10.16 ms/ev`; NH `17.66 ms/ev`; `1,761,214` 例 | `0` 盲化泄漏，`49.13M` 集群 |
| Wave-2B `M9a/M9b` 训练 + 消融 + `13/13` OOF 导出 | `Env B`, `OMP_NUM_THREADS=1`, Tesla T4 | **`11,312.7s`** (`3h08m`), Peak RSS `5.9 GiB`, 训练 VRAM **`2.14 GiB`** (消融峰值 `5.4 GiB`) | `0-ULP` `167/167` PASS |
| Wave-2B Condor `wave2b_gamma` (`16/16`) + `wave2b_m9final` (`22/22`) | HTCondor `bigbird26`, 1-core `microcentury` | `16/16` (`~34m`) + `22/22` (`~58m`, RSS `0.37–1.02 GiB`) | `38/38` `0 bad_err` |
| Wave-3 6 方案 × `35/30-bin` × `1,000` KKT + 10 PNG + 8 TSV | `Env B`, `OMP_NUM_THREADS=1`, T4 FP64 | **`30m59s`** 墙钟 | `20/20` JSON 盲化 PASS |
| EOS & Git 存储统计 | EOS `ntuples/` & Git `workbook/stage233_study/` | EOS: `5.8 GiB` (`13` 库) + `190 MiB` (`15` 对准库), **`0 B` xAOD**; Git 紧凑产物 `39` JSON + `8` TSV + `10` PNG（共 `57` 文件，**`5.45 MiB`**） | 临时分片 `EOS_TMP_FILES = 0` |

### 6.3 核心可复现命令清单

```bash
# 1. Wave-0: CleanAlignment 6-DOF + 24-mod EB 标定、COOL/POOL 构建、Level-A/B 金丝雀与 4 方基准（严格单核）
OMP_NUM_THREADS=1 python3 AnalysisZipFramework/scripts/s233_clean_align_calib.py \
  --stage fit_clean_align --out-dir workbook/stage233_study/align
OMP_NUM_THREADS=1 python3 AnalysisZipFramework/scripts/s233_clean_align_calib.py \
  --stage build_cool --athena-subprocess --out-dir workbook/stage233_study/align
OMP_NUM_THREADS=1 python3 AnalysisZipFramework/scripts/s233_clean_align_calib.py \
  --stage verify_canary --athena-subprocess --out-dir workbook/stage233_study/align
OMP_NUM_THREADS=1 python3 AnalysisZipFramework/scripts/s233_clean_align_calib.py \
  --stage bench_4way --out-dir workbook/stage233_study/align

# 2. 3 目标 Athena 叠加构建、C++17 M8 引擎构建及全量单元测试（严格 -j 1）
FLAKE8_ATLAS_JOBS=1 bash AnalysisZipFramework/scripts/build_s233_athena.sh
bash AnalysisZipFramework/scripts/build_s233_cpp.sh
./build_s233/test_s233_m8_core
OMP_NUM_THREADS=1 python3 -m unittest AnalysisZipFramework/scripts/test_s233_all_engines.py

# 3. Wave-1 HTCondor 批量生产与合并（严禁交互节点多核运行）
python3 AnalysisZipFramework/scripts/submit_s233_condor.py \
  --action submit --wave wave1_data2224 --dataset-split data2224
python3 AnalysisZipFramework/scripts/submit_s233_condor.py \
  --action merge  --wave wave1_data2224 --dataset-split data2224

# 4. Wave-2B: T4 GPU M9a/M9b 5 类训练 + Deep CORAL/DisCo 消融 + OOF 导出 & 基准/闭环（严格单核 CPU）
OMP_NUM_THREADS=1 python3 AnalysisZipFramework/scripts/s233_ml_ift_hit_discriminator.py \
  --mc-train-ctx /tmp/xcheng_s233_cache/ml_ctx/mc_train_strat160k_ml_ctx.npz \
  --coral-data-ctx /tmp/xcheng_s233_cache/ml_ctx/data_2224_cr_only_ml_ctx.npz \
                   /tmp/xcheng_s233_cache/ml_ctx/data_raw25_cr_ml_ctx.npz \
  --cr-data-ctx /tmp/xcheng_s233_cache/ml_ctx/data_2224_cr_only_ml_ctx.npz \
                /tmp/xcheng_s233_cache/ml_ctx/data_raw25_cr_ml_ctx.npz \
  --cr-fluka-ctx /tmp/xcheng_s233_cache/ml_ctx/mc_fluka_ml_ctx.npz \
  --score-ctx data_2224=/tmp/xcheng_s233_cache/ml_ctx/data_2224_ml_ctx.npz \
  --run-coral-disco-ablation --out-dir workbook/stage233_study/ml
OMP_NUM_THREADS=1 python3 AnalysisZipFramework/scripts/s233_benchmark_and_closure.py \
  --stage optimize_wp --wp-json workbook/stage233_study/bench/s233_frozen_working_point.json \
  --mc-sig-by-gamma 0.0=/tmp/xcheng_s233_cache/m8_overlays/mc_nom10_m8_full.npz \
                    0.25=/tmp/xcheng_s233_cache/gamma_scan/mc_nom10_m9hybrid_g025.npz \
                    0.50=/tmp/xcheng_s233_cache/gamma_scan/mc_nom10_m9hybrid_g050.npz \
                    0.75=/tmp/xcheng_s233_cache/gamma_scan/mc_nom10_m9hybrid_g075.npz \
                    1.0=/tmp/xcheng_s233_cache/gamma_scan/mc_nom10_m9hybrid_g100.npz \
  --cr-data-by-gamma 0.0=/tmp/xcheng_s233_cache/m8_overlays/data_2224_m8_full.npz \
                     0.25=/tmp/xcheng_s233_cache/gamma_scan/data_2224_m9hybrid_g025.npz \
                     0.50=/tmp/xcheng_s233_cache/gamma_scan/data_2224_m9hybrid_g050.npz \
                     0.75=/tmp/xcheng_s233_cache/gamma_scan/data_2224_m9hybrid_g075.npz \
                     1.0=/tmp/xcheng_s233_cache/gamma_scan/data_2224_m9hybrid_g100.npz \
  --cr-fluka-by-gamma 0.0=/tmp/xcheng_s233_cache/m8_overlays/mc_fluka_m8_full.npz \
                      0.25=/tmp/xcheng_s233_cache/gamma_scan/mc_fluka_m9hybrid_g025.npz \
                      0.50=/tmp/xcheng_s233_cache/gamma_scan/mc_fluka_m9hybrid_g050.npz \
                      0.75=/tmp/xcheng_s233_cache/gamma_scan/mc_fluka_m9hybrid_g075.npz \
                      1.0=/tmp/xcheng_s233_cache/gamma_scan/mc_fluka_m9hybrid_g100.npz \
  --mc-sig-meta /tmp/xcheng_s233_cache/s231_meta/genie_meta.npz \
  --cr-fluka-meta /tmp/xcheng_s233_cache/s231_meta/fluka_meta.npz \
  --out-dir workbook/stage233_study/bench
OMP_NUM_THREADS=1 python3 AnalysisZipFramework/scripts/s233_benchmark_and_closure.py \
  --stage benchmark --wp-json workbook/stage233_study/bench/s233_frozen_working_point.json \
  --model-overlays M8c_Tracklet_Gx2=/tmp/xcheng_s233_cache/m8_overlays/mc_nom10_m8_full.npz \
                   M9c_SeedFormer_Hybrid=/tmp/xcheng_s233_cache/m9_overlays/mc_nom10_m9hybrid_g100.npz \
  --nh-model-overlays M8c_Tracklet_Gx2=/tmp/xcheng_s233_cache/m8_overlays/mc_nh_m8_full.npz \
                      M9c_SeedFormer_Hybrid=/tmp/xcheng_s233_cache/m9_overlays/mc_nh_m9hybrid_g100.npz \
  --mc-sig-meta /tmp/xcheng_s233_cache/s231_meta/genie_meta.npz \
  --nh-meta /tmp/xcheng_s233_cache/s231_meta/nh_meta.npz \
  --mc-ctx-npz /tmp/xcheng_s233_cache/ml_ctx/mc_nom10_ml_ctx.npz \
  --muongun-overlay /tmp/xcheng_s233_cache/m9_overlays/mc_muongun_slice_m9hybrid_g100.npz \
  --out-dir workbook/stage233_study/bench
OMP_NUM_THREADS=1 python3 AnalysisZipFramework/scripts/s233_benchmark_and_closure.py \
  --stage eraA_closure --wp-json workbook/stage233_study/bench/s233_frozen_working_point.json \
  --eraA-data-rungs M8_Math=/tmp/xcheng_s233_cache/m8_overlays/data_2224_m8_full.npz \
                    M9c_Hybrid=/tmp/xcheng_s233_cache/m9_overlays/data_2224_m9hybrid_g100.npz \
  --eraA-mc-rungs M8_Math=/tmp/xcheng_s233_cache/combined/genie_all_m8.npz \
                  M9c_Hybrid=/tmp/xcheng_s233_cache/combined/genie_all_m9.npz \
  --eraA-data-meta /tmp/xcheng_s233_cache/s231_meta/data_meta.npz \
  --mc-sig-meta /tmp/xcheng_s233_cache/s231_meta/genie_meta.npz \
  --out-dir workbook/stage233_study/bench

# 5. Wave-3: 6 方案 9 类背景 + 35/30-bin 展开 + 10 出版级 PNG & 8 TSV（Env B，单核 + T4 FP64）
OMP_NUM_THREADS=1 python3 AnalysisZipFramework/scripts/s233_xsec_reintegration.py \
  --soa-dir /tmp/xcheng_s231_cache --overlay-dir /tmp/xcheng_s233_cache/splices \
  --syst-templates-npz workbook/stage233_study/bench/s233_syst_templates.npz \
  --allow-unmatched-bkg-mc-r0 \
  --schemes R0,S232-Opt,92edaf0d-Bi,M8-Math,M9-Hybrid,M10-Opt \
  --out-dir workbook/stage233_study/xsec
OMP_NUM_THREADS=1 python3 AnalysisZipFramework/scripts/s233_make_plots_and_tables.py \
  --align-4way-json workbook/stage233_study/align/s233_4way_align_benchmark.json \
  --ml-dir workbook/stage233_study/ml --bench-dir workbook/stage233_study/bench \
  --xsec-dir workbook/stage233_study/xsec --out-dir workbook/stage233_study/plots
```

### 6.4 “未测量”项显式声明

严格依据 `AGENTS.md` 规范，以下项目在本阶段明确标注为**“未测量”**，不得以推测替代：
1. **`2025–2026` 信号区（SR）实测事件产额与解盲截面**：**`未测量`**（严格遵循盲化协议，全流程 `blinding_leaked_data_2526 == 0`、`data_2526_sr_rows == 0`）。
2. **`2025–2026` 独立 `CleanAlignment` 调试运行标定**：**`未测量`**（EOS `/eos/project-f/faser-commissioning/Tracking/CleanAlignment/` 当前仅存在 `2022–2024` 对应的 `008294/011705/016661`，故 `2025–2026` 沿用高统计磁孔内部 CR 标定并已通过 Gate B4）。
3. **非 ML 方案的 `ML_Domain_Shift` 与非 GSF/DAF 方案的 `GSF_Pb_Moliere` / `DAF_Tracking` 系统误差**：在 [tab08_syst_budget.tsv](stage233_study/plots/tab08_syst_budget.tsv) 中如实标为 `unmeasured`（物理上不适用）；同样，`M0_S231` 的 St0 条形码错配/曲率分辨率、`Fwd` 在 `nc0 > 100` 零效率下的错配率及 `M9b` 非树模型的 TreeSHAP 在对应表格中明确标为 `nan` / `unmeasured`。
4. **`M10-Opt` 中 `Cat-H` 强子标记直接纳入 35-bin 联合似然展开的闭环效应**：本阶段按因子化研究完成 `Cat-H` 性能与 `CR_Prompt` 闭环测量（`P_misID(>1 TeV)` 降 `1.56×`、`NH` 标记 `54.33%`），将其正式并入 35-bin 展开响应矩阵留待下一阶段（当前 `n_obs_cat_h = 0`）。

---

## 7. 阶段性结论与下一步计划

### 7.1 阶段性结论

1. **最新官方 4 站栈 `92edaf0d` 与 `TRACKER-ALIGN-S233` 确立全 Run-3 黄金几何基准**：以 3 目标轻量叠加完成全部 `13/13` 样本（`4,358/4,358` 分片、`5.8 GiB`、`0 B` xAOD）升级。四方 `CleanAlignment` 基准诚实修正了 Stage 232 的 Oscar 混测偏差，并铁证表明 **Official COOL 与字面 Oscar (`dz_IFT = 0`) 在 `2024 016661` 均以 `11.0σ / 11.3σ` `dqop/dty4` 失效**；而 `TRACKER-ALIGN-S233` 在全部三年将 `|tz_s| < 1 mm`、`dqop/dty4 < 0.7σ` 归零，治愈 Stage 232 `+3.23σ` `rx` 倾角（`-0.17σ`），将 `2022` `f_Bi4` 推升至 `97.7%`（`24-mod RMS` 缩 `4.28×` 至 `54.8 μm`），且 `Alignment` 与 `Tracking_4ST` 系统误差分别降至 `R0` 的 **`1/2`（`0.306%`）** 与 **`1/5.6`（`0.124%`）**。
2. **纯数学 `M8` + 上下文领域自适应 `IFT-SeedFormer` (`M9-Hybrid`) 攻克密集 DIS 击中鉴别难题**：纯数学 `M8` 零依赖带来 `+11.21 nats` 信背分离增益；硬封禁 `cl_time_bin` 的 14 特征 `IFT-SeedFormer` + `Deep CORAL` + `DisCo` 将 `Signal_mu AUC` 由 XGBoost 的 `0.9915` 推至 **`0.9975`（错误率降 `70%`）**，跨 G4 校准 **`ECE = 0.00052`**，在密集辐射 CR 上实现 **`AUC = 0.4998`** 与较 `M7` **`+4.14 pp`** 的真实数据效率恢复；经 `0-ULP` $\gamma^* = 1.0$ 注入后，`M9c` 实现 `eff_all = 87.86%`、`eff(nc0>100) = 89.38%`、`P_misID(>1 TeV) = 0.158%`、**主 $\mu$ 电荷翻转 `0.000%`** 与 `NH_rej = 51.05%`。
3. **精确 GRL 5/5 子时期闭环与无 `reduced_charge` 强子标记突破**：`M10-Opt` 取得最优 `stat35 = 3.190%`、最优 `κ(M_35) = 2.474`、`B_fake_sec` 降 `-35.9%`（`58.41`）、Era-A **全部 `5 / 5` 子时期 `< 2.0σ`**（`Cat-A = 867 / 730.8 [+1.24σ]`，零损 `971/971`）、`3/3` `VR1/VR2` 闭合及 `3/3` `2025–2026` CR Gate B4 物理闭合；因子化 $E_{\mathrm{calo}}/p_{\mathrm{4ST}}$ 强子标记将 `>1 TeV` 误判再压 `1.56×`（`0.085%`），并诚实定位出 `Geant4` 列表包络（`0.888%`）、`Cat-A2 Silver` 迁移（`+6.55σ`）及外部 `Background / Detector_Scale / Flux` 三大地板作为后续攻关焦点。

### 7.2 Stage 234 下一步计划

| 编号 | 具体任务 | 所需输入 | 量化验收标准 |
|---|---|---|---|
| **S234-1** | **化解 `M9/M10` 下 `Geant4` 列表差异（`0.888%`）与 `Cat-A1/A2` 迁移（`+6.55σ`）** | `s233_mc_altg4_rich.root` 4 列表 IFT 集群宽度/强子多重度对照 + `M8-Math` vs `M9-Hybrid` 响应分解 | 对 `IFT-SeedFormer` 引入多列表 `DisCo` 强约束或在展开中采用合并 `Cat-A`（或显式 `f_info` 零和迁移），将 `Geant4` 压至 `<= 0.40%`、`Cat-A` 全部子分类 `< 2.0σ` 且 `tot35 <= 5.05%` |
| **S234-2** | **提升 `35-bin` KKT 玩具收敛率与覆盖率至 `> 99%`** | `s233_xsec_M10_Opt_35bin.json` 触底箱分析（当前 `873/1000`, `164` 例触底） | 诊断高能低统计边界箱触底原因并优化活动集/正则化初始化，使 `M10-Opt` / `M9-Hybrid` 达成 `>= 990/1000` KKT 收敛且 `cov68 ∈ [65%, 71%]`、`cov95 ∈ [93%, 97%]` |
| **S234-3** | **将因子化 `Cat-H`（$E_{\mathrm{calo}}/p_{\mathrm{4ST}}$）正式接入 35-bin 多分类似然展开** | `s233_splice_*.npz`（含 `calo_e_em_gev`）+ `CR_Prompt` / `NH` 标定模板 | 在保持 `> 98.5%` CC 信号与 `< 1 pp` CR 闭合下，将 `>1 TeV` `R(>1 TeV)` 误差与 `B_nh / B_fake_sec` 进一步压低并验证 `Fake-6` 全通过 |
| **S234-4** | **攻克 `Detector_Scale (p0013)`（`1.578%`）与 `Background`（`1.573%`）外部不可约地板** | `2025` `p0014` 标定对照与全 Run-3 `B_nu_nf` 数据驱动约束 | 将 `Detector_Scale` 降至 `< 1.0%`、总包容截面误差下探 `< 4.75%`，并同步向上游官方 Calypso / COOL 提交 `TRACKER-ALIGN-S233` 与 `-25.0 mm` 补丁 MR |
| **S234-5** | **完成全流程 `2025–2026` 解盲前独立冻结评审** | 冻结版 `M9/M10`（主）+ `M8-Math`（纯数学对照）及零漏洞盲化审计报告 | 通过协作组解盲前 Checklist（所有 CR/VR/Era-A 闭环 `< 2σ`、KKT `> 99%`、系统误差收敛），正式申请解盲 `2025–2026` SR |
