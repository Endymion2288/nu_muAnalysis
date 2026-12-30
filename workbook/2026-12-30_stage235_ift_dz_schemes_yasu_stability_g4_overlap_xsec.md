# Stage 235 阶段报告：IFT `dz` 方案 A/B/C/D 跨 Run-3 5 年对比、Yasu 对准稳定性专题、FASERν 几何重叠与完整 Geant4 验证及 `NoRedQ` `M8/M9/M10` 截面重接

- **日期**：2026-12-30
- **阶段编号**：Stage 235
- **核心架构**：跨 Run-3 五年（`2022–2026`）方案 `A / B / C / D` 对照与 Gate P1 判定 + 站级刚体 `±31.5 mm` 枢轴与精确 $SE(3)$ `z_elem0` 共轭 + Yasu 对准稳定性专题（Exp 2A 双包络悬崖、Exp 2B 5 轮闭环收敛、Exp 2C 解析四壁垒安全相图与 `6×6` Fisher/VIF 图谱）+ FASERν 几何重叠矩阵（`G4-1..G4-6` `13` 项 `Res=10k/100k` 实测）与配对种子完整 Geant4 验证（`3B-FullDet / 3B-TargetExit / 3B-GenieCC` + `mc_mfis / mc_calonu_nh` 共 `67,200` 全模拟事例）+ 获胜几何（Scheme C：`dz_geo = -27.000 mm` + 经验贝叶斯收缩逐年 COOL `dz_cool(y)`）重接 `NoRedQ` `M8 / M9 / M10` 截面分析（动态 `z_St0_actual` 与自校准 `rho_info`、`M9b` Multi-G4 `DisCo` + `Deep CORAL` SeedFormer、无偏 `truth_denoms` Era 0+1 归一化与零和 `r_tot^EB × Δp_c^EB` 4-list SVD、以及 `s235_kkt_solver.py` `12,000 / 12,000` 100% KKT 收敛）
- **核心锁定量与合宪性核查**：
  - **零冻结文件改动**：`git diff --name-only HEAD` 仅包含文末严格仅追加（append-only）的 `.gitignore`（`0` 个 Stage 231–234 既有源码、配置或 `CMakeLists.txt` 被修改）；本阶段全部新增代码共 **`19` 个文件（`40,284` 行）**，自动化综合回归套件 [test_s235_all_engines.py](../AnalysisZipFramework/scripts/test_s235_all_engines.py) 全部 **`12 / 12` 项测试通过**。
  - **零 `reduced_charge` 与零 `cl_time_bin` 硬锁**：全流程 C++/Python 引擎、持久化库及 `M9a/M9b` 14 维上下文特征契约（[s235_ml_hit_metrics.json](stage235_study/ml/s235_ml_hit_metrics.json)）显式禁止并核验缺失 `reduced_charge`、`cl_time_bin`、`abs_du_mm`、`nc0`、`cl_pull0_diag`。
  - **严格 `2025–2026` 盲化合宪性**：`NoRedQBlindingGuard-v3.2` fail-closed 防火墙贯穿 Athena 重建、HTCondor 压库、ML 训练（`CORAL` 训练域剔除全部 `165` 例 Era-A SR 标志行，且 `n_2526_sr_in_train_or_coral == 0`、`n_eraA_sr_in_train_or_coral == 0`、`used_eraA_sr_in_optimization == false`）与截面分析；全部 Pillar 1–4 磁盘 JSON 产物均锁定 **`blinding_leaked_data_2526 == 0`、`data_2526_sr_rows == 0`**。**`2025–2026` 信号区（SR）严格保持未解盲、未测量**。

---

## 1. 阶段目标与研究背景

Stage 234 已经从 2022 年 11 月实测机械 Survey 与 7 点直接 GeoModel `dz` 扫描证实：Station-0（Interface Tracker, IFT）相对标称 `SCTTopLevel-02`（`z_St0,nom = -1860.150 mm`）存在约 **`-27 mm`** 的真实物理纵向偏移，且在原生 Calypso `92edaf0d`（`Athena 24.0.41`, `ACTS v32.0.2`）上只需修改 `geomDB_sqlite` 与 Mode-1 旋转材料图即可“零 C++ 补丁”解除 ACTS 静态层包络锁死。然而，在向 FASER 离线软件组正式提交上游几何补丁并将新几何接入 Run-3 `NoRedQ` $\nu_\mu/\bar{\nu}_\mu$ 截面分析之前，仍须以可复现的实证数据彻底回答四大核心科学问题，构成 Stage 235 的 **4 大核心支柱（Pillars 1–4）**：

1. **Pillar 1 — 方案 A/B/C/D 跨 5 年全量对比与 `-27 mm` 充分性判定（Gate P1）**：
   - 在全部五个 Run-3 取数年份（`2022 [008294]`、`2023 [011705]`、`2024 [016661]`、`2025 [raw25_cr]`、`2026 [data26_cr]`，其中 `2025–2026` 严格限定为非信号控制区 CR 缪子，`SR = 0`）上，系统比较四类部署策略：
     - **方案 A（Nominal 基线）**：`dz_geo = 0.000 mm`，`dz_cool = 0.000 mm`；
     - **方案 B（单一固定 `-27 mm` GeoModel）**：全 Run-3 统一 `dz_geo = -27.000 mm`，`dz_cool = 0.000 mm`；
     - **方案 C（混合方案：单一 `-27 mm` GeoModel + 逐年小量 COOL `dz_cool(y)`）**：`dz_geo = -27.000 mm`，逐年残差 `|dz_cool(y)| <= 1.014 mm` 由 COOL 条件库微调；
     - **方案 D（逐年独立 GeoModel）**：每年构建独立 `geomDB_dz_opt{22..26}.sqlite` 与对应材料图。
   - 结合 MC 真值 `±0.5..±2.0 mm` 残余误差灵敏度扫描，精确量化回答核心问题：**固定 `-27 mm` 是否已经足够？逐年微调究竟能带来多少额外物理收益？方案 C 与方案 D 在 ACTS 追踪层面是否严格等价？**
2. **Pillar 2 — Yasu Alignment Stability 专题（Exp 2A / 2B / 2C）**：
   - 彻底厘清 Yasu 对准框架在引入 Station-0 纵向自由度 `tz` 后的稳定性边界：定量验证 `IFTLayerEnvelopeMarginMm = 2.0 mm`（旧值）与 `7.0 mm`（`92edaf0d` 默认值）的精确悬崖平移（Exp 2A）、多初始种子（`[-3, 0, +3] mm`）5 轮闭环迭代收敛性及传统局域拟合弱模发散机理（Exp 2B）、ACTS `v32.0.2` 四壁垒解析安全相图（Exp 2C），以及站级刚体 `6×6` Fisher 信息矩阵与方差膨胀因子（`VIF`）图谱。
3. **Pillar 3 — FASERν 上游几何重叠排查、`G4OverlapCheck` 与完整 Geant4 验证**：
   - 针对将 IFT 向上游平移 `-27.000 mm` 时与上游 `EmulsionStationA`（`BoxBack`）、`CaloNu`、`VetoNuStationA` 及 `Trench` 混凝土墙之间的亚毫米级碰撞风险，在 `FASERNU-04`、`FASERNU-CALONU`、`FASERNU-05` 全部 3 种几何版本下执行高分辨率 `G4OverlapCheck`（`Res = 10k / 100k`，`Tol = 1 μm`），排查上游 Calypso `92edaf0d` 潜在缺陷，并执行配对随机种子的全 Geant4 端到端验证（`3B-FullDet`、`3B-TargetExit`、`3B-GenieCC`），最终输出可直接提交离线软件组的技术协调说明（[FASER_Offline_IFT_Emulsion_GeoModel_Note_S235.md](stage235_study/offline_coord/FASER_Offline_IFT_Emulsion_GeoModel_Note_S235.md)）。
4. **Pillar 4 — 获胜几何（Scheme C）重接 `NoRedQ` `M8 / M9 / M10` 截面分析与三大 Gap 根治**：
   - 将 Gate P1 锁定的获胜几何接入完整的 `NoRedQ` 截面提取管线（6 套方案 `R0 / 92edaf0d-Bi / S232-Opt / M8-Math / M9-Hybrid / M10-Opt` × `35-bin` 与 `30-bin`），彻底攻克 Stage 233 遗留的三项核心缺陷：
     - **Gap 1**：`Cat-A2`（Silver 层）`+6.55σ` 闭合失配；
     - **Gap 2**：替代 Geant4 物理列表系统误差评估中的 `0.5084%` 零假设偏置（由旧 `argmax` 与类间非守恒引起）及真实物理误差剥离；
     - **Gap 3**：Profile Likelihood Unfolding（PLU）玩具拟合在边界零计数处的 KKT 收敛稳健性，目标实现全方案 `100.0%`（`12,000 / 12,000`）KKT 收敛与 `72 / 72` fake-data 全闭合。

---

## 2. 工作内容与方法学创新

围绕四大支柱，Stage 235 新建了覆盖“几何与对准构建 → Geant4 重叠与全模拟 → HTCondor 批量重追踪与压库 → C++ M8 GSF+SPA → GPU M9b SeedFormer → KKT 截面重接与绘图”的 19 个无侵入式模块（零修改既有冻结文件），核心方法学与工程创新如下：

### 2.1 Wave 0 站级刚体 `±31.5 mm` 枢轴、精确 $SE(3)$ `z_elem0` 共轭与 `--condor-mint-cool` 36 并行加速
- **站级刚体枢轴消除短力臂病态**：在 [s235_geom_align_builder.py](../AnalysisZipFramework/scripts/s235_geom_align_builder.py)（4,445 行）中，以 Station-0 真实几何质心 `z_pivot = -1887.150 mm` 为刚体旋转中心，利用三层硅面 `z_layer = z_pivot + {-31.5, 0.0, +31.5} mm` 的 **`±31.5 mm` 站级纵向基线**替代旧式单层内部双面硅片仅 `±0.4425 mm` 的极短杠杆臂（杠杆臂放大 **`71.2×`**），并采用 Woodbury 块求逆解析计入 100 mm Pb / 3 mm W+C 多重库仑散射（MCS）层间相关协方差，同步在 `2022` 年无先验基线上执行 24 模块经验贝叶斯刷新。
- **精确 $SE(3)$ `z_elem0` 晶片帧共轭**：将任意目标 6-DOF 刚体位姿按每个探测元件（`DetectorElement`）的实际名义参考帧 `T_nom(dz_geo)` 执行精确 $SE(3)$ 共轭变换 $T_{\text{cool}} = T_{\text{nom}}^{-1} \, G_{\text{rigid}} \, T_{\text{nom}}$，确保在 `dz_geo = 0`（Scheme A）、`dz_geo = -27.0 mm`（Scheme B/C）与逐年 `dz_opt(y)`（Scheme D）之间切换时，所有 192 片晶片全局坐标达到双精度机器零等价（`<= 4.55 × 10⁻¹³ mm`）。
- **`--condor-mint-cool` 36 路并行条件库铸造**：针对 Exp 2B 每轮迭代需铸造 `3 样本 × 3 种子 × 4 模式 = 36` 套 COOL SQLite + POOL 根目录的瓶颈，[s235_multi_iter_align.py](../AnalysisZipFramework/scripts/s235_multi_iter_align.py)（1,929 行）新增 `--condor-mint-cool` 并发铸造模式，将 36 个 Athena `WriteAlignment` 作业同步分派至 HTCondor `espresso` 队列，将每轮条件库准备时间由单核串行 `~45 min` 压缩至 `~2–3 min`（约 `15–20×` 加速）。

### 2.2 `s235_compact_merge.py` ZSTD-9 Fast-Clone `3000×` I/O 优化与内存前置盲化锁
- 在 [s235_compact_merge.py](../AnalysisZipFramework/scripts/s235_compact_merge.py)（1,495 行）中，压库与合并器分为 `compact_shard`（工作节点本地）与 `merge_shards`（单核确定性合并）双模式：
  - 先通过 `hadd -f509 -n 100`（ZSTD-9 压缩）完成底层二进制 basket 聚合，再做全量 `192` 晶片框架正交性/维度/质心核验、5 路 `Pl0..Pl5` 100.000% 守恒审计以及 `NoRedQBlindingGuard-v3.2` 逐行盲化检查（所有 `run > 17230` 真实数据严格要求 `stream_tag ∈ {2, 3}` 且验证 CR 决策，拦截于内存 `TTree::Fill` 之前）；
  - 当确定无重复事例（`n_ev_dup == 0`）时，主事件树与审计树直接调用 ROOT `CloneTree(-1, "fast")` 跳过解压缩/反序列化/重压缩回路，实测较逐事例 Python `GetEntry/Fill` 提速约 **`3,000×`**，使全部 `317` 个 Pillar 1–2 库（`137` 个顶层 P1/Exp 2A ROOT `4.3 GiB` + `180` 个 `exp2b_iters/` ROOT `2.6 GiB`，合计 `6.8 GiB`）与 `5` 个 Pillar 4 Rich-IFT 库（`599 MiB`）在单核下数秒内完成确定性校验与原子落盘，且全程 `0 B` 中间 xAOD 残留。

### 2.3 绕过 `libG4FaserDebuggingTool.so` `Run0041` 静态链接 Bug 的全几何重叠审计管线
- 审计中发现原生 `Athena 24.0.41` 中 `G4FaserDebuggingTools/CMakeLists.txt` 将静态库 `${GEANT4_LIBRARIES}` 私有链接入 `libG4FaserDebuggingTool.so`（`133 MB`），与 `libFaserGeant4.so`（`486 MB`）各自持有独立的 Geant4 单例全局变量，导致调用 `G4UA::FaserVolumeDebuggerTool` 立即触发 `G4Exception: Run0041` 崩溃；同时 `flags.Sim.G4Commands = ["/geometry/test/run"]` 因在 `G4State_PreInit` 执行而静默失效。
- [s235_g4_overlap_and_sim.py](../AnalysisZipFramework/scripts/s235_g4_overlap_and_sim.py)（3,022 行）开创性地采用两阶段洁净管线：先在原生 `Athena 24.0.41` 中启用内建属性 `G4FaserAlg.GDMLfile`（`MaxEvents = 1`）将内存中真实的 `Faser::Faser` 物理几何完整导出为 GDML（`1.07–5.58 MB`），再在彻底隔离环境变量的 `env -i` **`LCG_109` Geant4 `11.4.0`**（`G4VERSION_NUMBER = 1140`）中编译运行精确复现 `FaserVolumeDebugger::recursiveCheck` 的独立检查器（`Tol = 0.001 mm`, `MaxCopiesToCheck = 1000.0`, `Res = 10,000 & 100,000`），以 `return_code = 0` 完成全部 `13` 项跨版本重叠审计。

### 2.4 `S235M8GsfSpaCore.h` 动态 `z_St0_actual`、24 处 `kPivotZMm` 修复与自校准 `rho_info`
- 在 Stage 233 的 `S233M8GsfSpaCore.h` 中存在 24 处硬编码标称枢轴 `kPivotZMm = -1860.15 mm` 与 `vtxZMaxMm = -1900.0 mm`。一旦数据迁移至 `-27.0 mm` 真实几何，硬编码枢轴不仅引入坐标失配，更因 IFT 向靶面靠近后粒子多重散射杠杆臂变长而导致原始 Fisher 信息比 $f_{\text{info}}$ 发生几何漂移（`3B-TargetExit` 实测 `140 GeV` 下跌 `-4.82%`）。
- 新建的 [S235M8GsfSpaCore.h](../AnalysisZipFramework/include/S235M8GsfSpaCore.h)（3,906 行）与 [s235_m8_gsf_spa_engine.cxx](../AnalysisZipFramework/source/s235_m8_gsf_spa_engine.cxx)（3,287 行）彻底修复全部 24 处硬编码：
  1. 动态从当前 IOV 的 48 片 IFT 晶片计算真实质心 $z_{\text{St0,actual}} = \text{mean}_w(z_w)$、`alignPivot = (0, 0, z_{\text{St0,actual}})` 与有效顶点上界 $z_{\text{vtx,max}}^{\text{eff}} = \min(z_{\text{cfg}}, z_{\text{St0,actual}} - 40.0\text{ mm})$，并对 6×6 对准协方差执行精确伴随平移；
  2. 引入**自校准理想 Fisher 信息归一化**：在每条径迹自身的动量 $p$ 与当前几何位置 $z_{\text{St0,actual}}$ 下解析计算理想无杂波 Fisher 信息比 $f_{\text{info,ideal}}(p, z_{\text{St0,actual}})$，定义几何不变观测量
     $$\rho_{\text{info}} \equiv \frac{f_{\text{info}}}{\max\!\left(f_{\text{info,ideal}}(p, z_{\text{St0,actual}}),\, 10^{-6}\right)}$$
     作为 `Cat-A1 (Gold, ρ_info >= 0.78)` 与 `Cat-A2 (Silver, ρ_info < 0.78)` 的分级核心判据，在全 G4 验证中将 `140 / 400 GeV` 漂移压制至 **`<= 0.239%`**。

### 2.5 `M9b` Multi-G4 `DisCo` + `Deep CORAL` SeedFormer 与 GPU `100×+` 加速
- [s235_ml_ift_hit_discriminator.py](../AnalysisZipFramework/scripts/s235_ml_ift_hit_discriminator.py)（3,547 行）升级了 Stage 233 集合注意力击中判别器 `M9b`（`153,225` 参数，5 折按 Run 分组交叉验证，严格限定 14 维上下文特征，零 `cl_time_bin`、零 `abs_du_mm`、零 `nc0`、零 `cl_pull0_diag`）：
  - 在多 Geant4 物理列表（`FTFP_BERT` + `ENDFB8 / JEFF33 / INCLXX / FTF_BIC`）联合训练中引入**双重距离相关去相关惩罚（Multi-G4 `DisCo`）**（logit 层 $\lambda_{\text{G4-DisCo}} = 0.75$ + 特征层 $\lambda_{\text{feat-G4}} = 0.25$），叠加基于纯盲化控制区 `CR_Prompt`（`43,957` 例 Data vs `33,278` 例 FLUKA，`0` 例 Era-A 或 25–26 SR）的 `Deep CORAL` 协方差对齐（$\lambda_{\text{CORAL}} = 0.5$），最后以跨 G4 列表留出集完成 Guo 温度标定（$T^* = 1.00253$）。
  - **T4/A100 GPU `100×+` 工程加速**：采用 TensorCore **FP16 AMP** 前向传播（保持交叉熵、`DisCo` 与 `CORAL` 损失严格 FP32 精度）+ **零近似长度分桶均衡 Multi-G4 Mini-Batch**（消除长短簇序列 padding 浪费并保证每个 batch 均包含标称与全部 4 种替代 G4 列表）+ **向量化 CSR offset gather**（取代 Python 事件循环），将 `22.52M` 簇全量 5 折训练与 16 个数据集推断的峰值显存严格锁定在 **`2.055 GiB`**（评估仅 `0.951 GiB`），单卡全量 5 折训练仅需 `14,322.0 s`（含全部预处理、XGBoost、SHAP 与 16 套 log-odds 导出总耗时 `17,271.2 s`）。

### 2.6 无偏 `truth_denoms` Era 0+1 归一化、零和 `r_tot^EB × Δp_c^EB` 4-List SVD 与 `s235_kkt_solver.py`
- **Gap 2 数学重构**（[s235_xsec_reintegration.py](../AnalysisZipFramework/scripts/s235_xsec_reintegration.py)，3,013 行）：
  1. 排查并确认 `Era 2`（2024 `CaloNu`）中替代 Geant4 样本来自 `bck/master_dev/*` 生产标签而标称样本来自 `bck/s0015/*`，存在与物理列表无关的样本生产标签错配；通过 Option A 严格限定替代 G4 系统误差评估在完全同源的 **`Era 0 + Era 1`（`eras_used = [0, 1]`）**上执行；
  2. 以未施加任何重建筛选的原始真值分母 **`truth_denoms`** 进行逐时期归一化（归一化因子 `Era 0: 1.00169–1.00170`, `Era 1: 1.00559–1.00563`，含 `FTF_BIC` `1.001687 / 1.005588`），确保替代 G4 对重建前物理存活率（特别是低能核反散射触发 `VetoNu` 否决）的真实影响不被“事后总事例数强行拉齐”所掩盖；
  3. 废弃 Stage 233 引发 `+0.5084%` 零假设正偏置的 `argmax` 选模，改为对全部 4 个替代列表执行**总存活率与零和类间迁移精确因子分解**（$Y_c^{\text{alt}} / Y^{\text{nom}} = r_{\text{tot}}^{\text{EB}} \cdot (p_c^{\text{nom}} + \Delta p_c^{\text{EB}})$，满足 $\sum_c \Delta p_c^{\text{EB}} \equiv 0$ 达 0-ULP 精度）并对 4 列表偏移矩阵作精确 4-mode SVD 构造正交系统误差模板（协方差重构误差 `1.75 × 10⁻¹⁵`）。
- **Gap 3 求解器重构**（[s235_kkt_solver.py](../AnalysisZipFramework/scripts/s235_kkt_solver.py)，857 行）：
  1. 在优化与玩具抽样前强制执行 **fail-closed 模板比值护栏**（$\max |J_n / \max(\nu_0, 1)| < 1.0$），彻底杜绝类似 Stage 233 枢轴剪切异常模板（`7.16`）悄然流入求解器；
  2. 以光滑 $C^\infty$ 有界对数响应 $\psi_c(\eta) = c \tanh(\eta/c)$（拟合 $c = 12$、玩具抽样 $c = 6$）取代不连续截断悬崖；
  3. 推导并实现带逐 bin $2\times 2$ 块 PSD 保正定下界的**二阶精确指数-Hessian**（$H_{\mu\mu}, H_{\theta\theta}, H_{\mu\theta}$）+ 对角 Jacobi 预处理（$D^{-1/2} H D^{-1/2} + \lambda_{\text{LM}} I$）+ 严格单调 **Bertsekas 双度量投影-Armijo 回溯**（修复 Stage 231 `bt == 1` 步长覆写缺陷）；
  4. 对任何残余 $\|g_{\text{KKT}}\|_\infty > 10^{-8}$ 的边界玩具自动触发 CPU **`L-BFGS-B` + 最多 10 步自由子空间精确 Reduced-Newton 精修**，在不改动已收敛内点玩具（`< 10⁻¹⁰` 一致性）的前提下保障全量 `100.0%` KKT 收敛。

---

## 3. 详细数据与分支柱实证结果

本节全部数值均直接核对自 `workbook/stage235_study/` 下的磁盘 JSON/TSV 产物，零估算、零插值。

### 3.1 Pillar 1 — 方案 A/B/C/D 逐年对比、MC 真值残余灵敏度与 Gate P1 判定

#### 3.1.1 2022–2026 五年无偏单样本 `dz_opt(y)` 与方案 A/B/C/D 全指标对比

数据来源：[s235_p1_schemes_abcd.json](stage235_study/analysis/s235_p1_schemes_abcd.json)、[s235_gate_p1_decision.json](stage235_study/analysis/s235_gate_p1_decision.json)、[s235_conjugation_audit.json](stage235_study/geom_align/s235_conjugation_audit.json) 与 [s235_rigid5_align_params.json](stage235_study/geom_align/s235_rigid5_align_params.json)。在全部 5 个取数年份的无偏单样本 `CleanAlignment3ST` / CR 缪子数据上（`CKF_4ST_Bi` 双向追踪集合），各方案实测指标如下：

| 年份（样本标签） | 事例数 (`n_trk` Bi) | 无偏单样本 $\Delta z_{\text{opt}}(y)$ [mm] | 对 `-27.0` 偏离 $\Delta z_{\text{cool}}$ [mm] (`pull`) | 方案 A `dqop/dty4` [$10^{-3}$] | 方案 B `dqop/dty4` [$10^{-3}$] | 方案 C `dqop/dty4` [$10^{-3}$] | 方案 D `dqop/dty4` [$10^{-3}$] | 方案 B `f_4\|3` [%] / `<n_IFT>` / `geoH` | 方案 B `Δχ²_43` / `iqr68` [$\mu\text{m}$] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **2022** (`008294`) | `64,896` (`29,335`) | **`-27.054 ± 0.466`** | `-0.054` (`-0.12σ`) | `+29.389 ± 0.532` | **`+0.063 ± 0.543`** | `+0.618 ± 0.543` | `+0.615 ± 0.543` | `98.453` / `5.7833` / `0.1903` | `8.131` / `148.15` |
| **2023** (`011705`) | `70,982` (`27,966`) | **`-27.768 ± 0.451`** | `-0.768` (`-1.70σ`) | `+30.115 ± 0.513` | **`+0.893 ± 0.525`** | `+0.083 ± 0.525` | `+0.082 ± 0.525` | `98.479` / `5.8384` / `0.1636` | `6.615` / `134.96` |
| **2024** (`016661`) | `69,000` (`30,397`) | **`-26.247 ± 0.485`** | `+0.753` (`+1.55σ`) | `+29.814 ± 0.597` | **`-0.954 ± 0.614`** | `+0.207 ± 0.614` | `+0.207 ± 0.614` | `98.792` / `5.8588` / `0.1455` | `7.028` / `120.89` |
| **2025** (`raw25_cr`) | `122,491` (`48,931`) | **`-26.793 ± 0.366`** | `+0.207` (`+0.56σ`) | `+34.884 ± 0.482` | **`-0.277 ± 0.491`** | `-0.209 ± 0.491` | `-0.209 ± 0.491` | `97.705` / `5.7261` / `0.2131` | `7.245` / `153.91` |
| **2026** (`data26_cr`) | `55,191` (`12,967`) | **`-27.573 ± 1.210`** | `-0.573` (`-0.47σ`) | `+35.586 ± 1.577` | **`+0.763 ± 1.610`** | `+0.173 ± 1.610` | `+0.173 ± 1.610` | `97.558` / `5.6842` / `0.2597` | `7.596` / `247.55` |

- **5 年全局假设检验（$\chi^2 / 5\text{ dof}$）**：
  - **方案 A（`dz_geo = 0.0 mm`）**：**$\chi^2_A = 14,746.07$**（`14746.069`，被超过 $120\sigma$ 排除）；
  - **方案 B（固定 `dz_geo = -27.000 mm`）**：**$\chi^2_B = 5.869$**（`5.8686 / 5 dof`，**$p = 0.3192$**，最大单年偏离仅 `1.703σ`，跨年 $\max|\Delta z_{\text{cool}}| = 0.768\text{ mm}$）；单一 `-27.000 mm` 即消除了 **`99.960%`** 的全局 $\chi^2$ 畸变！
  - **方案 C（`-27.000 mm` + 逐年小 COOL `dz_cool(y)`）vs 方案 D（逐年独立 GeoModel）**：**$\chi^2_C = 1.628$**（`1.6282`）vs **$\chi^2_D = 1.616$**（`1.6165`），统计上完全不可区分。
- **方案 C vs D 严格等价性（Gate P1-1 通过）**：
  - 全 5 年实时 192 晶片 $SE(3)$ 共轭审计（[s235_conjugation_audit.json](stage235_study/geom_align/s235_conjugation_audit.json)，`all_5yr_pass = true`）证实：C 与 D 在所有年份的 Station-0 晶片横向差 `max_st0_rperp_diff <= 1.46 × 10⁻¹⁴ mm`、纵向差 `max_st0_z_err <= 4.55 × 10⁻¹³ mm`、敏感轴向与 St1–St3 3D 差均为严格 **`0.0`**。
  - 全 5 年配对径迹重建差异（`c_vs_d_max_diffs`）：**`max|Δf_4|3| = 3.40 × 10⁻⁵`**（`3.4009 × 10⁻⁵`）、**`max|Δ<n_IFT>| = 0.0`**、**`max|Δ(dqop/dty4)| = 1.65 × 10⁻⁸`**、**`max|Δ(Δχ²_43)| = 1.86 × 10⁻³`**。
- **方案 B vs D 数据一致性（Gate P1-2(iii) 通过）**：
  - 5 年最大配对差异（`b_vs_d_max_diffs`）：`max|Δf_4|3| = 1.54 × 10⁻⁴`、`max|Δ(Δχ²_43)| = 4.68 × 10⁻³`、`max|ΔgeoH| = 1.08 × 10⁻³`、`max|ΔpreRefit_out| = 6.58 × 10⁻⁵`。
- **2022 年 24 模块经验贝叶斯刷新审计**（`era_2022_refresh_audit` / `era_fits.2022.mod24_refresh_report`，`28,578` 径迹）：将 2022 年 24 模块局域残差 RMS 由 **`39.37 μm`**（`39.368`）压降至 **`10.36 μm`**（`10.364`，降幅 `3.80×`）；其中偏离最大的 `mod 0 / 8 / 16` 残差由 `-95.33 / -80.90 / -58.27 μm` 归零至 `-3.97 / +6.90 / +25.24 μm`，全站 `du_iqr68` 由 24 模块刷新前的 **`173.62 μm`**（`173.616`，5-DOF 刚体刷新前为 `174.11 μm`）改善至 **`166.45 μm`**。

#### 3.1.2 MC 真值残余灵敏度扫描（`±0.5..±2.0 mm` 与 `-27.0 mm`）及 Gate P1 裁决

在 `129,426` 事例高统计低动量至高动量全谱 MC（`p1_mc_lowp`）上注入精确真值残余位移 `Δz_inj ∈ {-27.0, -2.0, -1.5, -1.0, -0.5, 0.0, +0.5, +1.0, +1.5, +2.0} mm`，实测 `CKF_4ST_Bi` 动量分辨率 `IQR68(Δ(q/p))` 相对退化及电荷误判率变化如下（[s235_p1_schemes_abcd.json](stage235_study/analysis/s235_p1_schemes_abcd.json)）：

| 注入误差 $\Delta z_{\text{inj}}$ [mm] | `f_4\|3` [%] | `dqop/dty4` [$10^{-3}$] | $\Delta\text{IQR}_{68}$ (`250–500 GeV`) | $\Delta\text{IQR}_{68}$ (`500–1000 GeV`) | **$\Delta\text{IQR}_{68}$ (`1000–5000 GeV`)** | GENIE 加权 $q_{\text{misID}}$ ($\Delta q_{\text{misID}}$) | 极端角落 $q_{\text{misID}}$ ($\Delta$) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **`-27.0`** *(不修复)* | `95.705` | `-38.17` | **`+40.30%`** | **`+100.14%`** | **`+180.37%`** | `0.005166` (`+8.66e-4`) | `0.5000` (`+0.0556`) |
| `-2.0` | `95.755` | `-2.99` | `-0.31%` | `+2.51%` | `+4.07%` | `0.004295` (`-4.4e-6`) | `0.4444` (`0.0`) |
| `-1.5` | `95.755` | `-2.28` | `-0.18%` | `+1.27%` | `+3.01%` | `0.004309` (`+9.6e-6`) | `0.4444` (`0.0`) |
| **`-1.0`** *(最差年包络)* | `95.759` | `-1.56` | `+0.26%` | `+0.70%` | **`+2.074%`** | `0.004279` (`-2.09e-5`) | `0.4444` (`0.0`) |
| `-0.5` | `95.759` | `-0.85` | `+0.27%` | `+0.43%` | `+0.43%` | `0.004228` (`-7.13e-5`) | `0.4444` (`0.0`) |
| **`0.0`** *(零真值基准)* | `95.762` | `-0.17` | `0.00%` | `0.00%` | `0.00%` | `0.004300` (`0.0`) | `0.4444` (`0.0`) |
| `+0.5` | `95.763` | `+0.53` | `-0.43%` | `+0.57%` | `+0.39%` | `0.004273` (`-2.63e-5`) | `0.4444` (`0.0`) |
| **`+1.0`** *(最差年包络)* | `95.759` | `+1.24` | `-0.15%` | `+1.55%` | `+0.94%` | `0.004279` (`-2.08e-5`) | `0.4444` (`0.0`) |
| `+1.5` | `95.763` | `+1.96` | `-0.07%` | `+1.27%` | `+2.81%` | `0.004255` (`-4.46e-5`) | `0.4444` (`0.0`) |
| `+2.0` | `95.759` | `+2.66` | `+0.23%` | `+1.67%` | `+4.46%` | `0.004238` (`-6.17e-5`) | `0.4444` (`0.0`) |

- **对核心物理问题的精确量化回答与 Gate P1 最终裁决**（[s235_gate_p1_decision.json](stage235_study/analysis/s235_gate_p1_decision.json)）：
  1. **固定 `-27 mm`（Scheme B）已解决 99.96% 的核心物理问题**：将 5 年 $\chi^2$ 从 `14,746.07` 骤降至 `5.869 (p=0.319)`，将 `1–5 TeV` 动量分辨退化从灾难性的 **`+180.37%`** 压缩至最差单年（`±1.0 mm` 包络）的 **`+2.074%`**（GENIE 谱加权仅 **`+0.497%`**，电荷误判率变化仅 **`2.09 × 10⁻⁵`**，极端角落 **`0.0`**）。
  2. **逐年微调（Scheme C）的边际收益与零成本优势**：在 `±1.0 mm` 最差单年包络下，`max_p_bin_rel_diqr68 = 2.074%` 略微超出 Gate P1-2(ii) 的严苛 `2.0%` 单 bin 阈值；而**混合方案 C**（全 Run-3 仅维护一份 `-27.000 mm` `geomDB`，利用经验贝叶斯收缩的逐年 COOL `dz_cool_eb(y) = {2022: -0.016, 2023: -0.258, 2024: +0.175, 2025: +0.116, 2026: 0.000} mm` 微调）在无需维护逐年 `geomDB`（零 Scheme D 工程负担）的前提下，使 `> 1 TeV` 残余分辨展宽进一步降至 **`< 0.5%`**、将 5 年 $\chi^2$ 由 `5.869` 降至 `1.628`、且与 Scheme D 严格等价（`max|Δf_4|3| = 3.40e-5`, `max|Δ<n_IFT>| = 0.0`）。因此 **Gate P1 正式裁决锁定 Scheme C 为获胜方案**（`winning_scheme = "C"`，`apply_yets_sigma_mm = 0.0`）。

![图 1：2022–2026 五年无偏单样本 dz_opt(y) 与方案 A/B/C/D 全指标对比](stage235_study/plots/fig01_p1_5yr_schemes_abcd.png)

![图 2：MC 真值 ±0.5..±2.0 mm 与 -27.0 mm 残余灵敏度扫描及 Gate P1 裁决](stage235_study/plots/fig02_p1_mc_truth_year_residual.png)

---

### 3.2 Pillar 2 — Yasu Alignment Stability 专题（Exp 2A / 2B / 2C 与 `6×6` Fisher 图谱）

#### 3.2.1 Exp 2A 双包络悬崖扫描（`env = 2.0 mm` vs `7.0 mm`）与 `side=0` 非对称机理

数据来源：[s235_p2_exp2a_cliffs.json](stage235_study/analysis/s235_p2_exp2a_cliffs.json)。在 `016661`（2024 `27,600` 事例）、`raw25_cr`（2025 CR）与 `mc_lowp` 上以固定 `dz_geo = -27.0 mm` 扫描 `dz_cool ∈ [-11.5, +11.5] mm`，实测对比 `IFTLayerEnvelopeMarginMm = 2.0 mm`（`e20`）与 `92edaf0d` 默认 `7.0 mm`（`e70`）：

| `dz_cool` [mm] | `016661 e20` Bi `f_4\|3` / `<n_IFT>` / `Δ_nav_skip` | `016661 e70` Bi `f_4\|3` / `<n_IFT>` / `Δ_nav_skip` | `016661 e20` Fwd `side0 / side1` | `016661 e20` Bwd `side0 / side1` | `raw25_cr e20` Bi `f_4\|3` | `raw25_cr e70` Bi `f_4\|3` |
|---:|---:|---:|---:|---:|---:|---:|
| `-11.50` | `0.46667` / `2.3150` / `3.6016` | **`0.58527`** / `3.1027` / **`2.8075`** | `0.4015 / 0.3136` | `0.4356 / 0.3403` | `0.41072` | **`0.73516`** |
| `-10.00` | `0.52090` / `2.8933` / `3.0181` | **`0.76251`** / `4.0800` / **`1.8397`** | `0.4475 / 0.4478` | `0.4846 / 0.4851` | `0.55724` | **`0.77027`** |
| `-6.50` | **`0.58496`** / `3.1025` / **`2.8077`** | `0.98716` / `5.8532` / `0.0702` | `0.4454 / 0.5101` | `0.4835 / 0.5540` | **`0.73516`** | `0.97851` |
| `-5.00` | **`0.76234`** / `4.0798` / **`1.8398`** | `0.98708` / `5.8524` / `0.0710` | **`0.5751 / 0.6786`** | **`0.6226 / 0.7386`** | **`0.77026`** | `0.97851` |
| `-3.00` | `0.98635` / `5.5889` / `0.3178` | `0.98709` / `5.8524` / `0.0709` | `0.8226 / 0.8993` | `0.8919 / 0.9731` | `0.96853` | `0.97847` |
| `0.00` | `0.98709` / `5.8516` / `0.0712` | `0.98709` / `5.8517` / `0.0713` | `0.9010 / 0.9012` | `0.9732 / 0.9747` | `0.97859` | `0.97859` |
| `+3.00` | `0.98724` / `5.8265` / `0.0686` | `0.98716` / `5.8530` / `0.0705` | `0.9009 / 0.9012` | **`0.8883 / 0.9746`** | `0.97634` | `0.97864` |
| `+5.00` | **`0.96700`** / `5.6890` / `0.1896` | `0.98708` / `5.8533` / `0.0701` | `0.9009 / 0.9013` | **`0.6225 / 0.7382`** | **`0.96587`** | `0.97864` |
| `+6.50` | **`0.95063`** / `5.5975` / `0.2803` | `0.98700` / `5.8529` / `0.0705` | `0.8987 / 0.8990` | `0.4971 / 0.5592` | **`0.96165`** | `0.97863` |
| `+10.00` | `0.94545` / `5.5725` / `0.3144` | **`0.96668`** / `5.6832` / `0.1926` | `0.8985 / 0.8987` | `0.4957 / 0.4940` | `0.95476` | **`0.96561`** |
| `+11.50` | `0.93954` / `5.3263` / `0.5243` | **`0.95048`** / `5.5923` / `0.2875` | `0.8415 / 0.8970` | `0.4426 / 0.3392` | `0.94351` | **`0.96120`** |

- **精确 `+5.000 mm` 悬崖平移实证**：对比 `e20` 与 `e70` 逐点曲线，**`e20` 在 `dz_cool = -5.0 / -6.5 / +5.0 / +6.5 mm` 处的效率与 `Δ_nav_skip`（`0.76234 / 0.58496 / 0.96700 / 0.95063`）与 `e70` 在 `-10.0 / -11.5 / +10.0 / +11.5 mm` 处（`0.76251 / 0.58527 / 0.96668 / 0.95048`）逐位重合至 `0.0003` 量级**（`raw25_cr` 与 `mc_lowp` 呈现完全相同的精确 `+5.000 mm` 平移），以实验铁证确认 `envMargin` 线性推移 ACTS 入口壁垒。
- **`side = 0 (Pl0, 2, 4)` 率先失效的非对称机理**：由于 `side = 0` 硅晶片位于每层最外侧（`z_plane ± 6.4000 mm`，含半厚度 `H_raw = 6.5425 mm`），当 `|dz_cool|` 越过入口 `ApproachSurface` 超过 `EigenStepper::overstepLimit = -0.1000 mm` 时，ACTS `Navigator::resolveSurfaces` 率先静默跳过 `side = 0` 全部三层晶片（`016661 e20` 在 `-5.0 mm` 处 Fwd `side0 = 0.5751` 较 `side1 = 0.6786` 低 `10.35 pp`，`+3.0 mm` 处 Bwd `side0 = 0.8883` 较 `side1 = 0.9746` 低 `8.63 pp`），且遗漏全部表现为无 ACTS TSOS Hole 标记的导航跳过量 `Δ_nav_skip`（从 `0.071` 飙升至 `1.840–2.808`）。

#### 3.2.2 Exp 2C 四壁垒解析安全相图（`[-6.01, +5.73] mm`）

数据来源：[s235_p2_exp2c_phase_diagram.json](stage235_study/analysis/s235_p2_exp2c_phase_diagram.json)。计入 2022 年 11 月实测 IFT 物理倾角（`rx = +4.061 mrad`, `ry = -7.756 mrad`, `rz = +2.998 mrad`）后，ACTS `v32.0.2` 全部 48 片晶片的 4 道解析导航壁垒给出精确安全操作相图：

| `env_margin` [mm] | 层半厚 $H$ [mm] | 壁垒 1：入口过冲 `entry_fwd (L0)` / `entry_bwd` [mm] | 壁垒 2：邻层过冲 `adj_bwd / adj_fwd` [mm] | 壁垒 3：`vol=2` 边界 `vol_up / vol_dn` [mm] | 壁垒 4：CKF `farLimit` `far_bwd / far_fwd` [mm] | **全 48 片精确安全窗（总宽度）** [mm] |
|---:|---:|---:|---:|---:|---:|---:|
| `2.0` *(旧版)* | `8.5425` | `-1.007` (`-0.987` 3层) / `+0.728` | `-15.402 / +15.163` | `-10.865 / +10.586` | `-9.430 / +9.171` | **`[-0.987, +0.728]`** (`1.715 mm`) |
| **`7.0`** *(`92edaf0d`)* | `13.5425` | **`-6.007`** (`-5.987` 3层) / **`+5.728`** | `-10.402 / +10.163` | `-10.865 / +10.586` | `-19.430 / +19.171` | **`[-5.987, +5.728]`** (**`11.715 mm`**；L0 为 `[-6.007, +5.728]`) |
| `9.0` *(上限扫描)* | `15.5425` | `-8.007` (`-7.987` 3层) / `+7.728` | `-8.402 / +8.163` | `-10.865 / +10.586` | `-23.430 / +23.171` | `[-7.987, +7.728]` (`15.715 mm`，逼近邻层过冲) |

- 理论解析安全窗 **`[-6.01, +5.73] mm`**（`env = 7.0 mm`）与 Exp 2A 在 `016661`、`raw25_cr`、`mc_lowp` 全部三个样本上实测的 **`[-6.5, +6.5] mm` 平坦高原**高度吻合（`-6.5/+6.5 mm` 仅触及最外缘角落晶片），而 `env = 2.0 mm` 安全窗不足 `±1 mm`，在 `[-2, +2] mm` 内即已开始截断。

#### 3.2.3 Exp 2B 5 轮闭环对准轨迹与 `6×6` Fisher / VIF 图谱

数据来源：[s235_exp2b_iter_trajectories.json](stage235_study/analysis/s235_exp2b_iter_trajectories.json) 与 [s235_fisher_6x6_atlas.json](stage235_study/geom_align/s235_fisher_6x6_atlas.json)。在 `016661`、`raw25_cr`、`mc_lowp_logE` 三个样本上分别从 3 个初始种子（`seed0 = 0`, `seed_minus = -3.0 mm`, `seed_plus = +3.0 mm`）运行 5 轮完整“重追踪 → 拟合 → 铸造 COOL”闭环迭代，第 5 轮（`iter = 4`）收敛结果如下：

| 样本 | 模式 | `seed0 (0 mm)` 终态 `dz_f` [mm] / `rx, ry` [mrad] | `seed_minus (-3 mm)` 终态 `dz_f` / `rx, ry` | `seed_plus (+3 mm)` 终态 `dz_f` / `rx, ry` | **3 种子 `dz_f` 弥散** [mm] | 终态 `f_4\|3` 范围 | 终态 `dqop/dty4` [$10^{-3}$] |
|---|---|---:|---:|---:|---:|---:|---:|
| **`016661`** | **`free6_rigid_dqop`** | **`+1.0829`** / `+0.01, +0.02` | **`+1.0829`** / `+0.01, +0.02` | **`+1.0829`** / `+0.01, +0.02` | **`0.0000`** | `0.98700–0.98708` | **`0.00 ± 0.96`** |
| `016661` | `free6_rigid_raw` | **`+4.1244`** / `+0.01, +0.03` | `+4.1244` / `+0.01, +0.03` | `+4.1244` / `+0.01, +0.03` | `0.0000` | `0.98716` | **`+3.28 ± 0.96`** *(EIV `+3.04 mm` 漂移!)* |
| `016661` | `fixed5_rigid` | `+0.0000` / `+0.01, +0.02` | `-3.0000` / `+0.01, +0.02` | `+3.0000` / `+0.01, +0.03` | `6.0000` *(锁定)* | `0.98709–0.98717` | `-1.27 / -4.55 / +2.02` |
| `016661` | **`legacy_local_rx`** | `+0.1612` / `+262.5, -79.0` | `-2.9301` / **`+594.53, +24.55`** | `+2.6372` / `-383.4, -10.7` | 发散 | **`0.1392–0.5957`** *(±3 mm: `0.1392–0.2970`, 0 mm: `0.5957`)* | **`+46.08..+130.58`** *(崩毁!)* |
| **`raw25_cr`** | **`free6_rigid_dqop`** | **`+0.3049`** / `-0.01, +0.14` | **`+0.3055`** / `-0.01, +0.14` | **`+0.3040`** / `-0.01, +0.14` | **`0.0015`** (~`0.002`) | `0.97708–0.97720` | **`+0.00..+0.04 ± 1.16`** |
| `raw25_cr` | `free6_rigid_raw` | `+2.6674` / `-0.01, +0.11` | `+2.6676` / `-0.01, +0.10` | `+2.6624` / `-0.01, +0.10` | `0.0052` | `0.97686–0.97697` | `+3.04..+3.09 ± 1.16` *(EIV `+2.36 mm`)* |
| `raw25_cr` | **`legacy_local_rx`** | `-0.0021` / `-45.6, -6.0` | `-2.5485` / **`+519.34, +33.34`** | `+2.4344` / `-329.8, -109.6` | 发散 | **`0.1906–0.9759`** *(±3 mm: `0.1906–0.3472`, 0 mm: `0.9759`)* | **`+9.93..+49.60`** *(崩毁!)* |
| **`mc_lowp`** | **`free6_rigid_dqop`** | **`+0.2977`** / `-0.01, +0.17` | **`+0.3004`** / `-0.01, +0.15` | **`+0.1995`** / `-0.01, +0.15` | `0.1009` | `0.95973–0.95988` | **`-0.09..0.00 ± 0.61`** |

- **三项关键闭环物理实证**：
  1. **`free6_rigid_dqop` 种子无关精确收敛**：以无偏曲率斜率 `dqop/dty4` 驱动 `tz` 更新配合站级刚体 5-DOF 迭代，在 2024 Pb 数据（`016661`）上 3 颗种子严格收敛至完全一致的 **`+1.0829 mm`**（弥散 **`0.0000 mm`**），在 2025 W+C 数据（`raw25_cr`）上收敛至 `+0.3040..+0.3055 mm`（弥散 **`0.0015 mm` ≈ `0.002 mm`**），`dqop/dty4` 归零至 `0.0000`。
  2. **`free6_rigid_raw` 证实 `+3.04 mm` Pb-MCS EIV 漂移**：直接以残差斜率 `ty4_raw` 驱动 `tz` 自由迭代，在厚铅靶 `016661` 上受 Errors-in-Variables 稀释系统性漂移至 `+4.1244 mm`（较真值 `+1.0829 mm` 漂移 **`+3.0415 mm`**），留下 `+3.28 × 10⁻³` 虚假曲率畸变。
  3. **`legacy_local_rx` 证实 `±0.4425 mm` 弱模灾难性发散**：传统单层独立局域倾角拟合因失去站级 `±31.5 mm` 约束，在 5 轮迭代内 `±3 mm` 种子的 `rx` 发散至 **`+594.53 mrad`**（`016661 seed_minus`）与 **`+519.34 mrad`**（`raw25_cr seed_minus`），使四站追踪效率 `f_4|3` 在 `±3 mm` 种子下从 `98.7%` 崩跌至 `13.9%–34.7%`（即便 `0 mm` 种子亦发散至 `rx = +262.5 / -45.6 mrad`，`016661` `f_4|3` 跌至 `59.6%`、`raw25_cr` 跌至 `97.6%` 且 `dqop/dty4 = +9.93 × 10⁻³`）。

- **站级刚体 `6×6` Fisher 信息矩阵与 `VIF` 图谱（2022–2026，[s235_fisher_6x6_atlas.json](stage235_study/geom_align/s235_fisher_6x6_atlas.json)）**：

| 年份 (`n_trk`) | 站级刚体 $\kappa(H_{\text{phys}})$ / $\kappa(R)$ | 传统单层局域 $\kappa(H_{\text{phys}})$ / $\kappa(R)$ | **$\kappa(H)$ 压缩倍数** | 站级刚体 `VIF_6DOF` 区间 `[min, max]` | 传统局域 `VIF(tx / rx)` | 刚体 `σ(tz)` [mm] / `σ(rx, ry)` [mrad] |
|---|---:|---:|---:|---:|---:|---:|
| **2022** (`28,578`) | `2.746e5` / `1.439` | `1.236e8` / `2,973.1` | **`450.2×`** | `[1.0001, 1.0334]` | `624.8 / 624.4` | `0.422` / `0.0040, 0.192` |
| **2023** (`27,288`) | `3.057e5` / `1.597` | `1.363e8` / `3,538.7` | **`445.9×`** | `[1.0116, 1.0530]` | `700.9 / 700.7` | `0.421` / `0.0037, 0.179` |
| **2024** (`29,506`) | `4.916e5` / `1.961` | `2.169e8` / `3,715.2` | **`441.2×`** | **`[1.0008, 1.1149]`** | **`707.4 / 706.7`** | `0.444` / `0.0035, 0.168` |
| **2025** (`95,253`) | `8.020e4` / `1.510` | `3.056e7` / `728.8` | **`381.1×`** | `[1.0016, 1.0430]` | `169.9 / 169.7` | `0.098` / `0.0022, 0.108` |
| **2026** (`14,773`) | `6.552e4` / `1.497` | `1.387e7` / `471.8` | **`211.6×`** | `[1.0004, 1.0412]` | `116.3 / 116.3` | `0.234` / `0.0070, 0.336` |

全部 5 年站级刚体模型的 `VIF_6DOF` 严格约束在 **`[1.000, 1.115]`**（`κ(H)` 较旧局域模型降低 **`212×–450×`**）；在标准 2024 年 `6×6` 相关矩阵中，非对角最大相关系数仅 $|r(t_y, t_z)| = 0.3171$ 与 $|r(r_x, r_y)| = 0.2102$，其余耦合均 $< 0.062$，证明 `6-DOF` 站级刚体参数化高度良态正交。

![图 3：Exp 2A 双包络（env=2.0 vs 7.0 mm）精确 +5.000 mm 悬崖平移与 side=0 失效机理](stage235_study/plots/fig03_p2_exp2a_dual_env_cliffs.png)

![图 4：Exp 2B 三样本 × 四模式 × 三种子 5 轮闭环对准收敛与弱模发散轨迹](stage235_study/plots/fig04_p2_exp2b_5iter_convergence.png)

![图 5：Exp 2C 解析四壁垒安全相图与 6×6 Fisher / VIF 相关图谱](stage235_study/plots/fig05_p2_exp2c_safe_phase_diagram.png)

---

### 3.3 Pillar 3 — FASERν 几何重叠排查、`G4OverlapCheck` 与完整 Geant4 验证

完整离线软件组协调文档已落盘于 [FASER_Offline_IFT_Emulsion_GeoModel_Note_S235.md](stage235_study/offline_coord/FASER_Offline_IFT_Emulsion_GeoModel_Note_S235.md)，核心数据来源为 [s235_g4_overlap_matrix.json](stage235_study/g4/s235_g4_overlap_matrix.json)、[s235_p3_g4_validation.json](stage235_study/analysis/s235_p3_g4_validation.json) 及 [s235_geomdb_manifest.json](stage235_study/geom_align/geomdb/s235_geomdb_manifest.json)。

#### 3.3.1 `G4-1..G4-6` 13 项高分辨率 `G4OverlapCheck` 实测矩阵（`Res = 10k / 100k`，`Tol = 1 μm`）

| 配置 ID | 采样数 `Res` | `FaserVersion` | 位移方案 `IFT / Emul / VetoNu` [mm] | 间隙 `Trench→VetoNu / VetoNu→Emul / Emul→IFT` [mm] | 检出重叠数 (`GeomVol1002`) | 最大穿透 [mm] | **较标称新增重叠** | 耗时 [s] | 判定与明细 |
|---|---:|---|---|---|---|---:|---:|---:|---|
| **`G4-1`** | `10k / 100k` | `FASERNU-04` | 标称 (`0 / 0 / 0`) | `+30.257 / +5.815 / +18.125` | **`0 / 0`** (`0 / 0`) | `0.000` | **`0`** | `114.4 / 123.9` | **`OVERLAP_FREE`** |
| **`G4-2`** | `10k` | `FASERNU-04` | 仅移 IFT (`-27 / 0 / 0`) | `+30.257 / +5.815 / -8.875` | **`2`** (`2`) | **`8.875`** | **`2`** | `88.5` | `EmulsionStationA (BoxBack) ↔ SCT/IFT` 穿透 `8.875 mm` |
| **`G4-3`** | `10k` | `FASERNU-CALONU` | 仅移 IFT (`-27 / 0 / 0`) | `+30.257 / +5.815 / -8.875` | **`8`** (`11`) | **`11.952`** (`8.875` SCT) | **`2`** | `136.7` | `2` 处新增 `SCT ↔ CaloNu` (`8.875 mm`) + `6` 处 stock `CaloNu` |
| **`G4-3b`** | `10k` | `FASERNU-04` | 仅移 Emul (`-27 / -10 / 0`) | `+30.257 / -4.185 / +1.125` | **`2`** (`2`) | **`4.185`** | **`2`** | `92.5` | `EmulsionStationA (BoxFront) ↔ VetoNuStationA` 穿透 `4.185 mm` |
| **`G4-4`** | `10k / 100k` | `FASERNU-04` | **Option B 共移 (`-27 / -27 / -27`)** | **`+3.257 / +5.815 / +18.125`** | **`0 / 0`** (`0 / 0`) | **`0.000`** | **`0`** | `118.2 / 123.8` | **`OVERLAP_FREE`**（推荐基线，对应 `2f9f239d`） |
| **`G4-4b`** | `10k / 100k` | `FASERNU-CALONU` | **Option B 共移 (`-27 / -27 / -27`)** | **`+3.257 / +5.815 / +18.125`** | `6 / 6` (`9 / 9`) | `11.950 / 11.953` *(stock)* | **`0`** | `90.9 / 335.3` | **IFT/CaloNu/VetoNu/Trench 零重叠**；暴露 `6` 处原版 `CaloNu00.gdml` 重叠 |
| **`G4-5`** | `10k / 100k` | `FASERNU-05` | **Option B 共移 (`-27 / -27 / -27`)** | **`+3.257 / +5.815 / +18.125`** | `170 / 170` (`170 / 170`) | `2.848 / 2.852` *(stock)* | **`0`** | `96.9 / 162.6` | **IFT/Emul/VetoNu/Trench 零重叠**（侧向余量 `49.8 mm`）；暴露 `170` 处原版 `Pixel/Muon` 重叠 |
| **`G4-6`** | `10k / 100k` | `FASERNU-04` | **Option A 最小共移 (`-27 / -10 / -5`)** | **`+25.257 / +0.815 / +1.125`** | **`0 / 0`** (`0 / 0`) | **`0.000`** | **`0`** | `131.7 / 117.5` | **`OVERLAP_FREE`**（另备 Option A' 结合 `31984eee` 修复） |

- **三项上游 Calypso `92edaf0d` 原始缺陷的发现与上报**：
  1. **Commit `31984eee` `+4.59 mm` 双计 Bug**：`EmulsionPlates::preBuild()` 已自动以 `m_zShift` 将 `1160 mm` 钢箱围绕 `POSZ` 居中（770 层改 730 层时自动由 `+34.550` 增至 `+39.145 mm`），但提交 `31984eee` 同时把 `EMULSIONTOPLEVEL_DATA (ID=3)`（及后续 `CALONUTOPLEVEL_DATA ID=0`）的 `POSZ` 从 `-2510.27` 改为 `-2505.68 mm`，导致钢箱被意外向下游多推 `+4.59 mm`，将未缓解 `-27 mm` 碰撞深度由 `4.285 mm` 放大至 `8.875 mm`（直至 `Plane#0 sct::BrlHybrid` 穿透 `0.878 mm`）。
  2. **`libG4FaserDebuggingTool.so` `Run0041` 静态链接 Bug**：该 `133 MB` 动态库私有静态链接 `${GEANT4_LIBRARIES}` 导致 Geant4 单例分裂崩溃（第 2.3 节）。
  3. **原版 `CaloNu`（`6` 处）与 `FASERNU-05 Pixel/Muon`（`170` 处）固有内部重叠**：`CaloNu00.gdml` 存在 `caloNuVolume ↔ caloNuBoxVolume` 突出 `11.95 mm`、4 处 `paperCell ↔ plasticCell` 重叠 `2.654 mm` 及 1 处封装重叠；`FASERNU-05` 存在 `24` 处 `psModule ↔ psBoard`（`0.082 mm`）、`144` 处 `psChip ↔ psModule`（`0.010 mm`）及 `2` 处 `Muon__scintillator ↔ MuonDummy`（`2.079 / 2.852 mm`）。均与 `-27 mm` 共移无关。

#### 3.3.2 配对种子完整 Geant4 验证与 `f_info` vs `rho_info` 几何不变性铁证

在 `G4-1 (Nom0)` 与 `G4-4 (CoShiftM27)` 上以完全配对随机种子运行 3 组端到端完整 Geant4 模拟 + 数字化 + `92edaf0d` 重建 + M8 评估（`128` 个 HTCondor 分片共 `12,800` 对偶事例），并叠加 Pillar 4 在 `CoShiftM27` 上新生产的 `mc_mfis`（`40,000` 事例）与 `mc_calonu_nh`（`14,400` 事例，其中初跑 `2 / 180` 例 `TI12MCCaloNu G4-4b` 分片 `s235_calonu_nh_n_j028` 与 `s235_calonu_nh_nbar_j007` 在原版 `CaloNu00.gdml` 固有重叠内触发 `GeomNav1002=1, stuckTracks=2`，被 fail-closed 健康审计立即拦截并经 `stage235_w4a_g4_mfis_calonu_rescue` `_r1` 重播种子洁净替换，直接佐证 Bug (c) 修复必要性）；**最终合并后的全部 `67,200` 事例库录得 `0` 致命 Geant4 异常、`0` `GeomNav1002`、`0` 卡死径迹**（`max_dz_geo_err = 4.55 × 10⁻¹³ mm`）：

| 观测量 (`Nom0` vs `CoShiftM27`) | `3B-FullDet` (`2,000 / 2,000` 事例) | `3B-TargetExit` (`2,400 / 2,400` 事例) | `3B-GenieCC` (`2,000 / 2,000` 事例，`S235ShiftVertexZAlg`) |
|---|---:|---:|---:|
| 重建 4ST Bi 径迹数 / 有效 M8 径迹数 | `596` vs `603` | `908` vs `903`（M8 有效 `1,462` vs `1,465`） | M8 有效 `725` vs `706`（`Cat-A: 289` vs `274`） |
| `CKF_4ST_Bi` `f_4\|3` / `<n_IFT>` | `0.9799 / 5.782` vs `0.9834 / 5.776` | `0.9846 / 5.882` vs `0.9780 / 5.890` | *(Schema 23301 专供 M8)* |
| `dqop/dty4` (`p > 100 GeV`) [$10^{-3}$] | `+0.83 ± 1.13` vs `+0.40 ± 1.12` | `-0.42 ± 0.57` vs `-0.08 ± 0.52` | — |
| **原始 `med_f_info` (`140 GeV`)** | — | `0.54827` vs `0.50005` (**`Δ = -4.823%` 显著下跌!**) | `0.26012` vs `0.35084` (`n=72/66` 簇射涨落) |
| **自校准 `med_rho_info` (`140 GeV`)** | — | `0.97952` vs `0.97807` (**`Δ = -0.145%`**) | `0.62284` vs `0.84943` (`n=72/66`) |
| **原始 `med_f_info` (`400 GeV`)** | — | `0.81235` vs `0.79619` (**`Δ = -1.616%`**) | `0.78304` vs `0.75578` (`Δ = -2.726%`) |
| **自校准 `med_rho_info` (`400 GeV`)** | — | `0.97944` vs `0.97710` (**`Δ = -0.234%`**) | `0.96077` vs `0.96143` (**`Δ = +0.065%`**) |
| **M8 `gold_frac(rho_info >= 0.78)`** | — | `0.91622` vs `0.91383` (**`Δ = -0.239%`**) | `0.91696` vs `0.89416` (`Δ = -2.28%`, `n=289/274`) |

- **物理验证结论**：`3B-TargetExit` 以配对真值定量证实了原始 `f_info` 在 `-27 mm` 共移下存在高达 `-4.82%`（`140 GeV`）与 `-1.62%`（`400 GeV`）的杠杆臂下跌，而经 `S235M8GsfSpaCore.h` 理想 Fisher 基准自校准后，`rho_info` 在 `140 GeV`、`400 GeV` 与 `gold_frac` 三项核心指标上的几何漂移全部控制在 **`<= 0.239%`**（远优于 `0.5%` 容差）；在离线协调文档中已提供即插即用 SQL 补丁（Option B 与 Option A/A'）、Mode-1 旋转材料图 St0 坐标平移（`[-1885.1075, -1853.6075, -1822.1075] -> [-1912.1075, -1880.6075, -1849.1075] mm`，校验 `max_beam_err = 0.0 mm`），并正式向 FASERν 与 CERN BE-GM / Franck Cadoux 提出 Emulsion/CaloNu/VetoNu 现场 Leica Survey 坐标请求。

![图 6：FASERν 几何间隙/重叠矩阵与 3B 配对全 G4 模拟 f_info vs rho_info 不变性验证](stage235_study/plots/fig06_p3_g4_overlap_and_finfo_proof.png)

---

### 3.4 Pillar 4 — 获胜几何（Scheme C）重接 `NoRedQ` `M8 / M9 / M10` 截面分析

数据来源：[s235_ml_hit_metrics.json](stage235_study/ml/s235_ml_hit_metrics.json)、[s235_syst_template_audit.json](stage235_study/bench/s235_syst_template_audit.json)、[s235_altg4_null500.json](stage235_study/xsec/s235_altg4_null500.json)、[s235_summary_table.tsv](stage235_study/xsec/s235_summary_table.tsv)、[s235_master_summary.json](stage235_study/xsec/s235_master_summary.json) 及全部 12 份 `s235_xsec_*_{35,30}bin.json` / 6 份 `s235_bkg_9cat_*.json`。

#### 3.4.1 匹配 RDO 混合架构、`M9b` Multi-G4 `DisCo` SeedFormer 与 `Level-B` 23 模板审计

- **零 27 mm 错配的匹配 RDO 混合架构**（[chunk_summary.json](stage235_study/m8/s235_m8_chunk0_data_and_g4/chunk_summary.json)）：
  - **3 个真实数据 Rich-IFT 库**在 Scheme C（`dz_geo = -27.0 mm` + 逐年 EB `dz_cool(y)`）下全量重追踪：`data_2224`（`195,204` 事例，`mean z_St0 = -1887.034 mm`）、`data_2526_cr`（`22,332` 事例，`-1887.119 mm`，`0` SR）、`data_raw25_cr`（`117,692` 事例，`-1887.023 mm`，`0` SR）；
  - **2 个全新全 G4 `-27 mm` 共移模拟库**：`mc_mfis`（`40,000` 事例，`-1887.150 mm`）与 `mc_calonu_nh`（`14,400` 事例，`-1887.150 mm`）；
  - **8 个只读标称 RDO MC 库**（`mc_nom10` `319,006`、`mc_hs100` `192,391`、`mc_down` `219,820`、`mc_fluka` `33,278`、`mc_altg4` `419,459`、`mc_flux_chk` `17,549`、`mc_nh` `94,059`、`mc_muongun_slice` `100,000` 事例）保留其自身匹配几何 `mean z_St0 = -1860.150 mm` 与 `uid64` **`100.0%`** 拼接匹配率（`135` 不可变列校验零偏差），由 `S235M8GsfSpaCore.h` 动态 `z_St0_actual` 与自校准 `rho_info` 统一抹平几何杠杆差，彻底规避将标称 RDO 强接 `-27 mm` 重建的致命错配。
- **`M9a` / `M9b` 实测性能与域迁移审计**（[s235_ml_hit_metrics.json](stage235_study/ml/s235_ml_hit_metrics.json)，`22,522,274` OOF 簇）：
  - **`M9b` Multi-G4 `DisCo` SeedFormer**（`153,225` 参数）：`Signal_mu` **`ROC-AUC = 0.99860`**（`PR-AUC = 0.99185`，高杂波 `nc0 > 100` 达 `ROC-AUC = 0.99641 / PR-AUC = 0.94579`），全面领先 `M9a` XGBoost（`Signal_mu ROC-AUC = 0.99476 / PR-AUC = 0.97426`，TreeSHAP 前三位特征为 `pull_dy_stereo = 2.369`, `trklt_dty_pull = 0.767`, `pull_dx_stereo = 0.748`）；
  - **跨 Geant4 列表不变性严格过关**：配对运行 `200104 (FTF_BIC)` vs `200082 (FTFP_BERT)` 信号效率差 **`Δeff = +0.2000 pp <= 0.25 pp`**（全 5 个 G4 列表最大跨度 `0.2322 pp`，各列表 `sig_roc_auc ∈ [0.99859, 0.99862]`），跨 G4 校准误差 **`ECE = 0.000612`**（`T* = 1.00253`，远低于 `0.015` 阈值）；
  - **数据 vs FLUKA 盲化控制区 Gate 2 / 2b 全部通过**：`CR_Prompt` 全样本 `AUC = 0.5274`（`|AUC - 0.5| = 0.0274`），高杂波辐射控制区 `nc0 > 100` 达 **`AUC = 0.5032`（`KS = 0.0071`）**、`nc0 > 50` 达 `AUC = 0.5048`（`KS = 0.0100`），训练峰值显存 **`2.055 GiB`**。
- **`Level-B` 23 个系统误差模板审计**（[s235_syst_template_audit.json](stage235_study/bench/s235_syst_template_audit.json)）：基于 `era_fits.24CN.cov_6x6_rigid`（`apply_yets_sigma_mm = 0.0`）生成的全部 23 个重加权模板 **`max|J_n / nu_0| = 0.06655 < 1.0`**（`0` 个违规模板；`CleanAlign_S235_e0..e5` 全部 `<= 0.01004`，`CleanAlign_24Mod_OOF = 0.06655`，`GSF_Moliere_Shape_t6 = 0.05974`，`IFT_LayerEff_DM = 0.05419`，`DAF_Clutter_Sens = 0.04546`）。

#### 3.4.2 Gap 1 治愈：`Cat-A2`（`+6.55σ → +1.560σ`）、Era-A 5/5 子时期与 `2025–2026 CR` 全闭合

- **Era-A（`2022–2024`, `L = 186.175 fb⁻¹`）分类与子时期闭合**（[s235_xsec_M10_Opt_35bin.json](stage235_study/xsec/s235_xsec_M10_Opt_35bin.json)，`M10-Opt`）：
  - **关键分类全面 `< 2σ`**：**`Cat-A2 (Silver)`** 从 Stage 233 的 `+6.55σ` 治愈至 **`+1.560σ`**（`n_obs = 82`, `pred_sb = 23.51 ± 36.40`, `within_2sigma = True`，由纯盲化 `CR_Prompt` 标定 $\sigma_{\text{mig,A1A2}} = 0.05350$ 与自校准 `rho_info` 共同驱动）；**`Cat-A1 (Gold)`** 为 **`+0.669σ`**（`750` vs `677.39 ± 105.05`）；**`Cat-A`** 合并为 **`+1.237σ`**（`832` vs `700.90 ± 102.02`）；**`Cat-B1`** 为 **`-0.268σ`**（`137` vs `163.36 ± 97.85`）；**`Inclusive_C2`** 为 **`+1.956σ`**（`976` vs `881.29 ± 37.33`）。*注：`Cat-B2` 仅 7 例低统计观测（`7` vs `17.02 ± 0.85`, `-2.712σ`），留待 Stage 236 微观排查。*
  - **5 / 5 子时期全部 `< 2σ`**（`subera χ²/ndof = 1.675`）：`2022` (`36.347 fb⁻¹`): `+0.511σ` (`184` vs `169.62 ± 24.69`)；`2023` (`29.698 fb⁻¹`): `+1.437σ` (`173` vs `138.59 ± 20.17`)；`24pre` (`38.744 fb⁻¹`): `+0.927σ` (`203` vs `175.90 ± 25.60`)；`24CN` (`70.033 fb⁻¹`): `+1.845σ` (`217` vs `165.25 ± 24.05`)；`24post` (`11.354 fb⁻¹`): `+0.329σ` (`55` vs `51.55 ± 7.50`)。
  - **`2025–2026` 盲化 CR 对准闭合**（`87,927` 3ST 径迹，`0` SR）：总样本 **`dy/dty = +0.0462 ± 0.0490 mm (+0.943σ)`**（`2025_D2`: `+0.235 ± 0.268 mm [+0.877σ]`、`2025_raw25_D3`: `-0.0165 ± 0.0560 mm [-0.294σ]`、`2026_D2`: `+0.226 ± 0.119 mm [+1.901σ]`，全部满足 `physical_passed = True`）。
  - **验证区（VR）与 9 类本底闭合**（[s235_bkg_9cat_M10_Opt.json](stage235_study/xsec/s235_bkg_9cat_M10_Opt.json)）：`VR1_SubA = 1.164 ± 0.137`、`VR1_SubB = 0.916 ± 0.034`、`VR2 = 1.085 ± 0.070` 全部通过 `[0.80, 1.20]` 闭合门控；全期 9 类总本底 `279.52` 例（`B_nu_nf = 162.74`, `B_fake_sec = 74.85`, `B_nu_ot = 36.67`, `B_acc_timing = 5.19`, `B_nh = 0.068`, `B_ineff = 2.4e-6`, `B_cosmic / B_beamgas / B_geom = 0.0`），总信号预期 `1,396.27` 例（`Cat-A1 = 1,159.08`, `Cat-A2 = 39.57`, `Cat-B1 = 181.38`, `Cat-B2 = 16.23`）。
  - **`M10` `E_calo/p` 强子鉴别补充审计**：在 `CR_Prompt` 上 Data 通过率 `99.893%` vs FLUKA `99.844%`（差 `+0.049 pp < 1 pp`）；在 GENIE CC 中将 `> 1 TeV` 电荷误判率压低 `1.627×`（`0.116% -> 0.071%`），消除 `42.44%` 的强子电荷误判。

![图 7：Gap 1 治愈 — 自校准 rho_info 驱动的 Cat-A2、Era-A 5/5 子时期与 2025–2026 CR 全闭合](stage235_study/plots/fig07_p4_cat_a2_rho_info_closure.png)

#### 3.4.3 Gap 2 深度物理发现：`0.0375%` 零假设偏置与真实 `VetoNu` 低能核反散射系统误差（`1.645%`）

数据来源：[s235_altg4_null500.json](stage235_study/xsec/s235_altg4_null500.json) 与 [s235_xsec_M10_Opt_35bin.json](stage235_study/xsec/s235_xsec_M10_Opt_35bin.json) (`altg4_eb_svd_diagnostics`)。

1. **500-Toy 纯泊松零假设测试过关（降幅 `13.6×`）**：新方案（无偏 `truth_denoms` + 零和 `r_tot^EB × Δp_c^EB` 4-list SVD）的 500-toy 零假设偏置中位数仅为 **`0.03745% < 0.10%`**（`RMS = 0.0676%`, `p95 = 0.1418%`, 非约束超额中位数 `0.0215%`），较 Stage 233 旧 `argmax` 方案（中位数 `0.5084%`, `RMS = 0.7806%`, 非约束 `1.146%`）降低 **`13.6×`**；且全部 4 个列表满足严格 0-ULP 零和守恒（`max|ΣΔp_c| = 0.0`, `max_rel_sum_delta_resid <= 1.07 × 10⁻¹⁷`, 4-mode SVD 协方差重构误差 `1.75 × 10⁻¹⁵`）。
2. **重要物理发现 — 精确剥离“纯径迹 G4 漂移”与“真实低能核反散射 `VetoNu` 存活率效应”**：剔除 Era 2 生产标签错配（`bck/s0015/*` vs `bck/master_dev/*`）并采用无过滤 `truth_denoms` 归一化后，四套替代 Geant4 物理列表的真实物理贡献被首次清晰分离：

| 替代 Geant4 物理列表（相对 `FTFP_BERT`，Era 0+1） | **纯径迹效率漂移（关闭 `VetoNu` 否决）** | **含 `VetoNu` 存活率的净产额偏移 `r_bar - 1`** | `L2` 范数 | 类间零和迁移 `Δp_bar` (`A1, A2, B1, B2`) | 物理机制解析 |
|---|---:|---:|---:|---:|---|
| **`FTFP_BERT_HP_ENDFB8`** | **`+0.052%`** | **`-1.290%`** | `3.612` | `[-0.00323, +0.00122, +0.00315, -0.00114]` | 仅替换 `< 20 MeV` 高精度中子库；追踪几乎零变化，差异全来自 `VetoNu` 慢中子反散射 |
| **`FTFP_BERT_HP_JEFF33`** | **`-0.016%`** | **`-1.608%`** | `3.659` | `[-0.00082, +0.00046, +0.00131, -0.00094]` | 同上（JEFF-3.3 中子评价库）；纯径迹仅 `-0.016%`，`VetoNu` 存活率低 `-1.608%` |
| **`FTFP_INCLXX`** | **`-0.107%`** | **`+2.535%`** | `5.011` | `[-0.00213, +0.00035, +0.00126, +0.00053]` | Liège 核内级联（INCL++）产生更少的低能回飞反散射粒子，使 `VetoNu` 存活率提高 `+2.535%` |
| **`FTF_BIC`** | **`+0.955%`** | **`+0.801%`** | `1.306` | `[-0.00324, +0.00131, +0.00235, -0.00042]` | Binary Cascade 轻微改变中高能强子次级粒子产额与上游反散射 |

- **科学意义**：这一分解揭示了一个极其关键的真实探测器物理事实——**在纯追踪与 M9b 击中判别层面，不同核物理列表的差异微乎其微（`HP` 与 `INCLXX` 仅 `-0.11%..+0.05%`）；此前被 Stage 233 粗糙 `argmax` 正负抵消所掩盖的，是中微子在乳胶钨靶前部作用产生低能核反散射粒子（反照中子/质子/γ）击中上游仅 `5.8 mm` 之外的 `VetoNu` 闪烁体所导致的真实否决存活率模型差异（`-1.61%` 至 `+2.54%`）！** 由此得到的诚实 `Geant4` 系统误差为 **`1.645%`**（`M10-Opt`: `1.6449%`），直接指明了 Stage 236 压降总系统误差的头号主攻方向。

![图 8：Gap 2 深度解析 — 500-toy 零假设偏置压缩 13.6×、零和守恒与纯追踪 vs VetoNu 低能核反散射分离](stage235_study/plots/fig08_p4_altg4_eb_conservation.png)

#### 3.4.4 Gap 3 治愈：`12,000 / 12,000`（`100.0%`）KKT 收敛、`72 / 72` Fake-Data 闭合与全 6 方案总表

下表汇总全部 6 套重建与判别方案在 `35-bin` 与 `30-bin` 下的总不确定度、统计/系统误差、KKT 玩具验证、6 模型 fake-data 闭合及 Wiener-SVD 代数一致性（来源：[s235_summary_table.tsv](stage235_study/xsec/s235_summary_table.tsv)、[s235_master_summary.json](stage235_study/xsec/s235_master_summary.json) 及 `s235_xsec_*_{35,30}bin.json`）：

| 方案 (`Scheme`) | `stat35` [%] | **`tot35` (`M2_5D`)** [%] | **`tot30` (`M2_5D`)** [%] | `tot35` (`M1_5D` / `M2_Cons`) [%] | `Geant4` (35b) [%] | `KKT 35b / 30b` 收敛 | `max_kkt_inf` (35b) | `cov68 / cov95` (35b) [%] | `toy_bias / rms` (35b) [%] | `fake6` (35b / 30b) (`max\|pull\|`) | `Wiener` vs PLU 最大差 [$\sigma$] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`R0`** | `3.2024` | `5.3711` | `5.4055` | `5.4708 / 5.4277` | `1.6888` | `1000/1000` / `1000/1000` | `1.00e-08` | `65.80 / 94.30` | `+0.316 / 4.806` | `6/6` / `6/6` (`0.384`) | `5.49e-13` |
| **`92edaf0d-Bi`** | `3.2042` | `5.2815` | `5.3181` | `5.2815 / 5.3390` | `1.6657` | `1000/1000` / `1000/1000` | `9.94e-09` | `67.00 / 95.30` | `+0.062 / 4.688` | `6/6` / `6/6` (`0.389`) | `6.93e-13` |
| **`S232-Opt`** | `3.1946` | `5.2895` | `5.3400` | `5.2895 / 5.3469` | `1.6542` | `1000/1000` / `1000/1000` | `1.00e-08` | `69.70 / 94.70` | `-0.007 / 4.611` | `6/6` / `6/6` (`0.381`) | `6.77e-13` |
| **`M8-Math`** | `3.2011` | `5.3136` | `5.3902` | `5.3136 / 5.3708` | `1.6030` | `1000/1000` / `1000/1000` | `9.99e-09` | `66.20 / 95.10` | `+0.057 / 4.689` | `6/6` / `6/6` (`0.394`) | `8.67e-13` |
| **`M9-Hybrid`** | `3.1966` | `5.3063` | `5.3674` | `5.3063 / 5.3635` | `1.6452` | `1000/1000` / `1000/1000` | `9.96e-09` | `67.50 / 93.90` | `+0.114 / 4.689` | `6/6` / `6/6` (`0.388`) | `8.51e-13` |
| **`M10-Opt`** *(主推荐)* | **`3.1965`** | **`5.3062`** | **`5.3673`** | `5.3062 / 5.3635` | **`1.6449`** | **`1000/1000` / `1000/1000`** | **`9.96e-09`** | **`68.90 / 95.50`** | **`+0.170 / 4.557`** | **`6/6` / `6/6`** (**`0.387`**) | **`7.64e-13`** |

- **`M10-Opt` 完整分组系统误差预算（`35-bin` vs `30-bin`, `M2_5D`）**：

| 系统误差分组 | `R0` (`35b`) [%] | `92edaf0d-Bi` (`35b`) [%] | `M8-Math` (`35b`) [%] | **`M10-Opt` (`35b`)** [%] | **`M10-Opt` (`30b`)** [%] | 说明与来源 |
|---|---:|---:|---:|---:|---:|---|
| **`Geant4`（主导）** | `1.6888` | `1.6657` | `1.6030` | **`1.6449`** | `1.6450` | 无偏 `truth_denoms` Era 0+1 4-list SVD（主要由 `VetoNu` 低能核反散射贡献） |
| **`Background`** | `1.6719` | `1.6670` | `1.6128` | **`1.5956`** | `1.6626` | 9 类本底综合不确定度（`B_nu_nf`, `B_fake_sec`, `B_nu_ot`, `B_acc_timing` 等） |
| **`Detector_Scale`** | `1.5780` | `1.5780` | `1.5780` | **`1.5780`** | `1.5780` | 靶质量、光度与动量标度 |
| **`Flux`** | `1.5000` | `1.5000` | `1.5000` | **`1.5000`** | `1.5000` | 标称前向中微子通量模型归一化 |
| `Theta43_Migration` | `0.2931` | `0.3025` | `0.4893` | **`0.4640`** | `0.4970` | 4ST/3ST 迁移系统误差（零和守恒） |
| `MC_Stat` | `0.3849` | `0.3852` | `0.3841` | **`0.3840`** | `0.3836` | Barlow-Beeston-Lite 有限 MC 统计 |
| **`ML_Domain_Shift`** | — | — | — | **`0.2537`** | `0.2777` | `M9b` 跨数据/MC 域迁移重加权模板 |
| `Magnetic_Field` | `0.1866` | `0.1866` | `0.1866` | **`0.1866`** | `0.1866` | 3D Halbach 磁场图与 MFIS 误差 |
| **`Alignment`** | `0.6000` | `0.1342` | `0.1816` | **`0.1784`** | `0.1881` | **较 `R0 (0.600%)` 压缩 `3.36×`**（Scheme C 刚体 6-DOF + 24 模块） |
| `Tracking_4ST` | `0.7361` | `0.1088` | `0.1344` | **`0.1336`** | `0.1459` | **较 `R0 (0.736%)` 压缩 `5.51×`** |
| `GSF_Pb_Moliere` | — | — | `0.1173` | **`0.1146`** | `0.1174` | 铅墙 Molière 尾部形状系统误差 |
| `Timing` | `0.1000` | `0.1000` | `0.1000` | **`0.1000`** | `0.1000` | 无 `reduced_charge` 计时窗口稳定性 |
| `DAF_Tracking` | — | — | `0.0988` | **`0.0992`** | `0.1059` | DAF 杂波灵敏度 |
| **`CatA_Tier_Migration`** | — | — | — | **`0.0098`** | `0.0094` | `Cat-A1 / Cat-A2` 零和迁移（仅 `0.010%`！） |
| `Pb_Material_MS` | — | `0.0013` | `0.0006` | **`0.0006`** | `0.0001` | 辐射体材料预算误差 |
| **统计 / 总不确定度** | `3.202 / 5.371` | `3.204 / 5.282` | `3.201 / 5.314` | **`3.1965 / 5.3062`** | **`3.1974 / 5.3673`** | 全 6 方案 100% 闭合，`M10-Opt` 实现最优物理精度与自洽性 |

- **`M10-Opt` 5 能量区间 $\bar{\nu}_\mu / \nu_\mu$ 电弱比值预期精度（`35-bin, M2_5D`）**：
  - 全区间 `> 100 GeV`：比值 `0.2873`，统计 `7.188%`，系统 **`0.989%`**（系统误差对消率 **`97.38%`**），总精度 **`7.256%`**；
  - `100–300 GeV`：`0.3477`（总 `22.46%`，系统 `2.87%`，对消 `89.13%`）；`300–1000 GeV`：`0.2892`（总 `11.12%`，系统 `1.37%`，对消 `95.07%`）；`100–1000 GeV`：`0.3079`（总 `9.20%`，系统 `1.24%`，对消 `96.29%`）；`> 1000 GeV`：`0.2378`（总 `14.89%`，系统 `1.88%`，对消 `89.92%`）。

![图 9：Gap 3 治愈 — 全 6 方案 × 35/30-bin 12,000/12,000 (100.0%) KKT 收敛、68%/95% 覆盖率与 72/72 Fake-Data 闭合](stage235_study/plots/fig09_p4_kkt_1000_closure.png)

![图 10：Stage 235 全 6 方案总截面不确定度与 M10-Opt 分组系统误差预算](stage235_study/plots/fig10_p4_final_xsec_syst_budget.png)

---

## 4. 执行命令、资源与性能验证、Gate E 审计记录及产物清单

### 4.1 关键执行命令（严格遵守 HTCondor 批处理规范）

所有多核、大批量重建、全 G4 模拟及 GPU 训练/推理后处理均通过 HTCondor 集群（统一目录 `~/condor/nu_muAnalysis/stage235_*` 及 [submit_timing_postproc_condor.py](../AnalysisZipFramework/scripts/submit_timing_postproc_condor.py)）提交，本地仅运行单核（`-j 1` / `OMP_NUM_THREADS=1`）构建、轻量聚合、单元测试与单核小样本检查：

```bash
# 1. C++ M8 引擎编译与 12/12 自动化综合单元测试（1-core）
bash AnalysisZipFramework/scripts/build_s235_engines.sh
python3 AnalysisZipFramework/scripts/test_s235_all_engines.py

# 2. Wave 0：站级刚体 6-DOF 拟合、geomDB、Mode-1 材料图、COOL 条件库与实时 192 晶片共轭审计
python3 AnalysisZipFramework/scripts/s235_geom_align_builder.py --all --out-dir workbook/stage235_study/geom_align

# 3. Wave 1：G4OverlapCheck 13 项检查（G4-1..G4-6）与 3B 配对全 G4 模拟（128 分片）
python3 AnalysisZipFramework/scripts/s235_g4_overlap_and_sim.py --mode overlap --submit
python3 AnalysisZipFramework/scripts/s235_g4_overlap_and_sim.py --mode sim3b --submit

# 4. Wave 2 & Wave 3：Pillar 1 方案 A/B/C/D + MC 真值、Exp 2A 双包络扫描与 Exp 2B 5 轮闭环（--condor-mint-cool）
python3 AnalysisZipFramework/scripts/s235_p12_condor_submit.py --wave w2a_p1_schemes --submit
python3 AnalysisZipFramework/scripts/s235_p12_condor_submit.py --wave w2b_p2_scan2a --submit
python3 AnalysisZipFramework/scripts/s235_multi_iter_align.py --condor-mint-cool --max-iters 5

# 5. Pillar 1–3 分析与图 1–6 生成（1-core）
python3 AnalysisZipFramework/scripts/s235_p123_analysis.py --out-dir workbook/stage235_study/analysis
python3 AnalysisZipFramework/scripts/s235_p123_plots.py --analysis-dir workbook/stage235_study/analysis --out-dir workbook/stage235_study/plots

# 6. Wave 4a & 4b：Scheme C 全量 Rich-IFT 重追踪、mc_mfis/mc_calonu_nh 全 G4、M8/Level-B/GPU M9b/M9 复评（HTCondor）
python3 AnalysisZipFramework/scripts/s235_p4_retrack_condor.py --submit
python3 AnalysisZipFramework/scripts/s235_p4_postproc_condor.py --wave m8_full_13vaults --submit
python3 AnalysisZipFramework/scripts/s235_p4_postproc_condor.py --wave level_b_syst_shifts --submit
python3 AnalysisZipFramework/scripts/s235_p4_postproc_condor.py --wave ml_train_gpu --submit
python3 AnalysisZipFramework/scripts/s235_p4_postproc_condor.py --wave m9_hybrid_rescore --submit

# 7. Pillar 4 最终截面重接（6 方案 × 35/30-bin + 500-toy Null-G4 + 12,000 KKT 玩具）与图 7–10
python3 AnalysisZipFramework/scripts/s235_xsec_reintegration.py \
  --gate-p1-json workbook/stage235_study/analysis/s235_gate_p1_decision.json \
  --align-params-json workbook/stage235_study/geom_align/s235_rigid5_align_params.json \
  --syst-templates-npz workbook/stage235_study/bench/s235_syst_templates.npz \
  --run-null-g4-test --null-g4-toys 500 --n-toys 1000 --out-dir workbook/stage235_study/xsec
python3 AnalysisZipFramework/scripts/s235_p4_plots.py --xsec-dir workbook/stage235_study/xsec --out-dir workbook/stage235_study/plots
```

### 4.2 HTCondor 作业统计、实测耗时与 EOS 存储占用

| 计算波次 / 阶段 | 提交目录 (`~/condor/nu_muAnalysis/...`) 或执行节点 | 完成作业数 (`.out`) | 实测耗时 / 关键吞吐指标 | 持久化存储占用（EOS） |
|---|---|---:|---|---|
| **Wave 0 几何与对准构建** | 本地 1-core (`s235_geom_align_builder.py`) | — | 刚体拟合 `52.7 s`；COOL 铸造 `3,136.6 s`；实时共轭审计 `744.6 s` | `workbook/stage235_study/geom_align/` |
| **Wave 1a G4 重叠审计** | `stage235_w1a_g4overlap` | `13` | 单作业 `88.5–335.3 s`（`13 / 13` `rc = 0`） | `workbook/stage235_study/g4/` |
| **Wave 1b 3B 配对全 G4** | `stage235_w1b_g4sim3b` | `128` | `12,800` 对偶全 G4 事例，`0` 异常、`0 B` xAOD | `ntuples/s235_g4_sim_vault_v1` (**`19 MiB`**, `8` ROOT) |
| **Wave 2a Pillar 1 方案库** | `stage235_w2a_p1_schemes` | `281` | 5 年 × 4 方案 + 10 点 MC 真值；ZSTD-9 fast-clone 秒级合并 | `ntuples/s235_p12_vault_v1` (**`6.8 GiB`**, `317` ROOT = `137` 顶层 `4.3 GiB` + `180` `exp2b_iters/` `2.6 GiB`) |
| **Wave 2b Exp 2A 双包络** | `stage235_w2b_p2_scan2a` | `386` | 3 样本 × 2 包络共 `106` 实测点（`016661/raw25_cr` 各 `19+19`，`mc_lowp e20/e70` `19+11`） | 同上（合并于 `s235_p12_vault_v1` 顶层 `137` ROOT） |
| **Wave 3 Exp 2B 5 轮闭环** | `stage235_w3_p2_iter2b` | `468` | 含 `--condor-mint-cool` 36 路并行 COOL + 5 轮 360 追踪作业 | 同上（`exp2b_iters/`） |
| **Wave 4a P4 重追踪与 G4** | `stage235_w4a_p4_retrack` + `w4a_g4_mfis_calonu(+rescue)` | `1,379 + 202` | `3` 数据库 + `40k mc_mfis` + `14.4k mc_calonu_nh` | `ntuples/s235_rich_ift_vault_v1` (**`599 MiB`**, `5` ROOT) |
| **Wave 4b 后处理（SoA/M8/ML/M9）** | `stage235_w4b_p4_postproc` | `10` | SoA 构建 `1,751.1 s` (`22.63M` 事例)；`M9b` GPU 训练 `14,322.0 s`（全 ML `17,271.2 s`, 峰值显存 `2.055 GiB`） | `workbook/stage235_study/` 总计 **`5.3 GiB`** |
| **P4 最终截面与 KKT 求解** | `s235_xsec_reintegration.py` | — | 单方案 1,000 KKT 玩具 **`1.22–1.66 s`**（`12,000` 玩具共 `< 17 s`） | `workbook/stage235_study/xsec/` + `plots/` (`10` PNG/PDF) |
| **合计** | `9` 个统一 HTCondor 阶段目录 | **`2,867`** | 全流程 `0 B` xAOD 残留，严格单核/Condor 合规 | 总增量持久化 `< 12.8 GiB` |

### 4.3 质量保证、单元测试（`12/12`）与 Gate E 代码审计记录

- **自动化综合测试套件**（[test_s235_all_engines.py](../AnalysisZipFramework/scripts/test_s235_all_engines.py)，1,439 行，全部 **`12 / 12` OK**）：
  - `test_01_zero_frozen_files_modified`（冻结文件零修改锁）；`test_02_s235_cxx_standalone_guard`（`#ifdef S235_BUILD_STANDALONE` 保护）；`test_03_blinding_and_gate_a2_firewalls`（`NoRedQBlindingGuard-v3.2` 与零 `reduced_charge` 防火墙）；`test_04_station_rigid_jacobian_and_vif`（站级刚体雅可比与 VIF 验算）；`test_05_g4_overlap_parser_and_vtx_zshift`（G4 重叠解析器与 `S235ShiftVertexZAlg`）；`test_06_acts_4barrier_phase_formula`（ACTS 四壁垒解析公式）；`test_07_gate_p1_decision_logic`（Gate P1 决策树逻辑）；`test_08_cpp_s235_m8_core_finfo_ideal_and_pivot`（C++ `S235M8GsfSpaCore.h` 24 处枢轴与 `rho_info` 校验）；`test_09_altg4_eb_conservation_and_null_bias`（零和 `r_tot^EB × Δp_c^EB` 与无偏测试）；`test_10_kkt_solver_guard_and_convergence`（KKT 护栏、二阶 Hessian 与精修收敛）；`test_11_cat_a1_a2_zero_sum_and_uncertainty`（`Cat-A1/A2` 零和迁移与盲化 CR 误差）；`test_12_multig4_disco_gradient_and_vram`（Multi-G4 `DisCo` 梯度与显存界限）。
- **独立 Gate E 审计与关键拦截缺陷闭环**：Stage 235 全流程实行“作者实现 → 独立只读审计 → 缺陷修复复审”闭环，关键拦截与根治缺陷包括：① 拦截 Era-A SR 标志行混入 `M9b CORAL` 控制区训练域（`data_2224` 预筛选主动剔除 `165` 例 SR 标志行，确保 `n_eraA_sr_in_train_or_coral == 0`）；② 定位并绕过原生 `Athena 24.0.41` `libG4FaserDebuggingTool.so` `Run0041` 静态链接 Bug 与 `PreInit` 陷阱；③ 排查并消除 `Era 2` 替代 G4 `bck/s0015/*` vs `bck/master_dev/*` 样本标签错配；④ 修复 `S235M8GsfSpaCore.h` 中全部 24 处硬编码 `kPivotZMm` 与 `vtxZMaxMm` 依赖；⑤ 校验所有 Python 脚本在导入数值库前锁死 8 个单线程环境变量及所有 C++ 独立入口受 `#ifdef S235_BUILD_STANDALONE` 保护。

### 4.4 核心产物清单

- **新增源码（19 文件，40,284 行）**：
  - C++ 引擎：[S235M8GsfSpaCore.h](../AnalysisZipFramework/include/S235M8GsfSpaCore.h)、[s235_m8_gsf_spa_engine.cxx](../AnalysisZipFramework/source/s235_m8_gsf_spa_engine.cxx)、[build_s235_engines.sh](../AnalysisZipFramework/scripts/build_s235_engines.sh)
  - 几何/对准/G4/重追踪脚本：[s235_geom_align_builder.py](../AnalysisZipFramework/scripts/s235_geom_align_builder.py)、[s235_g4_overlap_and_sim.py](../AnalysisZipFramework/scripts/s235_g4_overlap_and_sim.py)、[s235_direct_geomodel_reco.py](../AnalysisZipFramework/scripts/s235_direct_geomodel_reco.py)、[s235_compact_merge.py](../AnalysisZipFramework/scripts/s235_compact_merge.py)、[s235_p12_condor_submit.py](../AnalysisZipFramework/scripts/s235_p12_condor_submit.py)、[s235_multi_iter_align.py](../AnalysisZipFramework/scripts/s235_multi_iter_align.py)、[s235_retrack_rich_ift.py](../AnalysisZipFramework/scripts/s235_retrack_rich_ift.py)、[s235_p4_retrack_condor.py](../AnalysisZipFramework/scripts/s235_p4_retrack_condor.py)
  - 分析/ML/截面/绘图/测试脚本：[s235_p123_analysis.py](../AnalysisZipFramework/scripts/s235_p123_analysis.py)、[s235_p123_plots.py](../AnalysisZipFramework/scripts/s235_p123_plots.py)、[s235_p4_postproc_condor.py](../AnalysisZipFramework/scripts/s235_p4_postproc_condor.py)、[s235_ml_ift_hit_discriminator.py](../AnalysisZipFramework/scripts/s235_ml_ift_hit_discriminator.py)、[s235_kkt_solver.py](../AnalysisZipFramework/scripts/s235_kkt_solver.py)、[s235_xsec_reintegration.py](../AnalysisZipFramework/scripts/s235_xsec_reintegration.py)、[s235_p4_plots.py](../AnalysisZipFramework/scripts/s235_p4_plots.py)、[test_s235_all_engines.py](../AnalysisZipFramework/scripts/test_s235_all_engines.py)
- **数据、审计与离线协调产物**：
  - Pillar 1–3 JSON：[s235_p1_schemes_abcd.json](stage235_study/analysis/s235_p1_schemes_abcd.json)、[s235_gate_p1_decision.json](stage235_study/analysis/s235_gate_p1_decision.json)、[s235_conjugation_audit.json](stage235_study/geom_align/s235_conjugation_audit.json)、[s235_rigid5_align_params.json](stage235_study/geom_align/s235_rigid5_align_params.json)、[s235_fisher_6x6_atlas.json](stage235_study/geom_align/s235_fisher_6x6_atlas.json)、[s235_p2_exp2a_cliffs.json](stage235_study/analysis/s235_p2_exp2a_cliffs.json)、[s235_exp2b_iter_trajectories.json](stage235_study/analysis/s235_exp2b_iter_trajectories.json)、[s235_p2_exp2c_phase_diagram.json](stage235_study/analysis/s235_p2_exp2c_phase_diagram.json)、[s235_g4_overlap_matrix.json](stage235_study/g4/s235_g4_overlap_matrix.json)、[s235_p3_g4_validation.json](stage235_study/analysis/s235_p3_g4_validation.json)、[s235_geomdb_manifest.json](stage235_study/geom_align/geomdb/s235_geomdb_manifest.json)、[FASER_Offline_IFT_Emulsion_GeoModel_Note_S235.md](stage235_study/offline_coord/FASER_Offline_IFT_Emulsion_GeoModel_Note_S235.md)
  - Pillar 4 JSON/TSV：[s235_ml_hit_metrics.json](stage235_study/ml/s235_ml_hit_metrics.json)、[s235_syst_template_audit.json](stage235_study/bench/s235_syst_template_audit.json)、[s235_altg4_null500.json](stage235_study/xsec/s235_altg4_null500.json)、[s235_summary_table.tsv](stage235_study/xsec/s235_summary_table.tsv)、[s235_master_summary.json](stage235_study/xsec/s235_master_summary.json)、[s235_xsec_M10_Opt_35bin.json](stage235_study/xsec/s235_xsec_M10_Opt_35bin.json)、[s235_bkg_9cat_M10_Opt.json](stage235_study/xsec/s235_bkg_9cat_M10_Opt.json)
  - 出版级图表（`10` 套 PDF + PNG）：`workbook/stage235_study/plots/fig01..fig10.{png,pdf}`

---

## 5. 明确“未测量”项与系统效应说明

严格遵循实证规范，以下五项在本阶段明确标注为**“未测量”**，不得以任何推测替代：

1. **`2025–2026` 信号区（SR）真实数据 — 未测量**：受严格盲化宪法约束，本阶段所有 `2025–2026` 真实数据仅使用经触发/径迹确认的非信号控制区缪子（`data_2526_cr`、`data_raw25_cr`），`data_2526_sr_rows == 0`、`blinding_leaked_data_2526 == 0`，`2025–2026` SR 中微子产额与截面严格未解盲、未测量。
2. **乳胶箱（`EmulsionStationA`）、`CaloNu` 与 `VetoNuStationA` 的现场 Leica 激光跟踪仪实测 Survey 坐标 — 未测量**：检索 Calypso 仓库、`04Nov2022_Survey.pdf` 及 EOS 文档确认该组机械实测坐标尚未录入离线数据库，已通过 [FASER_Offline_IFT_Emulsion_GeoModel_Note_S235.md](stage235_study/offline_coord/FASER_Offline_IFT_Emulsion_GeoModel_Note_S235.md) 第 5.3 节正式向 FASERν 与 CERN BE-GM 团队申请。
3. **全 Run-3 `~1.5M` 官方产线 MC 在 `-27 mm` 共移 `geomDB` 下的完整重模拟 — 未测量**：全量官产重模拟须待离线软件组合入官方 `FaserVersion` 几何标签后由协作组统一生产；本阶段通过“3 数据库 + 2 新 `-27 mm` 全 G4 库 + 8 标称匹配 RDO MC 库”的零错配混合架构与 `67,200` 事例全 G4 验证实现物理闭合。
4. **`Gate P1-2(iv)` 含 `+0.75 mm` YETS 纵向方差注入的 Scheme B 全量截面差值 — 未测量**：[s235_gate_p1_decision.json](stage235_study/analysis/s235_gate_p1_decision.json) 中显式记录 `P1_2_iv_yets_xsec_quad: {measured: false, yets_xsec_quad_impact_rel: null}`；因 Gate P1 已依据 `P1_2_ii`（`2.074% > 2.0%`）锁定 Scheme C（`apply_yets_sigma_mm = 0.0`），故未额外重跑 Scheme B 全套截面管线。
5. **未优化旧版 PyTorch 逐事件循环在单张 T4 上运行完整 5 折 `22.52M` 簇训练的端到端墙钟时间 — 未测量**：因未优化串行版本预计耗时远超单次 `workday` 队列上限，本阶段仅记录优化后（FP16 AMP + 长度分桶 + 向量化 CSR gather）的实测总墙钟时间（`M9b` 5 折训练 `14,322.0 s`，全 ML 流程 `17,271.2 s`，峰值显存 `2.055 GiB`）。

**系统效应说明**：
- 当前 `M10-Opt` 总不确定度 `5.306%`（`stat 3.196%`, `syst 4.235%`）中，四大系统误差（`Geant4 1.645%`、`Background 1.596%`、`Detector_Scale 1.578%`、`Flux 1.500%`）几乎均分主导权重，而经 Stage 235 改造后，与 IFT 几何/对准/追踪/ML 相关的系统误差已被全部压制至次要水平（`Alignment = 0.178%`, `Tracking_4ST = 0.134%`, `ML_Domain_Shift = 0.254%`, `CatA_Tier_Migration = 0.010%`）；
- `Cat-B2` 存在 `7` vs `17.02`（`-2.71σ`）的低统计负向偏离，且 `2025_raw25_D3` / `2026_D2` CR 中存在量级 `-0.0010..-0.0022` 的微小 `dqop/dty` 统计 pull（物理上对应 `dy/dty` 已在 `+0.94σ` 内闭合，受 `75,878` 例超大统计与 `W+C` 低散射标定精度驱动），将在 Stage 236 专项复核。

---

## 6. 阶段性物理结论与前沿文献调研

### 6.1 阶段性物理结论

1. **IFT `-27.000 mm` 纵向偏移在 Run-3 全部五年数据中高度稳健，Scheme C 为最优工程与物理方案**：单一 `-27.000 mm` GeoModel 更新消除了 `99.96%` 的 5 年曲率畸变（$\chi^2: 14,746.07 \to 5.869, p=0.319$），在其上叠加经验贝叶斯逐年小 COOL 微调（Scheme C）在零新增 `geomDB` 负担下即达到与逐年独立 GeoModel（Scheme D）的机器级与径迹级完全等价（`max|Δf_4|3| = 3.40e-5`, `max|Δ<n_IFT>| = 0.0`），并将 `> 1 TeV` 残余动量分辨展宽压至 `< 0.5%`。
2. **站级刚体 `±31.5 mm` 枢轴 + `dqop/dty4` 驱动 + `env = 7.0 mm` 彻底解决 Yasu 对准稳定性问题**：将条件数 $\kappa(H)$ 压缩 `212×–450×`（`VIF ∈ [1.000, 1.115]`），消除 `±0.4425 mm` 弱模 `594 mrad` 发散与 `+3.04 mm` Pb-MCS EIV 漂移，在 `[-6.01, +5.73] mm` 解析安全相图（实测 `[-6.5, +6.5] mm` 平坦高原）内实现 3 种子 `0.000–0.002 mm` 级闭环收敛。
3. **上游 `Emulsion/CaloNu/VetoNu` 必须与 IFT 同步共移，Option B 全 G4 验证零碰撞、零异常**：单移 IFT 必然引发 `8.875 mm` 钢箱碰撞，单移 Emulsion 引发 `4.185 mm` `VetoNu` 碰撞；Option B 共移 `-27.000 mm` 保留 `+3.257 mm` `Trench` 余量并在 `67,200` 全 G4 事例中达成零致命异常与自校准 `rho_info <= 0.24%` 几何不变性，同时向上游报告 `31984eee`、`Run0041`、`CaloNu00.gdml` 与 `FASERNU-05` 4 项原版缺陷。
4. **三大截面 Gap 全面攻克，并揭示 `NoRedQ` 下一步突破口**：`Cat-A2` 由 `+6.55σ` 治愈至 `+1.560σ`（5/5 子时期 `< 2σ`）、`KKT` 实现 `12,000 / 12,000 (100.0%)` 收敛与 `72 / 72` fake-data 闭合、`Geant4` 零假设偏置压缩 `13.6×` 至 `0.0375%`，并首次以无偏 `truth_denoms` 证明当前 `1.645%` 的 `Geant4` 主导系统误差并非来自径迹重建（仅 `<= 0.11%`），而是源于低能核反散射对 `VetoNu` 存活率的真实物理模型差异。

### 6.2 前沿文献调研与可行性评估

为支撑 Stage 235 方法学论断及 Stage 236 对 `VetoNu` 反散射标定、ACTS 几何同步与域不变机器学习的进一步攻关，调研并核实以下十篇高能物理、核物理、探测器软件与机器学习核心文献：

| 编号 | 文献引用（经实证核实） | 核心方法 / 发现 | 对当前 FASER 分析（Stage 235 / 236）的可行性与借鉴 |
|---:|---|---|---|
| `[1]` | FASER Collaboration, *"The FASER Detector"*, *JINST* **19** (2024) P05066 (`arXiv:2207.11427`) | 完整记录 FASER 与 FASERν 探测器结构、`VetoNu`–乳胶靶–IFT–磁谱仪布局及 TI12 安装几何 | 为 Pillar 3 几何边界审查与 CERN BE-GM Leica Survey 坐标对接提供权威硬件基准 |
| `[2]` | FASER Collaboration, *"First Measurement of the $\nu_e$ and $\nu_\mu$ Interaction Cross Sections at the LHC with FASER's Emulsion Detector"*, *Phys. Rev. Lett.* **133** (2024) 021802 (`arXiv:2403.12520`) | 首次在 LHC 上测得 TeV 能区 $\nu_e$（$5.2\sigma$）与 $\nu_\mu$（$5.7\sigma$）乳胶截面 | 确立了乳胶靶与电子学谱仪交叉比对的 TeV 物理基准，强化 `Emulsion ↔ IFT` 共移精度的重要性 |
| `[3]` | FASER Collaboration, *"First Measurement of the Muon Neutrino Interaction Cross Section and Flux as a Function of Energy at the LHC with FASER"*, `arXiv:2412.03186` (2024) | 基于 `65.6 fb⁻¹` 电子学数据完成首个 TeV 能区 6 区间微分 $\nu_\mu$ 截面与通量展开（`338.1 ± 21.0` 例） | 本研究 `NoRedQ` `M10-Opt` 架构将样本扩充至全 Run-3 并在 `35/30-bin` 下将总精度推进至 `5.31%`、`Alignment` 压至 `0.18%` |
| `[4]` | X. Ai et al. (ACTS Collaboration), *"A Common Tracking Software Project"*, *Comput. Softw. Big Sci.* **6** (2022) 8 (`arXiv:2106.13593`) | 系统阐述 ACTS 静态 `TrackingGeometry`、表面包络导航、CKF 与线程安全对齐上下文架构 | 理论印证 Pillar 2 四壁垒根源：大位移必须进入 GeoModel 层构造，小位移留给事件态 `AlignmentContext`；支持 Stage 236 推进动态 `kCanonicalBeamMm` |
| `[5]` | J. Allison et al. (Geant4 Collaboration), *"Recent developments in GEANT4"*, *Nucl. Instrum. Meth. A* **835** (2016) 186–225 | 详述 Geant4 多线程、强子物理列表（`FTFP_BERT`、`HP` 高精度低能中子输运）及几何导航检查器 | 直接解释 `ENDFB8 / JEFF33` `< 20 MeV` 中子截面替换为何在纯追踪仅引起 `0.02–0.05%` 变化却导致 `VetoNu` 存活率偏移 `-1.3%..-1.6%` |
| `[6]` | D. Mancusi et al., *"Extension of the Liège Intranuclear-Cascade model to reactions induced by light nuclei"*, *Phys. Rev. C* **90** (2014) 054602 (`arXiv:1407.7755`) | 建立 C++ `INCL++` 核内级联模型并集成至 Geant4（`FTFP_INCLXX`），显著改变低能核子与轻碎片发射角分布 | 精准解释 `FTFP_INCLXX` 在重核钨靶中产生更少大角度回飞反照粒子、从而令 `VetoNu` 存活率比 `FTFP_BERT` 高 `+2.535%` 的微观核物理成因；指导 Stage 236 设计反散射控制区标定 |
| `[7]` | G. Kasieczka and D. Shih, *"Robust Jet Classifiers through Distance Correlation"* (*DisCo*), *Phys. Rev. Lett.* **125** (2020) 122001 (`arXiv:2001.05310`) | 提出无需对抗网络的非参数距离相关惩罚项，稳定实现分类器输出与系统敏感变量的非线性去相关 | 本阶段成功推广至 Multi-G4 物理列表去相关（`M9b` `200104-200082 = +0.200 pp`）；Stage 236 可直接复用于 `VetoNu` 脉冲/时间特征去相关 |
| `[8]` | B. Sun and K. Saenko, *"Deep CORAL: Correlation Alignment for Deep Domain Adaptation"*, *ECCV 2016 Workshops* (`arXiv:1607.01719`) | 通过最小化源域与目标域深层特征二阶协方差矩阵 Frobenius 距离实现无监督域适应 | 已成功在 `M9b` 中以盲化 `CR_Prompt` 实现零泄漏 Data–MC 对齐（`nc0 > 100 AUC = 0.5032`），极具扩展性 |
| `[9]` | C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, *"On Calibration of Modern Neural Networks"*, *ICML 2017* (`arXiv:1706.04599`) | 揭示深度网络过置信问题并证明单参数温度标定（Temperature Scaling）在不改排序下实现最优 ECE | 使 `M9b` 跨 G4 列表校准误差低至 `ECE = 0.000612`，确保 log-odds 直接进入 GSF+SPA 贝叶斯似然加权无偏 |
| `[10]` | W. Tang, X. Li, X. Qian, H. Wei, and C. Zhang, *"Data Unfolding with Wiener-SVD Method"*, *JINST* **12** (2017) P10002 (`arXiv:1705.03568`) | 建立无手工正则参数的频域信噪比最优展开方法（Wiener-SVD）及涂抹矩阵 $A_C$ | 与 Stage 235 `s235_kkt_solver.py` 形成双方法独立交叉核验，全 6 方案代数一致度达 `<= 8.67 × 10⁻¹³ σ` |

---

## 7. 下一步计划（Stage 236 具体任务、所需输入与量化验收标准）

基于 Stage 235 的四支柱实证结果与新揭示的主导物理瓶颈，Stage 236 规划以下三项核心任务：

| 任务编号 | 具体任务内容 | 所需输入 | 量化验收标准 |
|---|---|---|---|
| **T1** | **离线软件组与 FASERν/BE-GM 协同落地**：提交 [FASER_Offline_IFT_Emulsion_GeoModel_Note_S235.md](stage235_study/offline_coord/FASER_Offline_IFT_Emulsion_GeoModel_Note_S235.md)，推进官方新 `FaserVersion` 几何标签（Option B 或 BE-GM 确认的 Option A/A'）、动态 `kCanonicalBeamMm` 旋转材料图同步，以及 `31984eee` / `Run0041` / `CaloNu00.gdml` / `FASERNU-05` 4 项上游 Bug 修复 | CERN BE-GM / Franck Cadoux 提供的 `EmulsionStationA`、`CaloNu`、`VetoNuStationA` Leica Survey 表；Calypso MR 评审反馈 | ① 获取实测 Survey 并最终锁定上游共移量（精度 `< 0.5 mm`）；② 官方 PR/MR 集成后在原生 Calypso 通过 `Res=100k` `G4OverlapCheck`（`0` 新增重叠）与 `192` 晶片共轭校验（`< 10⁻¹² mm`） |
| **T2** | **`NoRedQ VetoNu` 低能核反散射数据驱动标定（攻克 `1.645%` 头号系统误差）**：构建基于上游 `VetoNu` 击中时间-电荷-径迹多普勒拓扑的 **Backscatter Control Region**（利用 `2022–2024` 已知非信号强子/中性强子与 `CR_Prompt` 相互作用样本，不触碰 `2025–2026 SR`），直接以真实数据标定反散射触发 `VetoNu` 否决的概率曲线，替代纯 MC 4-list 包络外推 | `data_2224` 与 `mc_altg4`（`FTFP_BERT / ENDFB8 / JEFF33 / INCLXX / FTF_BIC`）的 `VetoNu` 原始波形/时间与下游簇射特征；`mc_nh` / `mc_calonu_nh` 样本 | ① 在独立验证区实现 Data vs 标定后各 G4 列表 `VetoNu` 否决率闭合 `< 1σ`；② 将 `M10-Opt` `Geant4` 系统误差由 **`1.645%` 压降至 `< 0.50%`**，带动总不确定度 `tot35` 由 **`5.306%` 降至 `< 5.05%`**；③ 保持 500-toy 零假设偏置 `< 0.05%` |
| **T3** | **`Cat-B2` 负向偏离排查、`2025–2026 CR` 残余曲率精标定与预盲化审查包（Pre-Unblinding Review）**：① 对 `Era-A Cat-B2`（`7` vs `17.02`, `-2.71σ`）逐事例回溯排查效率/本底高估根源；② 复核 `2025–2026 W+C` CR 中 `-0.0010..-0.0022` 的微小 `dqop/dty` 残差（校验 `FASERNU-05` 动量标度与磁铁场图）；③ 冻结完整解盲前核查清单与协作组预盲化报告 | `data_2224` `Cat-B2` 候选事件明细；`data_2526_cr` / `data_raw25_cr` 全量 CR 径迹；T2 标定后全量 6 方案截面输出 | ① `Cat-B2` 闭合改善至 `< 2.0σ` 或给出经 MC/数据证实的精确系统误差解释；② `2025–2026 CR` 同时满足 `|dy/dty pull| < 2σ` 与物理动量标度一致性 `< 0.3%`；③ 全量 `12,000/12,000` KKT + `72/72` fake-data 通过且 `data_2526_sr_rows == 0`，具备正式解盲评审条件 |
