# Stage 230 阶段报告：2022–24 实测 `[100, 105) mm` 107 例事件法医诊断、3D Halbach 磁轭场 `v2_ext260` 与 `(E, r, φ)` 三维通量统一建模及动态径向边界 `R(p_z, θ, φ)` 六门限安全裁决

- **日期**：2026-12-20
- **阶段编号**：Stage 230
- **当前锁定基线**：`B0_R100`（`3ST`，`r_max < 100 mm`，`r_ift < 95 mm`，`r_vn < 120 mm`，`θ < 25 mrad`，`p_z > 100 GeV`，严格质量与下游闪烁体 MIP 选择，`q_red < 30 pC`）
- **盲化合规**：`2025–26` 信号区（SR）全程严格盲化（`blinding_leaked_data_2526 == 0`），解盲实测数据严格限定于 `2022–24`（`run <= 17230, run != 8248`，实测最大 run 号 `17147`）。

---

## 1. 阶段目标

在 Stage 229 发现 `2022–24` 解盲数据在 `[100, 105) mm` 径向壳层出现 `107` 例候选事件（相对预期 `S + B ≈ 43.7` 显著超额且呈水平偶极平面富集）后，Stage 230 围绕 **`r_max < 100 mm` 基线（`B0_R100`）** 设立三大物理与工程目标，以彻底查明 `[100, 105) mm` 超额的物理与重建根因，并回答“在固定其余所有选择条件的前提下，是否可以通过物理建模或动态径向边界安全释放部分外环信号统计量”这一核心问题：

1. **P0（107 例实测事件法医诊断与真实数据 `4ST-KF + GeoRotation` 重建验证）**：对 `2022–24` 解盲数据中 `red30` 选择下的 `107` 例 `[100, 105) mm` 事件、对照壳层 `48` 例 `[95, 100) mm` 事件及核心控制样本 `50` 例 `[0, 95) mm` 事件（共计 `205` 例），直接回溯原始 PHYS 与 xAOD 文件，执行逐事件站点/方位角/径迹品质/簇射法医解剖与四类假设分解（`H1–H4`）；首次在真实 FASER xAOD 数据上完整重跑 `4ST-KF + GeoRotation`（`4r16`）重建，测量 7 态互斥迁移矩阵（`M1–M7`），并基于实测 `5×5` 协方差矩阵与精确 RK4 传输雅可比建立单径迹径向不确定度模型 `σ_r(p_z, θ, χ²/ndf, ndof, inSt0)`。
2. **P1（`(E, r, φ)` 三维通量与 3D Halbach 磁轭场 `v2_ext260` 统一建模及 `360k` 稠密 MFIS）**：
   - **P1a**：在严格排除 VR/SR 与 `2025–26` SR 的 `W1` 样本上，构建以 FLUKA/Stage 227 为锚定先验的 `(E, r, φ)` 芯区残差三维通量模型（8 节点 `log E` × 5 节点 `r` B 样条 + 原点正则 `m=1, 2` 傅里叶谐波），采用对偶（antithetic）高地多重散射（MCS）与 2 副本交叉拟合拉丁超立方（LHS）消除曝光噪声泄漏。
   - **P1b**：将官方磁场表 `FaserFieldTable_v2.root`（`±200 mm` 截断）通过 3D 亥姆霍兹/谐波外推平滑扩展至 `±260 mm` 完整 Halbach 磁轭回流区（`FaserFieldTable_v2_ext260.root`），经 Athena 探针与 8 象限精确节点验证后，在 HTCondor 产出 `360,000` 例 3D 磁轭 Geant4/Athena MFIS 引导样本，并在本地 Tesla T4 上以严格 IEEE-754 FP64（关闭 FMAD/fast-math）运行 `400k × 2` GPU 射线追踪与 2 折 RB-CV（Rao-Blackwellized Control Variate）估计，检验盲区 `VR1`/`VR2` 闭合及 `v2_ext260` 相对 `v2` 截断的精确差异。
3. **P2（固定其余选择条件下的动态径向边界优化与六门限 `SAFE-OPEN` 裁决）**：保持 `r_ift < 95 mm`（并检验 `r_ift < 100 mm` 敏感性）、`r_vn < 120 mm`、`θ < 25 mrad`、`p_z > 100 GeV` 等其余全部选择固定，在 30-bin Woodbury 截面不确定度引擎下，对 `B0_R100`、`Ref_R95`、`Ref_R105` 以及 4 类动态径向边界族（`B1_Rpz_th`、`B2_Rpz_th_phi`、`B3_r_plus_ksig`、`B4_combined`）在 `3ST` 与 `4ST-KF` 下执行严格 2 折 `event_id % 2` 折外交叉验证（OOF CV），并在冻结所有 MC 参数后以六项独立安全门限（`G1–G6`）对 `[100, 105) mm` 给出最终 `SAFE-OPEN` / `CONDITIONAL` / `KEEP_R100` 裁决。

---

## 2. 工作内容与审计闭环

### 2.1 新增脚本与仓库变更

Stage 230 严格遵循“零冻结文件修改”原则，仅新增 3 个独立 Python 脚本并在 `.gitignore` 尾部追加 11 行 Stage 230 大文件忽略规则（`+11/-0`，确保零 `.root/.npz/.ubj/.parquet/.pt/.bin` 进入 Git 追踪），所有既有冻结代码与配置字节级未动。

| 文件路径（相对 `workbook/`） | 行数（LOC） | 字节数（Bytes） | 职责摘要 |
|---|---:|---:|---|
| [submit_s230_condor.py](../AnalysisZipFramework/scripts/submit_s230_condor.py) | 4,019 | 202,944 | `v2_ext260` 3D 磁场构建与 Athena 探针验证；`forensic_scan`、`xaod_retrack`、`mfis_3dyoke` 三模式 HTCondor 提交、Canary 门禁、合并审计与 EOS 临时目录自动清理 |
| [s230_p0_forensics_and_flux3d.py](../AnalysisZipFramework/scripts/s230_p0_forensics_and_flux3d.py) | 2,310 | 137,459 | 双环境隔离 `extract`；P0 205 例事件法医解剖、`4r16` 7 态迁移矩阵、`5×5` RK4 `σ_r` 协方差传输与标定（`fig01–fig04`）；P1a FLUKA 锚定 3D `(E, r, φ)` 通量拟合与三项物理门禁 |
| [s230_p1_mfis3d_and_p2_dynamic_r.py](../AnalysisZipFramework/scripts/s230_p1_mfis3d_and_p2_dynamic_r.py) | 2,936 | 187,743 | P1b IEEE-754 FP64 CUDA/CPU 双镜像 3D 磁轭 RK4 追踪、8 象限与 GPU/CPU 一致性门禁、盲区 `VR1`/`VR2` 闭合、`360k` 2 折 RB-CV MFIS（`fig05–fig08`）；P2 30-bin Woodbury、OOF CV、局部 GMM `B_fake` 与 `G1–G6` 裁决（`fig09–fig12`） |
| [.gitignore](../.gitignore) | +11 / -0 | — | 忽略 Stage 230 临时目录与二进制大文件，白名单保留 `workbook/stage230_study/**/*.png` |
| **合计（3 个新增脚本）** | **9,265** | **528,146** | 全流程无 `import ROOT`（WP2/WP3）、懒加载 `uproot`/`cupy`/`matplotlib`、零 `.pyc` |

### 2.2 生产前独立只读审计闭环（WP1 R1–R4 / WP2 R1–R5 / WP3 R1–R2）

为杜绝大批量 HTCondor/GPU 计算中出现静默物理偏差或数值错误，Stage 230 对每个工作包均执行了独立的只读代码与物理审计，并在正式生产前拦截并修复了全部关键缺陷：

- **WP1（[submit_s230_condor.py](../AnalysisZipFramework/scripts/submit_s230_condor.py)，R1–R4 迭代闭环）**：
  1. **亥姆霍兹外推 `L_h / L_{2h}` 网格步长不匹配修复**：R1/R2 审计发现 3D 磁轭外推差分算子在粗细步长耦合处存在 `L_h / L_{2h}` 尺度失配，修复后 `v2_ext260` 内部 `|x|,|y| <= 200 mm` 达到严格 0 bit 偏差，接缝 `p99 = 0.0352 T`，`RMS(∇·B·dx) = 0.002826 T`。
  2. **真实数据 xAOD `EventInfoAux.` 分支访问修复**：修正真实数据 xAOD 与 MC 中 `EventInfoAux.` 元数据键名差异，保障 `forensic_scan` `205/205` 例 100% 精准定位。
  3. **`RotatedMaterialMap` 绝对路径与 `AddressRemapping` 崩溃修复**：真实数据 `xaod_retrack` Canary 暴露了 Calypso `RotatedMaterialMap.py` 相对路径解析失败及 `AddressRemappingCfg` 在重放原容器时的 StoreGate 键冲突；通过显式解析绝对材料映射路径并改用 `--retrack-distinct-sg-keys`（独立 StoreGate 输出键），成功实现 `205/205` 例真实数据全量无错重追踪（`used_distinct_sg = 205/205`），且保留的 `Orig_3ST` 与 PHYS 基准达到 `max|Δp_z0| = 0.0 GeV`、`max|Δr_max| = 0.0 mm`（WP2 匹配精度 `1.42×10⁻¹⁴ mm`）。
- **WP2（[s230_p0_forensics_and_flux3d.py](../AnalysisZipFramework/scripts/s230_p0_forensics_and_flux3d.py)，R1–R5 迭代闭环）**：
  1. **`BSpline.basis_element` 边界截断与 Period5 时代映射修复（R1–R2）**：采用规范的 `BSpline.basis_element` 构造平滑基并修正 2025/2026（Period5）时代映射及 `data_vault` `r < 100 mm` 核心无缝拼接。
  2. **外环效率反卷积尖峰根除（R3–R4）**：WP3 首轮 `VR1` 盲测（`11×–21×` 过估，对比冻结 `s227` 通量下同一批 `ext260` 射线即达 `1.26×`）反推出旧版 `_build_flux3d_efficiency_cube` 用低至 `0.02` 的薄透镜几何接收度反除计数的非物理 `6×` 径向尖峰与角分布宽度坍缩。R4 将 P1a 彻底重构为 **FLUKA/`s227` 锚定的芯区残差三维模型**（`model_mode = s227_anchored_core_residual_3d`），采用无晶圆接缝偏差的 `ltge1_all / all` 效率及 `r_anchor = 90 mm` 外推阻尼（`L_damp = 120 mm`），一举将 `s230/s227(r=150, E=100)` 从 `47.5` 修正至 `0.47–1.38`，`horiz/vert` 从 `8.1` 修正至 `0.94–1.00`。
  3. **单次 MCS 噪声泄漏与 OOF 交叉拟合修复（R4→R5）**：R4 审计发现单次 MCS 抽样（`k_mcs = 1`）在 `exp_det_rate_3d` 中引入 `5.8%` 单元 MC 噪声，压过 `2025` `data_vetogm` `0.35%` 泊松误差并导致两折共享 MC 噪声而令 OOF 惩罚崩溃至下界 `(0.5, 0.5, 2.0)`。R5 改为 **2 组独立 5D LHS 半副本（`2 × 512 = 1,024` 射线/单元）+ `k_anti = 8`（4 对 `±z`）对偶相关 Highland MCS + 环均匀准泊松 MC 方差项 + 两折交叉拟合曝光（`exp_f0` 用副本 A，`exp_f1` 用副本 B）**，将曝光 MC 中位精度压至 `0.91–1.03%`，并在合成各向同性检验上 100% 复现零噪声最优正则 `(10.0, 25.0, 80.0)`。
- **WP3（[s230_p1_mfis3d_and_p2_dynamic_r.py](../AnalysisZipFramework/scripts/s230_p1_mfis3d_and_p2_dynamic_r.py)，R1–R2 迭代闭环）**：
  1. **IEEE-754 FP64 CUDA/CPU 同步与 `K_RB = 16` 分组方差**：通过 `_assert_cuda_constants_synced` 强制校验 CUDA 与 CPU 常量/步长调度一致，采用 `K_RB = 16` 分组 Rao-Blackwellized 方差估计并保证 `y2g` 与配对 `lf_g` 经过完全一致的拒绝与门限变换（彻底杜绝 Stage 229 类偏差）。
  2. **`G5` 条件方位弧检验与 `G6` `S+B` `4ST` 存活率校验**：将 `G5` 升级为相对候选边界允许方位弧期望值 `⟨cos 2φ⟩_arc` 的条件检验（`z_cos2phi_conditional_arc`），将 `G6` 升级为区分 `reco4`（`96/107 = 89.72%`）与 `4ST` SR 候选存活（`43/107 = 40.19%`）的对照审计，确保六项门限统计口径自洽。

---

## 3. 详细数据

### 3.1 输入数据集、盲化验证与计算资源统计

#### 表 1：HTCondor 分布式批处理作业汇总（共 `1,007` 个生产作业 + `5` 个 Canary 作业）

| 批次 / 模式 | 所属阶段 | Schedd 与 Cluster ID | 完成作业数 | 合并输入规模 / 产出摘要 | 累计 CPU 时（h） | 单作业最大墙钟（s） | 盲化泄漏 (`blinding_leaked`) |
|---|---|---|---:|---|---:|---:|---:|
| `s227_reuse/vault` | WP0 | `bigbird11: 21973809` | 34 | `data_vault` 62,044,570 事例 + `fluka_v6` 424,330 + `genie_v7` 4,435,246 + `cosmic_vault` 0 | 0.91 | 678.0 | 0 |
| `s227_reuse/mc_muon_nh` | WP0 | `bigbird11: 21973810` | 16 | `fluka_210007` 39,247 + `mc_muon_eos` 4,208,089 + `mc_nh_eos` 230,894 | 0.13 | 162.0 | 0 |
| `s227_reuse/mc_genie_down` | WP0 | `bigbird11: 21973811` | 32 | `genie_down100` 3,000 文件 / 2,626,809 保存事例 | 0.20 | 87.0 | 0 |
| `s227_reuse/data_vetogm` | WP0 | `bigbird11: 21973812` | 43 | `data_vetogm` 425/427 非空文件 / 145,513,021 保存事例 | 4.08 | 627.0 | 0 |
| `s227_reuse/data_wide` | WP0 | `bigbird11: 21973813` | 30 | `data_wide` 143/146 非空文件 / 25,406,639 保存事例 | 1.04 | 430.0 | 0 |
| `s228_reuse/mc_phys_s228` | WP0 | `bigbird25: 14060297` | 71 | 1,350/1,356 非空文件 / 119,835,696 事例（`t_mc_fake` 13,123,300 行） | 0.50 | 113.0 | 0 |
| `s228_reuse/data2224_unblind` | WP0 | `bigbird25: 14060298` | 538 | 4,211/4,261 非空文件 / 2,536,742,125 读入事例（`run > 17230` 见 0 例） | 11.99 | 555.0 | 0 |
| `mfis_3dyoke/full` | WP1 | `bigbird10: 13408445`, `bigbird11: 21981702`, `bigbird12: 16362545`, `bigbird13: 15581733` | 180 | 360,000 例 3D 磁轭引导样本（`ext260_verified=true`, `n_lead_3st=61,701`, `n_lead_4st=64,844`, `n_cov=1,000`） | 26.05（内部 25.42） | 3,357.0（内部 3,268.7） | 0（纯 MC） |
| `forensic_scan/full` | WP1 | `bigbird13: 15581742` | 20 | 205/205 例法医全量提取（`[0,95)=50`, `[95,100)=48`, `[100,105)=107`, `max_run=17147`） | 3.99 | 1,587.0（内部 1,235.6） | 0 |
| `xaod_retrack/full` | WP1 | `bigbird13: 15581857` | 43 | 205/205 例真实数据 `4r16` 重追踪（`n_4st_pop=193`, `cov_pd_orig=205/205`, `cov_pd_4r16=194/194`） | 5.94（内部 5.89） | 1,032.0（内部 1,015.7） | 0 |
| **生产批次小计** | **WP0+WP1** | **6 台 Schedd** | **1,007** | **零失败、零残留 EOS 临时文件（`EOS tmp = 0 B`）** | **54.83** | **3,357.0** | **0** |
| *Canary 验证*（`mfis` + `retrack`） | WP1 | `bigbird11: 21973820` (2), `bigbird13: 15581856` (3) | 5 | `mfis` 400 例（`cpu=0.17 h`, `wall=774.8 s`）+ `retrack` 3 时代 3 例（`cpu=0.12 h`, `wall=280.9 s`） | 0.30 | 833.0 | 0 |

#### 表 2：本地单核（CPU `1-core`）及 Tesla T4（FP64）执行性能、内存与精度门禁验证

| 执行阶段 | 软件环境 | 内部耗时（s） | `/usr/bin/time -v` 墙钟 | 峰值 RSS | `Swaps` | `Exit` | 关键数值/合规门禁 |
|---|---|---:|---|---:|---:|---:|---|
| `v2_ext260` 构建 + Athena 探针 | Env C (Calypso) | 14.72 | — | — | 0 | 0 | `max_diff_inner = 0`（short），Athena 6 探针全 PASS |
| WP2 `--stage extract` | Env A (`LCG_109`) | 11.59 | `0:18.80` | 392.9 MiB (`402,320 KB`) | 0 | 0 | `s230_wp2_staged.npz` (`28.37 MB`)，6 项输入标志全 1 |
| WP2 `--stage p1a_flux` (R5) | Env B (`LCG_109_cuda`) | 535.58 | `8:57.81` | 31.39 GiB (`32,910,560 KB`) | 0 | 0 | `blinding_leaked_data_2526 = 0`，`vr_sr_rows_touched = 0`，3/3 物理门禁 PASS |
| WP2 `--stage p0` | Env B (`LCG_109_cuda`) | 25.58 | `0:28.13` | 386.8 MiB (`396,108 KB`) | 0 | 0 | `max_run = 17147 <= 17230`，RK4 雅可比相对差 `8.13×10⁻⁷` |
| WP3 `--stage extract` | Env A (`LCG_109`) | 8.30 | `0:19.96` | 956.8 MiB (`979,764 KB`) | 0 | 0 | `s230_wp3_staged.npz` (`90.8 MB`)，`pilot=360,000`，`forensic=205`，`retrack=205` |
| WP3 `--stage p1b_mfis --device cuda_strict` | Env B + Tesla T4 | 677.36 | `11:20.59` | 18.86 GiB (`19,775,580 KB`) | 0 | 0 | **8-octant 误差 `0.00 T`**；**GPU/CPU FP64 一致性 `7.98×10⁻¹⁷`**（`0.462 s` vs `15.622 s`，`33.8×`；首轮诊断 `0.420 s` vs `18.867 s`，`44.9×`）；`strata_hash = 018d47ef39a40edc`；`log_q` 最大差 `7.11×10⁻¹⁵` |
| WP3 `--stage p2_dynr` | Env B (`LCG_109_cuda`) | 2,230.88 | `37:16.58` | 58.97 GiB (`61,837,000 KB`) | 0 | 0 | `blinding_leaked_data_2526 = 0`，Anchor 闭合 `4.7553%` vs `4.7554%` |

---

### 3.2 P0 详细数据：107 例实测事件法医解剖、`4r16` 真实数据重追踪与 `5×5` RK4 `σ_r` 标定

#### 3.2.1 `[100, 105) mm` vs `[95, 100) mm` vs `[0, 95) mm` 确凿法医对比

数据源：[p0_data107_forensics/summary.json](stage230_study/p0_data107_forensics/summary.json)、[forensic_107_events.tsv](stage230_study/p0_data107_forensics/forensic_107_events.tsv)（`205` 例全部满足 `red30` 与 `|dist_coll| = 0`，其中 `[100, 105)` `n_raw30 = 106`、`n_red30 = 107`）。

| 诊断可观测量 | `[0, 95) mm` 控制样本 (`N = 50`) | `[95, 100) mm` 壳层对照 (`N = 48`) | `[100, 105) mm` 超额壳层 (`N = 107`) | 物理判据解读 |
|---|---:|---:|---:|---|
| 水平偶极平面占比 `horiz_frac`（`cos 2φ >= 0` 即水平象限） | `42.0%` (`21/50`, `p = 0.322`) | `54.2%` (`26/48`, `p = 0.665`) | **`75.7%` (`81/107`, `p = 9.37×10⁻⁸`)** | 强烈聚集于水平弯曲/磁轭切向平面 |
| 一阶偶极谐波 `c1 = ⟨cos φ⟩` (`Z`, Rayleigh `p1`) | `+0.149` (`+1.49σ`, `p = 0.200`) | `+0.168` (`+1.65σ`, `p = 0.251`) | **`+0.542` (`+7.93σ`, `p = 4.03×10⁻¹⁵`)** | 极端 `+x` 水平偏置 |
| 二阶四极谐波 `c2 = ⟨cos 2φ⟩` (`Z`, Rayleigh `p2`) | `-0.095` (`-0.95σ`, `p = 0.588`) | `+0.103` (`+1.01σ`, `p = 0.600`) | **`+0.409` (`+5.99σ`, `p = 7.66×10⁻⁹`)** | 约 `6σ` 水平双叶特征，与中微子各向同性不符 |
| 径迹 `χ²/ndf` 中位数（`p90`） | `0.964` (`1.539`) | `1.007` (`3.562`) | **`5.006` (`12.952`)** | `[100, 105)` 径迹拟合质量系统性崩坏 |
| 动量前后一致度 `\|(p1 - p0)/p0\|` IQR | **`0.00364%`** (`3.64×10⁻⁵`) | **`0.01225%`** (`1.23×10⁻⁴`) | **`9.861%`** (`9.86×10⁻²`) | 恶化约 **800–2,700 倍**，典型弯折/伪组合径迹特征 |
| `r_max` 所在站点分布 `S0 / S1 / S2 / S3` | `0 / 16 / 0 / 34` | `0 / 4 / 0 / 44` | **`0 / 37 / 16 / 54`** | **`S2` 出现 `16/107` 异常峰值**（对照组为 `0`），对应强曲率折线/误拼径迹 |
| 下游 `V1` 命中率 `v1_hit_frac` | `100.0%` | `87.5%` | **`54.2%`** | 近半数缺乏上游 `V1` 一致信号 |
| 入口簇数 `n_clusters0 >= 6` 占比 | `90.0%` | `81.25%` | **`41.1%`** | 缺乏高多重度钨靶深非弹顶点簇射 |
| 电荷比 `q+ / q-` (`n_q+ / n_q-`, 二项 `p`) | `0.316` (`12/38`, `p = 3.06×10⁻⁴`) | `0.333` (`12/36`, `p = 7.17×10⁻⁴`) | `0.574` (`39/68`, `p = 6.52×10⁻³`) | 正负电荷比显著偏离 `ν_μ / ν̄_μ` CC 预期 |
| 时代产率恒定性检验 `χ²` (`p`) | `2.83` (`p = 0.419`) | `12.98` (`p = 4.68×10⁻³`) | `11.23` (`p = 0.0106`) | `2022` (`0.870/fb`) 与 `2024_noCaloNu` (`0.759/fb`) 显著高于 `2023` (`0.348/fb`) |
| **四类法医假设分解** `H1 (W 顶点 ν)` / `H2 (Pb 墙 ν)` / `H3 (擦边晕 μ)` / `H4 (组合簇射假径迹)` | `45 (90.0%)` / `0 (0.0%)` / `3 (6.0%)` / `2 (4.0%)` | `37 (77.1%)` / `4 (8.3%)` / `2 (4.2%)` / `5 (10.4%)` | **`40 (37.4%)` / `7 (6.5%)` / `21 (19.6%)` / `39 (36.4%)`** | 非信号背景（`H3 + H4 = 60/107 = 56.1%`）与真信号（`H1 + H2 = 47/107 = 43.9%`）精准匹配 `43.7` 预期 |

#### 3.2.2 真实数据 `4ST-KF + GeoRotation`（`4r16`）7 态互斥迁移矩阵

数据源：[retrack_4st_migration.tsv](stage230_study/p0_data107_forensics/retrack_4st_migration.tsv) 与 [p0_data107_forensics/summary.json](stage230_study/p0_data107_forensics/summary.json)。首先，内嵌保留的 `Orig_3ST` 与原始 PHYS 的一致性验证达到 `n_matched = 205/205`、`max|Δp_z0| = 0.0 GeV`、`max|Δr_max| = 1.42×10⁻¹⁴ mm`、`cov_pd_orig = 100.0%`（`205/205`），证明重追踪流程零输入漂移；`4r16` 重建率为 `193/205`（`94.15%`），有效协方差正定率 `194/194 = 100.0%`（相对全部 205 例为 `94.63%`）。

| 互斥迁移态（4r16 重建后去向） | `[0, 95) mm` (`N = 50`) | `[95, 100) mm` (`N = 48`) | `[100, 105) mm` (`N = 107`) |
|---|---:|---:|---:|
| `M1_rmax_lt_100`（回迁至 `r_max < 100 mm` 且满足 `p_z > 100 GeV`） | **`50 (100.0%)`**（`48` 在 `<95`, `2` 在 `[95,100)`） | **`41 (85.4%)`**（`1` 在 `<95`, `40` 在 `[95,100)`） | `2 (1.9%)`（均在 `[95,100)`） |
| `M2_rmax_ge_105`（外移至 `r_max >= 105 mm`） | `0 (0.0%)` | `0 (0.0%)` | `3 (2.8%)` |
| `M3_pz0_le_100`（重建动量坍塌至 `p_z <= 100 GeV`） | `0 (0.0%)` | `5 (10.4%)` | **`44 (41.1%)`** |
| `M4_fail_shell_guard`（留存 `[100,105)` 但未过 `4r16` 壳层门卫） | `0 (0.0%)` | `0 (0.0%)` | **`11 (10.3%)`** |
| `M5_fail_base_qual`（无领衔径迹或未过基础品质选择） | `0 (0.0%)` | `2 (4.2%)` | **`16 (15.0%)`** |
| `M6_stay_100_105_qflip`（留存 `[100,105)` 且电荷翻转） | `0 (0.0%)` | `0 (0.0%)` | `0 (0.0%)` |
| `M7_survive_100_105_sameq`（过壳层门卫、同号留存 `[100,105)`） | `0 (0.0%)` | `0 (0.0%)` | **`31 (29.0%)`** |
| **总和校验（%）** | **100.0%** | **100.0%** | **100.0%** |

核心物理发现：**在核心区 `[0, 95) mm`，`4r16` 实现 `50/50 = 100.0%` 零损失保持（中位 `p_z0: 589.6 → 567.8 GeV`）；而在 `[100, 105) mm` 超额壳层，`107` 例在 `4r16` 下中位 `p_z0` 由 `273.5 GeV` 骤降至 `90.3 GeV`，`44` 例（`41.1%`）直接坍塌至 `p_z <= 100 GeV`（`M3`），`16` 例（`15.0%`）失去有效径迹或未过基础品质（`M5`）！** 壳层门卫前保留 `44` 例（`M1+M4+M7`，其中 `42` 例留在 `[100, 105)`），在 WP3 完整 `4ST` SR 候选选择下为 **`43` 例**，与该壳层 `2022–24` 预期总事例数 `43.72`（`S = 33.40`, `B_fake = 8.57`, `B_nu = 1.75`）完全闭合（**`pull_SB = -0.095σ`**），且留存 43 例的水平方位角不对称完全消失（**`⟨cos 2φ⟩ = +0.0172`，`z_cos2phi = +0.160σ`**）；再经 Stage 229 `4r16` 壳层门卫（`inSt0`, `n_s0_sides >= 4`, `χ²/ndf < 4.0`, `|Δθ_y| < 8 mrad`）过滤 `11` 例（`M4`）后，剩余 `M7 = 31` 例（`M1 + M7 = 33` 例），与纯中微子信号预期 `S = 33.8` 高度吻合（相对 `S + B = 43.2` 的 pull 为 `-1.55σ`）。

#### 3.2.3 精确 `5×5` RK4 协方差传输与 `σ_r` 标定

数据源：[sigma_r_calibration.tsv](stage230_study/p0_data107_forensics/sigma_r_calibration.tsv) 与 [p0_data107_forensics/summary.json](stage230_study/p0_data107_forensics/summary.json)。在 `v2_ext260` 磁场中逐径迹传输 `5×5` xAOD 协方差矩阵至各站点并求取最大半径处径向不确定度 `σ_r(z_max)`，RK4 传输雅可比与中心有限差分的最大相对偏差仅 **`8.13×10⁻⁷`**（验证通过），协方差正定率 `100%`（`205/205` `Orig_3ST` 与 `193/193` 有效 `4r16`）。

- **实测 xAOD `σ_r(z_max)` 分布**：`Orig_3ST` 中位数 **`0.3656 mm`**（`p90 = 0.4643 mm`，`N = 205`）；`4r16` 中位数 **`0.3422 mm`**（`p90 = 0.4182 mm`，`N = 193`）。
- **参数化模型与 MC 闭合**：采用 `σ_r = s_st0 · sqrt(0.25² + (18.0/p_z)² + (0.012·θ_mrad)²) · sqrt(max(1, χ²/ndf)) · (14 / ndof)`，在 MC `3ST` 样本（`N_fit = 24,500`）上标定得 `s_st0_in = 0.6383`、`s_st0_out = 0.7509`，独立验证集 pull IQR 达到 **`1.0012`**（中位数 `0.5762`）；在真实数据 xAOD 拟合模式下，`xaod_orig3st` 标定为 `s_st0_in = 0.425`、`s_st0_out = 0.500`，`xaod_4r16` 标定为 `s_st0_in = 0.4655`、`s_st0_out = 0.7636`。同时，在 1,000 例 `s230_mc04_cov_subset` 低能 MC 上，`xaod_3st` pull IQR 为 `2.060`（`n_spd = 210`），`xaod_4st` pull IQR 为 `4.383`（`n_spd = 227`），真实数据 MC 预测与 xAOD 中位比值为 `1.575`（`Orig_3ST`）与 `1.762`（`4r16`），说明高能实测径迹的实际径向分辨率略优于保守低能参数化模型。

![P0 107例空间分布与站点方位角法医诊断](stage230_study/p0_data107_forensics/fig01_p0_107_xy_phi_stations.png)

![P0 四类物理假设分解与各时代产率](stage230_study/p0_data107_forensics/fig02_p0_107_taxonomy_eras.png)

![P0 真实数据 4r16 7态迁移矩阵与壳层闭合](stage230_study/p0_data107_forensics/fig03_p0_4r16_migration_matrix.png)

![P0 5x5 RK4 协方差传输与 sigma_r 标定闭合](stage230_study/p0_data107_forensics/fig04_p0_sigma_r_closure.png)

---

### 3.3 P1 详细数据：`v2_ext260` 3D 磁轭场、FLUKA 锚定 3D `(E, r, φ)` 通量、盲区 `VR1`/`VR2` 闭合与 `360k` 2 折 RB-CV MFIS

#### 3.3.1 `v2_ext260` 3D Halbach 磁轭场构建与 Athena 探针门禁

数据源：缓存清理前采集的 `v2_ext260_audit.json` 与持久化 [p1_flux3d_yoke/summary.json](stage230_study/p1_flux3d_yoke/summary.json)（其中持久化 `summary.json` 保留核心网格、探针与 8 象限校验）。在官方 `FaserFieldTable_v2.root`（`81×81×861`，`x, y ∈ [-200, 200] mm`）基础上构建 `FaserFieldTable_v2_ext260.root`（`105×105×861`，`9,492,525` 格点，`x, y ∈ [-260, 260] mm`，`z ∈ [-1762.3, 2537.7] mm`，文件大小 `26.33 MB`，`bscale = 10⁻⁷`）：

| 验证门禁 | 实测结果 | 判定 |
|---|---|---|
| Gate 1：内部 `[-200, 200] mm` 位一致性 `max_diff_short` | **`0`**（精确零差异） | PASS |
| Gate 2：外推接缝跃变 `p99` / `max` | **`0.0352 T`** / **`0.0558 T`** | PASS |
| Gate 3：散度约束 `RMS(∇·B·dx)` / `max(∇·B·dx)` | **`0.002826 T`** / **`0.00915 T`** | PASS |
| D0 中平面 `z = -812.3 mm` 磁轭回流场 `B_x(200, 0)` / `B_x(205, 0)` / `B_x(250, 0)` | **`+0.5657 T`** / **`+0.5462 T`** / **`+0.4159 T`**（对比旧 `v2` 在 `x=205` 骤降为 `+1×10⁻⁵ T`） | PASS |
| Athena 探针验证（`bore_d0`, `collar_x205_d0`, `collar_x250_d0`, `collar_y205_d0`, `collar_diag_200`, `outside_265`） | `(-0.5689, 0, 0)`, `(+0.5462, 0, -0.0022)`, `(+0.4159, 0, -0.0016)`, `(+0.0003, 0, 0)`, `(+0.1512, +0.1511, -0.0021)`, `(+1e-5, +1e-5, +1e-5) T` | PASS |
| WP3 8 象限节点 + 非格点 GPU/CPU 一致性（`512` 格点） | `max_abs_node_diff_cpu = 0.0 T`, `max_abs_node_diff_gpu = 0.0 T`, `max_abs_offgrid_gpu_cpu = 0.0 T` | PASS |

#### 3.3.2 FLUKA 锚定 3D `(E, r, φ)` 通量全 5 时代闭合

数据源：[flux3d_summary.json](stage230_study/p1_flux3d_yoke/flux3d_summary.json) 与 [flux3d_era_closure.tsv](stage230_study/p1_flux3d_yoke/flux3d_era_closure.tsv)。训练样本仅使用 `W1`（`data_vault: 7,336,095 / 62,044,570`、`data_vetogm: 27,162,111 / 145,513,021`、`data_wide: 4,172,355 / 25,406,639`，剔除 `37,106,208` 条 `dist_coll` 事例，`vr_sr_rows_touched_in_fit == 0`，`blinding_leaked_data_2526 == 0`）。中间标定文件 `s230_flux3d_calib.npz`（`schema_version = 23005`，`0.45 MB`）包含 5 时代 `coef`（`(2, 200)`）、`base_rate_3d`（`(2, 16, 7, 18)`）、`eps_core_eff`（`(2, 16, 7, 18)`）及 `eps_ltge1_4d`（`(2, 14, 8, 6)`）。**三项物理门禁（`gate1_core_closure_0p95_1p05`、`gate2_radial_monotonicity_r150_lt_r50`、`gate3_outer_s227_and_hv_bounds`）全部 PASS。**

| 时代（Era） | 积分亮度 (`fb⁻¹`) | `wide / vault` (`100–2000 GeV`) | 芯区闭合比 (`eval / direct`, `r < 95 mm`) | `ΔOOF (3D - 2D)` `μ⁺` / `μ⁻` | `s230 / s227` (`r = 150, E = 100`) | `horiz / vert` (`r = 150, E = 100`) | 径向单调性 `r150 / r50` 范围（全能量电荷） | 曝光 MC 中位精度 |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| `2022_2023` | 66.045 | 1.0147 | **0.9829** | `-6,841` / `-14,448` | 0.8023 | 0.9418 | `0.449 – 0.704` (`< 1`) | `0.98% / 1.03%` |
| `2024_noCaloNu` | 50.097 | 1.0301 | **0.9719** | `-14,870` / `-20,516` | 1.3837 | 0.9874 | `0.486 – 0.768` (`< 1`) | `0.91% / 1.03%` |
| `2024_CaloNu` | 70.033 | 0.9931 | **0.9711** | `-20,762` / `-29,122` | 1.3552 | 1.0001 | `0.490 – 0.798` (`< 1`) | `0.97% / 1.03%` |
| `2025_2026` | 149.744 | 1.0075 | **0.9824** | `-16,136` / `-13,843` | 0.5480 | 0.9729 | `0.408 – 0.661` (`< 1`) | `0.98% / 1.01%` |
| `2025` | 118.740 | 1.0140 | **0.9797** | `-16,846` / `-12,369` | 0.4674 | 0.9770 | `0.415 – 0.655` (`< 1`) | `0.98% / 1.01%` |

#### 3.3.3 盲区 `VR1`/`VR2` 闭合检验与 `[100, 110) mm` 内唇 `~2.3×` 物理诊断

数据源：[p1_flux3d_yoke/summary.json](stage230_study/p1_flux3d_yoke/summary.json)、[vr_closure.tsv](stage230_study/p1_flux3d_yoke/vr_closure.tsv)（`p01_gm = 0.007086 [0.007013, 0.007161]`，源自独立外环 CR `n_both = 9,189` / `n_single = 1,287,559`，`n_dist_coll_dropped = 8,545,327`）。

| 盲区验证区域（VR） | 观测事例数 `Obs` | 预测 `Pred (ext260)` | 预测 `Pred (v2)` | 比值 `ext260` | 比值 `v2` | Stage 229 基线比值 | 物理评价 |
|---|---:|---:|---:|---:|---:|---:|---|
| `VR1_SubA`（外环无磁轭唇遮蔽） | 333,440 | 318,779.8 | 318,793.9 | **0.9560** | 0.9561 | — | **`4.4%` 极佳闭合** |
| `VR2_VetoGm`（2025–26 盲折，`lowE_frac = 91.3%`） | 136,522 | 147,031.8 | 147,031.8 | **1.0770** | 1.0770 | 0.2147 | **`7.7%` 闭合**（由 S229 偏低 `5×` 彻底拉平） |
| `VR1 cos 2φ [100, 150) mm` | `+0.20364`（`N=2,376,047`） | **`+0.21579`** | `+0.21578` | `Z = -26.48` | `Z = -26.47` | — | **方位角双叶幅度高度一致**（差仅 `0.012`） |
| `VR1_2224 2022_2023 [100,150)` (`lt1`) | 719,153 | 1,627,332.1 | 1,627,225.2 | **2.2628** | 2.2627 | 0.1781 | 内唇 `[100,110)` 占主导；`[110,150)` 为 `1.91`、`[120,135)` 为 `1.45` |
| `VR1_2224 2024_CaloNu [100,150)` (`lt1`) | 889,348 | 2,018,015.9 | 2,018,208.2 | **2.2691** | 2.2693 | 0.4546 | `[110,150)` 为 `1.82`、`[135,150)` 为 `1.47` |
| `VR1_2224 2024_noCaloNu [100,150)` (`lt1`) | 767,546 | 2,014,249.3 | 2,014,085.9 | **2.6243** | 2.6241 | 0.2015 | `[110,150)` 为 `2.28`、`[120,135)` 为 `1.65` |
| `VR1_SubB_VetoGm` (`lt1`) | 131,744 | 330,559.4 | 330,559.4 | **2.5091** | 2.5091 | 0.1621 | 与 `VR1_2224` 高度一致；`G3` (`[0.75, 1.25]`) 未过 |

**关于 `[100, 110) mm` 内唇 `~2.3×` 过估的诚实物理诊断**：从 [vr_closure.tsv](stage230_study/p1_flux3d_yoke/vr_closure.tsv) 逐箱数据可见，R5 三维通量与 `v2_ext260` 联合已彻底修复 Stage 229 的 `0.16–0.45×` 严重低估（`VR1_SubA = 0.956`、`VR2 = 1.077`、`cos 2φ: +0.2036 vs +0.2158`），而 `VR1_2224 [100, 150)` 剩余的 `2.26–2.62×` 过估高度集中在最内侧 `[100, 110) mm` 磁铁内唇箱（`lt1` 为 `13.7–15.9×`，`tight` 跃升至 `43.8–74.5×`）。实测数据在 `[100, 110) mm` 从 `lt1` 切到 `tight` 时事例数骤降 `3.4–5.0×`（如 `2024_CaloNu` 从 `28,433` 降至 `5,699`），而快速追踪采用的理想圆柱孔径（`r = 100 mm` 光滑边界 + 均匀 Nd₂Fe₁₄B）仅下降 `~6%`。这表明在 `r ∈ [100, 110) mm` 存在快速追踪未显式建模的真实机械孔径/铝外壳/真空腔法兰/16 瓣 Halbach 倒角及硅微条边缘死区损失；正是这一未闭合因子导致 `G3` 在 Stage 230 诚实判定为 **FAIL**（不掩盖、不外推微调）。

#### 3.3.4 `360k` 2 折 RB-CV MFIS 结果与 `v2_ext260` vs `v2` 截断零差异证明

数据源：[mfis_summary.tsv](stage230_study/p1_flux3d_yoke/mfis_summary.tsv)、[p1_flux3d_yoke/summary.json](stage230_study/p1_flux3d_yoke/summary.json)（`12` 层重要性抽样 `S0–S11`，`strata_hash = 018d47ef39a40edc`，`n_gen = 360,000`，`M2 = 400,000 × 2` 几何）。

| 工作点 (`wp_id`) | 重建模式 | 方位扇区 / 时期 | `n_pass_raw` (`/ 360k`) | `B_geom (ext260)` | `σ_MC` | `k=0` / 引导 `UL90` | GPU LF `lf_ext260` | GPU LF `lf_v2` | `Δ_trunc (v2 - ext260)` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `R95` | `3ST` | `all / Run3` | **0** | 0.000 | 0.000 | 2,465.0 | 7.315 | 7.315 | **0.000** |
| `R100` (`B0`) | `3ST` | `all / 2022_24` | **0** | 0.000 | 0.000 | 1,726.7 | 4.512 | 4.512 | **0.000** |
| `R100` (`B0`) | `3ST` | `all / Run3` | **0** | 0.000 | 0.000 | 2,465.0 | **7.315**（`horiz=7.315`, `vert=0.0`） | **7.315** | **0.000** |
| `R105` | `3ST` | `all / Run3` | **0** | 0.000 | 0.000 | 2,465.0 | 7.315 | 7.315 | **0.000** |
| `R105_vert` / `R105_guard` | `3ST` | `all / Run3` | **0** | 0.000 | 0.000 | 2,465.0 | 7.315 | 7.315 | **0.000** |
| `SH100_105`（壳层） | `3ST` | `all / Run3` | **0** | 0.000 | 0.000 | 2,465.0 | **0.000** | **0.000** | **0.000** |
| `R100` / `R105` | `4ST-KF` | `all / Run3` | **0** | 0.000 | 0.000 | 538.8 / 996.5 | 206.23（`horiz=191.94`, `vert=0.33`） | 206.23 | **0.000** |
| `R105_guard` | `4ST-KF` | `all / Run3` | **0** | 0.000 | 0.000 | 996.5 | 106.54（`vert=0.0078`） | 106.54 | **0.000** |
| `SH100_105`（壳层） | `4ST-KF` | `all / Run3` | **0** | 0.000 | 0.000 | 2,202.6 | **0.000** | **0.000** | **0.000** |
| `WP2_circle`（诊断对照） | `3ST` | `all / 2022_24` | **5** | 16,159.2 | 8,606.6 | 29,262.0 | 214.77（`Neff=3.53`, `k̂=0.250`） | 214.77 | **0.000** |
| `WP2_circle`（诊断对照） | `3ST` | `all / Run3` | **5** | 23,361.3 | 11,501.5 | 40,704.2 | 293.72（`Neff=4.13`, `k̂=-0.088`） | 293.72 | **0.000** |

**`v2_ext260` vs 原始 `v2` 截断效应结论**：在全部 129 行 `wp_results` 中，**`max|lf_v2 - lf_ext260| == 0.0` 且 `delta_trunc_v2_minus_ext260 == 0.0`**（`v2_over_ext260 == 1.00000`）；在盲区 `VR1`/`VR2` 中，`ext260` 与 `v2` 的最大相对差异亦严格 **`< 2×10⁻⁴`**（如 `VR1_2224 2022_2023`: `2.26285` vs `2.26270`）。这从物理上严格证明：**能够经磁轭偏转后重新进入硅径迹探测器孔径（`r < 105 mm`）的射线其轨迹始终位于 `|x|, |y| < 200 mm` 之内**，此前对 `FaserFieldTable_v2.root` `±200 mm` 截断导致遗漏远端磁轭回流背景的担忧被彻底排除。另一方面，尽管全量 `360,000` 例 Geant4 MFIS 引导样本在全部 SR 工作点上均为 `0` 例原始通过（`n_pass_raw = 0`），但由于引导提案分布覆盖宽广外环相空间，非支持区权重偏大，导致零命中保守上限 `UL90` 在 `3ST` 上仍高达 `2,465`（`4ST-KF` 为 `538.8–2,202.6`），成为下一步（Stage 231）针对实际 `lf > 0` 支撑流形定向加密采样的重要改进方向。

![P1 v2_ext260 与官方 v2 磁场 Bx 剖面对比](stage230_study/p1_flux3d_yoke/fig05_bx_profile_ext260_vs_v2.png)

![P1 盲区 VR1 与 VR2 闭合对比](stage230_study/p1_flux3d_yoke/fig06_vr_closure_ext260_vs_v2.png)

![P1 MFIS B_geom 分工作点与方位角扇区汇总](stage230_study/p1_flux3d_yoke/fig07_mfis_bgeom_wp_sector.png)

![P1 MFIS 重要性权重尾部诊断（3ST Run-3 PSIS k̂ 与 Kish Neff）及真能量分带分解](stage230_study/p1_flux3d_yoke/fig08_mfis_diag_bands.png)

---

### 3.4 P2 详细数据：动态径向边界 OOF 优化、30-bin Woodbury 精度、局部 GMM `B_fake` 与六门限 `SAFE-OPEN` 裁决

数据源：[p2_dynamic_r/summary.json](stage230_study/p2_dynamic_r/summary.json)、[dynamic_r_comparison.tsv](stage230_study/p2_dynamic_r/dynamic_r_comparison.tsv)、[safe_open_verdict.tsv](stage230_study/p2_dynamic_r/safe_open_verdict.tsv)、[bfake_local_gmm.tsv](stage230_study/p2_dynamic_r/bfake_local_gmm.tsv)。所有动态网格搜索（`B1: 220`、`B2: 1,260`、`B3: 169`、`B4: 819` 格点）均严格在 MC 2 折 `event_id % 2` 上执行折外交叉验证并冻结参数后，才接触 `2022–24` 实测壳层数据。

#### 3.4.1 基准 Anchor 闭合与 `r_ift < 100 mm` 敏感性校验（`3ST`，Woodbury 精确引擎）

| 工作点（`3ST`） | `r_max` (`mm`) | `r_ift` (`mm`) | 信号 `S` | `B_geom` | `B_fake` | `B_nh` | `B_ineff` | `B_nonnu` | `B_nu` | 精确 `σ_inc` (`%`) | 锚定 `σ_inc` (`%`) | 30-bin `σ_30` (`%`) | 相对 `B0_R100` (`pp`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Ref_R95` | 95 | 95 | 1,149.72 | 7.315 | 20.626 | 0.035 | `5.14×10⁻⁶` | 27.975 | 83.257 | 4.7928 | 4.7922 | 19.757 | `+0.037 pp`（变差） |
| **`B0_R100`（基线）** | **100** | **95** | **1,217.17** | **7.315** | **28.749** | **0.037** | **`5.44×10⁻⁶`** | **36.101** | **87.253** | **4.7554** | **4.7553** | **19.203** | **0.000 pp（最优）** |
| `Ref_R105` | 105 | 95 | 1,273.21 | 7.315 | 43.131 | 0.037 | `5.69×10⁻⁶` | 50.483 | 90.077 | 4.7654 | 4.7654 | 18.818 | `+0.010 pp`（变差） |
| `B0_R100_rift100` | 100 | **100** | 1,243.04 | 7.315 | 32.200 | 0.052 | `5.55×10⁻⁶` | 39.567 | 124.292 | **4.9050** | — | 19.321 | **`+0.150 pp`（显著恶化）** |
| `Ref_R105_rift100` | 105 | **100** | 1,307.04 | 7.315 | 49.247 | 0.053 | `5.84×10⁻⁶` | 56.614 | 129.318 | **4.9196** | — | 18.897 | **`+0.164 pp`（相对 `Ref_R105` `+0.154 pp`）** |

关键数值验证：快速批处理 Woodbury 引擎与冻结精确引擎在 `Ref_R95`、`B0_R100`、`Ref_R105` 上的全截面不确定度闭合至 **`0.0001–0.0006 pp`**（`4.7553%` vs `4.7554%`）。将 `r_ift` 从 `95 mm` 放宽至 `100 mm` 会使不可约中微子外靶本底 `B_nu` 激增 `+37.0` 至 `+39.2` 例，导致全截面精度恶化 **`+0.150 pp`**（`B0_R100`）与 **`+0.154 pp`**（`Ref_R105`），因此 **`r_ift < 95 mm` 保持严格最优**。此外，[bfake_local_gmm.tsv](stage230_study/p2_dynamic_r/bfake_local_gmm.tsv) 显示非预标定 `data2224_unprescaled_w1` 的局部假径迹比例 `f_fake_local` 在 `θ ∈ [0, 15) mrad` 上从 `[85, 95) mm` 的 `3.31%`、跳升至 `[95, 100) mm` 的 `14.90%`、`[100, 105) mm` 的 **`26.94%`**（`UL90 = 37.42%`）及 `[105, 115) mm` 的 `90.05%`（`[15, 25) mrad` 在 `[100, 105) mm` 亦达 `18.16%`），直接导致 `Ref_R105` 壳层非中微子本底信噪比 **`B_nonnu / S = 14.38 / 56.04 = 25.67%`**（远超 `15%` 安全阈值），即便在纯 MC 上也令全截面精度较 `B0_R100` 倒退 `+0.010 pp`。

#### 3.4.2 全部候选动态边界对比与六门限 `SAFE-OPEN`（`G1–G6`）最终裁决表

| 候选方案 | 重建 | 冻结最优参数 | `S` | `B_nonnu` | `σ_inc` (`%`) | `OOF Δσ_inc` (`pp`) | `OOF Δσ_30` (`pp`) | `G1` (OOF) | `G2` (壳层本底) | `G3` (VR/WS) | `G4` (壳层 S+B) | `G5` (`cos 2φ`) | `G6` (`4ST` 存活) | 通过数 | 最终裁决 |
|---|---|---|---:|---:|---:|---:|---:|:---:|:---:|:---:|:---:|:---:|:---:|---:|---|
| `Ref_R95` | `3ST` | `R=95.0` | 1,149.72 | 27.97 | 4.7922 | `-0.0376` | `-0.5643` | ✗ | ✓ | ✗ | ✓ | ✓ | ✓ | 4/6 | `REFERENCE` |
| **`B0_R100`** | **`3ST`** | **`R=100.0`** | **1,217.17** | **36.10** | **4.7553** | **0.0000** | **0.0000** | ✗ | ✓ | ✗ | ✓ | ✓ | ✓ | **4/6** | **`BASELINE`（锁定最优）** |
| `Ref_R105` | `3ST` | `R=105.0` | 1,273.21 | 50.48 | 4.7654 | `-0.0081` | `+0.3983` | ✓ | **✗** (`25.7%`, `UL=16.84`) | **✗** (`VR`, `WS=1.26%`) | **✗** (`107` vs `43.72`, **`+5.79σ`**) | **✗** (**`+5.99σ`**) | **✗** (`89.7%`, **`3.08σ`**) | **1/6** | **`KEEP_R100`** |
| `B1_Rpz_th` | `3ST` | `R0=100, c_p=0, c_th=0` | 1,217.17 | 36.10 | 4.7553 | 0.0000 | 0.0000 | ✗ | ✓ | ✗ | ✓ | ✓ | ✓ | 4/6 | `KEEP_R100` |
| `B2_Rpz_th_phi` | `3ST` | `R0=100, c_p=c_th=dR2=0` | 1,217.17 | 36.10 | 4.7553 | 0.0000 | 0.0000 | ✗ | ✓ | ✗ | ✓ | ✓ | ✓ | 4/6 | `KEEP_R100` |
| `B3_r_plus_ksig` | `3ST` | `R_wall=100, k=0` | 1,217.17 | 36.10 | 4.7553 | 0.0000 | 0.0000 | ✗ | ✓ | ✗ | ✓ | ✓ | ✓ | 4/6 | `KEEP_R100` |
| `B4_combined` | `3ST` | `R0=100, dR2=0, k=0` | 1,217.17 | 36.10 | 4.7553 | 0.0000 | 0.0000 | ✗ | ✓ | ✗ | ✓ | ✓ | ✓ | 4/6 | `KEEP_R100` |
| `Ref_R95` | `4ST-KF` | `R=95.0` | 1,149.72 | 124.73 | 4.8334 | `-0.0362` | `-0.1519` | ✗ | ✓ | ✗ | ✓ | ✓ | ✓ | 4/6 | `REFERENCE` |
| `B0_R100` | `4ST-KF` | `R=100.0` | 1,217.17 | 234.98 | 4.7909 | 0.0000 | 0.0000 | ✗ | ✓ | ✗ | ✓ | ✓ | ✓ | 4/6 | `BASELINE` |
| **`Ref_R105`** | **`4ST-KF`** | **`R=105.0`** | **1,273.21** | **249.37** | **4.7911** | **`-0.0037`** | **`+0.4705`** | **✓** | **✗** (`25.7%`, `UL_hf=1,454`) | **✗** (`VR`, `WS=1.26%`) | **✓** (**`43` vs `43.72`, `-0.095σ`**) | **✓** (**`+0.160σ`**) | **✗** (`89.7%`, `3.08σ`) | **3/6** | **`KEEP_R100`** |
| `B1_Rpz_th` | `4ST-KF` | `R0=100, c_p=0, c_th=0` | 1,217.17 | 234.98 | 4.7909 | `-0.0058` | `+0.3143` | ✓ (`gap=0.132%`) | ✓ | ✗ | ✓ | ✓ | ✓ | 5/6 | `CONDITIONAL`（仍退化回 `R=100`） |
| `B2_Rpz_th_phi` | `4ST-KF` | `R0=100, c_p=c_th=dR2=0` | 1,217.17 | 234.98 | 4.7909 | `-0.0058` | `+0.3143` | ✓ (`gap=0.132%`) | ✓ | ✗ | ✓ | ✓ | ✓ | 5/6 | `CONDITIONAL`（仍退化回 `R=100`） |
| `B3_r_plus_ksig` | `4ST-KF` | `R_wall=100, k=0` | 1,217.17 | 234.98 | 4.7909 | 0.0000 | 0.0000 | ✗ | ✓ | ✗ | ✓ | ✓ | ✓ | 4/6 | `KEEP_R100` |
| `B4_combined` | `4ST-KF` | `R0=100, dR2=0, k=0` | 1,217.17 | 234.98 | 4.7909 | 0.0000 | 0.0000 | ✗ | ✓ | ✗ | ✓ | ✓ | ✓ | 4/6 | `KEEP_R100` |

**裁决解读**：
1. 在现行 **`3ST` 生产链**上，全部 4 个动态边界族（`B1–B4`）在约束条件下均精确坍塌至 **`R = 100.0 mm`**（无一能在 `[100, 105) mm` 改善全截面或折外精度），而强行开放 `Ref_R105` 将在 `6` 项安全门限中失败 `5` 项（`G2, G3, G4, G5, G6` 全红）。
2. 在 **`4ST-KF` (`4r16`)** 上，真实数据重追踪**彻底治愈了 `G4` 与 `G5`**（`Ref_R105` 的壳层实测与预期从 `107 vs 43.72 (+5.79σ)` 精准收敛至 `43 vs 43.72 (-0.095σ)`，`cos 2φ` 不对称从 `+5.99σ` 降至 `+0.160σ`！）。然而，即便在 `4ST-KF` 下，由于 `G2`（壳层 `B_nonnu/S = 25.66% > 15%` 且 `k=0` `UL90_pilot_hf = 1,454`）与 `G3`（内唇 `VR1` 未闭合至 `[0.75, 1.25]`）及 `G6`（`4ST` 对 `3ST` 样本的整体重建率 `89.7%` vs `100%`）仍未通过，且 `B1/B2` 冻结最优解同样退化回 `R0 = 100.0 mm`（仅单折探索 `(98, 2.0, 0)`，`oof_delta_inc = -0.0058 pp`），当前仍**不能**安全开放 `[100, 105) mm`。

![P2 动态径向边界族对比](stage230_study/p2_dynamic_r/fig09_dynamic_boundaries.png)

![P2 两折 OOF 截面不确定度对比](stage230_study/p2_dynamic_r/fig10_oof_sigma_comparison.png)

![P2 六门限 SAFE-OPEN 安全裁决矩阵](stage230_study/p2_dynamic_r/fig11_safe_open_gates.png)

![P2 2022-24 实测 100–105 mm 壳层方位角分布（red30）与 3ST 候选闭合检验（G4 pull 与 G5 Z_{cos 2φ}；4r16 迁移见 fig03）](stage230_study/p2_dynamic_r/fig12_data_shell_2224.png)

---

### 3.5 可复现命令与产物清单

以下所有命令均遵循双环境隔离（Env A `LCG_109` 仅做 `uproot` 提取，Env B `LCG_109_cuda` 做计算与绘图，Env C `Calypso` 做磁场与 Athena 探针）、单核 `OMP_NUM_THREADS=1` 与 `PYTHONDONTWRITEBYTECODE=1` 约束（路径占位符 `$S230_CACHE` 为本地节点临时缓存目录）：

```bash
# 1. 构建 v2_ext260 3D 磁场并运行 Athena 探针（Env C）
PYTHONDONTWRITEBYTECODE=1 python3 AnalysisZipFramework/scripts/submit_s230_condor.py \
  --mode build_ext260 --cache-dir "$S230_CACHE"

# 2. WP1 HTCondor 三模式生产提交、Canary 验收、合并与 EOS 临时文件清理
PYTHONDONTWRITEBYTECODE=1 python3 AnalysisZipFramework/scripts/submit_s230_condor.py --mode forensic_scan --full --submit
PYTHONDONTWRITEBYTECODE=1 python3 AnalysisZipFramework/scripts/submit_s230_condor.py --mode mfis_3dyoke   --full --submit
PYTHONDONTWRITEBYTECODE=1 python3 AnalysisZipFramework/scripts/submit_s230_condor.py --mode xaod_retrack  --full --submit
# （各批完成后执行对应 --merge --clean-eos）

# 3. WP2: P0 法医诊断 + P1a FLUKA 锚定 3D 通量（Env A 提取 -> 清空环境变量 -> Env B 运行）
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  python3 -B AnalysisZipFramework/scripts/s230_p0_forensics_and_flux3d.py --stage extract
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  python3 -B AnalysisZipFramework/scripts/s230_p0_forensics_and_flux3d.py --stage p1a_flux
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  python3 -B AnalysisZipFramework/scripts/s230_p0_forensics_and_flux3d.py --stage p0

# 4. WP3: P1b 3D 磁轭 GPU MFIS + VR 闭合 & P2 动态径向边界六门限裁决（Env A -> Env B + Tesla T4）
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  python3 -B AnalysisZipFramework/scripts/s230_p1_mfis3d_and_p2_dynamic_r.py --stage extract
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  python3 -B AnalysisZipFramework/scripts/s230_p1_mfis3d_and_p2_dynamic_r.py --stage p1b_mfis --device cuda_strict
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  python3 -B AnalysisZipFramework/scripts/s230_p1_mfis3d_and_p2_dynamic_r.py --stage p2_dynr
```

**持久化产物清单（全部位于 `workbook/stage230_study/`，共 26 个文件，零二进制大文件）**：
- **P0（8 文件）**：[summary.json](stage230_study/p0_data107_forensics/summary.json)、[forensic_107_events.tsv](stage230_study/p0_data107_forensics/forensic_107_events.tsv)、[retrack_4st_migration.tsv](stage230_study/p0_data107_forensics/retrack_4st_migration.tsv)、[sigma_r_calibration.tsv](stage230_study/p0_data107_forensics/sigma_r_calibration.tsv)、[fig01](stage230_study/p0_data107_forensics/fig01_p0_107_xy_phi_stations.png)、[fig02](stage230_study/p0_data107_forensics/fig02_p0_107_taxonomy_eras.png)、[fig03](stage230_study/p0_data107_forensics/fig03_p0_4r16_migration_matrix.png)、[fig04](stage230_study/p0_data107_forensics/fig04_p0_sigma_r_closure.png)。
- **P1（10 文件）**：[flux3d_summary.json](stage230_study/p1_flux3d_yoke/flux3d_summary.json)、[flux3d_era_closure.tsv](stage230_study/p1_flux3d_yoke/flux3d_era_closure.tsv)、[summary.json](stage230_study/p1_flux3d_yoke/summary.json)、[vr_closure.tsv](stage230_study/p1_flux3d_yoke/vr_closure.tsv)、[mfis_summary.tsv](stage230_study/p1_flux3d_yoke/mfis_summary.tsv)、[eps_reco_factors.tsv](stage230_study/p1_flux3d_yoke/eps_reco_factors.tsv)、[fig05](stage230_study/p1_flux3d_yoke/fig05_bx_profile_ext260_vs_v2.png)、[fig06](stage230_study/p1_flux3d_yoke/fig06_vr_closure_ext260_vs_v2.png)、[fig07](stage230_study/p1_flux3d_yoke/fig07_mfis_bgeom_wp_sector.png)、[fig08](stage230_study/p1_flux3d_yoke/fig08_mfis_diag_bands.png)。
- **P2（8 文件）**：[summary.json](stage230_study/p2_dynamic_r/summary.json)、[dynamic_r_comparison.tsv](stage230_study/p2_dynamic_r/dynamic_r_comparison.tsv)、[safe_open_verdict.tsv](stage230_study/p2_dynamic_r/safe_open_verdict.tsv)、[bfake_local_gmm.tsv](stage230_study/p2_dynamic_r/bfake_local_gmm.tsv)、[fig09](stage230_study/p2_dynamic_r/fig09_dynamic_boundaries.png)、[fig10](stage230_study/p2_dynamic_r/fig10_oof_sigma_comparison.png)、[fig11](stage230_study/p2_dynamic_r/fig11_safe_open_gates.png)、[fig12](stage230_study/p2_dynamic_r/fig12_data_shell_2224.png)。

---

### 3.6 未测量项说明

以下项目在本阶段 **未测量**，严禁以推测替代：
1. **`2025–26` 信号区（SR）真实数据**：**未测量**（全程严格盲化，`blinding_leaked_data_2526 == 0`，等待最终解盲评审后开放）。
2. **Run-3 全量 `2.5×10⁹` 实测数据与官方全量 MC 的 `4ST-KF + GeoRotation`（`4r16`）全重建**：**未测量**（本阶段仅对 `205` 例重点实测法医事件与 `360,000` 例 MFIS 引导样本运行 `4r16`，故 `4ST-KF` 信号边界迁移率及全量 `4ST` `B_fake` 仍标记为未建模/未测量）。
3. **`E < 25 GeV` 极低能 μ 子磁轭穿透的直接 Geant4 全模拟**：**未测量**（本阶段通量与 MFIS 能量域限定于 `[25, 2000] GeV`）。
4. **`r ∈ [100, 110) mm` 磁铁内唇真空腔法兰/铝外壳/16 瓣 Halbach 机械倒角与 SCT 边缘死区的逐体元 Geant4 材料审计**：**未测量**（留待 Stage 231 定向诊断 `VR1 [100, 110)` 内唇 `~14×` 过估因子）。

---

### 3.7 文献调研与可行性评估

本阶段跨高能物理、磁体物理与统计机器学习领域系统检索并核验了 10 篇核心文献，支撑了 Stage 230 方法学设计及 Stage 231 路线规划：

| # | 主题 | 作者 / 合作组 | 年份 | 论文标题 | arXiv ID | DOI / 链接 | 对 Stage 230 / 231 的可行性与应用评估 |
|---|---|---|---|---|---|---|---|
| 1 | Halbach / 磁场 | Klaus Halbach | 1980 | Design of permanent multipole magnets with oriented rare earth cobalt material | — | https://doi.org/10.1016/0029-554X(80)90094-4 | 为 FASER 16 瓣永磁 Halbach 偶极子提供解析二维谐波基准，用于分离 3D 端面边缘场残差（已在 `v2_ext260` 验证中采用）。 |
| 2 | Halbach / 磁场 | Rasmus Bjørk | 2011 | The ideal dimensions of a Halbach cylinder of finite length | — | https://doi.org/10.1063/1.3525646 | 量化有限长 Halbach 筒体端部磁场衰减与边缘回流几何，指导磁铁孔径边缘偏转与内唇效应分析。 |
| 3 | FASER 磁体 | FASER Collaboration | 2024 | The FASER Detector | `arXiv:2207.11427` | https://doi.org/10.1088/1748-0221/19/05/P05066 | FASER 三台 0.57 T 永磁 Halbach 偶极子、孔径机械几何与径迹探测器布局的权威参考。 |
| 4 | FASER 磁体 | Luisa Fleig et al. | 2024 | Combination of Measurement Data and Domain Knowledge for Simulation of Halbach Arrays with Bayesian Inference | `arXiv:2306.12844` | https://doi.org/10.1109/TMAG.2023.3301976 | 利用 3D 霍尔探针实测与贝叶斯推断直接建模 FASER 0.57 T 磁体，启发 Stage 231 对内唇边缘场与机械偏差做实测残差校准。 |
| 5 | 径迹外推 | Esben Lund, Lars Bugge, Igor Gavrilenko, Are Strandlie | 2009 | Transport of covariance matrices in the inhomogeneous magnetic field of the ATLAS experiment by the application of a semi-analytical method | — | https://doi.org/10.1088/1748-0221/4/04/P04016 | 提供非均匀磁场中半解析雅可比 `5×5` 协方差传输框架，已在 Stage 230 P0 精确实现（与有限差分相对差 `8.13×10⁻⁷`）。 |
| 6 | 有效体积优化 | Arkadi Nemirovski, Alexander Shapiro | 2006 | Convex Approximations of Chance Constrained Programs | — | https://doi.org/10.1137/050622328 | 建立机会约束安全裕度 `r + kσ_r <= R_fid(p_z, θ, φ)` 的凸近似理论，构成 Stage 230 P2 `B3`/`B4` 候选族的数学基础。 |
| 7 | 通量建模 | Paul H. C. Eilers, Brian D. Marx | 1996 | Flexible smoothing with B-splines and penalties | — | https://doi.org/10.1214/ss/1038425655 | 惩罚 B 样条（P-spline）泊松 GLM 理论，已在 Stage 230 P1a 结合 `m=1,2` 傅里叶谐波稳定拟合 `(E, r, φ)` 三维通量。 |
| 8 | 前向 μ 子通量 | SND@LHC Collaboration | 2024 | Measurement of the muon flux at the SND@LHC experiment | `arXiv:2310.05536` | https://doi.org/10.1140/epjc/s10052-023-12380-3 | 对标 Run-3 前向 LHC μ 子通量空间分布与 FLUKA 模型，佐证本阶段 FLUKA 锚定残差建模与 `(r, φ)` 不对称度分析。 |
| 9 | 稀有事件 IS | Art Owen, Yi Zhou | 2000 | Safe and Effective Importance Sampling | — | https://doi.org/10.1080/01621459.2000.10473909 | 防御性混合重要性抽样与控制变量（RB-CV）方差界保证，已用于 Stage 230 P1b 12 层 MFIS，并指导 Stage 231 沿 `lf > 0` 支撑流形精化提议分布。 |
| 10 | 稀有事件上限 | Gary J. Feldman, Robert D. Cousins | 1998 | Unified Approach to the Classical Statistical Analysis of Small Signals | `arXiv:physics/9711021` | https://doi.org/10.1103/PhysRevD.57.3873 | 为零命中与超稀有泄漏单元提供严格经典 90%/95% CL 上限框架，直接支撑本阶段 `k=0` 几何泄漏 `UL90` 评估。 |

---

## 4. 阶段性结论

1. **物理根因与重建根因双重查明（`[100, 105) mm` 107 例超额彻底破案）**：
   - **物理原因**：`2022–24` 解盲数据中 `[100, 105) mm` 的 `107` 例事件并非新物理或未知远端磁轭回流泄漏，而是约 `~44` 例真实中微子信号/本底与约 `~63` 例水平偶极弯曲面擦边低能 μ 子（`H3 = 21`）及外环组合簇射伪径迹（`H4 = 39`）的叠加——其呈现 `75.7%` 水平富集（`c2 = +0.409 / +5.99σ`, `c1 = +0.542 / +7.93σ`）、`S2` `r_max` 异常峰（`16/107` vs 对照 `0`）、中位 `χ²/ndf = 5.01` 及 `|(p1-p0)/p0|` IQR 恶化千倍（`9.86%` vs `0.0036%`）。同时，`v2_ext260` 与官方 `v2` 在 MFIS 与 VR 上的零差异（`Δ_trunc = 0` / `< 2×10⁻⁴`）从根本上排除了 `±200 mm` 磁场截断丢失磁轭回流背景的假设。
   - **软件/重建原因**：现行 `3ST`（不含上游 IFT 站 `S0` 约束）在磁铁内唇 `[100, 105) mm` 无法抑制大曲率低能擦边径迹与组合假径迹的动量高估；首次在真实数据上执行的 `4ST-KF + GeoRotation`（`4r16`）重追踪令 `[0, 95) mm` 核心样本 **`50/50 = 100.0%`** 零损保留，而使 `[100, 105) mm` 中位 `p_z0` 由 `273.5 GeV` 骤降至 `90.3 GeV`（`M3 = 44` 例动量跌破 `100 GeV`，`M5 = 16` 例质量淘汰），令留存 SR 候选数直接回落至 **`43` 例**（对比预期 `43.72` 仅 **`-0.095σ`**），并彻底消除方位角不对称（**`z_cos2phi = +0.160σ`**）。
2. **三维通量与盲区验证取得量级突破，但内唇模型仍需细化**：FLUKA 锚定 3D `(E, r, φ)` 通量通过全部 3 项物理门禁（芯区闭合 `0.971–0.983`），联合 `v2_ext260` 在盲区实现 `VR1_SubA = 0.956`、`VR2 = 1.077` 与 `VR1 cos 2φ: +0.2036 vs +0.2158` 的高度闭合；剩余 `VR1_2224 [100, 150)` 的 `2.26–2.62×` 过估定位至 `[100, 110) mm` 内唇机械/硅片边缘效应（导致 `G3` 未过）。
3. **最终基线推荐（决定性结论）**：**正式锁定 `B0_R100`（`3ST`, `r_max < 100 mm`, `r_ift < 95 mm`, `σ_inc = 4.7554%`, `S = 1,217.17`, `B_nonnu = 36.10`, `B_nu = 87.25`）作为 Run-3 `ν_μ` 截面分析最优基线。** 在固定其余选择的条件下，`Ref_R95` 精度劣 `+0.037 pp`，`Ref_R105` 精度劣 `+0.010 pp` 且在 `3ST` 下未通过 `5/6` 安全门限，`r_ift < 100 mm` 恶化 `+0.150 pp`；在 `3ST` 下全部 4 类动态径向边界（`B1–B4`）均退化至 `R = 100 mm`（`KEEP_R100`）；在 `4ST-KF` 下，`Ref_R105` 虽治愈 `G4`/`G5` 但仍因 `G2`/`G3`/`G6` 未通过而维持 `KEEP_R100`，`B3`/`B4` 退化回 `R = 100 mm`（`KEEP_R100`），而 `B1`/`B2` 冻结最优解同样坍塌回 `R0 = 100 mm`（因 `shell_opened = false` 通过 `G2`、仅未通过 `G3`，故 `5/6 CONDITIONAL`），综合裁决仍严格锁定 `B0_R100`（`3ST`）。

---

## 5. 下一步计划（Stage 231）

为推进 Run-3 最终解盲并解决本阶段遗留的两项可量化瓶颈，Stage 231 规划如下 3 项具体任务：

1. **任务 A：`[100, 110) mm` 磁铁内唇 `VR1` `2.26×` 闭合诊断与全量 `4ST-KF + GeoRotation` 可行性评估**
   - **所需输入**：Calypso `FASERNU-04` / `FASERNU-CALONU` 精确 Geant4 几何体元材料扫描（真空腔法兰、铝结构环、16 瓣 Halbach 倒角、SCT 边缘有效面积）、`2022–24` `VR1` `[100, 110) mm` 子样本、单核/HTCondor 全量 `4r16` 重建耗时基准。
   - **验收标准**：量化 `[100, 110) mm` 真实材料/死区对 `lt1` 与 `tight` 效率的修正因子，使 `VR1_2224 [100, 150)` 全时代比值落入 `[0.75, 1.25]`（`G3` 通过），并给出全量 Run-3（data + MC）`4r16` 重建的 CPU/存储可行性定量结论。
2. **任务 B：面向 `lf > 0` 真实支撑流形的 MFIS 重要性抽样精化（压缩 `k=0` `UL90`）**
   - **所需输入**：Stage 230 导出的 `lf_ext260 > 0` GPU 射线相空间分布（集中于 `E ∈ [25, 100] GeV` 水平磁轭扇区）、`FaserFieldTable_v2_ext260.root`、HTCondor 分布式 Geant4/Athena 资源。
   - **验收标准**：在严格无偏防御混合提议分布下重配层权重，使 `B0_R100` 及外环壳层的 `k = 0` 保守上限 `UL90` 从当前的 `538.8–2,465` 压缩至 **`UL90 < 12`**（满足 `G2` 对 Geant4 高保真上限的严格判据），且保持 2 折 RB-CV 无偏验证通过。
3. **任务 C：`B0_R100`（`r_max < 100 mm, r_ift < 95 mm`）Run-3 盲化分析解盲就绪包（Unblinding Readiness Package）**
   - **所需输入**：冻结的 `B0_R100` 选择配置、Stage 227–230 全套系统不确定度（30-bin Woodbury 9 类系统误差、`B_fake` 局部 GMM、`B_geom` 3D 磁轭上限、`B_ineff`、`B_nh`）、`2022–24` 解盲闭合检验及 `2025–26` 盲化控制区（`W1`/`VR1`/`VR2`）稳定性审计。
   - **验收标准**：完成全部解盲前检查清单（Blinding Box Review Checklist），确保 `2025–26` 控制区与 `2022–24` 统计一致、总截面预期不确定度稳定在 `~4.76%` 且各项系统误差拆分完整可审计。
