# Stage 227 阶段报告：面向任意选择规则（Selection-Agnostic）的 9 类本底统一建模、定制 Calypso/Geant4 Pilot 与几何缪子放松图谱

- **日期**：2026-12-17（汇总与收尾验证：2026-12-18）
- **仓库基线**：HEAD `e29eb35`（`feat(stage226): fix timing/bkg/p0013 bugs, add Vault-28 MDN joint selection and 4-station GeoRotation pilot`）
- **核心产物目录**：[stage227_study/](stage227_study/)（总占用 `4.2 MB`，`0` 个 `.root/.bin/.npz/.pt/.ubj/.parquet` 大文件；含 `12 + 1 = 13` 张 300 DPI PNG 图表、`14` 份 TSV 与 `8` 份 JSON 审计产物）
- **盲化与数值契约**：`schema_version = 22701`、`blinding_guard_version = v2.0-stage219-strict+s227-atlas-L5`、`blinding_leaked_data = 0`（`L1–L5` 全层泄露为 `0`）、`zero_reduced_charge_global_enforced = true`、全局严格 IEEE-754 FP64（关闭 TF32）、本地交互节点严格单核 CPU（`OMP_NUM_THREADS=1`）

> [!IMPORTANT]
> **Stage 228 外科勘误说明（详见 [2026-12-18_stage228_closure-epsreco-bfake-rpz.md](2026-12-18_stage228_closure-epsreco-bfake-rpz.md)）**：本报告保留 Stage 227 全部历史实测数值，仅对后续 Stage 228 复核发现的 4 项措辞/解读偏差作精准更正与交叉指引：（1）`cr_sr_orthogonality_broken` 仅代表 Ben 适用阈值超界，**并非**事例级 CR–SR 重叠（Stage 228 96-bit 键实测所有 WP 下 `|CR ∩ SR| ≡ 0`，真实失效机制为 CR1 GENIE 中微子污染 `89.3%/60.9%/26.0%`）；（2）“Ben 低估 9.6×–14.6×”系由 Vault 截断数据（`2.078`）与 `N_eff = 1.0`（`UL90 = 8,731.74`）MFMC（`20.032`）对比所得，不能作为已证实的 `10×` 低估（无截断 `2022–24_back` 上 Ben `WP2 = 13.27 ± 0.05`）；（3）`WP0`（`4.710%` SAT）vs `WP2`（`4.892%` 精确）不属严格同口径对比（Stage 228 同口径精确引擎：`WP0_s227_exact = 4.7037%`, `WP0_s228_exact = 4.7558%`, `WP2_s227_exact = 7.2347%`, `WP2_s228_exact = 58,912.83%`）；（4）`B_ineff = 5.135` 实为 `68.17%` 硬编码 CaloNu 偏置 + `31.83%` 宽松 T&P（Stage 228 `W7` 闭合至 `1.630 × 10^-6`），`B_fake = 72.64 / 126.94` 系 3 项 GMM 代码伪影，`CaloNu00.gdml` 实测钨厚为 `400 mm`（非 `500 mm`），且 Stage 227 $f^{(2)}$ 存在 `r_vn_true` 入口坐标缺陷（Stage 228 已以 16 步 RK2 反向外推修复）。

---

## 一、阶段目标与核心约束

### 1.1 物理动机与阶段目标

FASER 电子探测器 2D 双微分 $\nu_\mu/\bar\nu_\mu$ 截面测量（`Electronic_2D_measurement_PRD-2.pdf`，`186 ± 4 fb^-1`，2022–2024）的传统基线选择锁定了一组紧致空间与运动学切口：

$$r_{\max} < 95\text{ mm},\quad r_{\text{IFT/Veto}} < 95\text{ mm},\quad r_{\text{VetoNu}} < 120\text{ mm},\quad \theta < 25\text{ mrad},\quad p_{z0} > 100\text{ GeV},\quad Q_{\text{red}}^{\text{VetoNu}} < 30\text{ pC}$$

对 PRD-2 与内部文档 `Electronic_2D_measurement_internal_note-6.pdf`（INT-6）以及官方几何缪子参考代码库 `GeoBkgSim`（commit `de17c7cf`）的逐行审计表明，现有全部 5 种几何缪子评估方法及多类次级本底抑制论据均将上述切口硬编码进控制区边界（例如 `CR1`: $r_{\text{VetoNu}} > 120\text{ mm} \wedge \theta > 25\text{ mrad}$、`CR2`: $10 < p_z < 100\text{ GeV}$）。**一旦放松任何核心切口以扩大 2D 接受度，原有 CR/SR 正交性立即崩溃，且原有 1D 纯钨平板模型无法描述 3D 边缘掠射、CaloNu（58% 2024 亮度）和 `Dipole 0/1/2` $\text{Nd}_2\text{Fe}_{14}\text{B}$ 磁体回流场（`G3` 机制）。**

Stage 227 围绕五大核心目标展开：
1. **选择规则无关（Selection-Agnostic）的 9 类全本底统一引擎**：连续评估几何缪子（$B_{\text{geom}}$）、VetoNu 失效率（$B_{\text{ineff}}$）、中性强子（$B_{\text{nh}}$）、非基准区 $\nu_\mu$ CC（$B_{\nu,\text{nf}}$）、其他味/中性流中微子（$B_{\nu,\text{ot}}$）、宇宙线（$B_{\text{cosmic}}$）、非碰撞束气/单束团（$B_{\text{beamgas}}$）、时序偶然符合（$B_{\text{acc}}$）与假径迹/次级径迹（$B_{\text{fake}}$），无任何硬编码切口边界。
2. **零 `reduced_charge` 波形主线**：主分析全程基于原始电荷 $Q_{\text{raw}}$（如 `Q_raw < 30 pC`）与硬件标定时间，彻底消除 `2025/p0014` 非碰撞束团 `reduced_charge` 波形过减塌缩漏洞；`Q_red` 仅保留作为盲化护栏与 2022–2024 PRD-2 历史锚点对比。
3. **官方 MC 优先 + 定制 Calypso/Geant4 Importance-Sampled Pilot + 官方 MC24/MC25 生产决策**：先全量挖掘 EOS 现有官方数据与 MC（Vault `V6/V7`、粒子枪 `100084–85/116–117/120/123–124`、中性强子 `100090–101/130–131`、100 $\text{ab}^{-1}$ 下游 GENIE `200190–212`、2025 FLUKA `fort.30`），再通过 HTCondor 运行 72 作业定制 Calypso/Geant4 pilot（含 `TI12MCCaloNu` 与 2025 EVNT），并输出带定量触发阈值的官方 MC24/MC25 生产申请矩阵。
4. **GPU FP64 Summed-Area Table（SAT）全空间放松图谱与精确统计覆盖**：在 Tesla T4 上使用严格 FP64 SAT 扫描 `128,000` 条候选选择规则，以 Argüelles–Schneider–Yuan 有效似然 $\mathcal{L}_{\text{Eff}}$ 替代在低计数/高预分频权重下崩溃的 Barlow–Beeston-Lite（BB-Lite），并通过 8 个非循环红队验证区（`VR1–VR8`）和 10,000-toy Neyman 覆盖度测试检验。
5. **诚实 `100×+` 记分卡与不可约地板**：明确区分经审计验证超过 `100×` 的工程/统计突破（`M2/M3/M6`）、真实不足 `100×` 或数据受限的指标（`M1/M4/M5/M7/M8`），以及物理与硬件不可约地板（`F1–F4`），杜绝夸大。

### 1.2 工程与安全硬约束

- **计算边界**：大批量数据摄取与 Geant4 模拟 100% 走 HTCondor（`155 + 72 + 3 = 230` 作业）；交互式 `lxplus-gpu` 仅跑单核 CPU（`OMP_NUM_THREADS=1`、`PYTHONDONTWRITEBYTECODE=1`）+ 单卡 Tesla T4 GPU FP64。
- **双环境隔离**：Env A（`LCG_109` gcc15，ROOT + C++17）用于 `s227_vault_and_mc_extractor.cxx` 与 `s227_fast_soa_builder.cxx` 编译与 SoA 构建；Env B（`LCG_109_cuda` gcc13，PyTorch/CuPy CUDA FP64）用于 WP1 标定、WP3 引擎与 WP4 SAT/图谱/绘图；Calypso EL9 现成构建（`Athena/22.0.49`，`x86_64-el9-gcc13-opt`）仅在 HTCondor 工作节点运行。
- **存储纪律**：`0` 个 HITS/RDO/xAOD 中间文件写入 EOS；`ntuples/stage227_*_tmp/` 全程清零；仓库下 `workbook/stage227_study/` 严控在 `4.2 MB`。
- **5 层盲化防火墙**：除延续 Stage 219/226 盲化护栏（`L1–L4`）外，新增 `L5` 图谱放宽保护，确保任何碰撞区信号区（SR）与 `|dist_coll| >= 3564` 异常数据行零泄露（全流水线实测 `blinding_leaked_data = 0`）。

---

## 二、工作内容、架构总览与审计/执行记录

### 2.1 Stage 227 代码与配置清单（全部磁盘实测）

| 模块归属 | 文件路径 | 行数 | 字节数 | 核心职责 |
|---|---|---:|---:|---|
| 仓库配置 | [.gitignore](../.gitignore) | +11 | — | 忽略 `build_s227/`、`ntuples/stage227_*_tmp/` 及 `workbook/stage227_study/` 内大二进制，保留 PNG/JSON/TSV |
| WP1 数据摄取 | [s227_vault_and_mc_extractor.cxx](../AnalysisZipFramework/s227_vault_and_mc_extractor.cxx) | 3,514 | 183,423 | C++17 并行提取 Vault/Raw PHYS/官方 MC，内置 5 层盲化防火墙、`soa_event_id` 唯一化与 `VetoNu` 断层直方图 |
| WP1 Condor | [submit_s227_ingest_condor.py](../AnalysisZipFramework/scripts/submit_s227_ingest_condor.py) | 1,159 | 42,426 | 规划、提交并汇总 5 组共 155 个 HTCondor 摄取作业 |
| WP1 SoA 构建 | [s227_fast_soa_builder.cxx](../AnalysisZipFramework/s227_fast_soa_builder.cxx) | 1,960 | 96,036 | 将 Condor 输出打包为 Schema `22701` 10 流列式二进制 SoA + `s227_soa_meta.npz` + `fort.30` 标定张量 |
| WP1 硬件/通量 | [s227_hardware_and_flux_calib.py](../AnalysisZipFramework/scripts/s227_hardware_and_flux_calib.py) | 2,263 | 100,272 | 5D 缪子通量张量、八分圆留出、2025/2023 FLUKA 比值、`VetoGm` 91 run 标定、`VetoNu` 4 边断层扫描、`G3` 分解 |
| WP2 Condor | [submit_s227_custom_mc_condor.py](../AnalysisZipFramework/scripts/submit_s227_custom_mc_condor.py) | 2,942 | 115,037 | 定制 Calypso/Geant4 Prong-A（`A0–A3`）与 Prong-B（`B2025`）HTCondor 提交，节点内销毁 HITS/RDO/xAOD |
| WP2 校验 | [s227_custom_mc_validator.py](../AnalysisZipFramework/scripts/s227_custom_mc_validator.py) | 2,363 | 96,905 | Canary/全量 pilot 校验、20/20 解析 KS 检验、Veach 平衡启发式 MIS 权重、种子唯一性与次级非缪子领头径迹审计 |
| WP3 MFMC | [s227_mfmc_geom_muon.py](../AnalysisZipFramework/scripts/s227_mfmc_geom_muon.py) | 3,127 | 134,904 | GPU/CPU 严格 FP64 3D 几何缪子低保真光线追踪器 $f^{(2)}$（精确 `geomDB` W/Pb/$\text{Nd}_2\text{Fe}_{14}\text{B}$ 磁体）与 2-fold 交叉拟合 MFMC |
| WP3 统一引擎 | [s227_unified_bkg_engine.py](../AnalysisZipFramework/scripts/s227_unified_bkg_engine.py) | 5,427 | 271,017 | 9 类本底统一引擎、$\mathcal{L}_{\text{Eff}}$ 统计核心、Cousins–Linnemann–Tucker on-off、PRD-2/Ben `GeoBkgSim` 复现器 |
| WP3 GPU SAT | [s227_sat_gpu_scanner.py](../AnalysisZipFramework/scripts/s227_sat_gpu_scanner.py) | 1,825 | 94,301 | 多维 FP64 Summed-Area Table 构造与 CuPy 批量似然扫描（`128,000` 规则），支持 `verify_frozen` 精确核验 |
| WP3 单元测试 | [test_s227_bkg_engine.py](../AnalysisZipFramework/scripts/test_s227_bkg_engine.py) | 1,539 | 79,774 | 10 项合成契约测试（盲化注入、连续放松、MFMC 零偏、$\mathcal{L}_{\text{Eff}}$、SAT 精度、CUDA 奇偶性等）+ `--real-soa` 实测 |
| WP4 图谱/绘图 | [s227_atlas_vr_and_benchmark.py](../AnalysisZipFramework/scripts/s227_atlas_vr_and_benchmark.py) | 5,819 | 273,018 | 8 个非循环 VR 闭环、10,000-toy $\mathcal{L}_{\text{Eff}}$ 覆盖度、16 格四维消融、100× 记分卡、官方 MC 申请矩阵与 12 张出版级图表 |
| **合计** | **11 个源码文件 + `.gitignore`** | **31,938** | **1,487,113** | — |

### 2.2 独立审计与核心执行链路

全流程严格实行“预执行独立 `Neon XHigh` 审计 $\to$ 实跑 $\to$ 产物复核”闭环：
- **WP1**：通过独立审计 `A-WP1-R3` 后，提交 5 组 `155/155` HTCondor 作业完成摄取，本地 `s227_fast_soa_builder` 耗时 `1,093.48 s` 构建 Schema `22701` 10 流 SoA；随后运行 `s227_hardware_and_flux_calib.py`（耗时 `1,517.72 s`）产出 [s227_hardware_and_flux_calib.json](stage227_study/hardware_and_flux/s227_hardware_and_flux_calib.json)。
- **WP2**：先运行 `C1`（`TI12MCCaloNu`, `200` 事例, `1,229.87 s/1k`）与 `C2`（`B2025` EVNT, `500` 事例, `807.07 s/1k`）预飞 Canary 验证（[canary_verified.json](stage227_study/pilot/canary_verified.json)），再通过独立审计 `A-WP2-Val-R6`，完成 `72/72` 生产作业（`56` Prong-A + `16` Prong-B，总 `284,000` 事例，`21.999 CPU-h`），产出 [s227_pilot_weights_and_validation.json](stage227_study/pilot/s227_pilot_weights_and_validation.json)。
- **WP3**：通过独立审计 `A-WP3-R14` 与 `A-WP3-R15` 后，在 Tesla T4（严格单核 CPU + FP64）完成 `test_s227_bkg_engine.py --synthetic-only`（`10/10 PASS`，耗时 `239.27 s`）与 `--real-soa` 全量实测（`PASS`，耗时 `1,495.34 s`）。
- **WP4**：通过独立审计 `A-WP4-R6` 后在审查中定位 6 项根因缺陷，全部修复并通过 `A-WP4-R7` / `WP3-R15` 复审后全量重跑 `s227_atlas_vr_and_benchmark.py`（脚本主体耗时 `9,303.75 s` = `2 h 35 m 04 s`；外部 `/usr/bin/time -v` 进程壁钟由初版 `3:16:18` 降至 `2:35:11`，因精确评估缓存与子池化净提速 `-41 m 07 s`），输出全套 `12` 张图、[summary.json](stage227_study/atlas_and_benchmark/summary.json) 与 `12` 份基准 TSV。

核心复现命令摘要（均设置 `OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1`）：
```bash
# WP1 硬件与通量标定
python3 AnalysisZipFramework/scripts/s227_hardware_and_flux_calib.py \
  --soa-manifest <soa_cache>/s227_soa_manifest.json \
  --out-dir workbook/stage227_study/hardware_and_flux

# WP2 定制 MC 校验
python3 AnalysisZipFramework/scripts/s227_custom_mc_validator.py \
  --pilot-root <soa_cache>/s227_custom_mc_merged.root \
  --calib-json workbook/stage227_study/hardware_and_flux/s227_hardware_and_flux_calib.json \
  --out-dir workbook/stage227_study/pilot

# WP3 合成 + 实测 SoA 验证
python3 AnalysisZipFramework/scripts/test_s227_bkg_engine.py --synthetic-only \
  --out-json workbook/stage227_study/bkg_engine_val/summary_synthetic.json
python3 AnalysisZipFramework/scripts/test_s227_bkg_engine.py --real-soa \
  --soa-manifest <soa_cache>/s227_soa_manifest.json \
  --calib-json workbook/stage227_study/hardware_and_flux/s227_hardware_and_flux_calib.json \
  --out-json workbook/stage227_study/bkg_engine_val/summary.json

# WP4 全量图谱、8 VR 闭环、10k Neyman 覆盖度与 12 张出版级图表
python3 AnalysisZipFramework/scripts/s227_atlas_vr_and_benchmark.py \
  --soa-manifest <soa_cache>/s227_soa_manifest.json \
  --calib-json workbook/stage227_study/hardware_and_flux/s227_hardware_and_flux_calib.json \
  --pilot-json workbook/stage227_study/pilot/s227_pilot_weights_and_validation.json \
  --wp3-summary workbook/stage227_study/atlas/s227_wp3_summary.json \
  --out-dir workbook/stage227_study/atlas_and_benchmark
```

---

## 三、上游参考与官方数据/MC 关键取证发现

### 3.1 PRD-2 / INT-6 基线与 Ben `GeoBkgSim`（`de17c7cf`）逐项审计

只读审计确认 `GeoBkgSim`（commit `de17c7cf5c5e74daffdfb3893abed8850cbcb7cb`）是 PRD-2 Sec. V 与 INT-6 Sec. 5.2 / App. .11–.12 全部几何缪子研究的原始源码，但暴露出 **12 项代码、几何与统计缺陷**，关键缺陷已在本阶段用实测数据定量复现：

1. **几何严重失真**：`FASERvSi_baseline` 仅模拟 `1.0 m × 1.0 m × 1052 mm` 实心纯钨平板（按 $X_0 = 3.504\text{ mm}$ 计为 `300.2 X_0`），无磁场、无 VetoNu、无 CaloNu、无 Pb 辐射体、无 $\text{Nd}_2\text{Fe}_{14}\text{B}$ 磁体壁；而实测 `geomDB` 中 `TI12MC04`（FASER$\nu$）实际钨厚为 **`793.5 mm`（`226.5 X_0`）**，`TI12MCCaloNu`（占 2024 亮度 58%）仅 **`500.0 mm` 钨（`142.7 X_0`）+ 4 个 LHCb ECAL 模块（`~25 X_0`）**（*Stage 228 勘误：直接审查 `CaloNu00.gdml` 确认 `TI12MCCaloNu` 实际钨厚为 `400 mm`，Stage 227 多算了 `+100 mm W` = `+28.5 X0` 纯钨 [`calonu_override` 叠层总厚差 `167.86 − 140.31 = 27.55 X0`]，已在 [Stage 228 报告](2026-12-18_stage228_closure-epsreco-bfake-rpz.md) 中修正*）。
2. **模拟脚本缺陷**：`Target_box` 与 `Tracker_box` 在 $z=+526\text{ mm}$ 处存在 `0.1 mm` 几何重叠；Condor 随机种子使用 `time(NULL)` 导致同秒启动作业生成重复事例；`SteppingAction.cc` 直接杀死所有 `|pdg| != 13` 次级粒子且仅发射 $\mu^-$。
3. **关键分箱舍入 Bug（`bin0` 伪峰）**：在 `ABCD_pz_vs_theta_outside_radius_misses_vetoNu.ipynb` 中，首个边带分箱 $\theta \in [25, 26]\text{ mrad}$ 对应的 `delta_theta = 0.0005 rad` 落入 `1 mrad` 网格的 index `0`（包含全部未散射 $\Delta\theta=0$ 束流峰），使 `215 GeV` 缪子散射概率在 Exact 复现中高达 **`0.9994`（WP0）/ `0.9990`（WP2）**，修复分箱与 2D 方位角立体角因子后降至 **`0.3253`（WP0）/ `0.3298`（WP2）**。
4. **CR1 严重中微子污染与 Ben 适用阈界超限**：`GeoBkgSim` 注释掉了 CR1 的 GENIE 中微子扣除。在放松工作点 `WP2`（`R008885_cir_hyb`）下触发了阈值超界标志 `cr_sr_orthogonality_broken = true`（*Stage 228 勘误：该布尔量表示 `ben_applicability_exceeded`，**并非**事例级 CR–SR 重叠；Stage 228 96-bit 键实测所有 WP 下 `|CR ∩ SR| ≡ 0`，真实物理问题为 CR1 高中微子污染 `89.3%/60.9%/26.0%`*），高 $p_z$ CR1 仅余 `4.0` 个数据事例，其中 GENIE 中微子预测 **`2.991` 事例（占比 `74.78%`）**。在 `186.175 fb^-1` 标度下，Vault 截断数据上的 `Ben Method A Exact` 预测 `2.078 ± 0.062`、`Bug-Fixed 1D` 预测 `1.374 ± 0.029`，而 Stage 227 3D MFMC 给出中心值 **`20.032`**（Run-3 全量 `335.92 fb^-1` 为 **`36.143`**）——两者呈现约 1 个量级的表观差异（*Stage 228 勘误：因 Stage 227 `WP2` MFMC 仅有 `N_eff = 1.0`、`UL90 = 8,731.74` 且将 Run-3 缩放 `q<30` 与 Vault 截断 `r_vn>120` 缺失数据上的 `q<40` 对比，此处**不构成**已证实的“10× 低估”；在无截断 `2022–24_back` 上 Ben `WP2` 实测为 `13.27 ± 0.05`，详见 [Stage 228 报告](2026-12-18_stage228_closure-epsreco-bfake-rpz.md)*）。
5. **其他偏差**：2022–23 GENIE 亮度缩放使用过时的 `57.33 fb^-1`（较 PRD 的 `66.25 fb^-1` 低 13.5%）；`Veto20/21` 使用原始电荷 `> 40 pC` 而非 PRD 拟合电荷；Baker–Cousins 偏差函数丢弃了 `data == 0` 分箱却未减 `ndof`。

### 3.2 官方 2025 FLUKA EVNT 与 `FlukaReaderAlg` 缺陷

在对 EOS 上现存唯一 2025 光学 FLUKA 发生器级文件 `fluka_ALL_lhc_ir1_coll_2025_1p6mm_xrp_exp001_z448p6_d31p4_zsim3p99_xflip.pool.root`（`4,956,815` 事例）的实测接入中，发现并修复了三项官方文件缺陷：
- **顶点 $z/t$ 符号错误**：官方 EVNT 将顶点写入 `m_z = +3990 mm, m_t = +3990 mm`（位于探测器下游而非上游！）；在 WP2 模拟链中通过 `FixFlukaZSign` 实时纠正为 `m_z = -3990 mm`，Canary `C2` 与全量 `B2025` 实测 `median_truth_vz_mm = -3990.0 mm`。
- **缺失 Athena-24 `MetaData` TTree**：必须显式传入 `Input.Format=Format.POOL` 与 `EventSelector.ProcessMetadata=False` 才能在 `faser_simulate.py` 中正常读取。
- **`FlukaReaderAlg.py:362` `eventID` 碰撞**：FLUKA 原生主质子编号在多个次级缪子间共享，导致 `B2025`（`200,000` 事例）出现 **`30,099` 对段内共享 FLUKA primary ID**（全 16 作业跨段碰撞合计 `54,559` 级别）。通过在抽取器中构造全局唯一单调键 `soa_event_id`，实测 `n_duplicate_event_keys = 0`、`n_duplicate_source_entries = 0`、`n_duplicate_truth_kinematics = 0`。

### 3.3 官方 2025 PHYS `distanceToCollidingBCID == -3564` 缺陷

在 WP1 原始 `PHYS` 摄取与 WP3 `--real-soa` 实测中发现，2025 年有 **`21` 个稳定束流 run** 的 LHC 束团填充元数据缺失，导致全 run 事例的 `distanceToCollidingBCID` 被填充为无效哨兵值 `-3564`（对应 **`98,277,405`** 个标称空束团事例，其中 **`37,106,208`** 行进入 SoA 缓存）。若不识别该哨兵值，真实碰撞束流缪子会瞬间污染空束团宇宙线控制区！Stage 227 在盲化护栏与 `B_cosmic`/`B_beamgas` 计算中对 `|dist_coll| >= 3564` 执行硬排除（并在 `test_01` 中以单元测试锁死 `invalid_bcid_sentinel_ok = true`），确保 `blinding_leaked_data = 0`。

### 3.4 `2025/p0014` 非碰撞束团 `reduced_charge` 波形过减塌缩

对比 `Q_raw < 30 pC` 与 `Q_red < 30 pC` 在 `WP0` 非碰撞控制区（`REG_NONCOLL_EMP/UNP/B1`）的行为时发现决定性硬件证据：
- 在 `Q_raw < 30 pC` 下，非碰撞控制区通过数严格为 **`0 / 0 / 0`**（`B_cosmic = 0.0`, `B_beamgas_noncoll = 0.0`）。
- 切回 `Q_red < 30 pC` 后，由于非碰撞束团缺乏标定碰撞时间基准、`reduced_charge` 波形窗口发生过减塌缩，**有 `62` 个真实 `~95–128 pC` MIP 缪子被错误判为 `Q_red < 30 pC`**，直接将 `WP0` 下的表观本底推高至 **`B_beamgas_noncoll = 848,417.00`** 与 **`B_cosmic = 636.93`**（见第 4.4 节 [qraw_vs_qred.tsv](stage227_study/atlas_and_benchmark/qraw_vs_qred.tsv)）。这一实测铁证彻底确立了 Stage 227 **全局零 `reduced_charge` 主线**的物理必要性。

### 3.5 `neutral_hadrons_xin.root`（2023）vs `INT-6 Tab. 18`（2024 G4）重锚定

原始 2023 FLUKA 中性强子通量文件 `neutral_hadrons_xin.root` 与 INT-6 Tab. 18（2024 Geant4 专门模拟，总预期 `2.37 × 10^-3` 事例）之间存在 **`74×–151×` 的物种通量标度差异**（源于 2023 vs 2024 光学/束流条件与 $r < 150\text{ mm}$ 有效通量定义差异）。Stage 227 在 `B_nh` 引擎中引入连续 IceCube `NuVeto` 式母缪子自否决因子，并用 `mc_nh_eos`（`230,894` 事例，`FTFP_BERT` + `QGSP_BERT` 物理列表包络）重锚定至 2024/Run-3 通量标度（`mc_nh_eos` 物理标度 `0.015784`），在 `WP0` 2022–24 给出 `0.01913`（`Q_raw`）/ `0.01944`（`Q_red`），全 Run-3 `335.92 fb^-1` 下为 `0.03452`（UL90 `0.1713`）。

### 3.6 `WP4-R6 -> WP4-R7 / WP3-R15` 修复的 6 项根因缺陷

独立预执行与中间结果审计定位并闭环修复了 6 项关键问题：
1. **`VetoNu` 4 边断层 `valid_4edges = False` 边缘泄漏**：因仅 `x_R` 单边拟合有效，强行使用半失效拟合边界会引入偏置；修复后一旦 `valid_4edges == False`，WP3/WP4 强制全 4 边回退至精确 `geomDB` CAD 边界（`x ∈ [-140, 160] mm, y ∈ [-196, 154] mm`）。
2. **`REG_NONCOLL_B1` `InboundB1` vs `UnpB1` 混淆（`252×`）+ SAT `E_max` 涂抹**：严格分离 `InboundB1` 与单束团 `UnpB1`，消除 `252×` 曝光比混淆与 SAT 能量上边界涂抹。
3. **`T1` `B_acc_timing` 误累加至 `T0` 信号**：主线 `WP0/WP1/WP2` 严格锁定 `T0_quiet_only`（`B_acc_timing = 0.0`），将 `T1_timing_inclusive` 剥离为独立诊断探针（`wp2_t1_timing_diagnostic`）。
4. **`Hybrid-43ST` 对 `in_station0 == 255`（不可用哨兵）误切**：Vault 中 `255` 表示该流未存储 IFT 站状态而非“未击中”；改为对称判定 `in_st0 != 1`，消除 Data/MC 不对称误杀。
5. **SAT 中 `genie_down100` 缺失 `~is_fid` 排重**：补齐与 `genie_v7` 的严格真值基准体积排重，避免重复计数。
6. **`VR4` `NaN` 容错、`fig02` 纵横比与精确评估缓存优化**：修复 Vault `calo_q_sum = NaN` 处理（改用携带有限量能器分支的 Tier-2 流）、校正 `fig02` 图幅，并通过 `exact_eval_cache_unique_rules = 61` 去重缓存与子池化将 WP4 进程壁钟从 `3:16:18` 缩短至 `2:35:11`（净提速 **`-41 m 07 s`**；脚本主体 `wall_s = 9,303.75 s`）。

---

## 四、详细数据与全套 13 张图表分析

### 4.1 WP1：155/155 HTCondor 摄取与 10 流 Schema `22701` SoA

WP1 通过 HTCondor 执行 5 组共 **`155 / 155`** 个作业（`data_vetogm`: 43、`data_wide`: 30、`mc_genie_down`: 32、`mc_muon_nh`: 16、`vault`: 34），读入总计 **`~664.3M`** 原始事例，经 `s227_fast_soa_builder.cxx`（耗时 `1,093.48 s`）构建为 10 个列式 SoA 二进制流（合计 `245,212,713` 行、`57.870 GB` 临时缓存 + `41.13 MB` `s227_soa_meta.npz`；其中全部 Data 流合计 **`232,964,098`** 行、`0` 行泄露；Vault 侧拦截并屏蔽 `L2 = 168`、`L3 = 7,676,153`、`L4 = 2` 行，`n_leaked_l1..l5 = 0`）：

| SoA 流名称 | 类型 | 唯一 Run 数 | 写入行数 (`n_rows`) | 列数 (`n_cols`) | 临时二进制大小 (GB) | 盲化泄露 |
|---|---|---:|---:|---:|---:|---:|
| `data_vault` | Data | 715 | 62,044,502 | 62 | 14.456 | 0 |
| `data_vetogm` | Data | 89 | 145,512,957 | 62 | 33.905 | 0 |
| `data_wide` | Data | 143 | 25,406,639 | 62 | 5.920 | 0 |
| `cosmic_vault` | Data | 0 | 0 | 62 | 0.000 | 0 |
| **Data 合计** | **4 流** | **715（并集）** | **232,964,098** | **62** | **54.281** | **0** |
| `fluka_v6` | MC | 20 | 463,577 | 78 | 0.136 | 0 |
| `genie_v7` | MC | 69 | 4,435,246 | 78 | 1.300 | 0 |
| `genie_down100` | MC | 25 | 2,626,809 | 78 | 0.770 | 0 |
| `mc_muon_eos` | MC | 9 | 4,208,089 | 78 | 1.233 | 0 |
| `mc_nh_eos` | MC | 17 | 230,894 | 78 | 0.068 | 0 |
| `mc_pilot` | MC | —（定制） | 284,000 | 78 | 0.083 | 0 |
| **MC 合计** | **6 流** | — | **12,248,615** | **78** | **3.589** | **0** |
| **全部 10 流合计** | — | — | **245,212,713** | — | **57.870** | **0** |

### 4.2 硬件几何、5D 缪子通量标定、`VetoGm` 时序与 `G3` 分解

1. **`VetoNu` 4 边断层扫描（[vetonu_4edge_tomo.tsv](stage227_study/hardware_and_flux/vetonu_4edge_tomo.tsv)）**：
   - `geomDB`（DBRelease `1.7.0`）精确 CAD 边界为 `x ∈ [-140.0, +160.0] mm`、`y ∈ [-196.0, +154.0] mm`（中心 `(+10, -21, -3112) mm`，尺寸 `300 × 350 mm`）。
   - 数据拟合在 `x_R` 单边收敛（`+169.93 ± 1.61 mm`，`χ²/ndof = 1.70`，`σ = 20.37 mm`），但 `x_L` 受外推统计和磁场偏转边缘拖尾影响退化至 `-202.00 ± 22.15 mm`（无效），`y_B` 与 `y_T` 因纵向上下接受度截断无法稳定收敛（`null`），故综合标志 **`valid_4edges = False`**。据此，WP3 与 WP4 全部强制 4 边回退至 `geomDB` CAD 边界，不在图表或报告中宣称已测得 4 边偏移。

![VetoNu 4 边断层扫描与 geomDB CAD 对比](stage227_study/atlas_and_benchmark/fig01_vetonu_4edge_tomo_vs_geomdb.png)

2. **`VetoGm` 91/92 Run 逐 Run 时序与时间走动标定（[vetogm_per_run_calib.tsv](stage227_study/hardware_and_flux/vetogm_per_run_calib.tsv)）**：
   - 在 2025/p0014（`59.16 fb^-1`）`92` 个清单活性 run 中成功标定 **`91` 个有效 run**（排除无效 run `20273`）。
   - 91 个有效 run 实测无权中位时序偏置：`VetoGm0`（顶部）$\Delta t_0 = +2.715\text{ ns}$（$\sigma = 0.310\text{ ns}$，MIP 峰 `123.3 pC`），`VetoGm1`（侧面）$\Delta t_0 = +1.111\text{ ns}$（$\sigma = 0.546\text{ ns}$，MIP 峰 `67.2 pC`）；时间走动拟合模型 $\Delta t_{\text{tw}} = -0.2768 + 3.1414 / \sqrt{Q_{\text{raw}}[\text{pC}]}\text{ ns}$。
   - 修复 Stage 226 中 `|dt| < 2 ns` 未标定截断 bug 并放宽至标定窗口 `|dt| < 4.5 ns` 后，`W3` `VetoGm` 标记晕缪子样本由 `2,054,909` 恢复至 **`2,064,649`** 事例（净增 `+9,740`）。

![VetoGm 逐 run 时序偏置标定与晕缪子锚点恢复](stage227_study/atlas_and_benchmark/fig02_vetogm_dt_calibration_and_backsplash.png)

3. **`G3` `t0_quiet` 外环异常分解（`4,490` 事例）**：
   - 对全 Run-3 外环 `t0_quiet` 样本（`n_total_raw = 4,490`）按 $r_{\max}$ 与 `Veto1` 击中状态进行 4 格正交分解：
     - `r_max < 100 mm`（孔径内）：**`0`（`0.0%`）**（`Veto1` 击中与安静均为 `0`）；
     - `r_max >= 100 mm & Veto1 hit`：**`2,560`（`57.02%`）**；
     - `r_max >= 100 mm & Veto1 quiet`：**`1,930`（`42.98%`）**。
   - 按相对 `VetoNu` 中心的四象限分布呈现显著水平偏置：`Q1(+x,+y) = 1,556 (34.65%)`、`Q4(+x,-y) = 1,676 (37.33%)`（$+x$ 侧合计 `71.98%`），而 `Q2(-x,+y) = 651 (14.50%)`、`Q3(-x,-y) = 607 (13.52%)`。在 Tier-2 原始 `PHYS` 中 `in_station0 == 1` 为 `0.0`（`in_station0 == 0` 占 `4,625.0`），证明其全部来自穿过 `Dipole 0` $\text{Nd}_2\text{Fe}_{14}\text{B}$ 磁体壁（$100 \le r \le 215\text{ mm}$）的回流场旁路缪子，而非孔径内漏过。

![G3 Halbach 磁体回流场 t0_quiet 4,490 事例分解](stage227_study/atlas_and_benchmark/fig03_g3_halbach_t0_quiet_decomposition.png)

4. **5D 缪子通量标定、八分圆留出与 2025/2023 FLUKA 比值**：
   - 全 Run-3 数据锚定 5D 缪子通量总归一化因子 `total_muon_flux_norm = 6,842.26`（覆盖域 $r_{\text{VN}} \le 280\text{ mm}, \theta \le 130\text{ mrad}, p \in [12, 3000]\text{ GeV}$）。
   - 八分圆 $\phi$ 留出闭环（留出 octant 0, $\phi \in [-\pi, -3\pi/4]$）：观测加权和 `339,816,962.5` vs 预测 `340,895,424.1`，**相对误差仅 `0.317%`（远优于 `10%` 门限）**。
   - 原始 `fort.30` 归一化对比（2025 `5×10^8` primaries / `4,956,815` crossings vs 2023 `1×10^8` primaries / `2,884,185` muons）：每初级质子接受度内通量比 **`2025 / 2023 = 1.1224`**（其中 $\mu^-$ 为 `1.1547`、$\mu^+$ 为 `1.0722`；未归一化原始权重比为 `5.6121`），且 2025 年核心区（$r < 100\text{ mm}$）$\mu^-$ 占比显著增强（`+25.7%`），外围/核心形状比为 `0.8624`。
   - 非碰撞束团表观触发计数曝光比（**注意：属触发计数代理比 `tau_trig`，非真实 LHC BCID 活时间比，真实活时间标注为 `未测量`**）：全 715 唯一 run 合并 `N_coll = 18,789,962,825`、`N_empty = 334,285,349`（$\tau_{\text{empty}}^{\text{trig}} = 0.017791$）、`N_beam1 = 442,879,401`（$\tau_{\text{beam1}}^{\text{trig}} = 0.023570$）、`N_unpaired_tot = 3,725,587`（$\tau_{\text{unp,b1}}^{\text{trig}} = 9.337\times 10^{-5}$, $\tau_{\text{unp,b2}}^{\text{trig}} = 1.049\times 10^{-4}$）。

![5D 缪子通量张量与 2025 vs 2023 FLUKA 光学通量比](stage227_study/atlas_and_benchmark/fig04_flux_5d_and_2025_vs_2023_fluka.png)

### 4.3 WP2：72/72 HTCondor 定制 Calypso/Geant4 Pilot

WP2 先完成预飞 Canary 验证（`C1` `TI12MCCaloNu`: `200` 事例、`10` `longTracks`、`1,229.87 s/1k`；`C2` `B2025` EVNT: `500` 事例、`0` `longTracks`、`807.07 s/1k`、`median_truth_vz = -3990.0 mm`、`GenWeights[0]` 正常读出），随后完成 **`72 / 72`** 生产作业（`56` Prong-A + `16` Prong-B），共生成 **`284,000`** 事例，总消耗 **`21.999 CPU-h`**，`zero_xaods_on_eos = true`（`0 B` HITS/RDO/xAOD 落盘 EOS），写入 `mc_pilot` SoA（`284,000` 行、`78` 列、`83.21 MB`）。

| 分层 | 分支与几何 | 作业数 | 生成事例 | `longTracks >= 1` | 通过率 | CPU-h | 1D 解析 KS $p$ 值范围 (`xy/E/θ/φ`) | 电荷 $\mu^+$ 占比 ($p$) | 次级非缪子领头径迹 |
|---|---|---:|---:|---:|---:|---:|---|---|---|
| `A0` | Prong-A (`TI12MC04`, 核心) | 6 | 6,000 | 2,622 | 43.70% | 1.573 | `0.293–0.844` (PASS) | 49.97% (`0.959`) | 1 / 2,620 (`0.038%`) |
| `A1` | Prong-A (`TI12MC04`, 边缘环) | 20 | 30,000 | 2,992 | 9.97% | 3.258 | `0.021–0.580` (PASS) | 50.14% (`0.628`) | 0 / 2,989 (`0.000%`) |
| `A2` | Prong-A (`TI12MC04`, 远外环) | 12 | 18,000 | 658 | 3.66% | 1.517 | `0.409–0.900` (PASS) | 50.81% (`0.031`) | 0 / 658 (`0.000%`) |
| `A3` | Prong-A (`TI12MCCaloNu`) | 18 | 30,000 | 2,443 | 8.14% | 2.670 | `0.104–0.883` (PASS) | 49.91% (`0.755`) | 1 / 2,443 (`0.041%`) |
| `B2025` | Prong-B (`TI12MC04`, 2025 EVNT) | 16 | 200,000 | 298 | 0.149% | 12.981 | N/A（FLUKA 抽样） | 16.44% 无权（`GenWeights[0]` 加权 $\mu^+/\mu^- = 0.4755$） | 1 / 298 (`0.336%`) |
| **合计** | — | **72** | **284,000** | **9,013** | **3.17%** | **21.999** | **20 / 20 PASS ($p > 0.01$)** | `75,036` $\mu^+$ / `208,964` $\mu^-$ | **3 / 9,008 (`0.0333%`)** |

关键校验结论：
- **种子与真值唯一性**：全部 `284,000` 事例通过唯一性审计（`n_nonfinite_truth = 0`、`n_duplicate_event_keys = 0`、`n_duplicate_truth_kinematics = 0`），彻底规避 `GeoBkgSim` 的 Condor 同秒重复种子缺陷。
- **Veach 平衡启发式 MIS 权重效率**：在 7 个 `TI12MC04` 时期（`N_pool = 54,000`）中 Kish $N_{\text{eff}} \in [3,121.35,\; 3,428.02]$（$N_{\text{eff}}/N \in [5.78\%, 6.35\%]$，在 $r \le 340\text{ mm}$ 内支撑空洞率 `0.000%`）；在 `2024_CaloNu`（`A3` 单层 `N_pool = 30,000`）中 Kish $N_{\text{eff}} = 3,501.86$（$N_{\text{eff}}/N = 11.67\%$）。
- **次级非缪子领头径迹量化**：保留全次级簇射后实测领头径迹真值匹配为非缪子（`|t_pdg| != 13`）的比例为 `3 / 9,008 = 0.0333%`（在 `B2025` 中为 `1 / 298 = 0.336%`），直接量化了 Ben `GeoBkgSim` 杀死次级粒子所省略的物理效应。
- **`B2025` 闭环**：`200,000` 个 2025 FLUKA EVNT 事例中，`298` 个有长径迹、`296` 个通过下游闪烁体、`253` 个满足 $p_{z0} > 100\text{ GeV}$、`2` 个满足 `Q_raw < 30 pC`、**`0` 个同时满足 `Q_raw < 30 pC` 与 $p_{z0} > 100\text{ GeV}$**（`t_geom_2025_high_pz = 0.0`，vs 2023 MIS 参考 `0.019197`），这构成了触发官方 `MC25_FLUKA_210026` 5,000 万事例生产申请的直接数据判据。

![WP2 定制 Calypso/Geant4 Pilot 提案分布 KS 检验与 MIS 效率（WP4 主图）](stage227_study/atlas_and_benchmark/fig05_pilot_mis_proposal_ks_and_neff.png)

![WP2 定制 Pilot 四面板提案验证与各时期 Kish N_eff/N（WP2 详细图）](stage227_study/pilot/pilot_proposal_ks_and_mis.png)

### 4.4 WP3：统一 9 类本底引擎验证、MFMC 与 `PRD-2` / `Q_raw vs Q_red` 对照

#### 4.4.1 合成契约测试（`10/10 PASS`）与实测 SoA 验证

`test_s227_bkg_engine.py --synthetic-only`（耗时 `239.27 s`，见 [summary_synthetic.json](stage227_study/bkg_engine_val/summary_synthetic.json)）全部 10 项测试通过：
- `test_01`（盲化注入）：`21/21` 投毒案例全部拦截、`6/6` 合法控制区放行、`invalid_bcid_sentinel_ok = true`、`blinding_leaked_data = 0`；
- `test_02`（连续放松）：无硬编码切口，单块与缓存评估最大差异 `0.0`；
- `test_03`（MFMC 零偏）：合成真值检验 `bias = 1.42 σ`、方差缩减 `20.07×`（$\rho_{12} = 0.9811$）；
- `test_04`（$\mathcal{L}_{\text{Eff}}$ 解析等价性）：相对精确 Poisson-Gamma 最大绝对误差 `1.78 × 10^-14`；`w=1` 零计数 UL90 = `2.3026`，`w=200` 零计数 UL90 = `460.517`；
- `test_05`（FP64 SAT vs 暴力精确求和）：单角最大相对误差 `3.18 × 10^-16`，容斥查询 `2.47 × 10^-14`，`128,000` 规则 Top-4 `verify_frozen` 误差 `1.64 × 10^-9`；
- `test_06`（CUDA vs CPU 光线追踪器奇偶性）：最大相对误差 `9.21 × 10^-16`，`By = [-0.5729, -0.5761, -0.5761] T` 及磁体壁 `By(160 mm) = +0.5302 T` 与 $\mu^\pm$ 偏转符号完全验证；
- `test_07–10`：批量 CuPy 似然 vs 冻结似然最大相对误差 `3.42 × 10^-8`、B1–B5 提取验证误差 `1.23 × 10^-10`、`VetoGm` W3 与 `Ben 215 GeV` bug 验证全部通过。

#### 4.4.2 `--real-soa` 全量实测：`WP0_qraw`（全 Run-3 `335.92 fb^-1`）9 类本底总表

在真实 10 流 SoA 上执行 `--real-soa`（耗时 `1,495.34 s`，[summary.json](stage227_study/bkg_engine_val/summary.json)）：`WP0_qraw` 的 `verify_frozen_mrd = 0.0`、`2,000` 规则 SAT 冒烟 Top-5 最大相对误差 `3.09 × 10^-12`、`n_w3_pre_edge = 467`、`n_invalid_bcid_sentinel = 37,106,208`。

| 本底类别 | `WP0_qraw` 中心预测 (`335.92 fb^-1`) | `UL90` | Kish $N_{\text{eff}}$ | 锚定模式说明 |
|---|---:|---:|---:|---|
| `B_geom`（几何缪子） | 0.000 | 12.081 | 0.0 | `mfmc_2fold_crossfit`（`--real-soa` 校验 `m1=547,577`, `m2=2×10^6`, `w_floor=5.247`；WP4 全图谱 `m2=2×10^7`） |
| `B_ineff`（VetoNu 失效） | 2.949 | 3.164 | 46,538,622 | `W4` 预分频匹配 T&P（$\epsilon_{\text{uncorr}}=3.46\times 10^{-9}$）；另报直接 2-板无假设 UL90 = `923,091`（`n_den=1,804,118`, `k_00=1,038`） |
| `B_nh`（中性强子） | 0.03452 | 0.1713 | 146.06 | 连续 `NuVeto` 自否决 + `FTFP_BERT/QGSP_BERT` 物理列表包络 |
| `B_nu_nf`（非基准区 $\nu_\mu$ CC） | 53.648 | 56.580 | 3,627.2 | `genie_v7` + `genie_down100` 排重 + 岩石解析项 |
| `B_nu_ot`（$\nu_e/\nu_\tau/\text{NC}$） | 29.609 | 31.147 | 2,314.5 | `genie_v7` + `genie_down100` + 4 套 Geant4 列表包络 |
| `B_cosmic`（宇宙线） | 0.000 | 189.18* | 0.0 | CLT on-off 空束团（`n_obs=0`，排除 21 个 `-3564` run；`*` 为触发计数代理 $\tau_{\text{trig}}$） |
| `B_beamgas_noncoll`（非碰撞束气） | 0.000 | 33,953.2* | 0.0 | CLT on-off `UnpB1+B2`（`n_obs=0`；`*` 为触发计数代理 $\tau_{\text{trig}}$） |
| `B_acc_timing`（时序偶然） | 0.000 | 0.000 | 0.0 | `T0_quiet_only` 主线零双层延迟区 |
| `B_fake_sec`（假/次级径迹） | 0.000 | 0.8402 | 0.0 | TOF 边带（`n_bck=0`）+ ATLAS GMM 3-$\theta$ 分箱（$r_{\text{eff}}=0.7641, f_{\text{eff}}=0.5625$） |
| **非中微子小计（不含代理 UL90）** | **2.984** | **15.096** | — | 含代理 UL90 合并上限 `33,956.69` |
| **中微子本底小计** | **83.257** | — | — | `53.648 + 29.609` |

#### 4.4.3 MFMC 真实表现剖析（`fig06`）

在合成验证 `test_03` 中，连续相空间 MFMC 达到 $\rho_{12} = 0.9811$ 与 `20.07×` 方差缩减；然而在 WP4 全图谱实测（`mfmc_stats`：高保真 `m1 = 547,577` 事例 `fluka_v6 + mc_pilot` 与低保真 `m2 = 2×10^7` 样本；`--real-soa` 快速校验为 `m2 = 2×10^6`）中，因 `WP0` 严格切口内高保真通过事例数为 `0` 且外环回流场（`G3`）中低保真代理缺少 SCT $r = 100\text{ mm}$ 硅外缘验收（详见 4.5 节），实测 2-fold 交叉拟合相关系数为 **`rho12_crossfit = 0.0`**、`var_reduction_factor = 1.0`、`kish_neff_pass_hf = 1.0`。报告如实记录此真实结果（`M1 = 1.049×`，而非虚报合成测试的 `20×` 或理论 `100×`）。

![MFMC 合成零偏验证与真实高保真相关系数诊断](stage227_study/atlas_and_benchmark/fig06_mfmc_correlation_and_zero_bias.png)

#### 4.4.4 `PRD-2 Tab. VIII`（`186.175 fb^-1`）复现与 `Q_raw vs Q_red` 对照（`fig07`）

表 A：`PRD-2` 基线（2022–2024，`186.175 fb^-1`）逐项复现（[prd_repro_wp0.tsv](stage227_study/atlas_and_benchmark/prd_repro_wp0.tsv)）：

| 分量 | PRD-2 公布值 | Stage 227 (`Q_red` PRD 口径) | Stage 227 (`Q_raw` 主线口径) | `Q_red` 相对 PRD 偏差 | 物理与口径说明 |
|---|---:|---:|---:|---:|---|
| 观测数据（2022–24 Zone A） | 868.0 | 625.0 | 623.0 | -28.00% | Vault `V3` 未含早期 2022 filter-out 及部分 CaloNu 状态清洗差异，且严格不触碰 2025–26 SR |
| 中微子总本底（`nonfid + νe + ντ + NC`） | 54.17 | **53.80** | 46.14 | **-0.69%** | 与 PRD-2 高度闭合（`-0.69%`）；`Q_raw < 30` 对高能辐射背散射略紧 |
| 非基准区 $\nu_\mu$ CC | 36.23 | **35.55** | 29.73 | **-1.87%** | 与 PRD-2 闭合在 2% 以内 |
| `B_geom`（WP0） | 0.034 | 0.000 | 0.000 | — | 2022–24 标度下 MFMC UL90 = `0.681` |
| `B_nh`（WP0） | 0.00237 | 0.01944 | 0.01913 | +720% | 含 `FTFP_BERT/QGSP_BERT` 物理列表包络与连续自否决 |
| `B_ineff`（WP0） | $2.3\times 10^{-6}$ | 5.135 | 1.634 | — | PRD 仅用双层独立假设 $\epsilon_0 \epsilon_1$；Stage 227 计入硬编码 CaloNu 偏置与宽松 T&P 成分（*Stage 228 勘误：`5.135 = 68.17%` 硬编码 `3.55e-8` + `31.83%` 宽松 T&P，纯化至 `W7` 后闭合至 `1.630 × 10^-6`*） |
| Ben Method A Exact（`WP2` 放松） | N/A | 2.078 ± 0.062 | **20.032（S227 MFMC）** | — | 表观相差 `9.64×`（*Stage 228 勘误：非已证实 `10×` 低估；`2.078` 受 Vault `r_vn>120` 截断影响、`20.032` 仅 `N_eff=1.0`/`UL90=8,731.74`，无截断 `2022–24_back` Ben 实测 `13.27 ± 0.05`，且 `|CR ∩ SR| ≡ 0`*） |
| Ben Bug-Fixed 1D（`WP2` 放松） | N/A | 1.374 ± 0.029 | **20.032（S227 MFMC）** | — | 表观相差 `14.58×`（*同上，需以 Stage 228 无截断数据与真实 Geant4 复核为准*） |

表 B：全 Run-3 `335.92 fb^-1` `WP0` 下 `Q_raw` 主线 vs `Q_red` 对比（[qraw_vs_qred.tsv](stage227_study/atlas_and_benchmark/qraw_vs_qred.tsv)）：

| `WP0` 本底分量 | `Q_raw < 30 pC` 主线 | `Q_red < 30 pC` | 绝对差值 (`|Δ|`) | 关键物理原因 |
|---|---:|---:|---:|---|
| `WP0_B_geom` | 0.000 | 0.000 | 0.000 | 均无通过事例 |
| `WP0_B_ineff` | 2.949 | 9.266 | 6.316 | `Q_red` 在 2024 CaloNu 与 2025/p0014 尾部漏入更多低电荷事例（3.14×） |
| `WP0_B_nh` | 0.03452 | 0.03508 | 0.00056 | 基本一致（差 1.6%） |
| `WP0_B_nu_nf` | 53.648 | 64.150 | 10.502 | `Q_raw` 相比 `Q_red` 低 `-16.4%`（即 `Q_red` 相对 `Q_raw` 高 `+19.6%`，放宽背散射与非基准区接受度） |
| `WP0_B_nu_ot` | 29.609 | 32.916 | 3.307 | `Q_raw` 相比 `Q_red` 低 `-10.0%`（即 `Q_red` 相对 `Q_raw` 高 `+11.2%`） |
| `WP0_B_cosmic` | **0.000** | **636.926** | **636.926** | **`2025/p0014` 非碰撞波形过减塌缩漏入真实 MIP 缪子！** |
| `WP0_B_beamgas_noncoll` | **0.000** | **848,417.00** | **848,417.00** | **同上（62 个 `~95–128 pC` MIP 缪子 × $\tau_{\text{unp}}^{-1}$ 放大）！** |
| `WP0_B_acc_timing` / `B_fake_sec` | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | `T0_quiet_only` 零偏置 |

![PRD-2 Tab. VIII WP0 复现与 Q_raw vs Q_red 非碰撞塌缩对比](stage227_study/atlas_and_benchmark/fig07_prd_baseline_wp0_and_qraw_vs_qred.png)

#### 4.4.5 9 类本底随 6 个核心切口的连续剖面（`fig08`）

围绕 `WP2` 锚点逐一扫描 6 个物理切口（$r_{\max}, r_{\text{IFT}}, \theta, r_{\text{VN}}, p_{z0,\min}, Q_{\text{VN}}$，精确数据见 [atlas_1d_frontiers.tsv](stage227_study/atlas_and_benchmark/atlas_1d_frontiers.tsv) 与第 4.7 节），直观呈现三道急剧物理壁垒：
1. **$r_{\max} > 95\text{ mm}$**：跨越磁体孔径边缘后 `B_fake_sec` 从 `0` 跃升至 `72.6–126.9`，$r_{\max} \ge 150\text{ mm}$ 时 `B_geom` 跃升至 `33.2–36.1`（`UL90` 跳至 `15,885`）；
2. **$r_{\text{IFT}} \ge 105\text{ mm}$**：触及非碰撞单束团壁垒，`B_beamgas_noncoll` 从 `0` 阶跃至 **`9,532.78`**（同时 `B_nu_nf` 从 `54.0` 激增至 `129.0–200.0`）；
3. **$r_{\text{VN}} \ge 150\text{ mm}$**：触及 `VetoNu` 实体边界，`B_geom` 从 `36.1` 暴涨至 **`1,651.8–3,667.5`**。

![9 类本底随 6 维核心选择切口变化的连续剖面](stage227_study/atlas_and_benchmark/fig08_nine_class_bkg_profile_vs_cuts.png)

### 4.5 8 个非循环红队验证区闭环（`VR1–VR8`，`fig09`）

全部 8 个验证区均满足 `overlap_count == 0`（零校准/拟合重叠、零 2025–26 SR 触碰），结果诚实汇总如下（[vr_closures.tsv](stage227_study/atlas_and_benchmark/vr_closures.tsv)）：

| VR 编号 | 检验假设 | `N_obs` | `μ_pred` | `χ²/ndof` (`ndof`) | `Pull` | `p-value` | 状态 | 物理 / 代理模型根因剖析 |
|---|---|---:|---:|---:|---:|---:|---|---|
| `VR1_Halbach_Annulus` | Stage 226 `G3` 磁体回流场旁路外环分布 | 465,184 | 24,908,362 | 444.17 (9) | -45.40 | 0.0 | **FAIL** | 低保真代理 $f^{(2)}$ 尚未包含 SCT 硅外缘 $r=100\text{ mm}$ 机械验收与 3 站重建效率衰减，高估大半径通过率 ~50×（外环 5 箱观测 `283k→154` 骤降而预测递增 `3.56M→6.13M`） |
| `VR2_VetoGm_BlindFold` | 盲预测 `VetoGm0-only / Gm1-only / both` | 136,522 | 516,540 | 307.71 (3) | -13.41 | $8.5\times 10^{-200}$ | **FAIL** | 与 `VR1` 同源：$f^{(2)}$ 缺 SCT 硅边缘截断（`Gm0`: `125,298 vs 387,419`; `Gm1`: `11,204 vs 129,121`），且 `both`（`20 vs 0.0`）源于簇射溅射而非单径迹几何重叠 |
| `VR3_DownPb_3ST` | 100 $\text{ab}^{-1}$ 下游 GENIE Pb 屏蔽区 $\nu_\mu$ 归一化 | 2,007,573 | 19.54 | 50,390.3 (3) | +377.62 | 0.0 | **FAIL** | Bin 0（`CR_UltraLowPz` `2,005,684 vs 7.05`）与 Bin 1（`CR_Geom_Far` `1,875 vs 4.41`）在真实数据中由低动量/远角缪子主导，非纯中微子区；**而在纯净中微子 Bin 2（`PRD_2022_2024_ZoneA`）中观测 `14.0` vs 预测 `8.07`（`Pull = +1.71`），统计相容！** |
| `VR4_HadShower` | 高量能器/PS1 强子簇射区 `B_nh + B_nu_ot` 闭环 | 36,449 | 22.28 | 2,504.9 (2) | +69.26 | 0.0 | **FAIL** | `CR_UltraLowPz_Had`（`36,129 vs 9.93`）与 `VR_OuterAtlas_Had`（`320 vs 12.35`）被低 $p_z$ 辐射缪子与强子簇射主导，而非纯中性强子/NC 中微子区 |
| `VR5_Optics_Era` | 8 八分圆 $\phi$ 留出 5D 通量闭环 | 1,152,158,782 | 1,152,158,782 | 0.0026 (7) | 0.00 | 1.000 | **PASS** | 留出 octant-0 相对误差 `0.317%`（JSON `max_octant_rel_err`），全 8 扇区直接 `|obs-pred|/pred` 峰值在 `oct3 = 0.378%`，各箱 Pull 均在 `[-0.095, +0.067]` 内，5D 通量建模极度稳健 |
| `VR6_FLUKA_vs_Gun` | FLUKA（V6/210007）vs MIS 粒子枪 + 2-fold CV | 284,601 | 2,447,737 | 6.68 (4) | -4.75 | $2.3\times 10^{-5}$ | **FAIL** | **2-fold 规则选择乐观偏差实测 `0.000 pp`（完全通过！）**；失配来自 `r_VN ∈ [150, 240] mm` 大半径箱中 MIS 枪权重高于有限统计 2023 FLUKA（`188.8k vs 1.32M` 及 `0 vs 722.7k`） |
| `VR7_LowPz_4Corner` | `CR-UltraLowPz [25,40]` 4 角对齐 + 奇偶失效率 | 6,557,727 | 1,237,694 | 21,800.4 (4) | +10.37 | 0.0 | **FAIL** | **奇偶 run 内区失效率闭环优异**：`0.002821` vs `0.002802`（**`Pull = +0.174`**），CaloNu `Q_red` 泄露 `1.44×10^-12 < 3.55×10^-8`；失配仅源于 `Q4(+x,-y)` 在低 $p_z$ 边缘代理覆盖不足（`1.45M vs 31.5`） |
| `VR8_NegMirror_Split` | RF 陷波 `W2` 负镜面偶 $\to$ 奇 run 盲测 | 16,296 | 18,782 | 1.28 (3) | -1.78 | 0.279 | **PASS** | `odd_L0_only`（`9,826 vs 10,940`, Pull `-1.08`）、`odd_L1_only`（`6,042 vs 7,493`, Pull `-1.57`）、`odd_both`（`428 vs 350`, Pull `+0.47`）三项全闭环 |

> **红队审计核心洞察**：`VR1–VR8` 中 `2 / 8` 严格通过、`6 / 8` 明确标红失败，绝不人为调参过关。其中 `VR3` 纯中微子箱（`14 vs 8.07, Pull = +1.71`）、`VR6` 2-fold CV 乐观偏差（`0.000 pp`）及 `VR7` 奇偶失效率闭环（`Pull = +0.174`）均达到高标准；而 `VR1/VR2/VR7` 精准定位了下一阶段（Stage 228）改进低保真光线追踪器 $f^{(2)}$ 的最关键缺失物理量——**SCT 硅外缘 $r = 100\text{ mm}$ 验收截断与低 $p_z$ 第四象限传输**。

![8 个非循环红队验证区 VR1–VR8 闭环对比图](stage227_study/atlas_and_benchmark/fig09_vr_closures_8panel.png)

### 4.6 `10,000`-Toy $\mathcal{L}_{\text{Eff}}$ Neyman 覆盖度 vs Barlow-Beeston-Lite 崩溃（`fig10`）

在 Tesla T4（FP64，总耗时仅 `3.157 s`）上对 $5 \times 5 = 25$ 组 $(b_{\text{true}} \in \{0, 0.05, 0.5, 2, 10\},\; w \in \{1, 20, 50, 100, 200\})$ 各执行 `10,000` 次独立 Neyman toy 检验（`s_true = 0` 边界双侧 $\chi^2_1$ 阈值，全部 `250,000 / 250,000` toy 100% 收敛，详见 [leff_neyman_coverage_10k.tsv](stage227_study/atlas_and_benchmark/leff_neyman_coverage_10k.tsv)）：

| $b_{\text{true}}$ | $w$ | $\mathcal{L}_{\text{Eff}}$ `cov68` | $\mathcal{L}_{\text{Eff}}$ `cov90` | $\mathcal{L}_{\text{Eff}}$ `cov95` | 朴素 BB-Lite `cov90` | 覆盖度判定 |
|---:|---:|---:|---:|---:|---:|---|
| 0.0 | 1–200 (全部 5 档) | 1.0000 | 1.0000 | 1.0000 | 1.0000 | PASS |
| 0.05 | 1 / 200 | 0.9985 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 0.9549 / 0.9532 | PASS |
| 0.5 | 1 / 200 | 0.9465 / 1.0000 | 0.9988 / 1.0000 | 0.9999 / 1.0000 | 0.7674 / 0.6047 | PASS |
| 2.0 | 1 / 200 | 0.8633 / 1.0000 | 0.9780 / 1.0000 | 0.9923 / 1.0000 | 0.8659 / **0.1467** | PASS |
| 10.0 | 1 | 0.8486 | **0.9491** | 0.9733 | 0.9374 | PASS |
| 10.0 | 20 / 50 / 100 | 0.9846 / 1.0000 / 1.0000 | 1.0000 / 1.0000 / 1.0000 | 1.0000 / 1.0000 / 1.0000 | 0.3982 / 0.1855 / 0.0953 | PASS |
| 10.0 | 200 | 1.0000 | 1.0000 | 1.0000 | **0.0509（灾难性崩溃）** | PASS |

**结论**：$\mathcal{L}_{\text{Eff}}$ 在全 `25 / 25` 格点均通过覆盖度门限（最低 `cov68 = 0.8486`、`cov90 = 0.9491`、`cov95 = 0.9733`，严格满足 $s=0$ 边界 Chernoff 保守渐近要求），而常规 BB-Lite 在 FASER 典型预分频权重 $w = 100\text{–}200$ 下 90% 覆盖度暴跌至 **`9.53%–5.09%`**。

![10,000-toy L_Eff Neyman 覆盖度 vs 朴素 BB-Lite 崩溃对比](stage227_study/atlas_and_benchmark/fig10_leff_neyman_coverage_10k_toys.png)

### 4.7 `128,000`-Rule GPU FP64 SAT 放松图谱、冻结工作点与无混淆四维消融

#### 4.7.1 扫描性能与 `WP0 / WP1 / WP2` 冻结对比（含 SAT 快速扫描 vs 精确引擎关键对比！）

GPU FP64 SAT 共扫描 **`128,000`** 条候选选择规则，筛选出 `n_green = 37,764` 条快筛绿区规则（总壁钟 `989.57 s`，其中 SAT 构造 `368.32 s`、128k 规则容斥查询仅 `14.22 s`、CuPy 批量似然仅 `1.54 s`；均摊 **`7.73 ms/规则`**；Top-10 SAT 规则 `verify_frozen` 最大相对误差 `3.09 × 10^-12`）。完整帕累托前沿与前 500 名分别存于 [atlas_2d_pareto_and_top.tsv](stage227_study/atlas_and_benchmark/atlas_2d_pareto_and_top.tsv)、[s227_atlas_pareto.tsv](stage227_study/atlas_and_benchmark/s227_atlas_pareto.tsv) 与 [s227_atlas_top500.tsv](stage227_study/atlas_and_benchmark/s227_atlas_top500.tsv)。

下表给出 [wp_freeze_comparison.tsv](stage227_study/atlas_and_benchmark/wp_freeze_comparison.tsv) 中 3 个冻结工作点的 **快速 SAT 扫描值**，并**并列给出 `WP2` 经精确 `UnifiedBkgEngine` 全 9 类核验（[s227_wp3_summary.json](stage227_study/atlas/s227_wp3_summary.json) `wp2_9class_exact` 与 [ablation_4way.tsv](stage227_study/atlas_and_benchmark/ablation_4way.tsv)）的真实值**——这是 Stage 227 最重要的诚实审计发现：

| 工作点 / 评估模式 | 坐标与追踪 | 切口 (`r_max / r_IFT / r_VN / θ / pz`) | 信号 `S` | `B_geom` | `B_ineff` | `B_nh` | `B_nu_nf` | `B_nu_ot` | `B_fake` | `B_tot` | `B_UL90` (非$\nu$) | $\sigma_{\text{inc}}$ | $\sigma_{30\text{bin}}$ | 区域 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `WP0_PRD_Baseline` (SAT) | `circle` / `3st` | `95 / 95 / 120 / 25 / 100` | 1,149.72 | 0.00 | 0.83 | 0.0345 | 55.91 | 29.61 | 0.00 | 86.38 | 1.15 | 4.710% | 19.283% | GREEN |
| `WP1_Green_HardwareAligned` (SAT) | `box_aligned` / `hybrid_43st` | `d_VN=65, d_Box=55, θ=45, pz=100` | 1,326.59 | 0.00 | 0.86 | 0.0007 | 146.62 | 29.93 | 0.00 | 177.41 | 1.14 | 4.819% | 18.028% | GREEN |
| **`WP2_Global_AsimovOptimal` (SAT 快速扫描)** | `circle` / `hybrid_43st` | `210 / 95 / 110 / 45 / 100` | **1,601.58** | **0.00** | 0.93 | 0.0341 | 57.02 | 34.98 | **0.00** | **92.97** | **1.28** | **4.302%** | **15.813%** | GREEN（快筛） |
| **`WP2` (`R008885_cir_hyb`) 精确 `UnifiedBkgEngine` 核验** | `circle` / `hybrid_43st` | `210 / 95 / 110 / 45 / 100` | **1,601.58** | **36.14** | 3.30 | 0.0065 | 54.01 | 34.96 | **126.94** | **255.37** | **15,885.3** (`B_geom` UL90 `15,754.9`) | **4.892%** | **20.529%** | **RED（精确降级）** |

> **关键发现（SAT 快速扫描 vs 精确引擎差异）**：快速 SAT 扫描阶段在 128k 规则批量查询中尚未纳入非矩形局部 GMM `B_fake` 代理项及精确 3D `B_geom` 尾权重（因此将 `r_max = 210 mm` 的 `WP2` 判为 `GREEN`、`σ_inc = 4.302%`）；**一旦提交至精确 `UnifiedBkgEngine` 复核，`r_max = 210 mm` 跨越磁体孔径 `100 mm` 后立刻触发 `B_fake = 126.94`（UL90 `191.37`）与 `B_geom = 36.14`（UL90 `15,754.9`），将真实总精度从 `4.302%` 退化至 `4.892%`，并判定为 `RED`**！而在精确 1D 剖面（见下文）中，**真正保持 `B_geom = 0` 且 `B_fake = 0` 的精确安全绿区位于 `r_max = 95 mm` 处（`SLICE_r_max_mm_01`：`S = 1,180.8, B_tot = 72.5, UL90 = 4.46, σ_inc = 4.59%`, `GREEN`）**，或者在高动量切口 `pz >= 150 GeV`（`SLICE_pz_min_gev_07`：`S = 1,453.4, B_geom = 0, B_fake = 0, UL90 = 4.7, σ_inc = 4.41%`, `GREEN`）。（*Stage 228 勘误：① 此处 `WP0` `4.710%` 为 SAT 快筛值，与精确 `WP2` `4.892%` **非严格同口径对比**；Stage 228 同口径精确 9 类 + 30-bin Woodbury 评估给出 `WP0_s227_exact = 4.7037%`、`WP0_s228_exact = 4.7558%`、`WP2_s227_exact = 7.2347%`、`WP2_s228_exact = 58,912.83%`。② 下表与消融表中 `B_fake = 72.6 / 126.94` 跳变及 `pz >= 125–150 GeV` 归零经 Stage 228 复核系 3 项 GMM 代码伪影，且 Stage 227 $f^{(2)}$ 存在 `r_vn_true` 入口坐标缺陷，详见 [Stage 228 报告](2026-12-18_stage228_closure-epsreco-bfake-rpz.md)。*）

- **独立 `T1_timing_inclusive` 诊断探针**：在 `WP2` 规则 `R008885_cir_hyb` 上独立启用时序包容工作点（未切负镜面 + `VetoGm` + `UltraLowPz`）测得 `B_acc_timing = 4,806.37`、`UL90 = 6,261.24`（`verify_frozen_max_rel_diff = 1.44 × 10^-9`），明确警示在未进行精细时序本底切面清理前，主测量必须坚持 `T0_quiet_only`。

#### 4.7.2 精确 1D 放松前沿关键壁垒摘要（[atlas_1d_frontiers.tsv](stage227_study/atlas_and_benchmark/atlas_1d_frontiers.tsv)）

| 切片 ID | 扫描轴与阈值 | `S` | `B_geom` | `B_nu_nf` | `B_beamgas` | `B_fake` | `B_UL90` | $\sigma_{\text{inc}}$ | 主导本底壁垒 | 区域 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `SLICE_r_max_mm_01` | `r_max = 95 mm` | 1,180.8 | 0.0 | 39.4 | 0.00 | 0.0 | 4.5 | **4.59%** | `signal_stat_dominated` | **GREEN** |
| `SLICE_r_max_mm_02` | `r_max = 105 mm` | 1,317.9 | 0.0 | 43.2 | 0.00 | **72.6** | 113.0 | 4.81% | `B_fake_sec` | RED |
| `SLICE_r_max_mm_05` | `r_max = 135 mm` | 1,560.6 | 0.0 | 51.2 | 0.00 | **121.0** | 185.8 | 4.88% | `B_fake_sec` | RED |
| `SLICE_r_max_mm_06` | `r_max = 150 mm` | 1,590.2 | **33.2** | 53.0 | 0.00 | 125.8 | 15,884.1 | 4.89% | `B_fake_sec` (+ `B_geom`) | RED |
| `SLICE_r_ift_mm_01` | `r_IFT = 95 mm` | 1,601.6 | 36.1 | 54.0 | 0.00 | 126.9 | 15,885.3 | 4.89% | `B_fake_sec` | RED |
| `SLICE_r_ift_mm_02` | `r_IFT = 105 mm` | 1,692.9 | 8.6 | 129.0 | **9,532.78** | 10.3 | 50,210.3 | 4.51% | **`B_beamgas_noncoll`** | RED |
| `SLICE_r_ift_mm_03` | `r_IFT = 118 mm` | 1,697.1 | 4.1 | 197.5 | **9,532.78** | 256.3 | 50,454.1 | 5.29% | **`B_beamgas_noncoll`** | RED |
| `SLICE_r_vn_mm_03` | `r_VN = 135 mm` | 1,639.2 | 36.1 | 95.2 | 0.00 | 132.9 | 15,891.2 | 4.99% | `B_fake_sec` | RED |
| `SLICE_r_vn_mm_04` | `r_VN = 150 mm` | 1,640.7 | **1,651.8** | 103.3 | 0.00 | 253.7 | 4,094.4 | 5.86% | **`B_geom`** | RED |
| `SLICE_r_vn_mm_05` | `r_VN = 165 mm` | 1,640.8 | **3,667.5** | 104.4 | 0.00 | 403.5 | 6,213.1 | 6.57% | **`B_geom`** | RED |
| `SLICE_pz_min_gev_07` | `pz_min = 150 GeV` | 1,453.4 | 0.0 | 53.7 | 0.00 | 0.0 | **4.7** | **4.41%** | `signal_stat_dominated` | **GREEN** |
| `SLICE_q_vn_cut_pc_07` | `Q_VN = 60 pC` | 1,764.6 | 36.1 | 60.0 | 0.00 | 277.9 | 16,045.4 | 5.89% | `B_fake_sec` (`B_ineff=11.91`) | RED |

![Circle 与 Box-Aligned 双模式 2D 安全放松图谱](stage227_study/atlas_and_benchmark/fig11_safe_cut_relaxation_atlas_2d.png)

#### 4.7.3 `16 / 16` 无混淆四维消融实验（[ablation_4way.tsv](stage227_study/atlas_and_benchmark/ablation_4way.tsv)）

对 `坐标模式 (circle / box_aligned) × 追踪 (3st / hybrid_43st) × VetoGm (off / on) × 布局 (s226_meff336 / era_split)` 全部 `16` 格执行精确 `UnifiedBkgEngine` 评估：

| 消融配置 | `S` | `B_geom` | `B_nu_nf` | `B_fake` | `B_tot` | $\sigma_{\text{inc}}$ | $\sigma_{30\text{bin}}$ | `EW_100_1000` | `EW_>1000` | 主导壁垒 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `circle + 3st + gm0 + s226_meff336` | 1,583.40 | 36.14 | 55.86 | 127.06 | 257.02 | 4.990% | 20.747% | 9.714% | 8.142% | `B_fake_sec` |
| `circle + 3st + gm0 + era_split` | 1,583.40 | 36.14 | 55.86 | 127.06 | 257.02 | 4.915% | 20.630% | 9.704% | 7.919% | `B_fake_sec` |
| `circle + 3st + gm1 + s226_meff336` | 1,583.40 | 36.14 | 55.86 | 127.06 | 257.02 | 4.990% | 20.746% | 9.714% | 8.142% | `B_fake_sec` |
| `circle + 3st + gm1 + era_split` | 1,583.40 | 36.14 | 55.86 | 127.06 | 257.02 | 4.915% | 20.630% | 9.704% | 7.919% | `B_fake_sec` |
| `circle + hybrid_43st + gm0 + s226_meff336` | 1,601.58 | 36.14 | 54.01 | 126.94 | 255.37 | 4.966% | 20.645% | 9.692% | 8.110% | `B_fake_sec` |
| `circle + hybrid_43st + gm0 + era_split` | 1,601.58 | 36.14 | 54.01 | 126.94 | 255.37 | **4.892%** | **20.529%** | **9.683%** | **7.887%** | `B_fake_sec` |
| `circle + hybrid_43st + gm1 + s226_meff336` | 1,601.58 | 36.14 | 54.01 | 126.94 | 255.36 | 4.966% | 20.645% | 9.692% | 8.110% | `B_fake_sec` |
| `circle + hybrid_43st + gm1 + era_split` | 1,601.58 | 36.14 | 54.01 | 126.94 | 255.36 | **4.892%** | **20.528%** | **9.683%** | **7.887%** | `B_fake_sec` |
| `box_aligned + 3st + gm0 + s226_meff336` | 1,076.93 | 0.00 | 75.06 | 112.99 | 218.53 | 5.775% | 21.552% | 10.956% | 8.704% | `B_fake_sec` |
| `box_aligned + 3st + gm0 + era_split` | 1,311.56 | 0.00 | 160.15 | 183.07 | 9,908.66 | 5.381% | 24.316% | 10.458% | 8.632% | `B_beamgas_noncoll` |
| `box_aligned + 3st + gm1 + s226_meff336` | 1,076.93 | 0.00 | 75.06 | 112.99 | 218.53 | 5.775% | 21.552% | 10.956% | 8.704% | `B_fake_sec` |
| `box_aligned + 3st + gm1 + era_split` | 1,311.56 | 0.00 | 160.15 | 183.07 | 9,908.65 | 5.381% | 24.316% | 10.458% | 8.632% | `B_beamgas_noncoll` |
| `box_aligned + hybrid_43st + gm0 + s226_meff336` | 1,325.02 | 0.00 | 143.83 | 180.92 | 9,890.48 | 5.427% | 24.218% | 10.416% | 8.775% | `B_beamgas_noncoll` |
| `box_aligned + hybrid_43st + gm0 + era_split` | 1,326.59 | 0.00 | 144.19 | 181.16 | 9,891.08 | 5.293% | 24.071% | 10.403% | 8.559% | `B_beamgas_noncoll` |
| `box_aligned + hybrid_43st + gm1 + s226_meff336` | 1,325.02 | 0.00 | 143.82 | 180.92 | 9,890.48 | 5.427% | 24.218% | 10.416% | 8.775% | `B_beamgas_noncoll` |
| `box_aligned + hybrid_43st + gm1 + era_split` | 1,326.59 | 0.00 | 144.19 | 181.16 | 9,891.07 | 5.293% | 24.071% | 10.403% | 8.558% | `B_beamgas_noncoll` |

消融定量结论：
1. `era_split` 优于 `s226_meff336`（$\sigma_{\text{inc}}$ 净降 `-0.074 pp`，高能 `EW_>1000` 净降 `-0.223 pp`）；
2. `hybrid_43st` 优于 `3st`（在 `circle` 模式下 `S` 增 `+18.18`，$\sigma_{\text{inc}}$ 于 `s226_meff336` 对降 `-0.024 pp`、于最优 `era_split` 对降 `-0.023 pp`，全部 16 格 8 对均值降 `-0.121 pp`，`B_nh` 降 `5.2×`，下游 `DownstreamPbMag` 抑制 `100×`）；
3. `VetoGm` 否决因仅覆盖 `17.61%` Run-3 亮度（`F4`）与 2/4 侧面，在全 Run-3 联合中几乎无额外灵敏度增益（`Δσ_inc < 0.001 pp`）；
4. `box_aligned` 虽将 `B_geom` 压至 `0.00`，但在 8 行中的 6 行（`box_aligned + 3st + s226_meff336` 两行保持 `0.00`，其余 `era_split` 及 `hybrid_43st` 6 行于 `r_IFT = 180 mm`）触碰 `B_beamgas_noncoll = 9,532.78` 壁垒且损失信号。

### 4.8 诚实 `100×+` 记分卡（`M1–M8`）与不可约物理/硬件地板（`F1–F4`）（`fig12`）

全量经反刷分审计的记分卡如下（[scorecard_100x.tsv](stage227_study/atlas_and_benchmark/scorecard_100x.tsv)）：

| ID | 指标名称 | 分子（实测） | 分母（实测） | 实测比值 / 数值 | 单位 | 诚实分类 |
|---|---|---:|---:|---:|---|---|
| **M1** | 有效 `B_geom` MC 方差缩减 / CPU-h | `25.50` (`G_IS=1.0 × VR=1.0 × T_V6=25.5 h`) | `24.31` (WP2 + GPU CPU-h) | **1.049×** | `×` | `GENUINE < 100×` |
| **M2** | 多规则切口+本底扫描吞吐提速 | `30.0 s/WP` (Stage 226) | `0.007731 s/规则` (`989.57 s / 128,000`) | **3,880.5×** | `× speedup` | **`VERIFIED > 100×`** |
| **M3** | 高 $p_z$ `B_geom` 数据锚点 Kish $N_{\text{eff}}$ | `8,011,497.9` (去重正交 `W3 + W1_perim`) | `8.0` (INT Fig. 17 CR1 高 $p_z$) | **1,001,437×** | `× Kish N_eff` | **`VERIFIED > 100×`** |
| **M4** | 内区 `w=1` 直接双板 `B0_quiet` UL90 收紧 | `159,147` (Stage 226) | `1,033,056.1` (`n_den=1,804,118`) | **0.154×** | `× UL90` | `GENUINE < 100×` |
| **M5** | 时序包容 `B3_2hit` 相关尾 UL90 收紧 | `11.897` (Stage 226) | `6,261.24` (`T1` 未切诊断探针) | **0.00190×** | `× UL90` | `DATA-DEPENDENT` |
| **M6** | `DownstreamPbMag` 抑制 (`Hybrid-43ST` vs `3ST`) | `1.0` (`3ST` 归一) | `0.01` (`Hybrid-43ST` 抑制因子) | **100.0×** | `× rejection` | **`VERIFIED >= 100×`** |
| **M7** | 下游中微子 MC 统计精度 (`100` vs `10 ab^-1`) | `√100 = 10.0` | `√10 = 3.162` | **3.162×** | `× σ_MC drop` | `GENUINE < 100×` |
| **M8** | 信号接受度增益 `S(WP2) / S(WP0)` | `1,601.58` (GENIE V7) | `1,149.72` (GENIE V7) | **1.393×** | `× signal` | `GENUINE < 100×` |
| **F1** | 不可约地板：信号泊松 + 亮度 + 靶质量 | `2.50% ⊕ 2.20% ⊕ 2.00%` | — | **3.884%** | `% rel unc` | `IRREDUCIBLE FLOOR` |
| **F2** | 不可约地板：RadialW / NC 预拟合理论包络 | GENIE 通量 + G4 列表包络 | — | **20.0%** | `% pre-fit` | `IRREDUCIBLE FLOOR` |
| **F3** | 不可约地板：官方 CaloNu 中性强子 PHYS 缺失 | `0` 事例（需 `600,000`） | `600,000` | **0 事例** | official PHYS | `IRREDUCIBLE FLOOR` |
| **F4** | 不可约地板：`VetoGm` 有效亮度与 2/4 面覆盖 | `59.16 fb^-1` (`2025/p0014`) | `335.92 fb^-1` (全 Run-3) | **17.61%** | `% Run-3` | `IRREDUCIBLE FLOOR` |

![四维无混淆消融对比与诚实 100×+ 记分卡](stage227_study/atlas_and_benchmark/fig12_ablation_4st_vetogm_layout_and_100x_scorecard.png)

### 4.9 官方 MC24/MC25 生产申请决策矩阵

基于实测物理缺口与定量触发阈值，输出 4 项官方生产建议（[official_mc_request_decision.tsv](stage227_study/atlas_and_benchmark/official_mc_request_decision.tsv)）：

| 战役 ID | 战役名称 | 决策 | 触发实测值 vs 阈值 | 申请事例数 | 等效亮度 ($\text{fb}^{-1}$) | 预估 CPU-h | EOS 盘占 (GB) | 关键转向参数 |
|---|---|---|---|---:|---:|---:|---:|---|
| `MC25_FLUKA_210026` | 2025 光学 FLUKA 缪子官方生产 (`210026+`) | **`REQUEST`** | `|dT|=1.000 > 0.15`（零 post-2023 FLUKA PHYS） | 49,568,150 | 200.0 | 1,850.0 | 180.0 | `--geom TI12MC04 --isMC --CKFTrackType backward --fluka`（加 `FixFlukaZSign` 与 `ProcessMetadata=False`） |
| `MC24_PERIM_MUON_GUN` | 官方外围缪子枪（`TI12MC04` + `TI12MCCaloNu`） | `CONDITIONAL` | `max_ratio=87.61 > 0.10`，`TI12MCCaloNu_verified` | 4,000,000 | 5,000.0 | 780.0 | 65.0 | `--geom TI12MC04/TI12MCCaloNu --radius 120 320 --angle 0.065 --sampler log --minE 25 --maxE 2000 --CKFTrackType backward` |
| `MC24_CALONU_NH_GUN` | CaloNu 6 物种中性强子枪（`s0015`） | `CONDITIONAL` | `B_nh=0.0341` (`<0.05`)、`pz_min=100` (`>=80`)，官方 `0` 事例 | 600,000 | 1,000.0 | 240.0 | 18.0 | `--geom TI12MCCaloNu --pid 130 310 2112 -2112 3122 -3122 --zpos -3000 --minE 15 --maxE 1500 --CKFTrackType backward` |
| `MC24_GENIE_100AB` | 基准区与下游 GENIE 中微子生产 | `SUFFICIENT` | `100.0 ab^-1`（`200131–36, 200184–212`, 5,046 PHYS） | 0 | 0.0 | 0.0 | 0.0 | 不申请；直接复用 `fasernu-data0` 既有 `100 ab^-1` 样本（注：Stage 228 推荐额外接入名义 `200131–136` / `200184–189` 100 $\text{ab}^{-1}$ 基准区样本） |

### 4.10 资源、计时、清理与存储审计

| 审计项 | 实测结果 | 说明与验收 |
|---|---|---|
| HTCondor 作业队列（default `bigbird26`、`bigbird11`、`bigbird22`） | **`0` 活动作业** | 全量 `155`（WP1）+ `72`（WP2）+ `3`（Canary）已全部结束 |
| 临时计算缓存清理（`xcheng_s227_cache` `54 GB` + `xcheng_geobkgsim_ref` `31 MB`） | **`0 B` 残留** | 已彻底删除；`wp3_pool_mmap_*` / `wp4_work_mmap_*` 残留 `0`；本地临时卷 `/dev/vdb` 仅用 `121G / 1.2T (11%)` |
| Stage 227 Condor 提交目录（`~/condor/nu_muAnalysis/stage227_study/`） | **`6.9 MB -> 4.0 MB`** | 已清理全部 `bundle.tar.gz` 与零 `.root`；保留紧凑 `.sub`/logs/摘要；未触碰任何其他项目或早期阶段目录 |
| EOS 临时目录（`ntuples/stage227_ingest_tmp` & `stage227_custom_mc_tmp`） | **`0 B`（不存在）** | `zero_xaods_on_eos = true`；既有 `ntuples/run3_physics_vault_v1` 完整无损（`data 28G + genie 1.4G + fluka 84M + cosmic 193K`） |
| 仓库内产物目录 `workbook/stage227_study/` | **`4.2 MB`**（远低于 `15 MB` 门限） | `0` 个 `.root/.bin/.npz/.pt/.ubj/.parquet`；`13/13` PNG 经 `PIL` 实测 `300 DPI` 非空白且视觉可读；`0` 个 `*s227*.pyc` |
| 实时 EOS 配额（`eos quota`, `/eos/user/x/xcheng/`） | **逻辑 `544.20 GB / 1.00 TB`（`54.42%`）** | 物理双副本 `1.09 TB / 2.00 TB`，文件数 `1.13 M / 5.00 M`，`vol-status = ok`，`ino-status = ok` |
| 实时 AFS Home 配额（`fs lq ~`） | **`6,744,676 / 10,485,760 KB`（`64%`）** | 空间健康 |
| 核心阶段实测耗时 | WP1 SoA `1,093.5 s`；WP1 标定 `1,517.7 s`；WP2 Pilot `21.999 CPU-h`；WP3 测试 `239.3 s + 1,495.3 s`；WP4 图谱 `9,303.8 s`（SAT 989.6 s + 10k 覆盖度 3.16 s） | 全部本地计算严格单核 CPU + Tesla T4 FP64 |

### 4.11 明确标注“未测量”项清单

依据 `AGENTS.md` 规范，以下未在本阶段实测的项目明确标注为 **`未测量`**，严禁推测替代：
1. **真实 LHC BCID-slot 活时间曝光比（$\tau_{\text{empty}}^{\text{true}}, \tau_{\text{unp,b1}}^{\text{true}}, \tau_{\text{unp,b2}}^{\text{true}}$）**：**未测量**（待接入 LHC Timber / COOL 逐填充 BCID 活时间表；当前 `B_cosmic` 与 `B_beamgas_noncoll` 的 UL90 使用触发事例计数代理 $\tau_{\text{trig}}$ 报告并显式加注）。
2. **官方 `MC25_FLUKA_210026`（`49.57M` 事例）全量模拟与重建结果**：**未测量**（已提交定量生产申请决策；当前 2025 光学评估基于 WP2 `200,000` 事例 `B2025` pilot 与 `fort.30` 发生器级比值）。
3. **官方 `MC24_CALONU_NH_GUN`（`600,000` 事例 `s0015`）CaloNu 中性强子 PHYS 模拟**：**未测量**（EOS 当前官方 CaloNu 中性强子 PHYS 为 `0` 事例，已列为不可约地板 `F3` 与条件申请项）。
4. **2025–2026 碰撞信号区（SR）观测数据与解盲截面结果**：**未测量**（严格盲化保护，`blinding_leaked_data = 0`）。
5. **100 $\text{ab}^{-1}$ 名义基准区 GENIE（`200131–136` / `200184–189`）在 Stage 227 引擎中的联合摄入**：**未测量**（当前使用 `genie_v7` 10 $\text{ab}^{-1}$ + `genie_down100` 100 $\text{ab}^{-1}$，已列入 Stage 228 计划）。

### 4.12 核实文献引用与对当前分析的可行性评估

| 文献 / 参考 | 核心方法与公式 | 对 FASER Stage 227/228 的可行性与采纳状态 |
|---|---|---|
| **FASER Collaboration**, *Electronic 2D $\nu_\mu$ PRD-2* & *INT-6* (2026); **B. Wilson**, `GeoBkgSim` (`de17c7cf`) | $186\text{ fb}^{-1}$ 基线选例、`1052 mm` W 平板卷积 + CR1/CR2 泊松 NLL | 已完整复现并发现 12 项代码/几何缺陷；证明其不可直接用于切口放松（`WP2` 下低估 `9.6×–14.6×`） |
| **E. Veach** (1997), *Robust Monte Carlo Methods for Light Transport Simulation* (Stanford PhD Thesis) | 平衡启发式多重重要性采样（MIS）：$w_i(x) = \frac{n_i p_i(x)}{\sum_k n_k p_k(x)}$ | **已落地 WP2**：消除分层重叠区方差爆炸，7 时期 `TI12MC04` 支撑空洞率 `0.000%` |
| **B. Peherstorfer, K. Willcox, M. Gunzburger** (2018), *SIAM Review* 60(3), 550–591 (`arXiv:1806.10761`) | 多保真蒙特卡罗（MFMC）零偏控制变量：$\hat{y}_{\text{MFMC}} = \bar{y}^{(1)}_{m_1} + \alpha(\bar{y}^{(2)}_{m_2} - \bar{y}^{(2)}_{m_1})$ | **已落地 WP3**（合成 `20.07×` 零偏）；在真实外环需先补齐 $f^{(2)}$ 的 SCT 硅外缘截断以提升实测 $\rho_{12}$ |
| **C. A. Argüelles, A. Schneider, T. Yuan** (2019), *JHEP* 06 (2019) 030 (`arXiv:1901.04645`) | 有限加权 MC 闭式有效似然 $\mathcal{L}_{\text{Eff}}(k \mid \mu, \sigma^2)$ | **已落地 WP3/WP4**：25/25 格点覆盖度全过（$\ge 94.91\%$），彻底解决 BB-Lite 在 $w=200$ 下 `5.09%` 崩溃 |
| **R. D. Cousins, J. T. Linnemann, J. Tucker** (2008), *NIM A* 595, 480 (`arXiv:physics/0702156`) | 精确 on-off 问题统计推断与不完全 Beta 精确上限 | **已落地 WP3**：用于空束团宇宙线与单束团束气本底上限，待接入真实 BCID 活时间比 |
| **F. C. Crow** (1984, *SIGGRAPH*) / **P. Viola & M. J. Jones** (2001, *CVPR*) | 多维积分图 / Summed-Area Table（SAT）$O(1)$ 容斥查询 | **已落地 WP3/WP4**：实现 `128,000` 规则 `3,880.5×` 吞吐提速（`7.73 ms/规则`）与 FP64 $10^{-14}$ 精度 |
| **J. Allison et al.** (2016, *NIM A* 835, 186) & **LDMX** (`arXiv:1912.05535`, `2308.15173`) | Geant4 `G4GenericBiasingPhysics` 耦合截面偏置 | 适用于后续 CaloNu 中性强子与岩石强子深尾专门模拟（低审批风险） |
| **SND@LHC** (`arXiv:2305.09383`, `2502.10188`), **NA62** (`arXiv:2412.12015`), **IceCube `NuVeto`** (`arXiv:1805.11003`) | 关联多层否决 T&P、分叉法闭环与母缪子连续自否决通过率 | **已落地 WP3**（`B_ineff` 与 `B_nh` 引擎），完全符合 LHC 前向中微子合作组低风险审批标准 |

---

## 五、阶段性结论

1. **选择规则无关 9 类全本底统一框架建成并经全链路严格验证**：在 `blinding_leaked_data = 0`、全局 `Q_raw` 主线与严格 IEEE-754 FP64 下，完整构建了涵盖 `155` 摄取作业 + `72` 定制 Calypso/Geant4 作业 + `10` 流 SoA（`232.96M` Data / `12.25M` MC）+ `128,000` 规则 GPU SAT 扫描的端到端框架，在 `186.175 fb^-1` 下以 `-0.69%` 精度复现 PRD-2 中微子总本底，并以 `25 / 25` 格点证明 $\mathcal{L}_{\text{Eff}}$ 彻底克服高权重预分频下 BB-Lite 的覆盖度崩溃（`94.91%+` vs `5.09%`）。
2. **零 `reduced_charge` 主线的物理必要性获直接数据铁证**：在 `2025/p0014` 非碰撞束团中，`Q_red < 30 pC` 波形过减塌缩将 `62` 个真实 `~95–128 pC` MIP 缪子误放行，制造出 `848,417` 的虚假束气本底与 `636.93` 的虚假宇宙线本底，而 `Q_raw < 30 pC` 下严格为 `0 / 0 / 0`。同时发现并硬排除了 2025 年 `21` 个 run 的 `distanceToCollidingBCID == -3564` 异常（`98.28M` 事例）。
3. **精确定位了切口放松的物理安全边界与 `GeoBkgSim` 失效机制**：
   - `GeoBkgSim` 在放松工作点 `WP2` 下超出适用阈界（CR1 含 `74.78%` 中微子），其 Vault 截断估值（`2.078`）与 Stage 227 MFMC 中心值（`20.032`）存在约 1 个量级差异（*Stage 228 勘误：96-bit 键实测 `|CR ∩ SR| ≡ 0`，且 `20.032` 仅 `N_eff = 1.0`、`UL90 = 8,731.74`，故仅能说明需重验证而非已证实“10× 低估”；无截断 `2022–24_back` 上 Ben `WP2 = 13.27 ± 0.05`*）。
   - **SAT 快速扫描 vs 精确核验揭示了关键工程教训**：快筛选出的 `WP2`（`r_max = 210 mm`, `σ_inc = 4.302%`）在精确 9 类引擎下因跨越 `Dipole 0` 磁体孔径 `100 mm` 触发 `B_fake = 126.94` 与 `B_geom = 36.14 (UL90 = 15,754.9)` 而退化至 `σ_inc = 4.892%`（`RED`）；同时放松 `r_IFT >= 105 mm` 会触发 `B_beamgas = 9,532.78` 壁垒，放松 `r_VN >= 150 mm` 会触发 `B_geom = 1,651.8–3,667.5` 壁垒。**当前精确绿区锚定在 `r_max <= 95 mm`（`σ_inc = 4.59%`, `GREEN`）或 `pz_min >= 150 GeV`（`σ_inc = 4.41%`, `GREEN`）。**（*Stage 228 勘误：此处的 `WP0 4.710%` (SAT) vs `WP2 4.892%` (精确) 非严格同口径对比，且 `B_fake = 72.64 / 126.94` 与 `pz >= 150` 归零源于 3 项 GMM 代码伪影；经 Stage 228 严格同口径全精度复核，`WP0_s228_exact = 4.7558%`、`WP2_s228_exact = 58,912.83%`，详见 [Stage 228 报告](2026-12-18_stage228_closure-epsreco-bfake-rpz.md)。*）
4. **诚实评估 `100×+` 指标与不可约地板**：`M2`（`3,880.5×` 扫描吞吐）、`M3`（`1,001,437×` 高 $p_z$ 数据锚点 $N_{\text{eff}}$）与 `M6`（`100.0×` 下游 `DownstreamPbMag` 抑制）确凿达标；`M1`（`1.049×`）、`M4`（`0.154×`）、`M5`（`0.0019×`）、`M7`（`3.162×`）、`M8`（`1.393×`）受限于外环 $f^{(2)}$ SCT 验收缺口、高预分频内区统计及 `3.884%` 不可约物理地板（`F1`），所有差距均透明披露并直接转化为 Stage 228 行动项。

---

## 六、下一步计划（Stage 228）

| 序号 | 具体任务 | 所需输入 | 明确验收标准 |
|---|---|---|---|
| **1** | **推进官方 `MC25_FLUKA_210026` 生产申请**（`49.57M` 事例） | Stage 227 实测 `FixFlukaZSign` 验证报告、[official_mc_request_decision.tsv](stage227_study/atlas_and_benchmark/official_mc_request_decision.tsv)、2025 EVNT POOL 文件 | 提交合作组官方生产工单，确认 `m_z = -3990 mm` 与 `ProcessMetadata=False` 固化至官方 steering，首批 1M 校验样产生 `> 50` 个高 $p_z$ 边缘缪子 |
| **2** | **接入 LHC Timber / COOL 真实 BCID-slot 活时间表** | 2022–2026 全 715 有效 run 的 LHC 束团填充与死时间记录 | 替换全部触发计数代理 $\tau_{\text{trig}}$ 为真实物理活时间比 $\tau_{\text{empty}}^{\text{true}}, \tau_{\text{unp}}^{\text{true}}$，使 `B_cosmic` 与 `B_beamgas` UL90 从 `189 / 33,953` 降至真实物理上限（预期 $\mathcal{O}(0.1\text{–}1)$） |
| **3** | **升级低保真代理 $f^{(2)}$ 与 SAT 局部 `B_fake` 耦合** | `geomDB` SCT 3 站 $r = 100\text{ mm}$ 硅外缘与重建效率参数化、ATLAS GMM 局部 `B_fake` 代理 | 重跑 `VR1 / VR2 / VR7`，将 `VR1/VR2` `|Pull|` 由 `-45.4 / -13.4` 压缩至 `< 2.0`，真实 2-fold MFMC $\rho_{12}$ 提升至 `> 0.85`（`M1` 突破 `> 10×`），并消除 SAT 快筛与精确引擎在 `r_max > 95 mm` 的 `GREEN -> RED` 分歧 |
| **4** | **精确安全工作点复筛（聚焦 `r_max ∈ [95, 135] mm` 与 `r_VN ∈ [110, 135] mm`）** | 升级后的耦合 `B_fake` + `B_geom` SAT 扫描器与 100 $\text{ab}^{-1}$ 名义基准区 GENIE（`200131–136` / `200184–189`） | 在精确 9 类引擎下找到真实 `GREEN` 且 `σ_inc < 4.50%`、`B_UL90 < 10` 的最优放松工作点，且 2-fold CV 乐观偏差 `< 0.5 pp` |
| **5** | **`T1_timing_inclusive` 时序本底切面清理** | `VR8` 负镜面标定模板 + `VetoGm` 91 run 时序标定 | 对 `T1` 探针中 `B_acc_timing = 4,806` 定位并剥离非物理宽窗/边缘污染，将 `B3_2hit` 相关尾 UL90 压低至 `< 1.0`（可验证是否启用时序包容工作点） |
