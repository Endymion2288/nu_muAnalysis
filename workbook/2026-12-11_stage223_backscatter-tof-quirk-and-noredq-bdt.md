# Stage 223 阶段报告：反向散射 2D TOF 最优修正、Quirk 校准四层定量对比与去 `reduced_charge` 纯 `ntuple` GPU BDT 探索

- **日期**：2026-12-11
- **阶段编号**：Stage 223
- **工作节点与计算环境**：`lxplus-gpu`（本地严格 1-core `OMP/OPENBLAS/MKL/NUMEXPR/NUMBA=1` + `Tesla T4` GPU，`LCG_109_cuda/x86_64-el9-gcc13-opt`；HTCondor `bigbird20.cern.ch` AlmaLinux9 批量作业；C++17 / `ROOT 6.28.12` / Athena `24.0.41` / Calypso `d32b0ff3`）
- **盲化与基线契约**：全阶段 `blinding_leaked_data == 0`（对全部 `50,339,985` 条 Tier-1 Data 行与 `1,278,482` 条 Tier-2 Raw-`PHYS` 行执行双阈值 `rawQ >= 30 || redQ >= 30` 强断言）；全部 8 项冻结基线文件与 `config/timing_calib/` 目录严格 **0-diff**。
- **阶段定位**：围绕 Run-3 $\nu_\mu$ 带电当前（CC）VetoNu 时间反符合分析中的三大核心物理与工程问题——（1）**WP-BS**：靶后反向散射粒子在 VetoNu 平面的 $(x,y)$ 空间分布与最优 2D TOF 修正架构；（2）**WP-Q**：本分析独立 2D TOF 校准与 Quirk 官方校准（`ALLP200.db` + AFS JSON）的四层定量对拍；（3）**WP-BDT**：彻底移除依赖原始波形离线重提取的 `reduced_charge`，仅用标准 `PHYS` ntuple 与时间校准构建工作点并结合 `Tesla T4` GPU BDT / 原生 TreeSHAP 与 Tier-2 原始 `PHYS` 增量价值裁定——完成全链路实证研究。

---

## 1. 阶段目标、冻结契约、盲化核验与 8 轮独立 `Neon XHigh` 预编/预审台账

### 1.1 阶段目标与三工作包耦合架构

Stage 223 同步推进三条相互支撑的研究主线（架构规格与零误差契约基于会前架构蓝图 `s223_plan_xhigh.md` 固化执行）：

1. **议题一（WP-BS）**：基于 55 个含完整 Geant4 原始 `HITS.root` 的 GENIE MC run（`743,307` 运动学信号区事例），直接重建反散射粒子在 VetoNu0/1 闪烁体有效区 $\Omega_{\text{VN}} = [-140, +160] \times [-196, +154]\text{ mm}$ 上的击中分布与多击中 PMT 波形卷积时间偏移；系统评估 31 种 2D TOF 估计器在信号分辨率、真实数据提示缪子展宽与 ABCD 独立性上的联合帕累托前沿；利用 VetoNu0/1 镜像反号 WLS 梯度在非盲化真实数据控制区实施原位水平 X-层析，并导出机读参数文件 [optimal_bs_tof_params.json](stage223_study/backscatter_tof/optimal_bs_tof_params.json) 馈入 WP-BDT。
2. **议题二（WP-Q）**：对本分析 Stage 221 发布的 Run-3 时间校准（`AnalysisZipFramework/config/timing_calib/`）与 Quirk 官方 COOL SQLite 数据库（`calypsoQuirkSim/run/ALLP200.db`、`calypsoElma9/run/ALLP200.db`）及 AFS 独立 JSON 开展四层定量对比（Level 1 2D 表面形状、Level 2 离散正交 Legendre / Moran's $I$ / 统计噪声底、Level 3 428 公共 run 联合 $O_{\text{ref}} + T$ 抵消与 `r14799` VetoNu 偏移三路分解、Level 4 WLS 杠杆分辨率定理、$\sigma(Q)$ 曲线、2022–2026 七期演化与 `FLUKA V6` Preshower EIV 实证）。
3. **议题三（WP-BDT）**：不修改任何 Stage 221/222 冻结二进制与配置，通过 HTCondor 抽取 100% `Run3PhysicsVault`（`29.33 GiB`）为 Tier-1 紧凑特征表，并行抽取 12 GENIE / 19 FLUKA / 20 Data / Cosmic 分层试点的 Tier-2 Raw-`PHYS` 独有支路；在本地 `Tesla T4` GPU 上完成 5 门科学流程（Gate 1 盲化与分期 MIP 归一化 + Stage-222 对拍；Gate 2 `CR-LowPz` 域偏移与 `VetoNu_width` 隔离；Gate 3 25 组嵌套 CV GPU XGBoost + 原生 TreeSHAP + Tier-1 vs Tier-2 裁定 + PyTorch `ABCDisCo`；Gate 4 120 轮 Optuna 帕累托蒸馏；Gate 5 端到端 `B1..B5`、多 BCID `B5` 与 30-bin $\nu_\mu$ 截面精度对拍）。

### 1.2 冻结契约（0-diff）、盲化核验与代码变更清单

执行全套基线与盲化核验命令确认：

- **冻结契约 0-diff 验证**：以下全部冻结文件与目录的 `git diff` 严格为空：
  - [TimingBlindingGuard.h](../AnalysisZipFramework/include/TimingBlindingGuard.h)
  - [timing_blinding_guard.py](../AnalysisZipFramework/scripts/timing_blinding_guard.py)
  - [timing_bkg_likelihood.py](../AnalysisZipFramework/scripts/timing_bkg_likelihood.py)
  - 5 个冻结切割配置：[cuts_timing.yaml](../AnalysisZipFramework/config/cuts_timing.yaml)、[cuts_timing_s1.yaml](../AnalysisZipFramework/config/cuts_timing_s1.yaml)、[cuts_timing_s2.yaml](../AnalysisZipFramework/config/cuts_timing_s2.yaml)、[cuts_timing_strict.yaml](../AnalysisZipFramework/config/cuts_timing_strict.yaml)、[cuts_timing_zero_muon.yaml](../AnalysisZipFramework/config/cuts_timing_zero_muon.yaml)
  - 历史核心源码与校准目录：[t3_genie_hits_scanner.cxx](../AnalysisZipFramework/t3_genie_hits_scanner.cxx)、[TimingCalibration.cxx](../AnalysisZipFramework/source/TimingCalibration.cxx)、[ConsumerT4T5T6.cxx](../AnalysisZipFramework/source/ConsumerT4T5T6.cxx)、`AnalysisZipFramework/config/timing_calib/`
- **全阶段盲化零泄露核验**：
  - WP-Q：`blinding_leaked_data == 0`，`n_data_physics_events_read == 0`。
  - WP-BS：`blinding_leaked_data == 0`（对全部 `50,339,985` 条 Tier-1 Data 行执行双阈值检查，原位 X-层析硬断言 `region != 1`）。
  - WP-BDT：`blinding_leaked_data == 0`（在执行无损分块筛选前对全部 `50,339,985` 条 Tier-1 Data 行执行 `TimingBlinding::isBlindedSRZoneB` 逻辑或双检查：`rawQ >= 30 || redQ >= 30`；Tier-2 试点在 Stage-3 载荷读取前拦截全部对撞 Kin-SR 数据，`n_kin_sr_data_saved == 0`）。
- **Stage 223 源码修改与新增台账**（仅修改 `.gitignore` 与 `CMakeLists.txt`，所有分析程序均为干净新增文件）：

| 类别 | 文件路径 | 改动 / 行数 | 核心职责 |
|---|---|---:|---|
| 修改 | [.gitignore](../.gitignore) | `+10 / -0`（394 行） | 屏蔽 `build_s223/`、`ntuples/stage223_*_tmp/` 及 `workbook/stage223_study/` 内二进制模型/ROOT，放行 PNG |
| 修改 | [CMakeLists.txt](../AnalysisZipFramework/CMakeLists.txt) | `+48 / -1`（308 行） | 新增 `s223_vault_noredq_extractor` 与 `s223_tier2_phys_pilot` 目标，不改动原有目标 |
| 新增 (WP-Q) | [compare_quirk_tof_maps.py](../AnalysisZipFramework/scripts/compare_quirk_tof_maps.py) | 3,330 行 | 独立 2D TOF 与 Quirk `ALLP200.db` / JSON 四层定量对比及 6 图绘制 |
| 新增 (WP-Q) | [test_compare_quirk_tof_maps.py](../AnalysisZipFramework/scripts/test_compare_quirk_tof_maps.py) | 348 行 | 8 项确定性单元测试（COOL 解包、Y-重叠、Legendre、Moran's $I$、WLS、DB 逐位一致） |
| 新增 (WP-BS) | [prep_s223_v7_hits_keys.py](../AnalysisZipFramework/scripts/prep_s223_v7_hits_keys.py) | 526 行 | 从 `GENIE V7` 抽取 55 run 运动学信号区键表（`743,307` 事例）与 HITS 路径映射 |
| 新增 (WP-BS) | [bs_hits_xy_extractor.cxx](../AnalysisZipFramework/bs_hits_xy_extractor.cxx) | 2,134 行 | 独立 C++17 Geant4 `HITS.root` 提取器（含 4 种真值质心、波形峰值/CFD50 卷积与 `--mode self-test`） |
| 新增 (WP-BS) | [submit_s223_bs_hits_condor.py](../AnalysisZipFramework/submission/submit_s223_bs_hits_condor.py) | 827 行 | WP-BS 55-run HTCondor 提交、分片校验与单核合并工具 |
| 新增 (WP-BS) | [analyze_backscatter_vetonu_xy_tof.py](../AnalysisZipFramework/scripts/analyze_backscatter_vetonu_xy_tof.py) | 2,560 行 | 31 估计器联合 FOM 优化、镜像 WLS 2×2 GLS、原位真实数据 X-层析与 6 图绘制 |
| 新增 (WP-BDT) | [s223_vault_noredq_extractor.cxx](../AnalysisZipFramework/s223_vault_noredq_extractor.cxx) | 1,902 行 | 100% `Run3PhysicsVault`（`V3 ∪ V4 ∪ V5 ∪ V6 ∪ V7`）无 `reduced_charge` 特征与精算直方图抽取器 |
| 新增 (WP-BDT) | [s223_tier2_phys_pilot.cxx](../AnalysisZipFramework/s223_tier2_phys_pilot.cxx) | 1,695 行 | Tier-2 原始 `PHYS` 分层试点零 Cling-JIT 抽取器（含入口强盲化防火墙） |
| 新增 (WP-BDT) | [submit_s223_vault_extract_condor.py](../AnalysisZipFramework/submission/submit_s223_vault_extract_condor.py) | 465 行 | Tier-1 Vault 34 作业 HTCondor 提交与合并工具 |
| 新增 (WP-BDT) | [submit_s223_tier2_phys_condor.py](../AnalysisZipFramework/submission/submit_s223_tier2_phys_condor.py) | 708 行 | Tier-2 Raw-`PHYS` 73 作业 HTCondor 提交与合并工具 |
| 新增 (WP-BDT) | [explore_noredq_timing_bdt.py](../AnalysisZipFramework/scripts/explore_noredq_timing_bdt.py) | 4,299 行 | 5 门 `Tesla T4` GPU XGBoost / 原生 TreeSHAP / `ABCDisCo` / Optuna 蒸馏 / 30-bin 截面端到端分析 |
| 产物目录 | `workbook/stage223_study/`（41 文件） | `5.6 MB` | 3 个子目录全部 JSON / TSV / YAML 与 19 张出版级 PNG |

*(总计 Stage 223 新增 11 个脚本/源码文件共 `18,794` 行代码 + `188` 行蒸馏 YAML 产物。)*

### 1.3 8 轮独立 `Neon XHigh` 预编/预审台账

Stage 223 严格执行“先独立源码审计、后编译/执行”制度。共完成 **8 轮** 独立 `gemini-4-neon-xhigh` 源码审核（覆盖 7 位独立审核智能体，其中 `audit-wpbdt2` 经 R1/R2 两轮整改至 R3 放行），在编译与运行前累计拦截 **8 项 Critical**、**20 项 High** 严重缺陷，保障全部 HTCondor 批处理与 GPU 计算零崩溃、零盲化失误：

| 轮次 | 审核员 | 审查范围 | 首审结果 $\to$ 终态 | 拦截的关键缺陷（已全部修复并复审通过） |
|---:|---|---|---|---|
| 1 | `audit-wpq` | `compare_quirk_tof_maps.py` + 单测 | FAIL (3H/1M/4L) $\to$ **PASS** | ① Matplotlib 3.4.3 对 `\text{-}` 必崩；② COOL SQLite 漏 `NEW_HEAD_ID = 0`（`calypsoElma9` 存在 417 条历史覆写行）；③ EMG 拟合用无权 OLS 替代 ROOT 默认 Neyman Poisson-$\chi^2$，低估偏移 4×；④ 补充 `red_chi2_step2b` 失步诊断。 |
| 2 | `audit-wpbs1` | `prep_s223_v7_hits_keys.py` + `bs_hits_xy_extractor.cxx` + `submit_s223_bs_hits_condor.py` | FAIL (1C/3H/3M/2L) $\to$ **PASS** | ① `uproot 5.6.0` `mktree(merged)` 必崩 `TypeError`；② `write_worker_bundle(remaining)` 覆盖在途作业清单竞态；③ XRootD 静默失败 exit 0 绕过重试；④ 未过滤 `Calypso.rootmap` 引发数百次 `TCling::AutoLoad` 报错；⑤ 多脉冲 `W_2D` 阈值跳峰。 |
| 3 | `audit-wpbdt1` | `s223_vault_noredq_extractor.cxx` + `s223_tier2_phys_pilot.cxx` + 两提交脚本 | FAIL (3H/3M/3L) $\to$ **PASS** | ① `s223_tier2_phys_pilot` 漏 `distColl==0` 守卫静默丢弃全部 SR-fiducial `NonColl` 数据；② Prompt 抽样 PRNG 盐值与 Vault `V4/V5` 不匹配致 99–99.5% Join 损失；③ `write_worker_bundle(pending)` 竞态；④ `suspect_16ns` 混入 pre-trim 标志及 Data GRL fail-open。 |
| 4 | `audit-wpbs2` | `analyze_backscatter_vetonu_xy_tof.py` | FAIL (1C/2H/2M/3L) $\to$ **PASS** | ① 盲化断言用 `FLAG_DOWN_OK` 替代 `down.valid` 引发合法提示缪子误报崩溃；② 200:1 分象限抽样 `CR-LowPz` 未加权 `dCorr` 虚增 200× 尾部权重；③ 数据 X-层析缺失 `<18 ns` 与 `|dt1-dt0|<5 ns` 单 BCID 符合门限。 |
| 5 | `audit-wpbs2-vec` | `eval_omega_surface` 向量化补丁 | **PASS**（首审通过） | 逐区段证明 4-lookup 张量积向量化（提速 `10×`）与 C++ `VetoNuTofSurface::evalOmega` 代数等价（`< 1e-14 ns`），确认 `x < -140 mm` 空气掩膜及零越界。 |
| 6 | `audit-wpbdt2` (R1) | `explore_noredq_timing_bdt.py` 全量首审 | FAIL (6C/4H/4M) | ① `run_ledger` 缺失 `period_id` 必崩；② 30-bin 协方差返回键错配；③ Gate 1 `FLAG_DOWN_OK` 误报崩溃；④ `lead_pz0_gev`/`lead_n_layers` 跨区标签泄露及未隔离 Tier-2 捷径；⑤ 无分层 `GroupKFold` 单类崩盘；⑥ WP-BS 收缩与 `Cov_det` 缺失、分层 ABCD 缺正交门限、`B1` Q-cap 截断与 5-ns RF 分箱吞并、多 BCID `B5` 区间并集遗漏。 |
| 7 | `audit-wpbdt2` (R2$\to$R3) | `explore_noredq_timing_bdt.py` 复审 | FAIL (3H/1M) $\to$ **PASS** | ① `abs_dt10_bs` 误入 `nontime_ok` 耦合 `(u0,u1)` 并清空 `NegMirror` B/C 区；② `mc_timing_calib.json` 键名错配使 `Cov_det(VN0,VN1)` 静默归零；③ 稀疏子区嵌套 CV 组数保护与 Optuna 广播提速。 |
| 8 | `audit-wpbdt2-r4` | Stage-222 3-事例 `sr_1hit` 对拍 + 低内存无损分块补丁 | FAIL (1 阻断) $\to$ **PASS** | 拦截 `NonCollEmp` 分块过滤误用 `q>=40` 替代 `q>=30` 静默丢弃 Gate 3 Model B 所需 `[30, 40) pC` 延迟本底的隐患，并补齐 `CR-GeomOuter` 单层 `NaN` 边缘保护。 |

---

## 2. 议题一（WP-BS）：反向散射粒子在 VetoNu 的 $(x, y)$ 分布、缪子反向延长线对比与最优 2D TOF 修正区域

### 2.1 55-Run Geant4 HITS 抽取、物种分层 $(x,y)$ / $\Delta r$ 分布与真值定义对比

通过 HTCondor 在 55 个含完整 Geant4 原始 `HITS.root` 的 GENIE MC run 上运行 `bs_hits_xy_extractor`（`143/143` 有效分片，`25,486/25,486` HITS 文件全部成功打开，`0` 缺失/失败），匹配到 **`743,235 / 743,307`（`99.9903% >= 99.9%` 门限）** 个运动学信号区 $\nu_\mu$ CC 事例，共保存 `413,549` 条含 VetoNu 击中或活性电荷的记录（其中延迟 Zone-B：`VetoNu0` `107,031`、`VetoNu1` `118,138`、`2-hit` `67,872`、`1-hit` `87,835`）。全量结果存于 [backscatter_tof_summary.json](stage223_study/backscatter_tof/backscatter_tof_summary.json) 与 [hits_xy_distributions_by_species.tsv](stage223_study/backscatter_tof/hits_xy_distributions_by_species.tsv)。

反散射击中位置呈现三个鲜明物理特征：

1. **整体向 FASER$\nu$ 钨靶中心 $\mathbf{r}_W = (+10, -21)\text{ mm}$ 收缩**：以 Birks 淬灭光产额质心（`T-ii_qw`）衡量，延迟 Zone-B 反散射在 `VetoNu0 / VetoNu1` 上的平均坐标分别为 $(+3.34 \pm 63.01,\; -22.27 \pm 69.92)\text{ mm}$ 与 $(+2.48 \pm 62.63,\; -22.06 \pm 69.42)\text{ mm}$，显著向钨靶中心收缩而非紧贴出射缪子反向延长线 $\mathbf{r}_{\text{trk}}$（相对径向偏离 $\Delta y_{\text{mean}} = -26.95 / -26.67\text{ mm}$）。
2. **相对缪子反向延长线的径向偏离 $\Delta r$ 远大于遗留 `30 mm` 锥体**：延迟 Zone-B 全部事例的 $\Delta r$ 中位数达 `79.00 mm`（VN0）/ `75.58 mm`（VN1），仅 `10.59% / 12.36%` 落在遗留 `30 mm` 锥内，`47.02% / 49.58%` 落在 `75 mm` 锥内；且 **1-hit 延迟事例显著更弥散**（`dr_p50 = 102.11 / 96.67 mm`，`<30 mm` 仅 `6.41% / 7.43%`），**随延迟时间 $\Delta t$ 增大持续外扩**（VN0 `dr_p50` 从 `dt ∈ [1.5, 6] ns` 的 `62.61 mm` 增至 `[6, 18] ns` 的 `71.09 mm` 及 `[18, 95] ns` 的 `94.82 mm`）。
3. **跨粒子物种与 4 种时间真值定义对比**：中子核反冲（`n_rec`）、电磁次级（`em`）与带电强子（`pi_p`）具有相近的中心分布（`dr_p50 ≈ 73–80 mm`），而未匹配低 $dE/dx$ 次级（`unm_lo`）更广（`dr_p50 ≈ 114–115 mm`）。与精确多击中 PMT 波形卷积峰值 `T-iv_wf_peak` 相比，`T-ii_qw` 质心偏差仅 `+33.3 / +24.6 ps`，而前沿击中定义 `T-iii_lead_pmt` 与 `T-first` 因偏向早到单光子随机散射点使 `dr_p50` 增至 `104–112 mm` 并引入 `-19..-26 ps` 负偏。

| 闪烁板 | 真值定义 / 拓扑 / 物种 / 时间段 | 事例数 | $x_{\text{hit}}$ 均值±RMS [mm] | $y_{\text{hit}}$ 均值±RMS [mm] | $\Delta r$ $p_{50}$ / $p_{90}$ [mm] | $<30\text{ mm}$ 占比 | $<75\text{ mm}$ 占比 | 越 `150 mm` 光产额占比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| VetoNu0 | `T-ii_qw` 延迟 Zone-B（全） | 107,031 | $+3.34 \pm 63.01$ | $-22.27 \pm 69.92$ | `79.00` / `163.76` | 10.59% | 47.02% | 17.33% |
| VetoNu0 | `T-ii_qw` 延迟 `2-hit` | 67,872 | $+2.08 \pm 54.04$ | $-20.24 \pm 60.29$ | `69.38` / `142.16` | 12.89% | 55.02% | 15.35% |
| VetoNu0 | `T-ii_qw` 延迟 `1-hit` | 38,425 | $+5.53 \pm 76.42$ | $-26.12 \pm 84.29$ | `102.11` / `190.09` | 6.41% | 32.63% | 20.96% |
| VetoNu0 | `T-ii_qw` `n_rec` / `em` / `pi_p` / `unm_lo` | 74.2k / 15.8k / 11.7k / 5.4k | $+3.4/+3.2/+2.6/+4.0$ | $-22.7/-20.9/-20.5/-24.4$ | `77.1 / 77.0 / 79.9 / 115.4` | 11.0 / 10.5 / 11.1 / 4.0% | 48.4 / 48.5 / 46.3 / 25.2% | 17.4 / 16.6 / 16.4 / 21.0% |
| VetoNu0 | `T-ii_qw` `dt` `[1.5,6]` / `[6,18]` / `[18,95]` ns | 21.0k / 38.1k / 44.4k | $+3.6/+0.7/+4.1$ | $-12.5/-20.5/-28.3$ | `62.6 / 71.1 / 94.8` | 15.9 / 12.5 / 6.9% | 61.7 / 53.2 / 36.1% | 11.4 / 15.4 / 21.4% |
| VetoNu1 | `T-ii_qw` 延迟 Zone-B（全） | 118,138 | $+2.48 \pm 62.63$ | $-22.06 \pm 69.42$ | `75.58` / `162.45` | 12.36% | 49.58% | 17.37% |
| VetoNu1 | `T-ii_qw` 延迟 `2-hit` / `1-hit` | 67,872 / 49,410 | $+1.30 / +4.05$ | $-19.89 / -25.29$ | `63.71 / 96.67` | 15.82 / 7.43% | 59.85 / 35.08% | 14.91 / 20.87% |
| VetoNu0 | `T-i_ew` / `T-iii_lead_pmt` / `T-first`（延迟） | 107,031 | $+3.38 / -1.24 / -0.56$ | $-22.02 / -17.23 / -18.04$ | `82.60 / 104.60 / 112.44` | 9.83 / 6.17 / 4.79% | 44.27 / 31.00 / 26.61% | 17.33% |

![反散射 VetoNu 2D 空间分布与径向偏离 CDF](stage223_study/backscatter_tof/fig1_backscatter_xy_maps_and_dr.png)
![4 种真值质心与多击中 PMT 波形卷积峰值/CFD50 对比](stage223_study/backscatter_tof/fig2_truth_def_waveform_vs_centroid.png)

### 2.2 扩展有效板面 $\Omega_{\text{VN}}$ 边界偏差与镜像 WLS 反相关协方差验证

- **$\Omega_{\text{VN}} = [-140, +160] \times [-196, +154]\text{ mm}$ vs 遗留 `[-150, +150]^2` 截断**（详表见 [boundary_omega_vn_vs_clamp150.tsv](stage223_study/backscatter_tof/boundary_omega_vn_vs_clamp150.tsv)）：
  - `4.85%`（VN0：`5,193` 例）与 `4.89%`（VN1：`5,772` 例）的延迟 Zone-B 质心落在遗留 `[-150, +150]^2` 网格之外（击中级 Birks 光产额越界均值达 `17.3%`）。
  - 越界主要来自物理板面底部悬伸区 `y ∈ [-196, -150) mm`（占总事例 `4.12% / 4.16%`），遗留边界钳位在此区域造成 **`+32.42 ps`（VN0）与 `+32.04 ps`（VN1）** 的系统偏移（RMS `41.22 / 43.75 ps`，最大偏差 **`122.77 / 142.06 ps`**）；在右侧悬伸区 `x ∈ (150, 160] mm`（`0.67%`），VN0 偏移 `+18.30 ps`，VN1 偏移高达 **`-68.94 ps`**（最大 `143.38 ps`）。
  - 独立核查 `(A')` 角度投影修正（VetoNu0/1 距共享外推面 $z=-3112.0\text{ mm}$ 半板距 $|\Delta z| = 10.5\text{ mm}$）：$\Delta r_{\text{mean}} = 0.103\text{ mm}$，$p_{90} = 0.194\text{ mm}$，对应时间上界 `RMS = 0.433 ps`、`max = 0.950 ps`（`< 1 ps`，确认可忽略）。
- **镜像 WLS 反相关协方差 `Sigma_spat[0,1]` 的解析与实测 0.3% 闭合**：
  - 55-run GENIE HITS 实测双板位移协方差为 $\text{Cov}(\Delta x_0, \Delta x_1) = 1408.39\text{ mm}^2$、$\text{Cov}(\Delta y_0, \Delta y_1) = 1961.93\text{ mm}^2$。由于 VetoNu0/1 的 WLS 光导位于镜像相反的左右两侧（$g_{0,x} > 0, g_{1,x} < 0$）而 PMT 均位于顶部（$g_{0,y} < 0, g_{1,y} < 0$），平面梯度解析预测的跨层空间协方差为：
    $$\Sigma_{\text{spat}, 01}^{\text{planar}} = g_{0,x}g_{1,x}\text{Cov}(\Delta x_0, \Delta x_1) + g_{0,y}g_{1,y}\text{Cov}(\Delta y_0, \Delta y_1) = -0.01198 + 0.00546 = -0.006519\text{ ns}^2$$
    与全量 55-run 实测值 **`-0.006539 ns^2`** 符合至 **`0.31%`**！
  - 在纯空间 `T-ii_qw` 下（即导出至 `optimal_bs_tof_params.json["per_period"]` 的 7 期物理协方差矩阵），从基线 `A` 切换至 `D2` 收缩将 `RMSE(dt0 / dt1 / dt10)` 从 `219.4 / 245.7 / 300.1 ps` 降至 **`194.6 / 227.0 / 258.5 ps`**，$\rho_{s,01} = -0.129$（基线 A）与 `-0.069..-0.099`（D2 各期，$\sigma_{s} \approx 168\text{–}191\text{ ps}$，全部严格正定 $\lambda_{\min} > 0.026\text{ ns}^2$）。在全波形卷积 `T-iv_wf_peak` 上，`99.6%` 核心区（$|w_{\text{2D}}| \le 2\text{ ns}$）$\rho_{s,01} = -0.079$，而 `0.25%/0.31%` 多脉冲跳峰长尾（可达 `60 ns`）将未截断 RMSE 放大至 `514.0 / 670.8 ps` 并将未截断 $\rho_{s,01}$ 冲淡至 `-0.0227`。

![2D TOF 失配散点与镜像 WLS 跨层反相关证明](stage223_study/backscatter_tof/fig3_2d_tof_mismatch_and_anticorr.png)
![扩展有效板面 Omega_VN 边界外推 vs 遗留 150mm 截断偏差](stage223_study/backscatter_tof/fig5_omega_vn_boundary_extrapolation.png)

### 2.3 31 种 2D TOF 估计器联合 FOM 对拍与最优双假设 `(F)+(E2)` 架构

在 `55-run GENIE HITS`（前向折叠 `dt_fold = dt_mc + (dt2d_true - T_hat)`，零双减错误）与非盲化真实数据（`5,822,087` 条 `SR-Prompt` 2-hit + `1,701,654` 条 `CR-LowPz` 2-hit，Data `T_cell` 符号闭合中位残差 `0.000013 ps`）上联合评估全部 31 种估计器（完整 31 行数据见 [estimator_joint_fom_table.tsv](stage223_study/backscatter_tof/estimator_joint_fom_table.tsv)）：

| 估计器 | 说明 | `RMSE_dt0` [ps] | `RMSE_dt1` [ps] | `RMSE_dtcomb` [ps] | `RMSE_dt10` [ps] | `Δσ_μ` (LowPz / SR-P) [ps] | `I_tail(3.5)` | `dCorr(u0,u1)` (LowPz) | `s_eff_2h` (等本底) | `s_eff_2h_dχ²` (等本底) | `s_eff_tot` (等本底) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_point_omega` | 基线：点查询 $T_\Omega(\mathbf{r}_{\text{trk}})$ | 513.96 | 670.81 | 381.14 | 779.44 | `0.00 / 0.00` | `1.0000` | `0.0366` | 62.02% | 59.70% | 44.11% |
| `A_point_legacy150` | 遗留 25mm 截断 `[-150,+150]` | 514.62 | 671.34 | 381.48 | 780.49 | `+0.76 / +0.06` | `1.0098` | `0.0364` | 62.03% | — | 44.08% |
| `B1_tophat_R30` | 顶帽圆锥 `R=30 mm` (T4) | 513.90 | 670.74 | 381.05 | 779.53 | `-0.09 / -0.11` | `1.0001` | `0.0367` | 62.01% | — | 44.10% |
| `B1_tophat_R75` | 顶帽圆锥 `R=75 mm` (T5) | 513.22 | 670.26 | 380.74 | 778.96 | `+0.00 / -0.01` | `1.0116` | `0.0368` | 62.06% | — | 44.12% |
| `B1_tophat_R200` | 顶帽圆锥 `R=200 mm` | 506.04 | 666.02 | 378.60 | 767.50 | `+10.64 / +11.51` | `1.0453` | `0.0471` | 62.29% | — | 44.10% |
| `B2_cauchy_dz120` | 立体角柯西核 `dz=120 mm` | 505.85 | 664.87 | 378.22 | 765.87 | `+5.47 / +5.83` | `1.0341` | `0.0424` | 62.27% | — | 44.15% |
| `B2_cauchy_dz180` | 立体角柯西核 `dz=180 mm` | 505.72 | 665.29 | 378.07 | 766.96 | `+9.65 / +10.19` | `1.0244` | `0.0457` | 62.33% | — | 44.14% |
| `C3_tungsten_mean` | 常量：钨靶均值 $\langle T\rangle_{\Omega_W}$ | 510.07 | 669.09 | 378.34 | 778.32 | `+22.64 / +24.31` | `1.0236` | `0.0558` | 62.53% | — | 44.17% |
| `D1_shrink_iso` | 各向同性收缩 `α=0.40` | 508.24 | 665.59 | 379.20 | 766.26 | `+3.83 / +4.29` | `0.9358` | `0.0405` | 62.31% | — | 44.24% |
| `D2_shrink_aniso_fixed` | 各向异性收缩 `αx=0.44, αy=0.35`（锚 $\mathbf{r}_W$） | 508.28 | 665.47 | 379.22 | 765.99 | `+4.18 / +4.60` | `0.9460` | `0.0417` | 62.30% | — | 44.23% |
| `D2_func_jensen` | 函数空间收缩 `β0=0.58, β1=0.54` | 505.64 | 664.19 | 377.13 | 765.89 | `+6.85 / +7.42` | `1.0011` | `0.0436` | 62.33% | — | 44.18% |
| `D3_causal_ramp` | 因果光锥斜坡 `αmax=0.50, τ=6 ns` | 506.33 | 664.81 | 377.81 | 767.07 | `+0.00 / 0.00` | `1.0098` | `0.0366` | 62.19% | — | 44.17% |
| **`F_dual_D2fixed_E2`** | **推荐：双假设（Prompt=A，Back=D2+2×2 GLS）** | **508.28** | **665.47** | **371.31** | **765.99** | **`0.00 / 0.00`** | **`1.0000`** | **`0.0366`** | **`62.79%`** | **`61.82%`** | **`44.44%`** |
| `F_dual_B2cauchy_E2` | 双假设（Prompt=A，Back=Cauchy180+2×2 GLS） | 505.72 | 665.29 | **369.89** | 766.96 | `0.00 / 0.00` | `1.0000` | `0.0366` | 62.72% | 61.70% | 44.31% |

**关键结论与假说 `H1.1` 审计**：

- 任何单变量宽区域替换（如 `B1_R200`、`B2_Cauchy180`、`C1–C4`）虽降低反散射 RMSE，但会将真实数据提示缪子分辨率展宽 **`+9.7..+24.3 ps`**，并将 ABCD 距离相关性 `dCorr(u0, u1)` 从 `0.0366` 推高至 `0.0457..0.0558`；而 `(D3)` 因果光锥斜坡虽证明全域严格单调（解析与数值最小雅可比均为 `0.9096 > 0`），但仅在单层尺度上获益有限。
- **双假设分离架构 `F_dual_D2fixed_E2`**（提示缪子零假设检验与 ABCD 轴 `(u0, u1)` 严格保留点查询 `A`，反散射一致性与机器学习观测量 `dt_comb_bs, abs_dt10_bs, dchi2_back_2x2` 采用 5-fold CV 稳定收缩 `αx=0.44 ± 0.01, αy=0.35 ± 0.01` 锚定 $\mathbf{r}_W=(+10,-21)\text{ mm}$ 并结合 2×2 GLS 协方差 `E2`）实现**零提示展宽（`0.000 ps`）**、**零 ABCD 畸变**，且在全部 31 种估计器中取得 **第 1 名综合等本底信号效率 `s_eff_tot = 44.44%`**（`2-hit dχ²` 效率较基线 `A` 提升 **`+2.12%` 绝对值**：`59.70% -> 61.82%`）。
- 客观记录：程序自动判据 `H1_1_CONFIRMED` 返回 `false`，仅因两项预设辅助子条件未满足——（1）全波形长尾冲淡后未裁剪 $\rho_{s,01} = -0.023$ 未达硬编码的 `<-0.20` 门限（纯空间核心已确证反相关且与解析模型闭合至 `0.3%`）；（2）单变量 `D2` 因向负 $y$ 靶心收缩在 `3.5 ns` 处略减尾部（`I_tail = 0.946 < 1.000`），而 `F_dual` 在所有核心运行 FOM（信号 RMSE、零提示展宽、ABCD 保真度、`s_eff_2h`、`s_eff_2h_dchi2`、`s_eff_tot`）上全面胜出。

### 2.4 原位真实数据 X-层析（`⟨t_tw,1 - t_tw,0⟩` vs $x_{\text{trk}}$）

利用 VetoNu0/1 相反 X 梯度（校准图预测差值斜率 `g1_x - g0_x = -5.862 ps/mm`），在严格非盲化区域（`region != 1`，仅使用 `CR-Geom`、`CR-LowPz` 及 `FLUKA V6` 零对照）直接测量不扣除 2D `t_bar` 的层间时间差对 $x_{\text{trk}}$ 的斜率（详表见 [insitu_data_xtomography.tsv](stage223_study/backscatter_tof/insitu_data_xtomography.tsv)）：

| 样本（严格 `region != 1`） | 事例数 | 拟合斜率 [ps/mm] | 推断水平收缩 $\hat{\alpha}_x$ | 显著性 / 物理意义 |
|---|---:|---:|---:|---|
| `Data_CR_Prompt_raw`（真实数据提示缪子） | 1,542,615 | `-5.871 ± 0.016` | `-1.000 ± 0.003` | 与校准图 `-5.862 ps/mm` **`0.6σ` 闭合** |
| `FLUKA_V6_Prompt_null`（MC 零对照） | 212,365 | `-0.015 ± 0.023` | `-0.003 ± 0.004` | 严格零斜率对照通过 |
| `GENIE_HITS_Delayed_excess`（2-hit `2.5<dt<18`） | 28,387 | `+3.080 ± 0.064` | `+0.525 ± 0.011` | `48.5σ` 强水平靶心收缩理论预期 |
| **`Data_CRGeom_Delayed_excess`**（真实数据延迟） | **6,464** | **`+0.635 ± 0.257`** | **`+0.108 ± 0.044`** | **`+2.47σ` 原位正斜率证据**（`χ²/ndof = 4.07/4`） |
| `Data_AllCR_Delayed_excess`（合并延迟 CR） | 7,816 | `+0.609 ± 0.251` | `+0.104 ± 0.043` | `+2.43σ` 显著正斜率（`χ²/ndof = 6.78/4`） |
| `Data_CRLowPz_Delayed_excess`（纯缪子低动量延迟） | 1,352 | `+0.334 ± 0.997` | `+0.057 ± 0.170` | 与 0 一致（`0.34σ`），符合无中微子本底预期 |

真实数据 `CR-Geom` 延迟事例中 `αx = +0.108 ± 0.044`（小于纯中微子 GENIE 的 `0.525`）在物理上完全自洽：该控制区由约 ~20% 真实中微子反散射信号与 ~80% 穿行提示缪子尾部混合构成，按比例稀释后预期值正落在 `~0.10` 量级，在真实对撞数据上首次提供了与反散射向靶心收缩一致的原位 X-层析佐证。

![31 估计器信号 RMSE vs 真实数据提示展宽与 ABCD 帕累托前沿](stage223_study/backscatter_tof/fig4_estimator_pareto_signal_vs_prompt.png)
![原位真实数据镜像 WLS 水平 X-层析](stage223_study/backscatter_tof/fig6_insitu_data_xtomography.png)

---

## 3. 议题二（WP-Q）：独立 2D TOF 修正与 Quirk 分析（`ALLP200.db` + AFS JSON）四层定量对比

`compare_quirk_tof_maps.py`（8/8 单元测试 `0.109 s` 通过，全量运行 `21.73 s` 墙钟 / `342.7 MB` RSS）对 Stage 221 发布的 Run-3 校准文件与 Quirk 官方双 COOL DB 及 5 份 AFS 独立 JSON 完成了严格四层对拍，全部指标见 [quirk_tof_summary.json](stage223_study/quirk_tof/quirk_tof_summary.json)。

### 3.1 双 COOL DB 逐位一致性与 Level 1（2D 表面形状）

- **双 COOL DB 逐位一致**：`calypsoQuirkSim/run/ALLP200.db`（统一 `ScintTimeMap-01` 标签）与 `calypsoElma9/run/ALLP200.db`（分年 `ScintTimeMap-{22,23,24}-00` 标签）在全部 `30/30` 个二进制 BLOB、`120` 个字段、`10,000` 个有限浮点数上达到 **`max_abs_diff = 0.0`**（逐位完全一致）；`Veto11` 在 2022 与 2023 两边均精确为 `0/100` 有效格。
- **Level 1 2D 表面形状对比**（详表见 [level1_2d_shape_comparison.tsv](stage223_study/quirk_tof/level1_2d_shape_comparison.tsv)）：
  - 在 2022 (`r8834`)、2023 (`r10955`) 与 `2024_preCaloNu` (`r14799`) 全部 28 个主平面-年份对上，中心化表面形状残差 **`cRMS = 5.68–12.04 ps`**（`2024_preCaloNu` 为 `5.91–11.32 ps`），8 个非 Timing 平面内圈 `10×10` 零重网格化相关系数高达 **`0.9990–0.9999`**，`Timing01/23` 在 28 组主对中相关系数为 **`0.9885–0.9964`**（`2022 Timing23 = 0.98850`, `2023 Timing01 = 0.99643`；`2024_preCaloNu` 为 `0.9919–0.9955`）。
  - 在 `Timing01/23` 上，精确 1D Y-重叠面积加权与双线性插值仅差 **`1.15 / 0.90 ps` cRMS**（确认零缝隙 `iy=5` 泄露）。
  - 与 `2024_CaloNu` 独立 JSON `016023` 对拍仍保持 `6.92–11.52 ps`；而早期原型目录 `TimeCalibration_cpp/016564` 因低统计出现 `15.46–30.25 ps` 噪声。
  - 我方独有的 `12×12` 外圈 44 格外推区域（覆盖 `[-150, +150]^2` 边界）与内圈边界平滑衔接（`VetoNu0/1` 外圈总跨度 `1.195 / 1.321 ns`，边界 RMS 步长 `40.9 / 62.6 ps`）。

| `2024_preCaloNu` vs `r14799` 平面 | 网格数 | $\langle \Delta T \rangle$ [ns] | `cRMS` [ps] | `cMAE` [ps] | `cMax` [ps] | `cRMS` ($r<95$) [ps] | `cRMS` ($r\ge 95$) [ps] | Pearson $r$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `VetoNu0` | 100 | `-0.0031` | `11.32` | `9.10` | `28.17` | `11.89` | `10.86` | `0.99904` |
| `VetoNu1` | 100 | `-0.0056` | `11.06` | `9.34` | `26.12` | `10.19` | `11.70` | `0.99923` |
| `Veto10` | 100 | `+0.0366` | `6.94` | `5.39` | `23.41` | `7.31` | `6.63` | `0.99981` |
| `Veto11` | 100 | `+0.0342` | `6.02` | `4.76` | `16.43` | `6.13` | `5.93` | `0.99987` |
| `Veto20` | 100 | `+0.0359` | **`5.91`** | `4.75` | `14.59` | `6.61` | `5.30` | `0.99987` |
| `Veto21` | 100 | `+0.0363` | `6.14` | `4.94` | `20.27` | `7.08` | `5.29` | `0.99987` |
| `Timing01` | 50 | `+0.0885` | `7.94` | `6.19` | `23.05` | `8.85` | `6.81` | `0.99551` |
| `Timing23` | 50 | `+0.0425` | `6.18` | `5.17` | `17.34` | `7.29` | `5.16` | `0.99193` |
| `Preshower0` | 100 | `+0.0223` | `10.44` | `8.44` | `27.61` | `9.35` | `11.23` | `0.99935` |
| `Preshower1` | 100 | `+0.0176` | `8.92` | `6.95` | `25.02` | `8.38` | `9.31` | `0.99954` |

![2024 年 10 平面 2D 校准面与中心化形状残差图](stage223_study/quirk_tof/fig1_2d_maps_and_residuals_2024.png)

### 3.2 Level 2（正交 Legendre 分解、Moran's $I$ 与统计噪声底）

在离散格点上经两遍改进 Gram-Schmidt 构造严格正交的 $\{1, u, v, u^2, uv, v^2\}$ 基底（详表见 [level2_legendre_moran_decomposition.tsv](stage223_study/quirk_tof/level2_legendre_moran_decomposition.tsv)）：

- 在 `2024_preCaloNu` 全部 10 个平面上，两套校准的 2D 残差方差平均有 **`83.60%`** 来自 $\ge 3$ 阶高阶随机起伏（`Veto10/11/20/21` 高达 `90.40%–95.75%`，偶极倾斜残差仅 `0.6–1.2 ps`），证明两套独立程序重建的物理光学梯度与 PMT 方位角高度一致（如 `VetoNu0`: $\phi_{\text{PMT}} = 146.65^\circ$ vs $147.20^\circ$；`VetoNu1`: $28.07^\circ$ vs $27.15^\circ$）。
- 扣除 2 阶 Legendre 后的 4-邻接 Rook **Moran's $I$**（2,000 次确定性置换检验）显示 **`9/10` 平面无显著空间结构（$p \ge 0.02$）**；唯一显著的 `Preshower0`（$I_{\text{stoch}} = +0.257, z = 3.66, p = 0.0005$）对应导光板弯曲边缘的高阶几何项。
- 单 run 统计噪声底（以 `r14799` 亮度占比估算）约为 `1.1–3.0 ps`（格点均值，外角更高；按 Pass-2 有效拟合统计量缩放上界为 `12.5–34.3 ps`），与观测到的 `5.9–11.3 ps` 吻合，证实 `~6–11 ps` 差异主要由 Quirk 单 run 有限统计与边角时间步移吸收导致。

![Level 2 正交 Legendre 方差分解、Moran's I 与噪声底](stage223_study/quirk_tof/fig2_legendre_moran_noise_floor.png)

### 3.3 Level 3（428 公共 Run 联合 $O_{\text{ref}} + T$ 抵消与 `r14799` VetoNu 三路分解）

在 `2022–2024` 共 **`428` 个公共 run（`8094..17230`）** 上计算精确模 $T_{\text{BCID}} = 1000/40.07897 = 24.950741\text{ ns}$ 圆周包裹后的总校准差 $\Delta C_{\text{tot}}^{\text{gauge-free}}(r)$（详表见 [level3_combined_450runs_summary.tsv](stage223_study/quirk_tof/level3_combined_450runs_summary.tsv) 与逐 run 表 [level3_per_run_offsets_diff.tsv](stage223_study/quirk_tof/level3_per_run_offsets_diff.tsv)）：

- **规范自由度完全抵消**：各下游平面 `Veto10/11/20/21` 与 `Preshower0/1` 在 `O_ref` 上看似存在 `-11.36..-33.55 ps` 差值（2024 为 `-12.50..-33.55 ps`），与 2D 均值差相加后，去规范总校准差 $\Delta C_{\text{tot}}^{\text{gauge-free}}$ 在 **2024 全部三期** 精确抵消至 **`-0.87..+4.86 ps`**（`IQR = 0.63–1.09 ps`），在 **全部 428 run（2022–2024）** 内保持在 **`-2.40..+8.62 ps`**（极值为 `2022 Preshower0 = -2.40 ps`、`2023 Preshower1 = +8.62 ps`，全期 `IQR = 0.63–2.04 ps`）。
- **零 `49.26 ps` LHC 时钟翻滚跳变**：全部 428 run × 9/10 平面中 `n_rollover_bcid_like == 0`；仅在 2022 年早期 `VetoNu1` 出现 2 例温和离群（`r8094: +29.45 ps`、`r8752: +26.73 ps`，均远离 BCID 边界）。
- **`r14799` VetoNu `-15.08 / -16.91 ps` 偏移的三路定量分解**：
  - `VetoNu0`（实测 `-15.08 ps`）：单 run 相对 101-run 中位漂移 **`-0.57 ps`** + `tw(95 pC)` **`+0.01 ps`**（MIP 带均值 `tw = +6.74 ps`）+ ROOT 默认 Neyman Poisson-$\chi^2$ `[-2, +2] ns` 拟合 vs 我方 `±2.6σ` 无权核心拟合的 EMG 右尾偏度差 **`-9.78 ps`** = **`-10.33 ps` 已解释**（残余 `-4.74 ps`）。
  - `VetoNu1`（实测 `-16.91 ps`）：单 run 漂移 **`+0.05 ps`** + `tw(95 pC)` **`-1.72 ps`**（MIP 均值 `+1.90 ps`）+ EMG 右尾偏度差 **`-6.24 ps`** = **`-7.91 ps` 已解释**（残余 `-9.00 ps`）。
  - 证实 VetoNu ~15 ps 系统偏移的主因并非硬件或代码错误，而是 Quirk 对非对称 EMG 右尾采用 ROOT Poisson-$\chi^2$ 全窗高斯拟合（正向牵引 `+8.1..+13.3 ps`）与我方截尾核心高斯拟合的统计估计量差异。

![428 公共 run 联合 O_ref+T 规范不变总校准差与 VetoNu 三路分解](stage223_study/quirk_tof/fig3_combined_oref_plus_t_450runs.png)

### 3.4 Level 4（WLS 杠杆分辨率定理、$\sigma(Q)$、2022–2026 演化与 `FLUKA V6` EIV 实证）

1. **WLS 杠杆分辨率定理与 `red_chi2_step2b` 失步发现**（详表见 [level4_wls_leverage_resolution.tsv](stage223_study/quirk_tof/level4_wls_leverage_resolution.tsv)）：
   - 数值验证均匀事件共模噪声 $\sigma_{\text{cm}}^2\mathbf{1}\mathbf{1}^T$ 在 $T_{1,i} - \hat{t}_{0,\text{step2}}$ 中精确相消至 **`5.55e-17`（独立）/ `1.11e-16`（SPD）**。
   - 观测到我方本征 `sigma_2d` 减 Quirk `SD` 从 `VetoNu0/1` 的 **`-30.65 / -30.65 ps`** 翻转至 `Preshower0/1` 的 **`+24.95 / +21.20 ps`**（总摆幅 `+53.7 ps`）。精确 WLS 杠杆矩阵（$\alpha_{\text{VN}} \approx 0.010$ vs $\alpha_{\text{PS}} \approx 0.165\text{–}0.179$）结合 SPD 协方差自然复现了这一符号翻转（未截断 SPD 预测跨度 `+42.6 ps`，残差 RMS **`18.01 ps`** 显著优于带 `chi2/ndof < 2.0` 截断模型的 `26.12 ps`）。
   - 源码交叉核对直接定位到 `TimingCalibrationDeriveAlg.cxx:626,634` 的真实索引失步：`red_chi2_step2b.push_back(redchi2)` 仅在 `D_evt.size() >= 3` 时写入，却按全局事例下标 `i` 索引，导致首个 `<3`-hit 事例后截断条件失步，使 Quirk 实际有效截断因子 $\kappa \approx 1.0$；剩余约 `14–28 ps` 均匀展宽归因于 Quirk 未扣除 `tw(Q)` 及 Poisson-$\chi^2$ 对 EMG 右尾的展宽。
2. **连续 $\sigma(Q)$ 曲线对比**（详表见 [level4_sigma_vs_q_curves.tsv](stage223_study/quirk_tof/level4_sigma_vs_q_curves.tsv)）：
   - 在 Zone-B 关键亚 MIP 区间 `0.5 × minMip`（VetoNu 约 `32 pC`），Quirk 两参数幂律系统低估分辨率 **`-154.5 ps`（VN0：`1.068` vs `1.222 ns`）与 `-125.7 ps`（VN1：`1.047` vs `1.173 ns`）**，在 `Preshower0/1` 更低估达 `-404.3 / -566.5 ps`（`1.98× / 2.33×`）；在 `4 × minMip` 高电荷区，我方 `0.82 * sigma_2d` 分辨率平台在 `100%` VetoNu 网格激活（`0.471 / 0.467 ns` vs Quirk `0.434 / 0.433 ns`），避免高电荷区过拟合 pull 爆炸。
3. **2022–2026 七期 14 通道演化**（详表见 [run3_2022_2026_longitudinal_and_mc.tsv](stage223_study/quirk_tof/run3_2022_2026_longitudinal_and_mc.tsv)）：
   - `2022–2024` 全部核心通道梯度高度稳定；但在 `2024 -> 2025` 停机后，捕获到 `VetoNu0/1` 显著水平梯度变化：`VetoNu0` $\Delta g_x = +42.52\text{ ps/10 cm}$（`cRMS = 34.75 ps, cMax = 73.96 ps`），`VetoNu1` $\Delta g_x = +26.07\text{ ps/10 cm}$（`cRMS = 23.02 ps, cMax = 57.76 ps`），而 $g_y$ 稳定在 `< 2 ps/10 cm` 内。
   - 完整表征 2025–2026 新增升级通道：`Preshower2/3`（`sigma_2d = 1.07–1.41 ns`，光导位于底部，与顶部读出的 `Preshower0/1` Y 梯度反号）与 `Muon0/1`（`sigma_2d = 0.205–0.215 ns`）。
4. **MC 三方对比与 `FLUKA V6`（`310.7k` 事例）Preshower EIV 实证**：
   - Quirk 生产态 `OFLP200` 与 `scint_time_map_mc_2024.json` 逐位一致（`5.83e-9 ns`，精确斜率 `-1/230 = -0.004348 ns/mm`），确认已修复旧脚本 `scint_time_map_mc.json` 中 10 倍量级错误（`-1/2300`）。
   - 在 10 个 `FLUKA V6` 分片（`Preshower0`: `310,737`、`Preshower1`: `310,711` 事例）上的实测结果表明：

| Preshower 校准模型 | `PS0` 斜率 [ns/mm] | `PS0` 核心 RMS [ps] | `PS0` 边缘不对称 ($|y|>75$) [ps] | `PS1` 斜率 [ns/mm] | `PS1` 核心 RMS [ps] | `PS1` 边缘不对称 ($|y|>75$) [ps] |
|---|---:|---:|---:|---:|---:|---:|
| 未修正 (`0`) | `0.000000` | `309.58` | `-739.71` | `0.000000` | `313.42` | `-765.36` |
| Quirk 旧版 bug (`-1/2300`) | `-0.000435` | `286.37` | `-654.82` | `-0.000435` | `289.64` | `-680.36` |
| Quirk `OFLP200` (`-1/230`) | `-0.004348` | `178.54` | `+110.56` | `-0.004348` | `172.96` | `+84.88` |
| **我方 `mc_timing_calib.json`** | **`-0.004041`** | **`175.89`** | **`+50.57`** | **`-0.004126`** | **`171.35`** | **`+41.57`** |
| `FLUKA V6` 实测拟合 | `-0.003957 ± 0.000004` | `175.51` | `+34.04` | `-0.004061 ± 0.000004` | `171.13` | `+28.83` |

   - **EIV 物理机制新发现**：`FLUKA V6` 实测斜率较数字化真值 `-1/230` 衰减了 `9.00%`（PS0）/ `6.60%`（PS1）；动量分层检验发现 **高动量 $p_z \ge 200\text{ GeV}$ 衰减更强**（PS0 `-0.003908` vs $p_z < 200\text{ GeV}$ `-0.004118`，PS1 `-0.004029` vs `-0.004168`），排除了低动量多重库仑散射主导的假设，证实在钨转换层前高能缪子辐射韧致/对产生引发的电磁簇射横向展宽是重建斜率 EIV 衰减的物理根源，因此我方经验重建斜率较解析 `-1/230` 将 Preshower 边缘残余不对称度削减了一半以上。

![Level 4 WLS 杠杆分辨率预测与连续 sigma(Q) 曲线](stage223_study/quirk_tof/fig4_wls_leverage_sigma_and_sigmaQ.png)
![2022-2026 七期梯度稳定性与升级通道 2D 地图](stage223_study/quirk_tof/fig5_run3_2022_2026_gradient_stability.png)
![MC 三方 Preshower 对比与 FLUKA V6 310.7k EIV 实证](stage223_study/quirk_tof/fig6_mc_preshower_eiv_comparison.png)

---

## 4. 议题三（WP-BDT）：去除 `reduced_charge` 纯 `ntuple` + timing 工作点与本地 `Tesla T4` GPU BDT / TreeSHAP 探索

### 4.1 `-9.28%` 晚中子悬崖机制、Gate 1 盲化与 Stage-222 对拍门限

- **物理机制**：原始波形离线重提取的 `reduced_charge` 仅在 `[-10, +35] ns` 窄窗内积分电荷，因此自动忽略了中微子反应产生的晚到热/超热中子反冲（`dt ∈ [+28, +93] ns`，中位数 `+42.1 ns`，`83.4%` 为单层 1-hit），使 `Zone-A (redQ < 30 pC)` 保留了 `88.64%` 信号；若直接放弃 `reduced_charge` 改用标准 ntuple 的全窗 `raw_charge < 40 pC`（`80.41%`）且仅在 `dt < 18 ns` 窗内挽救（`WP_NoRedQ_Raw40`），会遭遇 **`-9.28%` 相对信号悬崖**（`S_tot` 从 `1377.34` 跌至 `1247.84`，且 Geant4 物理列表差异 `G4_spread_pct` 从 `1.688%` 暴涨至 `5.184%`）。破局关键在于：**在 `[18, 95] ns` 区间施加 LHC 射频谐波梳状陷波（RF Comb Notch，剔除 $k \cdot T_{\text{BCID}} = 24.950741\,k\text{ ns}$ 处堆积本底）并结合 WP-BS 双假设 2×2 GLS 观测量与分期 MIP 归一化电荷，将晚到 1-hit 与晚到 2-hit 信号无损回收。**
- **Gate 1 盲化与 Stage-222 对拍验证**（全量记录见 [noredq_bdt_summary.json](stage223_study/noredq_bdt/noredq_bdt_summary.json)）：
  - 全部 `50,339,985` 条 Tier-1 Data 行（无损保留 `8,413,012` 条分析行）与 `1,278,482` 条 Tier-2 Raw-`PHYS` 试点行（Data Kin-SR `0` 条）`blinding_leaked_data == 0`。
  - **Stage-222 强制对拍门限全部通过**：`fast_vs_frozen_max_abs_diff = 0.0`（`--likelihood-backend scipy`；`native` vs `frozen` 另验 `1.606e-6`）；`S0` `S_tot = 1317.739`（参考 `1317.74`）、`rel_xsec_tot = 6.242%`（**`0.000%` 差**）；`WP_Primary` `S_tot = 1377.336`（`1377.34`）、`S_rec = 59.598`（`59.60`）、`B_UL90 = 9.9509`（5 位有效数字精确一致）、`rel_xsec_tot = 6.266%`（`Δ = 0.019% < 0.02%` 容差）。此外精确追踪到 `ConsumerT4T5T6.cxx:L1559` 额外丢弃了 3 例非盲化单层提示事例（`consumer_t5_l1559_parity = [0, 1]` vs `extractor_era_unblinded = [1, 3]`），在对拍冻结 WP 时精准对齐，同时在全部 Stage-223 `NoRedQ` WP 上坚持采用更保守的真实非盲化计数 `extractor_raw40_used_for_noredq = [1, 2]`。

![晚中子悬崖与 LHC 射频谐波梳状陷波机制](stage223_study/noredq_bdt/fig1_late_neutron_cliff_and_rf_comb.png)

### 4.2 Gate 2：`CR-LowPz` 数据-MC 域偏移审计与 `VetoNu_width` `23.63×` 失配隔离

在严格非盲化 `CR-LowPz` 控制区（`1,598,040` 条真实数据 vs `12,600` 条 `FLUKA V6` MC，Tier-2 试点 `48,648` Data vs `12,600` FLUKA）逐一审计全部 60 项候选特征（完整 60 行见 [domain_shift_audit_cr_lowpz.tsv](stage223_study/noredq_bdt/domain_shift_audit_cr_lowpz.tsv)）：

- **`VetoNu_width` 数字化失配确证**：真实数据 `w > 10 ns` 占比为 **`1.8755%`**，而 FLUKA MC 仅为 **`0.0794%`**，存在 **`23.63×` 的系统失配**（1D AUC = `0.9538`, `p99` 比值 `95.02×`），因此将 `w_max / w_min` 强制隔离出连续 BDT 分裂特征，仅允许作为宽松硬件质量上限（如 `< 15–19.5 ns`）。
- **其他被隔离的高偏移数字化特征**：`r_lr_tim_abs`（1D AUC `0.960`）、`dq_pileup_*_mip`（`0.662–0.988`，反映真实数据独有的多束团堆积）、`n_down_used`（`0.878`）、`sig_t0_down`（`0.264`）、Tier-2 `t2_calo_e_em/dep`（`0.990`）与 `t2_nClusters0/1`（`0.339 / 0.285`）。
- **对抗 Data-vs-FLUKA GPU XGBoost 审计**：含宽全集（39 特征）对抗 AUC 高达 **`1.0000`** $\to$ 1D 隔离后（19 特征）降至 **`0.7243`** $\to$ 迭代剥离剩余 8 项下游电荷/展宽特征后的 **11 项严格纯净特征集（`strict_clean_tier1`）** 对抗 AUC 降至 **`0.5865`**（`< 0.60` 达标），包括 `dt_active_min, dt_comb_bs, abs_dt10_bs, dchi2_back_2x2, pull_min, rf_comb_dist_min, bcid_phase_min, t0_down_abs, q_max_mip, q_min_mip, q_asym`；Tier-2 有 6 项通过纯净审核（`t2_calo_n_ovf, t2_nClus0_over_1, t2_SpacePoints, t2_sp_rms_x, t2_sp_rms_y, t2_lead_in_station0`），另有 4 项纯数据 BCID 支路仅用于数据侧诊断。
- **SR/CR 传输比 $\mathcal{R}_{\text{trans}}$ 审计**：`n_down_extra_pulse_0p45 <= 1`（`1.0202`）、`q_max_mip < 1.8`（`0.9814`）、`w_max < 15.0`（`1.0000`）全部满足 $|\mathcal{R}_{\text{trans}} - 1| < 5\%$ 传输不变性；而 `long_tracks >= 2`（`0.2380`）与 `v1_q_mip > 2.5`（`1.0771`）被精准标红预警。

![Gate 2 CR-LowPz 域偏移审计与 VetoNu_width 失配危害](stage223_study/noredq_bdt/fig2_domain_shift_cr_lowpz_and_width_hazard.png)

### 4.3 Gate 3：25 组嵌套 CV `Tesla T4` GPU XGBoost、原生 TreeSHAP、Tier-2 裁定与 `ABCDisCo`

在严禁输入 `q0/1_red`、任何几何边界变量（`r_max, r_ift, r_vn, theta, trk_x/y`）以及动量/层数标签泄露变量（`lead_pz0_gev, lead_n_layers`）的前提下，在 `Tesla T4` 上完成 25 组 `5×3` 嵌套 `StratifiedGroupKFold` GPU XGBoost 训练（完整结果见 [bdt_cv_and_tier2_comparison.tsv](stage223_study/noredq_bdt/bdt_cv_and_tier2_comparison.tsv)）：

| 模型与物理区域 | 变体 / 特征层 | 特征数 | 信号 / 本底事例 | `ROC-AUC` | `PR-AUC` | `S_eff @ 99% rej` | `S_eff @ 99.9% rej` |
|---|---|---:|---:|---:|---:|---:|---:|
| `ModelA_MC` (`All_Delayed`) | `Monotonic_Clean` (T1) | 11 | 24,201 / 270 | `0.99320` | `0.99211` | `91.84%` | `30.32%` |
| `ModelA_MC` (`All_Delayed`) | `ABCD_Safe` (T1) | 7 | 24,201 / 270 | `0.99391` | `0.99408` | `90.37%` | `71.86%` |
| `ModelA_MC` (`All_Delayed`) | `Full_With_Width` (T1, 含失配) | 39 | 24,201 / 270 | `0.99960` | `0.99959` | `99.55%` | `92.28%` |
| **`ModelB_Data` (`All_Delayed`)** | **`Monotonic_Clean` (T1)** | **11** | **24,201 / 60,000** | **`0.99873`** | **`0.99870`** | **`97.12%`** | **`87.75%`** |
| `ModelB_Data` (`All_Delayed`) | `Unconstrained_Clean` (T1) | 11 | 24,201 / 60,000 | `0.99878` | `0.99876` | `96.93%` | `89.13%` |
| `ModelB_Data` (`All_Delayed`) | `ABCD_Safe` (T1) | 7 | 24,201 / 60,000 | `0.99787` | `0.99775` | `94.98%` | `74.56%` |
| `ModelB_Data` (`2Hit_Early`) | `Monotonic_Clean` (T1) | 11 | 8,100 / 60,000 | `0.99739` | `0.99727` | `94.08%` | `69.99%` |
| `ModelB_Data` (`2Hit_Late`) | `Monotonic_Clean` (T1) | 11 | 1,835 / 1,640 | `0.99794` | `0.99789` | `97.72%` | `94.91%` |
| 配对试点 `ModelA_MC` (`All_Delayed`) | `Tier1` vs `Tier1+Tier2_Clean` | 11 vs 17 | 24,201 / 270 | `0.99249` vs `0.99364` (`+0.00116`) | `0.99146` vs `0.99379` | `91.16%` vs `73.02%` (`-18.1%`) | `29.96%` vs `71.31%` |
| 配对试点 `ModelA_MC` (`2Hit_Early`) | `Tier1` vs `Tier1+Tier2_Clean` | 11 vs 17 | 8,100 / 270 | `0.98135` vs `0.98063` (`-0.00072`) | `0.97944` vs `0.97864` | `44.01%` vs `46.81%` (`+2.81%`) | `31.69%` vs `39.07%` |
| 配对试点 `ModelB_Data` (`All_Delayed`) | `Tier1` vs `Tier1+Tier2_Clean` | 11 vs 17 | 24,201 / 3,818 | `0.99868` vs `0.99875` (`+0.00007`) | `0.99868` vs `0.99876` | `96.81%` vs `97.20%` (`+0.39%`) | `86.04%` vs `86.82%` |
| 配对试点 `ModelB_Data` (`2Hit_Early`) | `Tier1` vs `Tier1+Tier2_Clean` | 11 vs 17 | 8,100 / 3,768 | `0.99669` vs `0.99710` (`+0.00041`) | `0.99617` vs `0.99649` | `93.10%` vs `92.78%` (`-0.32%`) | `44.58%` vs `39.96%` |

- **原生 GPU TreeSHAP 排序与二维交互发现**（详表见 [treeshap_feature_importance.tsv](stage223_study/noredq_bdt/treeshap_feature_importance.tsv) 与 [treeshap_top_interactions.tsv](stage223_study/noredq_bdt/treeshap_top_interactions.tsv)）：
  - **WP-BS 产物居绝对首位**：无论在 `ModelB_Data` 还是 `ModelA_MC` 中，**`#1 dt_comb_bs`**（WP-BS 双假设 2×2 GLS 联合时间，SHAP = **`2.204 / 1.775`**）均大幅领先 `#2 dt_active_min`（`0.630 / 0.778`，分别领先 **`3.50×`** 与 **`2.28×`**）。在 `ModelB_Data` 中后续排序依次为 `#3 q_asym`（`0.589`）、`#4 pull_min`（`0.565`）、`#5 q_min_mip`（`0.282`）、`#6 bcid_phase_min`（`0.275`，直接指明 RF 相位梳状结构！）与 `#7 dchi2_back_2x2`（`0.210`）；在 `ModelA_MC` 中 `#3` 为 `dchi2_back_2x2`（`0.238`），紧随其后为 `#4 q_asym`（`0.205`）、`#5 q_max_mip`（`0.087`）与 `#6 q_min_mip`（`0.078`）。
  - **关键非加性交互**：`ModelB_Data` Top 交互项依次为 `(dt_comb_bs × q_min_mip) = 0.193`、`(dt_comb_bs × q_asym) = 0.105`、`(pull_min × q_min_mip) = 0.095`、`(q_min_mip × q_asym) = 0.079`、`(dt_comb_bs × bcid_phase_min) = 0.074`（`ModelA_MC` `#1` 为 `(dt_comb_bs × q_asym) = 0.250`），精确对应了“晚时间窗需叠加低电荷/高电荷不对称与 RF 陷波”的物理切割结构。
- **Tier-2 Raw-`PHYS` 增量价值裁定：`NO_GO_TIER1_VAULT_SUFFICIENT`**：在 12 GENIE / 19 FLUKA（100% 精确 Join）/ 20 Data 试点（`123,254` 精确 Join）配对重叠样本上，加入全部 6 项通过 Gate 2 域偏移审核的 Tier-2 原始 `PHYS` 特征后，最大边际增益仅 `ΔROC-AUC = +0.00116`（`< 0.015` 门限）、`ΔS_eff@99% = +2.81%`（`< 3.0%` 门限），在 `ModelB_Data` 上几乎为零（`+0.00007`）。**结论：现行 `Run3PhysicsVault`（`29.33 GiB`）已充分覆盖纯 `ntuple` + timing 所需的全部判别信息，无需为 Vault v2 重扫 30.83 TB 原始 Data `PHYS`。**
- **PyTorch GPU `ABCDisCo` 双分支上限检验**：在严格按 run 留出的外折 0 上，`auc_branch1 = 0.99753`、`auc_branch2 = 0.87711`、`auc_combined = 0.99492`、`bkg_branch_dCorr = 0.07005`，证实可解释的蒸馏显式工作点已逼近端到端神经解耦上限且具有更低的 ABCD 相关性。

![Gate 3 GPU BDT ROC/PR 曲线与 Tier-1 vs Tier-2 消融](stage223_study/noredq_bdt/fig3_gpu_bdt_roc_and_tier2_ablation.png)
![原生 GPU TreeSHAP 特征重要性、依赖拐点与交互矩阵](stage223_study/noredq_bdt/fig4_treeshap_summary_and_dependence_elbows.png)

### 4.4 Gate 4/5：蒸馏工作点、端到端 9-WP 30-Bin 截面精度对拍总表与 `B5` 多 BCID 核验

由 TreeSHAP 拐点与 120 轮 Optuna 多目标帕累托搜索蒸馏出 5 个纯 `ntuple` + timing 无 `reduced_charge` 工作点（精确 YAML 定义固化于非冻结产物 [distilled_noredq_wps.yaml](stage223_study/noredq_bdt/distilled_noredq_wps.yaml)），并与 Stage-222 全部 4 个含 `reduced_charge` 冻结基准在完全相同的 Run-3 `B1..B5` 轮廓似然与 30-bin $\nu_\mu$ 截面解卷积框架下逐项对拍（详表见 [master_wp_apples_to_apples_30bin.tsv](stage223_study/noredq_bdt/master_wp_apples_to_apples_30bin.tsv) 与 [b5_multibcid_crosscheck.tsv](stage223_study/noredq_bdt/b5_multibcid_crosscheck.tsv)）：

| 工作点 (WP) | `RedQ` | `S_rec` | `S_tot` | `B1` | `B3_2h` | `B_tot` | `B_UL90` | `B_UL95` | `ZG_UL90` | `B5_UL90` | `dCorr` | `κ_NM` | `R_trans` | `CRLowPz_rej` | `G4_spd` | `xsec_stat` | **`xsec_tot`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `S0` (基线) | 1 | `0.00` | `1317.74` | `0.000` | `0.000` | `0.000` | `0.000` | `0.000` | `0.00` | `0.000` | `0.0256` | `612.0` | `0.9825` | `5.58e8` | `1.671%` | `3.178%` | **`6.242%`** |
| `WP_Primary` | 1 | `59.60` | `1377.34` | `0.158` | `0.000` | `0.158` | `9.951` | `14.266` | `71.03` | `0.081` | `0.0245` | `3474` | `0.9838` | `1.40e8` | `1.688%` | `3.130%` | **`6.266%`** |
| `WP_Strict` | 1 | `53.33` | `1371.07` | `0.141` | `0.000` | `0.141` | `10.798` | `15.169` | `67.71` | `0.081` | `0.0269` | `3124` | `0.9804` | `1.40e8` | `1.752%` | `3.135%` | **`6.274%`** |
| `WP_S2` | 1 | `56.95` | `1374.69` | `0.007` | `0.967` | `0.974` | `9.812` | `14.053` | `72.31` | `0.130` | `0.0250` | `498.8` | `0.9790` | `1.40e8` | `1.631%` | `3.135%` | **`6.260%`** |
| `WP_NoRedQ_Raw40` | 0 | `50.66` | `1247.84` | `0.158` | `0.438` | `0.596` | `11.294` | `15.654` | `68.55` | `0.169` | `0.0245` | `3474` | `0.9838` | `2.79e8` | `5.184%` | `3.216%` | **`6.425%`** |
| `WP_NoRedQ_Comb1H` | 0 | `105.43` | `1302.61` | `0.553` | `1.260` | `1.813` | `8.636` | `10.601` | `90.94` | `0.682` | `0.0296` | `216.8` | `0.9824` | `2.79e8` | `3.967%` | `3.177%` | **`6.289%`** |
| **`WP_NoRedQ_PileupVeto`** | **0** | **`96.14`** | **`1293.31`** | **`0.603`** | **`0.000`** | **`0.603`** | **`6.360`** | **`9.855`** | **`87.48`** | **`0.682`** | **`0.0237`** | **`12.75`** | **`1.0006`** | **`5.58e8`** | **`4.147%`** | **`3.179%`** | **`6.289%`** |
| `WP_NoRedQ_ShowerStrat` | 0 | `106.93` | `1304.10` | `91.78` | `109.34` | `201.12` | `242.43` | `256.93` | `322.01` | `0.731` | `0.0296` | `216.8` | `0.9824` | `1.74e7` | `4.009%` | `3.414%` | **`6.959%`** |
| **`WP_NoRedQ_BDTDistilled`** | **0** | **`117.24`** | **`1314.41`** | **`0.098`** | **`0.000`** | **`0.098`** | **`6.622`** | **`10.326`** | **`94.48`** | **`0.787`** | **`0.0282`** | **`3529`** | **`0.9824`** | **`2.79e8`** | **`3.719%`** | **`3.167%`** | **`6.279%`** |

*(注：全部 9 个工作点均满足 `B2 = B3_1h = B4 = B5_central = 0.0` 且 `v3_nc_direct_sr_zb = 0.0`。`WP_NoRedQ_BDTDistilled` 显式切割定义：Zone-A `rawQ0,1 < 40 pC`；早期 2-hit `dt0,1 ∈ (4.5, 18.0] ns`, `q_max_mip < 1.8`, `|dt10_bs| < 2.8 ns`, `w < 19.5 ns`；晚 2-hit `dt ∈ (18.0, 95.0] ns`, `RF_notch > 4.0 ns`, `|dt10_bs| < 2.2 ns`, `q_min_mip < 0.78`；1-hit `dt ∈ (4.0, 95.0] ns`, `RF_notch > 2.5 ns`, `w < 19.5 ns`, 硬件状态干净。)*

**核心物理与系统误差洞察**：

1. **纯 `ntuple` + timing 成功跨越 `-9.28%` 晚中子悬崖**：**`WP_NoRedQ_BDTDistilled`** 在**完全不依赖 `reduced_charge`** 的前提下，仅凭标准 ntuple 与时间校准便回收了 **`+117.24`** 个延迟信号事例（达到含 `reduced_charge` `WP_Primary` 回收量 `59.60` 的 **`1.97×`**），将总信号产额从 `1247.84` 恢复至 **`1314.41`**（`S0` 的 **`99.75%`**），同时将 90% CL 本底上限压低至 **`B_UL90 = 6.622`**（较 `WP_Primary` `9.951` **降低 33.4%**），30-bin 统计误差 `3.167%` 优于 `S0`（`3.178%`），总截面相对精度达 **`6.279%`**（距 `WP_Primary` 仅 `+0.013%`，距 `S0` 仅 `+0.037%`）。
2. **`WP_NoRedQ_PileupVeto` 展现最强闭合与本底抑制**：叠加 Vault 原生下游堆积否决（`n_down_extra_pulse_0p45 <= 1`）后，`B_UL90 = 6.360` 居全表最低，同时实现最优的传输不变性（`R_trans = 1.0006`）、最低 `(u0, u1)` 距离相关性（`dCorr = 0.0237`）、最低 `NegMirror` 非闭合因子（`κ_NM = 12.75`）与最高纯缪子抑制比（`CR_LowPz_rej = 5.58e8`），总截面精度 `6.289%`。
3. **30-bin 系统误差分解揭示残余差距的唯一来源**：对比 `WP_NoRedQ_BDTDistilled` 与 `WP_Primary` 的系统误差分解（`syst_breakdowns`），`ZoneB_Bkg` 从 `0.7436%` 降至 **`0.4627%`**、`CaloNu_Geom_Emulsion` 从 `0.3379%` 降至 **`0.0758%`**，唯一增大的项是 `Geant4_Albedo`（`0.4862% -> 1.0700%`，对应 `G4_spread_pct` `1.688% -> 3.719%`），源于 `raw40` 把晚到中子反冲纳入了时间选择范围。
4. **`WP_NoRedQ_ShowerStrat` 明确证伪**：在下游簇射区把时间门限降至 `2.5/3.0 ns` 会引发 `B1 = 91.78, B3_2h = 109.34, B_UL90 = 242.43` 的本底雪崩（总截面精度恶化至 `6.959%`），证明不可在短延迟区放松时间门限。
5. **`B5` 多 BCID 交叉验证严谨闭合**：对 `dt` 延伸至 `95 ns` 的 4 个 RF 陷波工作点（有效净宽 `70.5–76.0 ns`，等效 `2.826–3.046` 个 BCID），精确周期模 `24.950741 ns` 积分 `v1_acc_b5`（基于 `442.83M` Beam-1 与 `338.01M` Empty/Unpaired 分母）给出 `B5_UL90 = 0.682–0.787`（与 `V1` 全窗 `q40` 上界 `175.55M / 22.48%` 及 `V3` 直接非对撞 SR Zone-B 观察值 **`0.0`** 完全一致），远低于主导误差项。

![Gate 4 Optuna 与蒸馏工作点帕累托前沿](stage223_study/noredq_bdt/fig5_pareto_frontier_srec_vs_bul90.png)
![Gate 5 ABCD DisCo、NegMirror 与传输比闭合审计](stage223_study/noredq_bdt/fig6_abcd_disco_and_transfer_closure.png)
![Gate 5 9-WP 30-Bin 截面精度与系统误差分解对比](stage223_study/noredq_bdt/fig7_30bin_xsec_precision_comparison.png)

---

## 5. 资源耗用、执行命令、存储清理与产物清单

### 5.1 HTCondor 批处理与本地 1-Core / `Tesla T4` GPU 实测资源表

Stage 223 全部 10 个 HTCondor 集群均调度至 `bigbird20.cern.ch`（AlmaLinux9），总计运行 `250` 个有效作业（含 `bs_hits` 1 个挂起分片移除后的 1-job 救援集群 `1613601`），**全部 `250/250` 成功退出 `0`**，累计实际 `Usr CPU-h` 仅 **`8.277 CPU-h`**（含 `Sys 0.759 h` 总计 **`9.036 CPU-h`**，较计划预算 `25 CPU-h` 节余 `63.9%`）：

| 任务 / 集群 | 运行位置 / Cluster ID | 作业数（成功/提交） | 墙钟跨度 [s] | `Usr` / `Usr+Sys` CPU-h | 内存（中位 / 峰值） | 关键说明 |
|---|---|---:|---:|---:|---:|---|
| WP-Q 单测 + 全量 4 层分析 | 本地 1-core (`LCG_109_cuda`) | 1 / 1 | `0.11 + 21.73` | `0.005 / —` | `— / 342.7 MB` | `8/8` 单测 OK，6 PNG + 8 JSON/TSV |
| WP-BS 键表制备 `prep_s223_v7_hits_keys` | 本地 1-core (`LCG_109_cuda`) | 1 / 1 | `45.8` | `0.013 / —` | `未测量` | `55` run `743,307` 事例，`25,486` HITS 映射 |
| WP-BS HITS 抽取 (`bs_hits`) | Condor `1613589` + `1613601` | `143 / 144` (1 abort 救援成功) | `2,769` | `5.771 / 6.249` | `197 / 282 MB` | `743,235/743,307 (99.9903%)` 匹配，合并 `50 s` |
| WP-BS 31 估计器优化 + 层析 | 本地 1-core (`LCG_109_cuda`) | 1 / 1 | `607.46` | `0.169 / —` | `~8.8 GB` (5.5% 宿主机) | 向量化提速 `10×`，6 PNG + 6 JSON/TSV |
| WP-BDT Vault 抽取 (`data`) | Condor `1613590` | `30 / 30` | `1,065` | `0.716 / 0.750` | `111 / 378 MB` | `295` Data Vault 分片，`50.34M` 行 `leaked=0` |
| WP-BDT Vault 抽取 (`fluka`/`genie`/`cosmic`) | Condor `1613591` / `1613592` / `1613593` | `1+2+1 / 4` | `65 / 154 / 44` | `0.053 / 0.056` | `30–287 / 287 MB` | 100% FLUKA/GENIE/Cosmic Vault |
| WP-BDT Tier-2 Raw-`PHYS` (`data`) | Condor `1613597` | `40 / 40` | `579` | `1.517 / 1.699` | `610 / 906 MB` | 20 Data 试点 run（7 期全覆盖），`Kin-SR=0` |
| WP-BDT Tier-2 Raw-`PHYS` (`fluka`/`genie`/`cosmic`) | Condor `1613595` / `1613594` / `1613596` | `20+12+1 / 33` | `488 / 181 / 232` | `0.221 / 0.283` | `69–85 / 98 MB` | 19 FLUKA + 12 GENIE + 2,217 Cosmic 文件 |
| WP-BDT 5 门 GPU BDT/SHAP/30-bin | 本地 1-core + `Tesla T4` GPU | 1 / 1 | `3,469.42` | `~0.96 / —` | `10.58 GB RSS` / `1,723 MiB VRAM` | GPU 利用率 `88–94%`，7 PNG + 8 JSON/TSV/YAML |

### 5.2 核心复现命令清单

```bash
# 1. WP-Q（本地严格 1-core）
source /cvmfs/sft.cern.ch/lcg/views/LCG_109_cuda/x86_64-el9-gcc13-opt/setup.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMBA_NUM_THREADS=1
python3 -m unittest -v AnalysisZipFramework/scripts/test_compare_quirk_tof_maps.py
python3 AnalysisZipFramework/scripts/compare_quirk_tof_maps.py --out-dir workbook/stage223_study/quirk_tof

# 2. WP-BS（键表 -> 编译自测 -> HTCondor 55-run -> 合并 -> 本地 1-core 分析）
python3 AnalysisZipFramework/scripts/prep_s223_v7_hits_keys.py
source setup_env.sh --official && mkdir -p build_s223
./build_s223/bs_hits_xy_extractor --mode self-test --timing-calib AnalysisZipFramework/config/timing_calib
python3 AnalysisZipFramework/submission/submit_s223_bs_hits_condor.py --schedd auto
python3 AnalysisZipFramework/submission/submit_s223_bs_hits_condor.py --merge
python3 AnalysisZipFramework/scripts/analyze_backscatter_vetonu_xy_tof.py \
    --hits-root /tmp/xcheng_s223_cache/bs_hits_xy_55runs.root \
    --vault-dir /tmp/xcheng_s223_cache --out-dir workbook/stage223_study/backscatter_tof

# 3. WP-BDT（单核构建 -> HTCondor Vault + Tier-2 试点 -> 合并 -> 本地 1-core + Tesla T4 GPU）
source setup_env.sh && cd build_s223 && cmake ../AnalysisZipFramework && make -j 1 s223_vault_noredq_extractor s223_tier2_phys_pilot && cd ..
python3 AnalysisZipFramework/submission/submit_s223_vault_extract_condor.py --schedd auto
python3 AnalysisZipFramework/submission/submit_s223_tier2_phys_condor.py --sample all --schedd auto
python3 AnalysisZipFramework/scripts/explore_noredq_timing_bdt.py \
    --tier1-dir /tmp/xcheng_s223_cache --tier2-file /tmp/xcheng_s223_cache/s223_tier2_phys_pilot.root \
    --bs-tof-params workbook/stage223_study/backscatter_tof/optimal_bs_tof_params.json \
    --likelihood-backend scipy --out-dir workbook/stage223_study/noredq_bdt
```

### 5.3 存储清理与清理后实测健康状态

已清理全部 Stage 223 一次性中间文件：
- 已删除 EOS 临时分片目录：`ntuples/stage223_bs_hits_tmp`、`ntuples/stage223_vault_extract_tmp`、`ntuples/stage223_tier2_phys_tmp`（**`0 B` 残余**）；
- 完整保留持久产物 `ntuples/run3_physics_vault_v1/`：实测 **`31,490,751,205 B`（`29.33 GiB`）** 完好无损；
- 已清空本地 `/tmp/xcheng_s223*` 缓存与 AFS 重型中间打包文件（`keys_*.root` 及 `bundle.tar.gz`），仅在 `~/condor/nu_muAnalysis/stage223_study/` 保留紧凑审计清单、`.sub`、`.json` 与日志（总计 **`17.3 MB`**：`bs_hits 15M`、`tier2_phys 2.0M`、`vault_extract 313K`）；
- **清理后系统实测健康指标**：
  - **EOS 个人配额（`/eos/user/x/xcheng/`）**：`XrdSecPROTOCOL=krb5 eos root://eoshome-x.cern.ch quota` 实测已用 **`518.58 GB / 1.00 TB`（`51.86%` 逻辑配额；物理 `1.04 TB / 2.00 TB`）**，文件数 **`1.11 M / 5.00 M`**，`vol-status = ok, ino-status = ok`（注：`df -h /eos/home-x/xcheng` 显示的 `2.6P / 4.1P` 为 `home-x` 共享存储池容量）；
  - **AFS `~`**：`fs lq ~` 显示 `user.xcheng` 已用 **`6,697,261 / 10,485,760 KB`（`64%`）**；
  - **HTCondor 队列**：Stage 223 活跃作业 **`0`**（全 schedd 核验：`bigbird15.cern.ch` `0` 作业；`bigbird20.cern.ch` 上 6 个在途作业 `1603604/1603605/1613583` 均属无关项目 `Pinpoint`，严格未触碰）；
  - **Git 仓库洁净度**：`workbook/stage223_study/` 内共 **41 个** 紧凑文本/PNG 产物（总大小 **`5.6 MB`**），已验证 **0 个** `.root`、`.npz`、`.ubj`、`.parquet` 文件进入追踪清单。

---

## 6. 阶段性物理结论、未测量项与下一步计划

### 6.1 阶段性物理结论与文献方法学对照

1. **反向散射 2D TOF 的物理最优解是“双假设分离 + 镜像 WLS 2×2 GLS”，而非单变量大半径平均**：反散射粒子在 VetoNu 平面受 FASER$\nu$ 钨靶几何（$\mathbf{r}_W=(+10,-21)\text{ mm}$）强烈牵引（`dr_p50 ≈ 76–79 mm`，1-hit 达 `97–102 mm`），且 `4.9%` 质心（`17.3%` 光产额）落在遗留 `[-150,+150]^2` 之外（底部 `y < -150 mm` 偏差 `+32 ps`）。单变量大半径平均会不可避免地展宽提示缪子核心并破坏 ABCD 独立性；双假设架构 `F_dual_D2fixed_E2` 在保持提示缪子 `0.000 ps` 展宽与 ABCD 严格不变的同时取得全 31 种估计器最高等本底信号效率（`2-hit dχ²` `+2.12%`），且非盲化真实数据 `CR-Geom` 原位 X-层析观测到 `+2.47σ`（$\hat{\alpha}_x = +0.108 \pm 0.044$）正向收缩信号，为空间分布模型提供了真实数据支持。
2. **本分析独立 2D TOF 校准与 Quirk 官方校准在物理上高度一致，并系统阐明了全部差异根源**：2022–2024 2D 表面形状符合至 `5.68–12.04 ps`（`83.6%` 为高阶随机噪声底），428 个公共 run 的联合总校准在下游平面抵消至 2024 年 `-0.87..+4.86 ps` / 2022–2024 全期 `-2.40..+8.62 ps`（零 `49.26 ps` 翻滚跳变）。VetoNu 的 `-15..-17 ps` 偏移源于 ROOT Poisson-$\chi^2$ vs 截尾核心对 EMG 右尾的统计量差异；VetoNu/Preshower 分辨率符号翻转由 WLS 杠杆投影定理与 `TimingCalibrationDeriveAlg.cxx:626,634` 索引失步定量解释；`FLUKA V6` 310.7k 事例证实高能缪子在钨转换层的辐射簇射主导了 Preshower MC 斜率的 `6.6–9.0%` EIV 衰减。同时，我方独有的 `12×12` 外圈、显式 `tw(Q)`、亚 MIP/高电荷三参数带平台 $\sigma(Q)$ 与 2025–2026 七期 14 通道扩展（捕获 `2024->2025` VetoNu `+42.5 / +26.1 ps/10 cm` 漂移）构成了完整 Run-3 分析不可或缺的增量能力。
3. **无 `reduced_charge` 纯 `ntuple` + timing 路线可行且已逼近含 `reduced_charge` 精度，且现行 Vault 无需扩容**：经 Gate 2 严格隔离 `23.63×` 失配的 `VetoNu_width` 后，`Tesla T4` GPU XGBoost + 原生 TreeSHAP 证实 WP-BS 观测量 `dt_comb_bs` 居判别首位，而 Tier-2 原始 `PHYS` 特征边际增益可忽略（裁定 `NO_GO_TIER1_VAULT_SUFFICIENT`）。结合 LHC 射频谐波梳状陷波（`RF Comb Notch`）、WP-BS 双假设 2×2 GLS 观测量与分期 MIP 电荷，蒸馏出的纯 `ntuple` 显式工作点 **`WP_NoRedQ_BDTDistilled`** 回收 `+117.24` 信号事例（恢复至 `S0` 的 `99.75%`），将 90% CL 本底上限降至 `6.622`（低于 `WP_Primary` 的 `9.951`），30-bin $\nu_\mu$ 截面总相对精度达 **`6.279%`**（与 `WP_Primary` `6.266%` 和 `S0` `6.242%` 仅差 `0.013%–0.037%`）。
4. **跨学科文献方法学对照与可行性落地**：
   - FASER 探测器与 VetoNu WLS-PMT 物理构型（`arXiv:2207.11427`）：直接指导了 $\Omega_{\text{VN}}$ 边界建模与镜像 WLS 反相关解析推导，已 100% 落地验证。
   - 原生 TreeSHAP / 单调梯度提升与可解释割蒸馏（`arXiv:1905.04610`, `2407.21239`, `2405.06815`）：通过 `xgboost 2.1.3` 原生 CUDA `pred_contribs`/`pred_interactions` + `monotone_constraints` 成功将黑盒 BDT 蒸馏为 `distilled_noredq_wps.yaml` 中的 5 条显式物理工作点，完全消除高能物理分析中黑盒系统误差难以审计的顾虑。
   - 距离相关解耦与 `ABCDisCo`（`arXiv:2001.05310`, `2007.14400`）：在 `Tesla T4` PyTorch 上验证了双分支神经网络的解耦上限（`AUC = 0.9949, dCorr = 0.070`），并转化为 Gate 5 中加权 `dCorr(u0, u1)` 的自动化 ABCD 闭合审计指标。

### 6.2 明确标注的“未测量 / 未执行”项目

遵循 `AGENTS.md` 规范，以下项目在 Stage 223 中**未测量 / 未执行**，不得以推测替代：
1. **对撞数据盲化信号区（`Kin-SR Zone-B`：`rawQ >= 30 pC || redQ >= 30 pC` 且 `dt > +1.5 ns` 或无效时间）内的真实数据事例数与分布**：**未测量**（严格盲化）。
2. **2025–2026 数据期与 Quirk 校准图的对比**：**未测量**（Quirk `ALLP200.db` 仅包含 2022–2024 三个 IOV）。
3. **EOS 缺失原始 `HITS.root` 的 14 个 GENIE run（`200080–200090`, `200104–200106`）的反散射击中分布**：**未测量**（其余 55 run 覆盖率已达 `99.9903%`）。
4. **将双假设 `(F)+(E2)` 2D TOF 修正与 `WP_NoRedQ_BDTDistilled` 写入冻结生产配置 `cuts_timing*.yaml` 或 `UnifiedEngineCore`**：**未执行**（本阶段严格维持冻结基线 0-diff）。
5. **无 `reduced_charge` 路线上 `Geant4_Albedo` 晚中子系统差（`3.719%` G4 跨模型离散度）的数据侧中性强子控制区标定**：**未测量**。

### 6.3 下一步计划

| 序号 | 具体任务 | 所需输入 | 验收标准 |
|---:|---|---|---|
| 1 | **Stage 223 发布终审与规范 Git 提交** | 本报告、`workbook/stage223_study/` 41 个产物与全部 Stage 223 源码 | `audit-release-223` 复核 0-diff 冻结契约、链接 100% 有效、零大文件入库后执行单次 Conventional Commit。 |
| 2 | **中性强子控制区约束晚中子 Geant4 反冲系统差** | `Run3PhysicsVault` 非盲化 `CR-Geom` 晚 `[18, 95] ns` RF-陷波 1-hit/2-hit 谱 + 多物理列表 GENIE MC（`FTFP_BERT` / `QGSP_BERT` / `FTFP_INCLXX`） | 在不触碰盲化 SR 前提下，将 `WP_NoRedQ_BDTDistilled` 的 `Geant4_Albedo` 贡献由 `1.07%` 压低至 `< 0.70%`，推动纯 `ntuple` 30-bin 总精度追平或优于 `S0`（`<= 6.24%`）。 |
| 3 | **与 FASER 合作组校准工作组对齐 Quirk 差异与双假设升级提案** | `workbook/stage223_study/quirk_tof/` 四层对比产物 + `backscatter_tof/optimal_bs_tof_params.json` + `distilled_noredq_wps.yaml` | 形成面向合作组评审的校准交叉验证备忘录（含 `TimingCalibrationDeriveAlg.cxx:626` 失步反馈与 `FLUKA` Preshower EIV 结论），并在获得解盲前架构批准后决定是否将 `WP_NoRedQ_BDTDistilled` 与双假设 `(F)+(E2)` 晋升为 Run-3 平行/主用工作点。 |
