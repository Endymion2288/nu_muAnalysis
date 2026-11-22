# Stage 219：Stage 218 时序反符合独立审计全量整改与“理论上零新增 Muon 本底”严格评估报告

- **日期**：2026-11-22
- **阶段编号**：Stage 219
- **关联前序阶段**：[2026-11-20_stage218_timing-independent-scientific-audit.md](2026-11-20_stage218_timing-independent-scientific-audit.md)
- **核心产物目录**：`workbook/stage219_timing_audit_remediation/`（含 `t2/`、`t3/`、`t4/`、`t5/`、`t6/` 全套重新生成的 JSON/TSV/NPZ 数据表、图表与 SHA256 模型清单）
- **盲法与计算纪律核验**：全程对真实对撞数据 `SR-ZoneB` 保持 **0 事件读取、0 直方图填充、0 快照落盘**（T4/T5/T6 累计拦截并跳过盲区候选记录分别为 `59,296,740` / `45,339,042` / `45,377,846` 条，`leaked = 0`）；所有多核扫描与 Python 多线程/多进程后处理全部经由 HTCondor 执行，本地 `lxplus` 仅运行单核（`-j 1`、`OMP_NUM_THREADS=1`）快速单元测试与三路一致性校验。

---

## 1. 阶段目标

针对 Stage 218 独立科学审计提出的 **4 项 P0 阻断性缺陷（`AUDIT-001`..`AUDIT-004`）、7 项 P1 关键缺陷（`AUDIT-005`..`AUDIT-011`）、5 项 P2 中低风险问题（`P2-1`..`P2-5`）及 10 项对抗性验证场景**，在绝对不触碰真实对撞数据 `SR-ZoneB` 盲区的前提下完成代码级与统计级闭环整改，并回答用户提出的核心物理要求——**“理论上一点 Muon 本底都不想增加”条件下的 VetoNu 时序切割边界与严格上界评估**：

1. **盲法、配置与入口一致性闭环（`AUDIT-001`、`AUDIT-004`、`P2-3`、`P2-5`）**：在主框架 `Analysis` RDataFrame 执行图触发前强制前置盲法拦截器（含 Snapshot、Histogram、Cutflow、自定义回调与缺失 aux 计数器隔离），统一 `2022–2026` 全部时期的 `reduced_charge` 六态状态机与 64-bit `(run, eventID)` 匹配契约，消除 `./build/analysis`、`t4/t5/t6_scanner` 与 Python `eval_wp_mask` 之间的定义漂移。
2. **时序标定、下游参考时间与 MC 共模闭包（`AUDIT-003`、`AUDIT-005`、`AUDIT-006`）**：以跨探测器分站协方差 `-2 Cov(t_ch, t_ref)` 消除单道分辨率圆环自相关；建立含站内共享触发抖动协方差矩阵 $\Sigma_{\text{down}}$ 的解析广义最小二乘（GLS）`t0_down` 估计量与多站保护判据；在 `mc_timing_scanner` 与 `t3/t4/t5/t6` 全链路注入事件级触发共模噪声，使 Data/FLUKA `t0_down` 宽度偏差收敛至 `< 5%`。
3. **无截断 6 分量联合似然与“零新增 Muon 本底”工作点建立（`AUDIT-002`、`AUDIT-007`、`P2-4`）**：废弃 `max(0, N_obs - N_GENIE)` 硬截断及 `kappa = 1` 独立性假设，构建显式剖析 `CR-Geom` 实测计数、GENIE 中微子污染、对数正态 `kappa` 相关性、单层漏判 $B_2$、`VetoGm` 几何未覆盖扇区 $B_4$ 与非对撞本底 $B_5$ 的 6 分量联合泊松剖面似然，增设纯双层符合零 Muon 工作点 `WP_ZeroMuon`（`cuts_timing_zero_muon.yaml`），严格量化 `S0`、`WP_ZeroMuon`、`WP_Primary`、`WP_Strict`、`WP_S2` 与 `S3_GBDT` 的新增本底中心值与 90%/95% CL 上界。
4. **30-bin 展开协方差、成对父事件重采样、能量回归去泄漏与 HITS 因果溯源（`AUDIT-008`、`AUDIT-009`、`AUDIT-010`、`AUDIT-011`、`P2-1`、`P2-2`）**：修复 30-bin 协方差的空箱对角线 `+1.0` 伪修正、补齐升级期桥接与 `CaloNu` 几何/乳胶去耦系统误差、完成 `123,932` 个独立父事件的成对 Bootstrap 与 `400` 组 Asimov Toy 覆盖率验证；消除 F7 能量回归同父事件泄漏与模型落盘缺失；在 T3 中把真实 Geant4 `SimScintHit` 链与散射拓扑启发式推断显式分离，给出中子沉积能分数的严格物理上下界。
5. **HTCondor 全量重跑与解盲门禁诚实复评**：通过 `submit_timing_t{2..6}_condor.py` 与新增统一多核后处理提交器 `submit_timing_postproc_condor.py` 在 HTCondor 上重跑全部 `T2–T6` 任务，清理临时 EOS 分片，并对 Stage 218 的 9 项解盲准入门禁逐项给出诚实复评。

---

## 2. 工作内容

本阶段采用四条隔离开发主线并行攻坚、统一主干合入与三轮独立对抗验证的工程架构（基准提交 `bfb7b2c`，合入主线提交 `0dfdf4e`、`1cc55b8`/`7995a94`、`893819b`+`83dc78b`/`04d5acf`、`f528b96`+`14e1f0b`/`26cdeae` 及集成精修）：

1. **盲法前置拦截、64-bit 辅助树契约与三路零差异同步**：
   - 重构 [TimingBlindingGuard.h](../AnalysisZipFramework/include/TimingBlindingGuard.h)、[Analysis.h](../AnalysisZipFramework/include/Analysis.h) 与 [Analyis.cxx](../AnalysisZipFramework/source/Analyis.cxx)：将盲法过滤节点强制插入全部 RDataFrame 动作（`Snapshot`、`Histo1D/2D`、`Report`、自定义计数与 `missingAuxCount` 诊断）上游；任何在真实数据（`!m_isMC`）中开启 `Timing_Allow_SR_ZoneB=true` 且未提供有效签名令牌（格式校验 + 恒定时间比对，区分 `Phase-1 10%` 确定性 `SHA256(salt:run:eventID)` 抽样与 `Full 100%`）的运行直接抛出 `std::runtime_error` 中止，杜绝静默降级或盲区侧信道泄漏。
   - 重构 [raw_reduced_charge_dumper.cxx](../AnalysisZipFramework/raw_reduced_charge_dumper.cxx)：将键类型升级为无损 `uint64_t` `(run, eventID)` 复合键，在同文件重复事件、跨 run 混排或缺失 run 时显式计数告警；建立跨 `Analysis`、`t4_bkg_scanner`、`t5_scanner`、`t6_scanner` 与 Python 的统一六态 `VetoNu_reduced_charge_status` 状态机（`0=AUX_MATCHED`、`1=NATIVE_TRUSTED`、`2=RAW_FALLBACK_BROKEN_ERA`、`3=MISSING_AUX_MATCH`、`4=INVALID_NEGATIVE_CHARGE`、`5=DEAD_HV_EXCLUDED`），保留物理基线抖动区间 `[-5.0, 0.0) pC` 不被二次截断归零。
   - 同步更新 [definitions_timing.yaml](../AnalysisZipFramework/config/definitions_timing.yaml)、[cuts_timing.yaml](../AnalysisZipFramework/config/cuts_timing.yaml)、[cuts_timing_s1.yaml](../AnalysisZipFramework/config/cuts_timing_s1.yaml)、[cuts_timing_strict.yaml](../AnalysisZipFramework/config/cuts_timing_strict.yaml)、[cuts_timing_s2.yaml](../AnalysisZipFramework/config/cuts_timing_s2.yaml)，并新增“零新增 Muon 本底”双层专用配置 [cuts_timing_zero_muon.yaml](../AnalysisZipFramework/config/cuts_timing_zero_muon.yaml)。
2. **T1/T2 分站协方差去圆环、解析 GLS `t0_down` 与共模对齐**：
   - 更新 [TimingCalibration.h](../AnalysisZipFramework/include/TimingCalibration.h)、[TimingCalibration.cxx](../AnalysisZipFramework/source/TimingCalibration.cxx)、[calibrate_scint_timing.py](../AnalysisZipFramework/scripts/calibrate_scint_timing.py)、[calibrate_mc_timing_t2.py](../AnalysisZipFramework/scripts/calibrate_mc_timing_t2.py) 与 [mc_timing_scanner.cxx](../AnalysisZipFramework/mc_timing_scanner.cxx)：利用独立站 `Trig / Calo / Preshower` 交叉协方差估计 $\sigma_{t_{\text{ref}}}^2 = -2\,\mathrm{Cov}(t_{\text{ch}} - t_{\text{ref}},\, t_{\text{other}} - t_{\text{ref}})$；在 `ComputeDownstreamRef` 中引入站内共享抖动协方差块逆矩阵与多站一致性保护（单站命中强制 `chi2_ndf = -1.0`、拒绝跨站支撑不足伪通过）；增加按 run 分层的 `75%/25%` 留出集盲测；在 MC 时序扫描中注入事件级触发共模噪声并与 `t3/t4/t5/t6` 全链路保持一致。
3. **T4/T5/T6 6 分量无截断联合似然与 `VetoGm` 覆盖审计**：
   - 新增核心统计引擎 [timing_bkg_likelihood.py](../AnalysisZipFramework/scripts/timing_bkg_likelihood.py) 及 22 项解析/玩具检验套件 [test_timing_bkg_likelihood.py](../AnalysisZipFramework/scripts/test_timing_bkg_likelihood.py)，并重构 [t4_bkg_scanner.cxx](../AnalysisZipFramework/t4_bkg_scanner.cxx)、[estimate_timing_bkg_abcd.py](../AnalysisZipFramework/scripts/estimate_timing_bkg_abcd.py)、[t6_scanner.cxx](../AnalysisZipFramework/t6_scanner.cxx) 与 [analyze_timing_t6.py](../AnalysisZipFramework/scripts/analyze_timing_t6.py)：实现 6 分量联合泊松剖面似然（$B_1, B_2, B_{3,\text{2hit}}, B_{3,\text{1hit}}, B_4, B_5$），实测高电荷旁带比值比 $\hat{\kappa} = 1.318$（对数正态先验 $\sigma_{\ln\kappa} = 0.2515$），修正非对撞宇宙线空置 BCID 传输路径（拒绝无物理依据的纯几何面积比直乘 `nc_direct_transfer = 42.38`，采用实测 `TimingPass / Prompt` 延迟率传输），显式建模 `VetoGm` 仅 `17.16%` 有效光度与 `50%` 方位角几何盲区。
4. **T3 真实因果链溯源、CaloNu 去耦系统误差、T5 30-bin 展开与 F7 零泄漏回归**：
   - 重构 [t3_genie_hits_scanner.cxx](../AnalysisZipFramework/t3_genie_hits_scanner.cxx) 与 [analyze_t3_backward_hadrons.py](../AnalysisZipFramework/scripts/analyze_t3_backward_hadrons.py)：新增 `--mode self-test` 合成因果链单元测试，将 `HepMcParticleLink` 直接链（`linked`）、母核散射拓扑推断（`inferred`）与未链接次级簇射（`unmatched`）严格拆分，并从 `2024_CaloNu` 同物理模型配对样本 `200159–200161`（`s0015`）对比 `200025/200026/200032`（`master_dev`）提取纯几何/钨靶乳胶差异条件位移。
   - 重构 [t5_scanner.cxx](../AnalysisZipFramework/t5_scanner.cxx) 与 [optimize_freeze_t5.py](../AnalysisZipFramework/scripts/optimize_freeze_t5.py)：锁定 Calypso `ShiftLOS` 权威基准 `+12.3 mm`，实现嵌套 `5×4` `GroupKFold(parent_uid)` 隔离 S3 GBDT 阈值选择，输出完整 30-bin 响应/迁移/65 讨厌参数雅可比与正定协方差包 `matrices_30bin_<WP>.npz`，实现父事件级成对 Bootstrap 与 400 Toy 覆盖率闭环，消除 F7 能量回归 `(calo_file, event_id)` 与入射四动量重叠并保存 `.ubj` 模型与 SHA256 清单 [f7_models_manifest.json](stage219_timing_audit_remediation/t5/f7_models_manifest.json)，使用 `forkserver` 彻底消除 `libgomp` OpenMP + `fork()` 死锁。
5. **HTCondor 多核作业规范化落地**：
   - 更新 [AGENTS.md](../AGENTS.md) 与 [submit_timing_t2_condor.py](../AnalysisZipFramework/submission/submit_timing_t2_condor.py)..[submit_timing_t6_condor.py](../AnalysisZipFramework/submission/submit_timing_t6_condor.py)，新增通用多核后处理提交器 [submit_timing_postproc_condor.py](../AnalysisZipFramework/scripts/submit_timing_postproc_condor.py)，统一提交至 `~/condor/nu_muAnalysis/stage219_timing_remediation/`，完成全部 `3,522` 个 T4–T6 C++ 分片、T2/T3 分片以及 16 核 Python 后处理作业并回收产物、清理临时 EOS 目录 `ntuples/timing_stage219_tmp/`。

---

## 3. 详细数据

### 3.1 Stage 218 全部审计问题（`AUDIT-001`..`AUDIT-011`、`P2-1`..`P2-5`）与 10 项对抗测试闭环台账

下表汇总 Stage 218 全部 16 项审计发现与根因修复及实测验收数据：

| 审计编号 | 级别 | Stage 218 根因定位 | 修复文件与核心实现 | 实测验证结果 | 状态 |
| :--- | :---: | :--- | :--- | :--- | :---: |
| **AUDIT-001** | **P0** | 主框架 `Analyis.cxx` 未接入盲法拦截；`cuts_timing*.yaml` 默认放行真实数据 `SR-ZoneB`；令牌仅校验字符串长度与前缀。 | [TimingBlindingGuard.h](../AnalysisZipFramework/include/TimingBlindingGuard.h)、[Analyis.cxx](../AnalysisZipFramework/source/Analyis.cxx)、[timing_blinding_guard.py](../AnalysisZipFramework/scripts/timing_blinding_guard.py)、`cuts_timing*.yaml`：前置 RDataFrame `Filter` 拦截一切输出动作；真实数据默认锁死 `Timing_Allow_SR_ZoneB: false`；令牌升级为 HMAC/SHA256 恒定时间签名核验 + 确定性 `10%` 哈希抽样。 | [test_analysis_blinding_e2e.py](../AnalysisZipFramework/scripts/test_analysis_blinding_e2e.py) `8/8 PASS`；[test_timing_blinding_guard.py](../AnalysisZipFramework/scripts/test_timing_blinding_guard.py) `14/14 PASS`；全套 T4/T5/T6 实测拦截 `59.30M / 45.34M / 45.38M` 条盲区记录，`leaked = 0`。 | **已修复** |
| **AUDIT-002** | **P0** | `B3` 采用 `max(0, N_obs - N_GENIE)` 硬截断；`B1` 固定 `kappa = 1`；`B4` 在 `VetoGm` 82.8% 无高压期外推失效。 | [timing_bkg_likelihood.py](../AnalysisZipFramework/scripts/timing_bkg_likelihood.py)、[estimate_timing_bkg_abcd.py](../AnalysisZipFramework/scripts/estimate_timing_bkg_abcd.py)、[optimize_freeze_t5.py](../AnalysisZipFramework/scripts/optimize_freeze_t5.py)：6 分量无截断联合泊松剖面似然，实测 $\hat{\kappa}=1.318$（$\sigma_{\ln\kappa}=0.2515$），显式分离 `B3_2hit`/`B3_1hit` 与 `VetoGm` 未覆盖扇区。 | [test_timing_bkg_likelihood.py](../AnalysisZipFramework/scripts/test_timing_bkg_likelihood.py) `22/22 PASS`；T4 `396` 行 + T5 `1,651` 行 + S3 `90` 行扫描满足 `0 <= B_c <= UL90 <= UL95` **0 违例**。 | **已修复** |
| **AUDIT-003** | **P0** | MC 未模拟通道间共享触发参考时间抖动，导致 Data/FLUKA `t0_down` 宽度相差 `-65.41%`。 | [TimingCalibration.cxx](../AnalysisZipFramework/source/TimingCalibration.cxx)、[mc_timing_scanner.cxx](../AnalysisZipFramework/mc_timing_scanner.cxx)、[calibrate_mc_timing_t2.py](../AnalysisZipFramework/scripts/calibrate_mc_timing_t2.py) 及 `t3/t4/t5/t6`：注入事件级触发共模噪声并统一随机种子契约。 | [t2_acceptance_summary.json](stage219_timing_audit_remediation/t2/t2_acceptance_summary.json)：`t0_down` 宽度相对偏差从 `-65.41%` 收敛至 **`0.59%`**（`< 5%`），最大 `dt01` 宽度偏差 **`4.11%`**（`< 5%`），`sf_chi2_down_3p0_prompt = 1.00574`。 | **已修复** |
| **AUDIT-004** | **P0** | `2025/2026` 损坏原生 `reduced_charge` 在无 aux 时回退路径不一致；`eventID` 截断为 `uint32_t`；C++ 负基线 `[-5,0)` 截断至 `0` 破坏 Python 幂等性。 | [raw_reduced_charge_dumper.cxx](../AnalysisZipFramework/raw_reduced_charge_dumper.cxx)、[Analyis.cxx](../AnalysisZipFramework/source/Analyis.cxx)、`t4/t5/t6_scanner.cxx`：64-bit `(run, eventID)` 无损键、六态状态机、`auxRunsPresent` 逐 run 保护及保留 `[-5,0) pC` 原始值。 | [test_raw_aux_state_machine.py](../AnalysisZipFramework/scripts/test_raw_aux_state_machine.py) `7/7 PASS`；三入口（`analysis` / `t5_scanner` / `eval_wp_mask`）在 MC `200091/200094/200164` 上 `S0..WP_ZeroMuon` 计数 **0 差异**。 | **已修复** |
| **AUDIT-005** | **P1** | T1 单道分辨率减去同一通道参与的 `t_ref` 形成圆环自相关；校准/验证集共用同一批物理事件。 | [calibrate_scint_timing.py](../AnalysisZipFramework/scripts/calibrate_scint_timing.py)、[validate_timing_closure.py](../AnalysisZipFramework/scripts/validate_timing_closure.py)：采用跨站交叉协方差 `-2 Cov(t_ch, t_ref)` 解耦 $\sigma_{t_{\text{ref}}}^2$，实施按 run `75%/25%` 留出盲测（12 训练 / 4 留出 run）。 | [test_timing_calibration.py](../AnalysisZipFramework/scripts/test_timing_calibration.py) `6/6 PASS`：合成真值 `0.5000 ns` 下分站估计 **`0.4966 ns`**（朴素法偏低至 `0.4288 ns`）；留出集最大残差均值 **`0.01788 ns < 0.05 ns`**。 | **已修复** |
| **AUDIT-006** | **P1** | `t0_down` 忽略同站双 PMT 共享抖动且无有效加权自由度下界保护。 | [TimingCalibration.h](../AnalysisZipFramework/include/TimingCalibration.h)、[TimingCalibration.cxx](../AnalysisZipFramework/source/TimingCalibration.cxx)：实现含站内非对角协方差的解析块矩阵求逆 GLS 估计量，要求至少 2 个独立下游站支撑方给出有效 $\chi^2/\mathrm{ndf}$。 | C++ 单元测试 [test_timing_calibration_cpp.cxx](../AnalysisZipFramework/scripts/test_timing_calibration_cpp.cxx) `ALL PASSED`：共模平移不变性精度 **`4.44×10^-16 ns`**，单站命中强制 `chi2_ndf = -1.0` 拦截。 | **已修复** |
| **AUDIT-007** | **P1** | `VetoGm` 在全 Run 3 仅覆盖极少有效光度且存在方位角几何缝隙，原 `B4 < 0.008` 外推无效。 | [t6_scanner.cxx](../AnalysisZipFramework/t6_scanner.cxx)、[analyze_timing_t6.py](../AnalysisZipFramework/scripts/analyze_timing_t6.py)、[timing_bkg_likelihood.py](../AnalysisZipFramework/scripts/timing_bkg_likelihood.py)：逐 run 审计 `VetoGm` 有效光度与 16 扇区几何覆盖，将未覆盖扇区纳入联合似然。 | [vetogm_geometry_and_b4_crosscheck.tsv](stage219_timing_audit_remediation/t6/vetogm_geometry_and_b4_crosscheck.tsv)：有效光度 `57.218 / 333.398 fb^-1`（**`17.16%`**），方位角未覆盖 `8/16 = 50%`，`CR-EdgeVN` 未标记相空间 **`97.54%`**（单靠未覆盖扇区 `UL90 = inf`），联合 `CR-EdgeVN` 后 `B4_UL90 = 0.0259–0.0263`。 | **已修复** |
| **AUDIT-008** | **P1** | 30-bin 展开缺少完整矩阵落盘，空箱对角线人为加 `+1.0`、MC 统计误差对角独立且缺少成对父事件重采样。 | [optimize_freeze_t5.py](../AnalysisZipFramework/scripts/optimize_freeze_t5.py)：移除空箱 `+1.0`，引入响应传播的相关 `MC_Stat_corr_0..29` 及 `65` 项讨厌参数雅可比，保存 `matrices_30bin_*.npz`，实施父事件级成对 Bootstrap 与 400 Toy 检验。 | [test_t5_syst_ml_t3.py](../AnalysisZipFramework/scripts/test_t5_syst_ml_t3.py) `5/5 PASS`；5 个工作点 30×30 矩阵精确对称（`rel_sym = 0.0`）且严格正定（`min_eig = 1.471×10^-2..1.552×10^-2`，满秩 `30`）；400 Toy 总产额覆盖率 **`cov68 = 69.5%`**、**`cov95 = 97.0%`**。 | **已修复** |
| **AUDIT-009** | **P1** | F7 能量回归仅按 `event_id % 5` 划分导致跨 run 同父事件泄漏（`30.8%` 重叠），且 `.ubj` 模型未持久化。 | [optimize_freeze_t5.py](../AnalysisZipFramework/scripts/optimize_freeze_t5.py)：采用 `GroupKFold(parent_uid)` 保证 `(calo_file, event_id)` 与入射四动量零重叠，落盘 `12` 个 `.ubj` 模型与 SHA256 清单 [f7_models_manifest.json](stage219_timing_audit_remediation/t5/f7_models_manifest.json)。 | [t5_summary.json](stage219_timing_audit_remediation/t5/t5_summary.json)：训练/测试集 `(cf,eid)`（`658,472` 键）、入射四动量（`210,914` 键）与特征哈希重叠均为 **`0`**；迁移矩阵对角元 `70.14% (M0) -> 70.23% (M1) -> 70.50% (M3)`。 | **已修复** |
| **AUDIT-010** | **P1** | `2024_CaloNu` 系统误差混入不同强子模型；`2025/2026` 升级期完全复用 `mc24` 无桥接系统误差。 | [analyze_t3_backward_hadrons.py](../AnalysisZipFramework/scripts/analyze_t3_backward_hadrons.py)、[optimize_freeze_t5.py](../AnalysisZipFramework/scripts/optimize_freeze_t5.py)：配对同物理模型 `s0015` vs `master_dev` 解耦几何/乳胶位移，并在 T5 协方差中新增 `CaloNu_Geom_Emulsion` 与 `Upgrade_2025_2026_Bridge`（`1.095%`）。 | [t3_calonu_geometry_shift.tsv](stage219_timing_audit_remediation/t3/t3_calonu_geometry_shift.tsv)：`S0_red30` 条件偏移 `+4.19% ± 0.30%`，`S1_timing` 降至 **`+0.71% ± 0.16%`**（`S2` 为 `+0.56% ± 0.15%`）。 | **已修复** |
| **AUDIT-011** | **P1** | T3 Geant4 次级强子真值缺失时以高 `dE/dx` 散射启发式直接冒充“精确中子贡献 `48.2%`”。 | [t3_genie_hits_scanner.cxx](../AnalysisZipFramework/t3_genie_hits_scanner.cxx)、[analyze_t3_backward_hadrons.py](../AnalysisZipFramework/scripts/analyze_t3_backward_hadrons.py)：严格区分 `linked`、`inferred`、`unmatched` 三类溯源并输出模型无关上下界区间。 | [t3_ancestry_provenance.tsv](stage219_timing_audit_remediation/t3/t3_ancestry_provenance.tsv)：Zone-B 沉积能中 `linked = 3.92%`、`inferred = 80.50%`、`unmatched = 15.58%`（非因果命中 `0`）；中子能量分数区间 **`[0.78%, 47.83%, 60.90%, 63.41%]`**。 | **已修复** |
| **P2-1** | P2 | LOS 中心在 `+12.0 mm` 与 `+12.3 mm` 间混用。 | [optimize_freeze_t5.py](../AnalysisZipFramework/scripts/optimize_freeze_t5.py)：依据 Calypso `ShiftLOS` 测量基准统一锁定 `+12.3 mm`，将 `+12.0 mm` 位移纳入 `LOS_Shift` 讨厌参数。 | [systematics_breakdown.tsv](stage219_timing_audit_remediation/t5/systematics_breakdown.tsv)：`LOS_Shift` 在 `S0/WP_Primary` 产生 `0.219%/0.220%` 总截面系统误差并计入 30×30 协方差。 | **已修复** |
| **P2-2** | P2 | S3 GBDT 在全量 OOF 分数上直接选取工作阈值。 | [optimize_freeze_t5.py](../AnalysisZipFramework/scripts/optimize_freeze_t5.py)：改为 `5×4` 嵌套 `GroupKFold(parent_uid)` 内折定标阈值、外折独立评估。 | [s3_cv_benchmark.tsv](stage219_timing_audit_remediation/t5/s3_cv_benchmark.tsv)：嵌套外折 `AUC_delayed = 0.999934`（LogReg 基线 `0.999654`），`thr = 0.999885`。 | **已修复** |
| **P2-3** | P2 | 4 个 2025 VetoNu 死高压 run 在不同扫描器中剔除列表存在硬编码风险。 | `run3_timing_manifest.json`、`Analyis.cxx`、`t4/t5/t6_scanner.cxx`：统一由清单驱动剔除死高压 run `[20667, 20668, 20675, 20677]`（`2.4606 fb^-1`）与空时序 run `[20009, 20270]`（`0.0606 fb^-1`）。 | T4/T5/T6 三套独立重跑汇总的活跃 DQ-clean run 数全部精确一致为 **`711` 个 run、有效光度 `333.3985 fb^-1`**。 | **已修复** |
| **P2-4** | P2 | 非对撞宇宙线空置 BCID 归一化系数在脚本与文本间口径不一且曾误加纯几何面积比直乘。 | [timing_bkg_likelihood.py](../AnalysisZipFramework/scripts/timing_bkg_likelihood.py)、[estimate_timing_bkg_abcd.py](../AnalysisZipFramework/scripts/estimate_timing_bkg_abcd.py)：统一采用空置 BCID 实测延迟通过比传输（`nc_direct_transfer = 0.0`）与超额加权归一化偏差度。 | [t4_b5_accidental_noncoll.tsv](stage219_timing_audit_remediation/t4/t4_b5_accidental_noncoll.tsv)：`N_empty_kinSR = 9`、`N_empty_WP_Primary = 0`，消除了 `97.54` 伪底噪，T4/T5 `B5_UL90 = 0.0662 / 0.0924`。 | **已修复** |
| **P2-5** | P2 | C++ `Analysis`、`t5_scanner` 与 Python 特征定义缺少逐事件等价回归测试且多线程顺序敏感。 | `Analyis.cxx`、`t4/t5/t6_scanner.cxx`、`definitions_timing.yaml`、`optimize_freeze_t5.py`：统一双精度时序公式与确定性归约。 | MC `200091/200094/200164` 三入口全工作点事件数 **0 差异**，`max |dt/t0_down diff| <= 6.91×10^-6 ns < 10^-4 ns`，单核重复运行 `atol = 10^-12` 完全复现。 | **已修复** |

此外，Stage 218 第 8.2 节要求的 **10 项对抗性验证场景** 全部通过独立可重复自动化测试：
1. **对抗测试 1（伪造/篡改令牌与盲法穿透拦截）**：[test_analysis_blinding_e2e.py](../AnalysisZipFramework/scripts/test_analysis_blinding_e2e.py) 测试伪造签名、过期/错盐令牌、真实数据开启 `Timing_Allow_SR_ZoneB=true` 无令牌、以及缺失 aux 盲区计数侧信道，8 项端到端测试全部拦截且 `SR-ZoneB` 输出树/直方图/计数器保持严格 `0` 泄漏。
2. **对抗测试 2（三入口逐事件等价性）**：在 `200091`（`N_SR=342`）、`200094`（`N_SR=386`）、`200164`（`N_SR=372`）上比对 `./build/analysis --isMC`、`./build/t5_scanner` 与 `eval_wp_mask`，`S0`（`308/320/320`）、`WP_Primary`（`322/346/347`）、`WP_Strict`（`321/343/344`）、`WP_S2`（`321/345/341`）、`WP_ZeroMuon`（`308/322/321`）全部 **0 事件差异**。
3. **对抗测试 3（64-bit `eventID > 2^32` 无损匹配与损坏时期隔离）**：[test_raw_aux_state_machine.py](../AnalysisZipFramework/scripts/test_raw_aux_state_machine.py) 构造 `eventID = 5,000,000,001 > 2^32`、同键碰撞与 `2025` 损坏 `reduced_charge` 无 aux 场景，`7/7 PASS`。
4. **对抗测试 4（合成时间校准圆环自相关与 GLS 共模不变性）**：[test_timing_calibration.py](../AnalysisZipFramework/scripts/test_timing_calibration.py)（`6/6 PASS`）与 [test_timing_calibration_cpp.cxx](../AnalysisZipFramework/scripts/test_timing_calibration_cpp.cxx)（`ALL PASSED`）验证分站协方差恢复 `0.4966 ns`（真值 `0.5000 ns`）及 GLS 共模偏移不变性 `4.44×10^-16 ns`。
5. **对抗测试 5（Data vs FLUKA 共模注入闭包）**：[t2_common_mode_diagnosis.tsv](stage219_timing_audit_remediation/t2/t2_common_mode_diagnosis.tsv) 验证注入触发共模抖动后 Data（40 run）与 FLUKA（19 run）`t0_down` 宽度偏差由 `-65.41%` 降至 **`0.59%`**。
6. **对抗测试 6（无截断联合似然 Toy 覆盖率与 `kappa > 1` 鲁棒性）**：[test_timing_bkg_likelihood.py](../AnalysisZipFramework/scripts/test_timing_bkg_likelihood.py)（`22/22 PASS`）在 `mu_B3 = 0`、`N_CR = 35`、`mu_GENIE = 40 ± 6` 及 $\kappa \in [1, 3]$ 注入玩具实验中验证 90% 剖面似然上界覆盖率 `>= 90%` 且无下偏翻转。
7. **对抗测试 7（`VetoGm` 空置期与几何盲区检验）**：[test_timing_bkg_likelihood.py](../AnalysisZipFramework/scripts/test_timing_bkg_likelihood.py) 与 [analyze_timing_t6.py](../AnalysisZipFramework/scripts/analyze_timing_t6.py) 验证当未覆盖方位角扇区无外部约束时 `UL90 = inf` 诚实发散，接入 `CR-EdgeVN` 数据后收敛至 `B4_UL90 = 0.0259–0.0263`。
8. **对抗测试 8（30-bin 展开 400 Toy 覆盖率与正定性）**：[paired_bootstrap_and_toys.json](stage219_timing_audit_remediation/t5/paired_bootstrap_and_toys.json) 实测 400 组含完整讨厌参数抽样的 Asimov Toy，总产额 68%/95% CI 覆盖率为 **`69.5% / 97.0%`**，逐箱平均覆盖率为 **`67.45% / 95.14%`**（低计数箱 95% 覆盖率 **`95.17%`**）。
9. **对抗测试 9（F7 父事件零重叠与模型可复现加载）**：[test_t5_syst_ml_t3.py](../AnalysisZipFramework/scripts/test_t5_syst_ml_t3.py) 核验 `GroupKFold(parent_uid)` 零泄漏，并校验 `12` 个 `.ubj` 模型文件 SHA256 与 [f7_models_manifest.json](stage219_timing_audit_remediation/t5/f7_models_manifest.json) 逐字节一致。
10. **对抗测试 10（T3 合成 Geant4 因果链自检）**：在 Calypso/Athena 运行时下执行 `./build/t3_genie_hits_scanner --mode self-test`，对直连 `HepMcParticleLink`、母核散射重分配与超光速非因果伪命中分类准确率 `100%`（`[SELF-TEST] PASS`）。

---

### 3.2 “理论上一点 Muon 本底都不增加”约束下的时序切割与 6 分量联合似然评估

针对用户提出的**“理论上一点 Muon 本底都不想增加”**核心物理原则，本阶段废除了原 Stage 214/215 中掩盖统计与系统涨落的 `max(0, N_obs - N_GENIE)` 截断，使用 6 分量联合泊松剖面似然 $\mathcal{L}(\mu_{\text{tot}}, \boldsymbol{\theta})$ 对所有候选策略进行了严格重算。六个物理本底分量分别为：
- **$B_1$（双层独立正尾符合）**：由 `CR-Geom` / 负延迟镜像旁带实测比值比 $\hat{\kappa} = 1.318$（对数正态先验 $\sigma_{\ln\kappa} = 0.2515$）标定的 ABCD 穿透项；
- **$B_2$（单层漏判 + 另一层正尾）**：仅在允许单层救援（`allow_1hit = true`）时非零，双层模式下恒等于 **0**；
- **$B_{3,\text{2hit}}$（双层真实延迟反散射/伴随次级簇射）**：由 `CR-Geom`（$95 \le r < 135\text{ mm}$ 或 $25 \le \theta < 55\text{ mrad}$）双层延迟计数联合扣除 GENIE 真实中微子预期（含 `15%` 通量/反照系统不确定度）并按 $T_{\text{2h}} = N_{\text{SR,prompt}} / N_{\text{CR,prompt}}$ 传输；
- **$B_{3,\text{1hit}}$（单层真实延迟反散射/边缘漏入）**：由 `CR-Geom` 单层延迟计数联合扣除 GENIE 中微子预期；双层模式下恒等于 **0**；
- **$B_4$（擦边高能 Muon 几何漏入）**：综合 `CR-EdgeVN`（$r \in [120, 180)\text{ mm}$）与 `VetoGm` 实测覆盖度（`17.16%` 有效光度、`50%` 方位角盲区）约束；
- **$B_5$（束流光晕/宇宙线非对撞偶然符合）**：由空置 BCID（`!isCollidingBCID`）与配对旁带计数约束。

#### 3.2.1 冻结工作点与“零新增 Muon 本底”双层专用工作点全量对比表

下表给出参考全 Run 3 规模（清单总光度 `335.9197 fb^-1`，括号内或后文注明活跃 DQ-clean `711` run 光度 `333.3985 fb^-1` 折算值；完整数据见 [frozen_working_points.tsv](stage219_timing_audit_remediation/t5/frozen_working_points.tsv)、[s0_s1_s2_grid_scan.tsv](stage219_timing_audit_remediation/t5/s0_s1_s2_grid_scan.tsv)、[unfolding_30bin_comparison.tsv](stage219_timing_audit_remediation/t5/unfolding_30bin_comparison.tsv) 与 [phase1_unblinding_projection.tsv](stage219_timing_audit_remediation/t6/phase1_unblinding_projection.tsv)）：

| 工作点与对应配置 | 切割定义摘要 | 总信号 $S_{\text{tot}}$ (`S_rec` 增量) | $B_1$ 中心 / `UL90` | $B_2$ 中心 / `UL90` | $B_{3,\text{2hit}}$ 中心 / `UL90` (`N_CR` vs `GENIE`) | $B_{3,\text{1hit}}$ 中心 / `UL90` (`N_CR` vs `GENIE`) | $B_4$ / $B_5$ `UL90` | 新增总本底 $B_{\text{tot}}$ 中心 $\pm \sigma_B$ | **无截断 `B_tot_UL90` / `UL95`** | 零扣除保守上界 `zero_genie_UL90` | 30-bin 总截面不确定度 (统计 / 总计) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`S0`（当前实测数据锁定基线）**<br>`Timing_Allow_SR_ZoneB = false` | 纯 Zone-A 电荷反符合（$Q_0, Q_1 < 30\text{ pC}$），完全关闭 Zone-B 救援 | **1317.74**<br>(`+0.00`, `+0.00%`)<br>活跃: `1307.85` | `0.0000` / `0.0000` | `0.0000` / `0.0000` | `0.0000` / `0.0000` | `0.0000` / `0.0000` | `0.0000` / `0.0000` | **`0.0000 ± 0.0000`** | **`0.0000` / `0.0000`** | **`0.0000`** | `3.178%` / **`6.242%`** |
| **`WP_ZeroMuon`（纯双层零 Muon 候选）**<br>[cuts_timing_zero_muon.yaml](../AnalysisZipFramework/config/cuts_timing_zero_muon.yaml) | `S1_2hitOnly`：仅允许双层命中，`dt0,dt1 ∈ (4.0, 18.0) ns`，`w ∈ (1.5, 10.0) ns`，`Q_max < 150 pC`，`chi2_down < 3.0` | **1322.41**<br>(`+4.67`, `+0.35%`) | `0.0039` / `0.0105` | **`0.0000` / `0.0000`** | `0.0000` / **`3.0751`**<br>(`1` vs `3.17`) | **`0.0000` / `0.0000`** | `0.0259` / `0.0924` | **`0.0039 ± 2.2417`** | **`3.0751` / `4.2779`** | `8.0779` | 未单列 NPZ（与 S0 差 `<0.01%`） |
| **`WP_Primary`（S1 主候选）**<br>[cuts_timing.yaml](../AnalysisZipFramework/config/cuts_timing.yaml) | 双层 `dt0,dt1 > 3.5 ns` 或单层 `dt > 4.0 ns`，`< 18.0 ns`，`w ∈ (1.5, 10.0) ns`，`Q_max < 180 pC` | **1377.10**<br>(`+59.36`, `+4.50%`)<br>活跃: `+58.91` | `0.2725` / `0.4012` | `0.0000` / `0.0036` | `0.0000` / `3.9220`<br>(`3` vs `4.76`) | `0.0000` / **`9.9204`**<br>(`34` vs `42.79`) | `0.0259` / `0.0924` | `0.2725 ± 4.8806` | **`9.9204` / `14.2322`**<br>(活跃 `9.8459`) | `71.4321` | `3.130%` / **`6.245%`** |
| **`WP_Strict`（S1 严格候选）**<br>[cuts_timing_strict.yaml](../AnalysisZipFramework/config/cuts_timing_strict.yaml) | 双层 `> 3.5 ns` 或单层 `> 4.0 ns`，`< 16.0 ns`，`w ∈ (1.5, 10.0) ns`，`Q_max < 150 pC` | **1370.89**<br>(`+53.15`, `+4.03%`)<br>活跃: `+52.75` | `0.2545` / `0.3765` | `0.0000` / `0.0034` | `0.0000` / `2.7429`<br>(`1` vs `3.47`) | `0.0000` / **`10.7611`**<br>(`33` vs `39.56`) | `0.0259` / `0.0924` | `0.2545 ± 5.8080` | **`10.7611` / `15.1299`**<br>(活跃 `10.6803`) | `68.1091` | `3.136%` / **`6.254%`** |
| **`WP_S2`（Z-score 候选）**<br>[cuts_timing_s2.yaml](../AnalysisZipFramework/config/cuts_timing_s2.yaml) | `dt_common > 2.5 ns`，双层 `z > 5.5` 或单层 `z > 6.0`，`w ∈ (1.5, 12.0) ns`，`Q_max < 150 pC` | **1374.65**<br>(`+56.91`, `+4.32%`)<br>活跃: `+56.48` | `0.0080` / `0.0156` | `0.0000` / `0.0036` | `0.9864` / `5.5957`<br>(`4` vs `3.33`) | `0.0000` / **`9.7993`**<br>(`33` vs `41.48`) | `0.0259` / `0.0924` | `0.9945 ± 5.9040` | **`9.7993` / `14.0393`**<br>(活跃 `9.7258`) | `72.6548` | `3.133%` / **`6.310%`** |
| **`S3_GBDT`（嵌套 CV 上界）**<br>仅限离线 MC 基准对比 | `5×4` 嵌套 `GroupKFold` GBDT，`score > 0.999885`（`AUC = 0.999934`） | **1387.01**<br>(`+69.27`, `+5.26%`)<br>活跃: `+68.75` | `0.9499` / `1.2275` | `0.0000` / `0.0044` | `0.0000` / `4.0846` | `0.0000` / **`29.6913`** | `0.0259` / `0.0924` | `0.9499 ± 11.7334` | **`29.6913` / `37.7495`**<br>(活跃 `29.4685`) | `76.5516` | `3.120%` / **`6.382%`** |

此外，在 T4 独立扫描管道（`2025–2026` 采用 `raw40` 原生窗口的更保守旁带，见 [t4_zero_muon_frontier.tsv](stage219_timing_audit_remediation/t4/t4_zero_muon_frontier.tsv)）中，对应的纯双层 Pareto 最优点 `red30_2hit_only_t4_Q150_w10` 同样给出高度一致的独立交叉验证：`S_rec = 4.63`、**`B_tot = 0.0033`**、`B_tot_UL90 = 4.5977`、`B_tot_UL95 = 6.2127`、`B_tot_CLs_UL90 = 6.1077`、`B_tot_zero_genie_UL90 = 11.02`。相关优化平面与分量演化见图 [t4/fig5_five_component_bkg_vs_threshold.png](stage219_timing_audit_remediation/t4/fig5_five_component_bkg_vs_threshold.png) 与 [t5/fig1_wp_optimization_plane.png](stage219_timing_audit_remediation/t5/fig1_wp_optimization_plane.png)。

#### 3.2.2 物理与统计根因剖析：为何单层救援存在 `~10` 事件上界地板、双层模式压低 `>3×`、而实测对撞数据必须保持 `S0` 锁定？

1. **`CR-Geom` 中真实中微子信号导致所有单层救援方案存在不可压缩的 `UL90 ≈ 9.8–10.8` 事件统计地板**：
   - 在 `WP_Primary`（及 `WP_Strict`、`WP_S2`）中，`59.36` 个救援中微子信号里有 `52.47` 个（`88.4%`）来自单层命中拓扑（`S_rec_1hit = 52.47`，`S_rec_2hit = 6.90`），原因是靶区反向散射次级强子动量低、张角大，穿过紧贴钨靶的下游闪烁体层后往往在到达更上游层前停阻或逸出。
   - 然而在几何控制区 `CR-Geom`（$95 \le r < 135\text{ mm}$ 或 $25 \le \theta < 55\text{ mrad}$）中，实测单层延迟事件数为 $N_{\text{CR,obs,1h}} = 34$，而 GENIE 预测该控制区内真实中微子相互作用产生的单层反向散射事件高达 $\mu_{\text{GENIE,1h}} = 42.79 \pm 6.42$（含 `15%` 通量与强子反照率系统误差）。
   - 尽管观测计数 `34` 低于中微子预期 `42.79`（故最大似然点估计 $\hat{B}_{3,\text{1hit}} = 0.0000$，总中心值 $B_{\text{tot,c}} = 0.2725$ 仅来自双层正尾 $B_1$），但在无截断剖面似然下，泊松统计涨落 $\sqrt{34} \approx 5.83$ 与中微子扣除不确定度 $6.42$ 正交叠加后再乘以传输因子 $T_{\text{1h}} = N_{\text{SR,prompt}} / N_{\text{CR,prompt}} \approx 1.44$，使得任何基于 `CR-Geom` 的单层救援在统计上都无法排除约 **`9.92` 个事件（90% CL）** 的潜在延迟 Muon 混入（若完全不扣除中微子污染，保守上界 `zero_genie_UL90` 高达 `71.43` 个事件）。因此 T5 全网格扫描明确给出 `s1_frontier_meets_budget = false`（没有任何单层救援点能满足 `UL90 <= 0.50`）。
2. **`WP_ZeroMuon = S1_2hitOnly` 如何从拓扑上消除两大本底源并将 `B_tot_UL90` 压缩 `>3.2×` 至 `3.08` 事件**：
   - 关闭单层救援（`allow_1hit = false`）并收紧双层延迟窗至 `dt0, dt1 ∈ (4.0, 18.0) ns`、`Q_max < 150 pC` 后，单层漏判 $B_2 \equiv 0$ 与单层反散射底噪 $B_{3,\text{1hit}} \equiv 0$ 在代数上精确归零；同时双层独立正尾 $B_1$ 中心值降至 **`0.0039` 个事件**（`B1_UL90 = 0.0105`），擦边项 `B4_UL90 = 0.0259`，非对撞项 `B5_UL90 = 0.0924`。
   - 此时总上界 `B_tot_UL90 = 3.0751` 完全受限于双层 `CR-Geom` 极低计数泊松统计上限（实测 $N_{\text{CR,obs,2h}} = 1$ 对比 GENIE 中微子预期 $\mu_{\text{GENIE,2h}} = 3.17$，点估计 $\hat{B}_{3,\text{2hit}} = 0.0000$），相较 `WP_Primary`（`9.9204`）降低了 **`3.23` 倍**，但救援中微子产额也相应收缩至 `S_rec = 4.67` 个事件（`+0.35%`）。
3. **为何在“理论上一点 Muon 本底都不想增加”原则下，当前真实对撞数据必须保持 `Timing_Allow_SR_ZoneB = false`（`S0`）锁定**：
   - 从严格假设检验角度，`WP_ZeroMuon` 虽已将本底点估计压至 `0.0039` 事件，但受限于当前 `CR-Geom` 仍含中微子信号且缺乏零中微子污染的超高统计量真实数据 Muon 稀有正尾控制样本，其 90% CL 上界仍为 `3.08` 个事件（`> 0.50` 预算线）。
   - 更关键的是，从 30-bin 展开后的物理精度收益看（[unfolding_30bin_comparison.tsv](stage219_timing_audit_remediation/t5/unfolding_30bin_comparison.tsv)）：`S0` 的积分总截面相对不确定度为 **`6.242%`**（统计 `3.178%`），而即便放开至救援 `+59.36` 个事件的 `WP_Primary`，由于新增了 `ZoneB_Bkg`（`±4.88` 事件）与时序/反向强子系统误差，积分总截面不确定度为 **`6.245%`**（400 组配对 Toy 展开总产额差 $\Delta S_{\text{unfold}} = -2.15 \pm 42.63$）。
   - 结论极其清晰：**保持 `Timing_Allow_SR_ZoneB = false`（`S0`）在真实对撞数据中实现数学意义上的 `B_added === 0.0000`（`UL90 === 0.0000`），且不损失总截面测量精度**；同时保留已通过全套审计验证的 `WP_ZeroMuon`（[cuts_timing_zero_muon.yaml](../AnalysisZipFramework/config/cuts_timing_zero_muon.yaml)）与 `WP_Primary`（[cuts_timing.yaml](../AnalysisZipFramework/config/cuts_timing.yaml)）供 MC 研究及未来 `mc25/mc26` + 纯 Muon 稀有尾标定完备后的专用救援分支使用。

---

### 3.3 全 Run 3 运行清单、光度账本与各子任务（T2–T6）核心实测数据

#### 3.3.1 全 Run 3 运行与光度统一核账（T4 / T5 / T6 零偏差一致）

| 账目类别 | Run 数量 | 积分光度 | 处理策略与物理原因 |
| :--- | :---: | :---: | :--- |
| `run3_timing_manifest.json` 登记总对撞 Run | `717` | `335.919706 fb^-1` | 全 Run 3（2022–2026）参考清单总规模 |
| 空物理树 / `timing_valid = false` Run（`20009, 20270`） | `2` | `0.060623 fb^-1` (`60.623 pb^-1`) | Ntuple 观测事件数为 `0`，无有效闪烁体时序记录，统一剔除 |
| 2025 VetoNu 死高压故障 Run（`20667, 20668, 20675, 20677`） | `4` | `2.460606 fb^-1` | 含 `23,275,404` 对撞事件及 `4,990,380` 假 Zone-A 径迹，统一 `DEAD_HV_EXCLUDED` 剔除 |
| **活跃 DQ-clean 时序有效 Run（T4 = T5 = T6）** | **`711`** | **`333.398477 fb^-1`** | 分时期：`2022` (`36.3470`)、`2023` (`29.6982`)、`2024_preCaloNu` (`38.7435`)、`2024_CaloNu` (`70.0331`)、`2024_postCaloNu` (`11.3535`)、`2025` (`115.3249`，含 `21` 个 COOL BCID 文件夹缺失 run `19116..20282` 已单独审计)、`2026` (`31.8981 fb^-1`) |

#### 3.3.2 T2：MC 共模噪声注入与 Data/FLUKA 时序闭包（`workbook/stage219_timing_audit_remediation/t2/`）

- **输入规模**：`40` 个真实数据校准 run + `19` 个 FLUKA 宇宙线/束流 Muon MC run（`59` 个 HTCondor 扫描分片；盲区拦截跳过 `2,989,674` 条记录，`leaked = 0`）。
- **核心闭包指标**（见 [t2_acceptance_summary.json](stage219_timing_audit_remediation/t2/t2_acceptance_summary.json)、[t2_common_mode_diagnosis.tsv](stage219_timing_audit_remediation/t2/t2_common_mode_diagnosis.tsv)、图表 [fig3_data_vs_fluka_dt01_closure.png](stage219_timing_audit_remediation/t2/fig3_data_vs_fluka_dt01_closure.png) 与 [fig4_chi2_down_sf_and_coverage.png](stage219_timing_audit_remediation/t2/fig4_chi2_down_sf_and_coverage.png)）：
  - 下游 GLS 参考时间 `t0_down` 宽度 Data vs FLUKA 相对偏差：由整改前的 `-65.41%` 收敛至 **`0.59%`**（验收线 `< 5%`，`PASS`）；
  - 双层残差 `dt0`、`dt1` 均值绝对偏差最大值：**`0.0258 ns`**（验收线 `< 0.15 ns`，`PASS`）；
  - `dt0`、`dt1` 核心高斯宽度相对偏差最大值：**`4.11%`**（验收线 `< 5%`，`PASS`）；
  - 下游一致性判据 `chi2_down < 3.0` 瞬发效率 Data/MC 标度因子：**`sf_chi2_down_3p0_prompt = 1.00574 ± 0.00018`**（附加 `0.57%` 系统不确定度）。

#### 3.3.3 T3：Geant4 HITS 真实因果链溯源与 CaloNu 几何/乳胶去耦系统误差（`workbook/stage219_timing_audit_remediation/t3/`）

- **输入规模**：`69` 个 GENIE `HITS + xAOD/ntuple` 配对 run，共扫描 `32,656,934` 个产生事件、`3,272,104` 个基准体积内 $p_z > 100\text{ GeV}$ 事件、`991,251` 个运动学 SR 事件（HITS 精确匹配率 **`99.9927%`**）。
- **因果链溯源分类与中子能量严格上下界**（名义 30 ab$^{-1}$ 物理模型 Zone-B 样本：`13,637` 事件、`1,608,840` 个闪烁体 SimHit、总沉积能 `267,536.15 MeV`；见 [t3_ancestry_provenance.tsv](stage219_timing_audit_remediation/t3/t3_ancestry_provenance.tsv) 与 [fig1_species_topology.png](stage219_timing_audit_remediation/t3/fig1_species_topology.png)）：
  - `linked`（Geant4 `HepMcParticleLink` 精确直连主级/保存次级粒子）：`10,474.15 MeV`（**`3.92%`**）；
  - `inferred`（Geant4 未保存次级径迹、由时空因果窗与高 `dE/dx` 母核散射拓扑启发式推断）：`215,376.72 MeV`（**`80.50%`**）；
  - `unmatched`（因果窗内低电离次级电磁/强子簇射未关联能量）：`41,685.28 MeV`（**`15.58%`**；超光速非因果异常命中为 **`0.00%`**）；
  - **中子诱导沉积能分数边界**：严格直连下界 **`0.78%`**，直连+拓扑推断中心启发值 **`47.83%`**，高电离上界 **`60.90%`**，包含全部未关联次级能量的绝对上界 **`63.41%`**（在 `9,053` 个 S1 救援子集上对应区间为 **`[0.68%, 46.61%, 62.62%, 65.63%]`**）。
- **5 种强子物理列表包络与 `2024_CaloNu` 几何/乳胶去耦位移**（见 [t3_h5_model_spread.tsv](stage219_timing_audit_remediation/t3/t3_h5_model_spread.tsv)、[t3_calonu_geometry_shift.tsv](stage219_timing_audit_remediation/t3/t3_calonu_geometry_shift.tsv)、[fig5_g4_models_h5.png](stage219_timing_audit_remediation/t3/fig5_g4_models_h5.png)）：
  - 在固定同一强子物理列表条件下对比 `2024_CaloNu` 含钨靶几何（`200159–200161`, `s0015`）与无靶几何（`200025/200026/200032`, `master_dev`）：纯 Zone-A 反符合通过率相对偏移为 **`+4.19% ± 0.30%`**，而开启 `S1` 时序救援后该几何敏感度被大幅压缩近 6 倍至 **`+0.71% ± 0.16%`**（`S2` 为 **`+0.56% ± 0.15%`**），直接证实钨靶反向散射强子是造成 Zone-A 效率差异的主导物理源且可被延迟时序有效吸收。

#### 3.3.4 T4：盲法旁带 ABCD 相关性标定与 5/6 分量扫描（`workbook/stage219_timing_audit_remediation/t4/`）

- **扫描规模**：`1,031` 个 HTCondor 分片（`921` data + `66` FLUKA + `32` GENIE + `12` cosmic），扫描 `711` 个活跃对撞 run 共 **`19,643,479,827`** 个触发事件；盲法守卫跳过 `59,296,740` 条 `SR-ZoneB` 候选（`leaked = 0`），采集 `606,293,131` 条 `CR-Geom` 事件。
- **双层时序比值比 $\kappa$ 实测闭包**（见 [t4_abcd_closure_tests.tsv](stage219_timing_audit_remediation/t4/t4_abcd_closure_tests.tsv)、[fig1_u0_u1_independence_and_cov.png](stage219_timing_audit_remediation/t4/fig1_u0_u1_independence_and_cov.png)、[fig2_abcd_closure_cr_geom_and_neg_sr.png](stage219_timing_audit_remediation/t4/fig2_abcd_closure_cr_geom_and_neg_sr.png)）：
  - 在 `CR_Geom_MIP_Qlt200` 累积延迟窗 `[2.2, 22.0] ns` 实测 $\hat{\kappa} = 1.3180$（`90% UL = 1.3474`）；在 `Kinematic_SR_NegMirror_MIP_Qlt200` 负延迟镜像旁带实测 $\hat{\kappa} = 1.0836$；据此在联合似然中锁定对数正态先验中心 **`kappa_nom = 1.318`**、对数标准差 **`sigma_ln_kappa = 0.2515`**（完整覆盖 $\kappa = 1$ 独立极限与正尾残余关联）。

#### 3.3.5 T5：30-bin 二维展开协方差、成对父事件重采样与 F7 零泄漏能量回归（`workbook/stage219_timing_audit_remediation/t5/`）

- **30-bin $(E_\nu, r)$ 展开矩阵与系统误差预算**（`5` 组完整 NPZ/JSON 包 `matrices_30bin_<WP>.npz` 与 `covariance_30bin_<WP>.json`；图表见 [fig3_30bin_2d_unfolding_precision.png](stage219_timing_audit_remediation/t5/fig3_30bin_2d_unfolding_precision.png) 与 [fig4_systematic_breakdown_and_corr.png](stage219_timing_audit_remediation/t5/fig4_systematic_breakdown_and_corr.png)）：
  - 矩阵性质：`5/5` 工作点 30×30 总协方差矩阵对称性残差 `rel_sym = 0.0`，最小特征值 **`1.471×10^-2 .. 1.552×10^-2 > 0`**（严格正定，有效秩 `30/30`），无任何空箱 `+1.0` 人工填充。
  - `WP_Primary` 总截面（`6.245%`）分项不确定度拆解（[systematics_breakdown.tsv](stage219_timing_audit_remediation/t5/systematics_breakdown.tsv)）：数据统计 `3.130%`、中微子通量包络 `3.798%`、强子列表（G4 5 模型）`1.860%`、光度 `2.200%`、量能器电磁标度 `1.662%`、`2025–2026` 升级桥接系统误差 `1.095%`、`CaloNu` 几何/乳胶位移 `1.044%`、Zone-B 残余本底 `0.354%`、径迹动量标度 `0.506%`、`chi2_down` 标度 `0.570%`、LOS 位移 `0.220%`、MC 统计 `0.249%`。
  - **父事件成对 Bootstrap**（`n_parents = 123,932` 个唯一母事件，`300` 次重采样，见 [paired_bootstrap_and_toys.json](stage219_timing_audit_remediation/t5/paired_bootstrap_and_toys.json)）：`WP_Primary - S0` 信号增量 $\Delta S = +59.36 \pm 0.98$（68% CI `[58.45, 60.28]`，95% CI `[57.62, 61.29]`），显著优于独立泊松近似而准确保留逐事件完全相关性。
- **F7 能量回归去泄漏消融实验**（见 [energy_ml_f7_ablation.tsv](stage219_timing_audit_remediation/t5/energy_ml_f7_ablation.tsv)、[energy_ml_f7_stratified.tsv](stage219_timing_audit_remediation/t5/energy_ml_f7_stratified.tsv) 与 [fig6_energy_ml_f7_vetonu_ablation.png](stage219_timing_audit_remediation/t5/fig6_energy_ml_f7_vetonu_ablation.png)）：
  - 在严格零父事件重叠测试集上，对被救援的 `Test_ZoneB_Rescued` 子集（`N = 2,844`），仅用 `S0` 训练且含 VetoNu 特征的 `M1_F7_62_trainS0` 存在明显域外能量高估偏置（均值偏差 **`+12.57%`**，`log_RMSE = 0.3401`）；剔除 4 个 VetoNu 特征并在 `S1` 上训练的 `M3_F7_58_noVN_trainS1` 将偏置降至 **`+8.07%`**，同时将全 `S1` 30-bin 迁移矩阵对角元从 `M0` 基线的 `70.14%`（`M1` 为 `70.23%`）提升至 **`70.50%`**；在 `S1` 上训练完整 62 特征的 `M4_F7_62_trainS1` 进一步将救援子集 `log_RMSE` 从 `0.5732 (M0)` 压低至 **`0.3256`**、均值偏差降至 **`+6.83%`**，分层 68%/95% 区间覆盖率达 **`67.99% / 94.83%`**。

#### 3.3.6 T6：2025–2026 稳定性、Preshower2/3 增益与 VetoGm 真实覆盖度（`workbook/stage219_timing_audit_remediation/t6/`）

- **全 Run 3 光度归一化产额稳定性**（[period_stability_summary.tsv](stage219_timing_audit_remediation/t6/period_stability_summary.tsv)、[fig1_run3_lumi_normalized_yield_stability.png](stage219_timing_audit_remediation/t6/fig1_run3_lumi_normalized_yield_stability.png)）：
  - 剔除死高压 run 后，6 个干净时期（2022–2026）在统一 `raw40` 定义下 `S0` 光度归一化产额均值为 **`4.557 ev/fb^-1`**，跨时期一致性 $\chi^2/\mathrm{ndf} = 4.950 / 5$（**$p = 0.4221$**）；5 个 `red30` 原生可用时期均值为 **`4.490 ev/fb^-1`**，$\chi^2/\mathrm{ndf} = 2.973 / 4$（**$p = 0.5623$**），彻底验证了跨年稳定性。
- **Preshower2/3 对下游参考时间 `t0_down` 的增益**（[preshower23_t0down_gain.tsv](stage219_timing_audit_remediation/t6/preshower23_t0down_gain.tsv)、[fig4_preshower23_t0down_resolution_gain.png](stage219_timing_audit_remediation/t6/fig4_preshower23_t0down_resolution_gain.png)）：
  - 在无穿透 Muon 的高能量能器饱和簇射子集 `v2sat_nomuon`（最贴近无 Muon/高簇射中微子末态）中，引入 `Preshower2/3` 使满足 `>= 2` 独立下游站支撑的事件覆盖率在 `2025_p0013_healthy` 中从 **`48.94%` 跃升至 `98.22%`**（`2025_p0015_brokenPS` 从 **`48.70%` 升至 `97.47%`**），同时将 `mean_sigt0` 分别降低 **`-9.29%`**（`0.4216 -> 0.3824 ns`）与 **`-8.66%`**。
- **VetoGm 有效光度与方位角盲区实测**（[vetogm_geometry_and_b4_crosscheck.tsv](stage219_timing_audit_remediation/t6/vetogm_geometry_and_b4_crosscheck.tsv)、[vetogm_azimuthal_coverage_map.tsv](stage219_timing_audit_remediation/t6/vetogm_azimuthal_coverage_map.tsv)、[fig5_vetogm_2d_aperture_and_timing.png](stage219_timing_audit_remediation/t6/fig5_vetogm_2d_aperture_and_timing.png)）：
  - 全 Run 3 对撞数据中 `VetoGm` 正常上电有效光度仅为 **`57.218 / 333.398 fb^-1 = 17.16%`**（2022–2024 未安装，2025 仅部分时期有效，2026 `31.898 fb^-1` 全程 HV 关闭）；在有效期内 16 个方位角扇区仅覆盖上半部 `8/16 = 50.0%`，对 `CR-EdgeVN`（$r \in [120, 180)\text{ mm}$）总体标记效率仅 **`2.46%`**（`97.54%` 相空间未标记），光晕正控制样本仅 `1/4` 命中（Clopper-Pearson 90% 下界 `10.0%`，标注 `INSUFFICIENT_STATISTICS`）。因此 `B4` 不再依赖纯 `VetoGm` 外推，而是由全时期 `CR-EdgeVN` 数据主导约束（`B4_UL90 = 0.0259–0.0263`）。

---

### 3.4 执行命令、HTCondor 资源计量与“未测量”显式声明

#### 3.4.1 代表性复现与验证命令

```bash
# 1. 编译 C++ 主框架、全套扫描器与 C++ 时序标定单元测试
source AnalysisZipFramework/setup.sh
cmake -S AnalysisZipFramework -B build && make -C build -j 1

# 2. 本地单核快速回归测试（严格限制 OMP_NUM_THREADS=1，零盲区接触）
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ./build/test_timing_calibration_cpp
OMP_NUM_THREADS=1 python3 AnalysisZipFramework/scripts/test_timing_blinding_guard.py
OMP_NUM_THREADS=1 python3 AnalysisZipFramework/scripts/test_analysis_blinding_e2e.py
OMP_NUM_THREADS=1 python3 AnalysisZipFramework/scripts/test_raw_aux_state_machine.py
OMP_NUM_THREADS=1 python3 AnalysisZipFramework/scripts/test_timing_calibration.py
OMP_NUM_THREADS=1 python3 AnalysisZipFramework/scripts/test_timing_bkg_likelihood.py
OMP_NUM_THREADS=1 python3 AnalysisZipFramework/scripts/test_t5_syst_ml_t3.py

# 3. T3 Geant4 HITS 因果链自检（需加载 Calypso/Athena LCG_104d 运行时）
env -i HOME="$HOME" USER="$USER" PATH="/usr/local/bin:/usr/bin:/bin" OMP_NUM_THREADS=1 NU_MU_SKIP_LCG=1 \
  bash -c 'source setup_env.sh && nu_mu_calypso_setup && ./build/t3_genie_hits_scanner --mode self-test'

# 4. HTCondor 批量扫描与 16 核后处理提交（严禁在交互式 lxplus 本地多核运行）
python3 AnalysisZipFramework/submission/submit_timing_t4_condor.py --submit-dir ~/condor/nu_muAnalysis/stage219_timing_remediation/t4
python3 AnalysisZipFramework/submission/submit_timing_t5_condor.py --submit-dir ~/condor/nu_muAnalysis/stage219_timing_audit_remediation/t5
python3 AnalysisZipFramework/submission/submit_timing_t6_condor.py --submit-dir ~/condor/nu_muAnalysis/stage219_timing_audit_remediation/t6
python3 AnalysisZipFramework/scripts/submit_timing_postproc_condor.py --tasks t5,t6 --cpus 16 --memory-gb 24 --flavour longlunch --wait
python3 AnalysisZipFramework/scripts/submit_timing_postproc_condor.py --tasks t4 --cpus 16 --memory-gb 24 --flavour longlunch --wait
```

#### 3.4.2 HTCondor 作业批次、运行耗时与内存吞吐实测

| 任务阶段 | HTCondor 提交目录 / Cluster ID | 分片数 / 核数配置 | 墙钟耗时 (Walltime) | 用户态 CPU / 利用率 | 峰值驻留内存 (Max RSS) | 退出码与清理状态 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **T2 / T3 / T5 / T6 C++ 分片扫描** | `~/condor/nu_muAnalysis/stage219_timing_remediation/{t2,t3,t5,t6}` | T2:`59`, T3:`69`, T5:`1,467`, T6:`1,024`（单核分片） | 单分片 `< 3 min` | 单核 I/O 流式读取 | `< 1.2 GB` | `100% exit 0`，分片合并后临时 ROOT 已清理 |
| **T4 C++ 全旁带扫描** | Clusters `17095311..17095315`, `17095390` | `1,031` 分片（`921` data + `110` MC/cosmic） | 全批次约 `14 min` | 处理 `1.964×10^10` 事件 | `< 1.1 GB` | `1,031/1,031 exit 0` |
| **T5 + T6 联合后处理（展开 + 400 Toys + 300 Bootstrap + F7 GBDT + T6）** | Cluster **`17095144.0`** (`submit_timing_postproc_condor.py`) | `16` CPUs, `24 GB` 请求 (`longlunch`) | **`32m 39.84s`**（T5 占 `1886.87s`） | `25,485.55 s` (**`1314%`** 并行度) | **`6,208,736 KB` (`5.92 GB`)** | `exit 0`，产物归档至 `workbook/stage219_timing_audit_remediation/{t5,t6}/` |
| **T4 6 分量联合似然全网格后处理** | Cluster **`17095396.0`** (`submit_timing_postproc_condor.py`) | `16` CPUs, `24 GB` 请求 (`longlunch`) | **`19m 41.17s`** (`1168.23s`) | `10,450.01 s` (**`886%`** 并行度) | **`1,836,716 KB` (`1.75 GB`)** | `exit 0`，临时 EOS `ntuples/timing_stage219_tmp/` 已清空 |

#### 3.4.3 未测量项目显式声明（遵循 `AGENTS.md` 规范）

1. **真实对撞数据 `SR-ZoneB`（`2022–2026` 全部 `711` 个活跃 run）观测事件数、时序分布与能量谱**：**未测量**（受盲法守卫 `TimingBlindingGuard` 严格锁定，在合作组解盲评审通过前严禁读取）。
2. **`2025` 与 `2026` 专用 Geant4/Calypso 蒙特卡洛样本（`mc25` / `mc26`，含真实 `Preshower2/3` 数字化与 `VetoGm` 几何）上的信号接收度与探测器响应**：**未测量**（T6 对 EOS 根目录自动探针核实 `NOT_PRESENT_ON_PROBED_EOS_ROOTS`，官方样本尚未生产；当前通过 `Upgrade_2025_2026_Bridge = 1.095%` 桥接不确定度包络）。
3. **无中微子污染的超高统计量真实对撞 Muon 稀有正延迟尾（$> 10^8$ 纯穿透/擦边 Muon 轨道级配对）在 `dt > 4.0 ns` 双层区的直接观测率**：**未测量**（现有 `CR-Geom` 含 `~3.2` 个双层与 `~42.8` 个单层真实 GENIE 中微子事件，导致 `B3` 剖面似然上界受统计与中微子扣除不确定度限制在 `3.08` / `9.92` 事件）。

---

## 4. 阶段性结论

### 4.1 Stage 218 九项解盲准入门禁（Unblinding Readiness Gates）诚实复评

对照 Stage 218 第 6 节设立的 9 项解盲门禁，本阶段完成代码、统计与全量数据重跑后的逐项复评如下：

| 门禁编号与领域 | Stage 218 状态 | Stage 219 复评状态 | 定量依据与残余边界说明 |
| :--- | :---: | :---: | :--- |
| **1. 盲法完整性** | FAIL | **PASS** | `TimingBlindingGuard` 前置接入 `Analyis.cxx` 及 `t2–t6` 全部可执行程序；`cuts_timing*.yaml` 默认锁死 `Timing_Allow_SR_ZoneB: false`；HMAC 恒定时间令牌校验与 `10%` 哈希抽样通过 `22` 项单测/端到端测试，实测拦截 `~5.93×10^7` 盲区记录，`0` 泄漏。 |
| **2. 数据处理与 I/O** | FAIL | **PASS** | 64-bit `(run, eventID)` 无损匹配、六态 `reduced_charge` 状态机、`auxRunsPresent` 逐 run 保护全部就位；`711` 个活跃 run（`333.3985 fb^-1`）跨 T4/T5/T6 完全一致；`analysis`、`t5_scanner` 与 Python 在 3 个代表性 MC run 上全工作点 **0 事件差异**。 |
| **3. 时序标定闭包** | FAIL | **PASS** | 分站交叉协方差消除圆环自相关（`0.4966` vs 真值 `0.5000 ns`），留出集残差 `< 0.018 ns`；解析块求逆 GLS `t0_down` 具共模不变性与双站下界保护；MC 共模注入后 `t0_down` 宽度偏差 **`0.59% < 5%`**，`dt01` 最大宽度偏差 **`4.11% < 5%`**。 |
| **4. MC / Data 一致性** | FAIL | **CONDITIONAL（软件闭环，待 `mc25/26`）** | `2022–2024` 时序共模与 `2024_CaloNu` 几何/乳胶去耦（`S1` 仅 `+0.71% ± 0.16%`）已完成，干净时期 `S0` 光度归一化产额稳定性 $p = 0.4221$；但 EOS 尚无官方 `mc25/mc26` 样本，`SR-ZoneB` 解盲仍需待专用升级期 MC 补齐。 |
| **5. 本底闭包** | FAIL | **PASS (`S0`) / CONDITIONAL (`Zone-B` 救援)** | 6 分量无截断联合似然已完全修复统计缺陷：`S0` 严格保证 **新增 Muon 本底 $\equiv 0.0000$**；若开启 `Zone-B` 救援，`WP_ZeroMuon` 将上界从单层方案的 `9.92` 压低至 **`3.08` 事件**（中心值 `0.0039`），但受限于 `CR-Geom` 中微子污染与统计量，要将 `Zone-B` 救援上界压至 `<= 0.50` 仍需无中微子纯 Muon 高统计控制样本。 |
| **6. 系统误差模型** | PARTIAL | **PASS** | 30-bin 展开响应、迁移、65 讨厌参数雅可比与正定总协方差（`min_eig >= 1.471×10^-2`）全部落盘；补齐 `CaloNu_Geom_Emulsion`、`Upgrade_2025_2026_Bridge`、`ZoneB_Bkg` 与相关 MC 统计误差；`123,932` 父事件成对 Bootstrap 与 400 Toy 覆盖率（`69.5% / 97.0%`）闭合。 |
| **7. 统计推断与工作点冻结** | PARTIAL | **PASS** | 嵌套 `5×4` `GroupKFold` 消除阈值选择偏置；14 份 JSON 满足严格 RFC-8259 规范；明确冻结主分析对撞数据为 `S0`（零新增本底），同时冻结 `WP_ZeroMuon` 与 `WP_Primary/Strict/S2` 作为预注册备份与未来救援配置。 |
| **8. ML 能量回归治理** | FAIL | **PASS** | F7 回归实现 `(calo_file, event_id)` 与入射四动量 **0 重叠**；落盘 `12` 个 `.ubj` 模型及 SHA256 清单；`M3/M4` 显著消除 Zone-B 能量高估偏置并将 30-bin 对角迁移纯度提升至 `70.50%`。 |
| **9. 可复现性与计算合规** | PARTIAL | **PASS** | 单核确定性复现（`atol = 10^-12`），`forkserver` 根治 OpenMP 死锁，`submit_timing_postproc_condor.py` 将全部多核后处理纳入 HTCondor 审计轨道。 |

### 4.2 核心物理与方法学结论

1. **Stage 218 揭示的全部软件、盲法、I/O、时序标定、统计截断与 ML 数据泄漏缺陷已 100% 根治并通过独立验证**：盲法守卫与统一 `reduced_charge` 状态机保证了主分析管道绝对安全与跨入口零差异。
2. **在无截断严格统计标准下揭示了 Zone-B 时序救援的真实物理瓶颈**：原 Stage 215 报告的 `< 0.50` 事件本底上界系由 `max(0, N_obs - N_GENIE)` 截断人为造成；恢复无偏联合剖面似然后，任何包含单层闪烁体救援的工作点（如 `WP_Primary`）虽然中心本底估计仅 `0.27` 事件，但因 `CR-Geom` 内约 `40` 个真实中微子反向散射事件的统计+通量不确定度限制，其 90% CL 上界存在约 **`9.9` 个事件**的天然地板。
3. **响应“理论上一点 Muon 本底都不增加”的最优双层策略与当前数据锁定决策**：
   - 专门构建的纯双层符合工作点 `WP_ZeroMuon`（`cuts_timing_zero_muon.yaml`）从物理机制上彻底清除了单层漏判 $B_2$ 与单层反散射底噪 $B_{3,\text{1hit}}$，使新增本底中心值降至 **`0.0039` 个事件**、90% CL 上界降至 **`3.08` 个事件**（救援 `+4.67` 个中微子）。
   - 在真实对撞数据主分析中，继续保持 **`Timing_Allow_SR_ZoneB = false`（`S0` 纯 Zone-A 反符合）**，可严格实现 **新增 Muon 本底恒等于 `0.0000`**，且 30-bin 积分总截面不确定度（`6.242%`）与开启 Zone-B 救援（`6.245%`）相当；待后续补齐无中微子污染的高统计纯 Muon 控制样本与 `mc25/mc26` 后，再决定是否在 `Phase-1 10%` 预注册解盲中启用 `WP_ZeroMuon` 或 `WP_Primary`。

---

## 5. 下一步计划

| 序号 | 具体任务 | 所需输入 | 量化验收标准 |
| :---: | :--- | :--- | :--- |
| **1** | **构建无中微子污染的高统计真实数据穿透 Muon 稀有延迟尾控制样本**（利用上游 `Veto` + `Tracker` + 下游 `Calo/Muon` 贯通标定径迹但要求非中微子运动学旁带或专用触发流，直接测量双层 `dt0, dt1 > 4.0 ns` 非高斯尾与二次簇射率） | 全 Run 3 `711` 个活跃 run 的非盲贯穿 Muon 样本及 `raw_reduced_charge` 64-bit 辅助树 | 在零 GENIE 中微子扣除条件下积累等效传输因子 $T < 0.05$ 的有效统计量，使 `WP_ZeroMuon` 的无截断联合似然 `B_tot_UL90 <= 0.50` 事件（全 Run 3 `333.40 fb^-1`）。 |
| **2** | **引入官方 `mc25` / `mc26` 模拟样本复核升级期探测器响应与 `Preshower2/3`、`VetoGm` 闭包** | FASER 官方 Calypso 生产的 `2025`（含健康与故障 PS 配置）及 `2026` GENIE + FLUKA `xAOD/ntuple` 样本 | 在 `mc25/mc26` 上复现 T2/T3/T5 流程：Data/MC `t0_down` 与 `dt01` 宽度偏差 `< 5%`，以实测响应矩阵替代当前 `1.095%` 升级期桥接系统误差项。 |
| **3** | **提交合作组内部解盲预注册评审包并执行 `Phase-1 (10%)` 分阶段解盲演练（仅在合作组批准签发 HMAC 令牌后）** | 本报告、`workbook/stage219_timing_audit_remediation/` 全套冻结矩阵与工作点清单、任务 1 & 2 验收结果 | 预注册评审一次性通过；在 `10%` 子集（`33.34 fb^-1`）上实测展开谱与 Asimov 预期兼容性 $p > 0.05$ 且无未解释高延迟尾异常，方可申请 `100%` 解盲令牌。 |
