# Stage 218 · FASER νμ Timing 独立科学审计

日期 2026-11-20。阶段目标是判断 Timing 选择的物理依据、预期信号恢复、本底和测量精度是否足以支持合作组批准分阶段解盲。

审计对象为 `main` 的 `bfb7b2c9fd688ac77ab8a6d4c4550451b5290f6b`，与本地记录的 `origin/main` 一致。开始时已跟踪文件无改动。T0–T6 分别来自 `9902bda`、`b8e6d4c`、`536104a`、`cfc40f3`、`36e590b`、`2883a3a`、`bfb7b2c`。Stage 217 是 HEAD 最新 Timing 阶段。`docs/nu_mu_veto_timing_roadmap.md` 是既有未跟踪文件，作为研究计划证据。另有既有未跟踪的 tracker-occupancy 工作和本地运行副产物，均未纳入 Timing 结果。以下代码路径相对仓库根目录，行号默认对应完整 HEAD SHA。被引用的 T4/T5/T6 表格是已存档证据。由表格复算的量与用独立事件级计算复现的量有各自的明确分母。

本次审计的运行输入限于明确识别的三份 GENIE MC、一份 FLUKA MC 的有界抽样、已确认无碰撞束团的专用 cosmic 文件、GENIE 父事件分区账本、CVMFS 条件及几何数据库和人工合成事件。碰撞数据 SR-ZoneB 的事件、产额、分布和历史预切输出均未读取或生成。盲区物理验证标记为 **BLOCKED BY BLINDING**。运行产物在隔离本地目录。依据本次审计明确授权，只新增本报告，生产文件和 Git 提交历史保持原状。

## 第一部分 · 执行科学裁决

| 审查问题 | 裁决 | 证据与判断 |
| --- | --- | --- |
| 1. Timing 方法有合理物理基础吗？ | CONDITIONAL PASS | 后向传播产生正的飞行时间差，幅度覆盖冻结窗。时序可识别延迟能量沉积。前向 μ 的反照、异常相位与共同参考偏移也可进入该窗。 |
| 2. 整个 Run 3 的时序重建已可证明正确吗？ | FAIL | 缺失 run 零点、时期与原生分支耦合、p0013 cut 路径不一致。新探测器权重有覆盖率支持，独立尾部和绝对参考验证缺失。 |
| 3. 恢复信号估计可靠吗？ | INSUFFICIENT EVIDENCE | 三份 mc24 输入确认可执行的恢复机制。冻结值来自旧处理和外推曝光，升级后信号响应没有匹配的模拟验证。 |
| 4. 本底模型可靠吗？ | FAIL | `0.027` 来自稀疏尾部、共享对照的截断扣除及人为零下限。`10.778` 例的误差几乎全来自 B3。已有闭包无法约束冻结正尾对共同偏移和拓扑迁移的灵敏度。 |
| 5. 系统不确定性可信吗？ | FAIL | 可复算归一化项，但缺少可签名的联合响应模型、共享 MC 统计传播和近边界本底似然。整体 `0.026%` Timing 变动只覆盖指定的扰动。 |
| 6. 能申请分阶段解盲吗？ | FAIL | 主入口的预切直方图及逐切割账本有独立盲法缺口。冻结本底、校准和样本版本须先闭合。 |
| 7. 最强科学结果是什么？ | CONDITIONAL PASS | 真实 mc24 GENIE 波形级 NTuple 中，固定下游切割后，名义和替代 EPOS K 文件各有 28 和 24 个事件可按冻结主点恢复。三份 MC 的 S0/S1 数学重算与可执行配置一致。它支持机制可行性和深度依赖，证据范围是该小样本模拟。 |
| 8. 最严重的未决问题是什么？ | FAIL | 稀有前向 μ 背景能产生相同的延迟，现有对照和传递模型未给出其全 Run 3 上限。同时，历史主程序输出的盲法完整性须由指定保管方仅查元数据和权限。 |

## 处理流程与主张溯源

```mermaid
flowchart LR
    RAW["RAW ADC / clock / trigger"] --> W["Calypso waveform reconstruction"]
    W --> NT["PHYS NTuple"]
    RAW --> RC["RAW reduced-charge integrator"]
    NT --> RC
    NT --> TD["Data offsets, unwrap, TOF and time walk"]
    MC["GENIE or FLUKA → Geant4 → digitization"] --> NTMC["MC PHYS or HITS"]
    NTMC --> TM["MC localtime alignment and smearing"]
    NTMC --> TR["HITS ancestry and Geant4 comparison"]
    RC --> Z["Reduced/raw charge activity"]
    TD --> R["t0_down, dt, pull"]
    TM --> R
    R --> S["S0 / S1 / S2 / S3"]
    Z --> S
    S --> B["Blinding and open control likelihood"]
    S --> E["Truth efficiency and 30-bin response"]
    S --> ML["F7 energy regression"]
    B --> X["Asimov covariance / future measurement"]
    E --> X
    ML --> X
```

| 转换 | 输入 → 输出及单位 | 运行条件、缺失行为和主要失效模式 | 可执行入口 |
| --- | --- | --- | --- |
| RAW → waveform → PHYS | 2 ns ADC ticks、PMT 负脉冲、时钟相位和 COOL → `*_localtime/triggertime/bcidtime/width`（ns）、`*_status`、`*_charge/raw_charge`（pC）、`inputBits`、`distanceToCollidingBCID` | Calypso 拟合、raw fallback、CaloNu Digitizer-2、2025 PMT 更换。Data 时钟校正，MC 无等价 BCID 路径。缺道可见 sentinel，需用 schema 与 status 联合解释。 | [NtupleDumperAlg.cxx](../AnalysisZipFramework/calypso_port/NtupleDumperAlg.cxx#L218) |
| RAW 与 PHYS → Aux | RAW 片段 event counter、PHYS `eventID`、baseline、站点状态和 localtime → `charge35_nu0/1`（pC）及匹配状态 | Veto2 → PS0/1 → Timing，p0013 可显式禁用 PS。短窗末端在预期到达后 35 ns。未找到参考或缺数据产生 NaN。主分析和扫描器的无效、饱和与回退路径分叉。 | [raw_reduced_charge_dumper.cxx](../AnalysisZipFramework/raw_reduced_charge_dumper.cxx#L395) · [Calypso port](../AnalysisZipFramework/calypso_port/README.md) |
| Data 时序校准 | `bcidtime`、`triggertime`、`raw_charge`、径迹坐标（mm）→ `t1,t2,caltime,cal_sigma`（ns） | 每 run 的零点、每时期的 12×12 位置图、charge time-walk。失效时可无校准通道或使用默认 σ。VetoNu 启用 10 pC 亚 MIP 时序门槛，锚点仍需超过各自 MIP 门槛。 | [TimingCalibration.cxx](../AnalysisZipFramework/source/TimingCalibration.cxx#L484) |
| MC 时序校准和 HITS | MC `localtime`、reco 轨迹、charge → 对齐及固定 seed 展宽时间。HITS `barcode,energyLoss,meanTime` → 直接链接及推断类别 | 缺本地时间、charge、family calibration 会淘汰通道或使用 family 回退。mc22/mc24 向 2025–26 曝光外推。Geant4 HITS 真值分支用于标签与诊断。 | [TimingCalibration.cxx](../AnalysisZipFramework/source/TimingCalibration.cxx#L553) · [t3_genie_hits_scanner.cxx](../AnalysisZipFramework/t3_genie_hits_scanner.cxx#L264) |
| 几何与参考 | `Track_X/Y_at*`（mm）、`Track_p[xyz]0`（MeV）和通道时间 → 领先径迹、`t0_down,dt0,dt1`（ns）、`pull,delta_chi2_back` | 方向沿 \(+z\)。同站多通道可被当作独立权重，Timing 双端合并。Preshower2/3 在 HEAD 默认加入。标称与 legacy 掩码可比较。 | [Analyis.cxx](../AnalysisZipFramework/source/Analyis.cxx#L1040) · [TimingCalibration.cxx](../AnalysisZipFramework/source/TimingCalibration.cxx#L715) |
| 选择与控制区 | GRL 时间、BCID、触发、径迹、几何、raw/red、波宽和参考 → Zone A/Zone B、CR-Prompt、CR-Geom、CR-EdgeVN、CR-NonColl | Data 使用 run/time、HV、CaloNu DQ，MC 有 truth fiducial 及 mode 差异。主程序选择锁、扫描器 guard 的位置、输入和副作用各自需要验证。 | [cuts_timing.yaml](../AnalysisZipFramework/config/cuts_timing.yaml) · [TimingBlindingGuard.h](../AnalysisZipFramework/include/TimingBlindingGuard.h) · [t5_scanner.cxx](../AnalysisZipFramework/t5_scanner.cxx#L2380) |
| 本底、效率和系统 | CR 计数、MC 曝光、几何和选择 → B1–B5、\(\sum w\)、\(\sum w^2\)、\(Y_{ik}\)、\(V\) | 时代组合、正负尾 transfer、GENIE 扣除、不同 physics list 和 nuisance。空控制格、无效响应列、阈值附近的共享误差会主导外推。 | [estimate_timing_bkg_abcd.py](../AnalysisZipFramework/scripts/estimate_timing_bkg_abcd.py#L1363) · [optimize_freeze_t5.py](../AnalysisZipFramework/scripts/optimize_freeze_t5.py#L463) |
| 回归与物理测量 | 62 或 58 个 F7 特征 → \(\widehat E_\nu\)，reco \(y_\mu,q/p'\) → 30 箱响应和 Asimov 误差 | 可部署特征的版本和父事件分组须可追溯。能量回归消融与正式使用的 30 箱投影有不同入口。T7 实测尚待批准。 | [optimize_freeze_t5.py](../AnalysisZipFramework/scripts/optimize_freeze_t5.py#L1692) |

| 阶段与产物 | 产生入口及依赖 | 使用限制 |
| --- | --- | --- |
| T0 · manifest、schema、Digitizer-2、三图和 audit JSON | `audit_timing_contract_t0.py`、`timing_blinding_guard.py`、`make_fileconfig.py`、DQ manifest、GRL、`*_back/unfilt` | 文件版本及允许窗口是条件的一部分。 |
| T1 · ref offsets、TOF maps、7 图、closure 和 unwrap TSV | `timing_calib_scanner`、`submit_timing_t1_condor.py`、`calibrate_scint_timing.py fit-pass1/2`、`validate_timing_closure.py` | 拟合与闭包共用 pass-2 输入体系。 |
| T2 · MC timing JSON、4 图、宽度与 SF TSV | `mc_timing_scanner`、`submit_timing_t2_condor.py`、`calibrate_mc_timing_t2.py`、T1 maps | FLUKA 单 μ 核心作为 smearing 检查，缺升级后信号域。 |
| T3 · HITS、五模型、效率、物种、6 图和 JSON | `t3_genie_hits_scanner`、`submit_timing_t3_condor.py`、`analyze_t3_backward_hadrons.py` | T3 时窗、全模型混合与冻结点分母不同。 |
| T4 · 控制区闭包、B1–B5 scan、6 图和 JSON | `t4_bkg_scanner`、`submit_timing_t4_condor.py`、`estimate_timing_bkg_abcd.py` | 需要每格事件数、抽样权重和 transfer 协方差才能重建。 |
| T5 · 站点峰值、冻结表、ROC、F7、30 箱、图 0–6 | `measure_reduced_charge_timediffs.py`、`raw_reduced_charge_dumper`、`submit_reduced_charge_2526_condor.py`、`t5_scanner`、`submit_timing_t5_condor.py`、`optimize_freeze_t5.py` | 报告冻结于 `2883a3a`。模型、完整矩阵及逐格输入缺少可用审计包。 |
| T6 · DQ、运行稳定性、PS2/3、VetoGm 图表和 JSON | `t6_scanner`、`submit_timing_t6_condor.py`、`analyze_timing_t6.py` | 复核了控制性能和 S0。T5 冻结背景、效率与 ML 文件没有随 T6 重算。 |

## 第二部分 · 主要发现

### AUDIT-001 · P0 · Software / Blinding · VERIFIED

**位置与根因。** 三个 S1 cuts 文件的 `t0_down_preVetoNu` 在 VetoNu 最终 cut 前预订，缺少 `data_type: ASIMOV`。`ConfigUtils` 将缺省值解析为 ALL。`applySelection` 在各自的数据流节点上立即预订直方图。`Timing_Allow_SR_ZoneB=false` 只进入 YAML 的恢复条件。主入口没有调用 `TimingBlindingGuard` 来保护这个直方图。`eventID_pass` 是独立节点，每条 cut 用 Define 记录，通过未经串行筛选的节点写出 run/eventID 及逐切标志。两个输出都超出最终选择的保护范围。另一个独立入口 `measure_reduced_charge_timediffs.py` 的「throughgoing」mask 仅需 long track、两层 raw>40 与任一 Veto2>40。源码缺少正交 guard 或互斥拓扑条件。RAW aux 生成入口也读取选定 NTuple 的全套 long-track timing 和 RAW 波形，应由获授权数据保管方生产，只向已遮蔽的下游接口提供结果。 [cuts_timing.yaml:127](../AnalysisZipFramework/config/cuts_timing.yaml#L127) · [cuts_timing_s1.yaml:127](../AnalysisZipFramework/config/cuts_timing_s1.yaml#L127) · [cuts_timing_strict.yaml:127](../AnalysisZipFramework/config/cuts_timing_strict.yaml#L127) · [ConfigUtils.cxx:139](../AnalysisZipFramework/source/ConfigUtils.cxx#L139) · [Analyis.cxx:368](../AnalysisZipFramework/source/Analyis.cxx#L368) · [Analyis.cxx:833](../AnalysisZipFramework/source/Analyis.cxx#L833) · [Analyis.cxx:1274](../AnalysisZipFramework/source/Analyis.cxx#L1274) · [measure_reduced_charge_timediffs.py:116](../AnalysisZipFramework/scripts/measure_reduced_charge_timediffs.py#L116)

**证据、影响与复现。** 用已编译的真实 C++ guard 测试一个满足全部 SR 条件、双层高电荷且 \(\Delta t=(5,5)\) ns 的合成事件，guard 返回 true。独立 YAML 读取显示两个 dt histogram 属 ASIMOV，`t0_down` 属 ALL。ROOT 的节点行为可用附录合成测试重建。ROOT fixture 输出为预切直方图 1、最终选中 0、逐切账本 1。 仓库原有 `test_timing_blinding_guard.py` 的 18 个用例和 bypass refusal 在同 HEAD 通过。该 suite 直接测试 predicate。新增 ROOT fixture 测试 action 位置，两者均只用合成输入。历史产物的内容核验为 **BLOCKED BY BLINDING**，其生成记录及访问权限可由数据保管方核对。影响为盲法门禁失效及潜在分析人员对 SR 信息的接触。T3/T5/T6 的末端 `nt` 检查覆盖范围有限。修正应在任何预切动作和账本前用唯一、保守且版本化的 guard，同时保留对计数侧信道的授权约束。验收须在纯合成数据上检查所有输出动作，对输入不变而仅增加 masked fixture 的输出逐项比较，再由数据保管方仅以批准的方式核对既有产物产生记录及访问权限。

### AUDIT-002 · P0 · Background / Statistics · VERIFIED（估计器缺陷）

**位置与根因。** T5 B1 的 \(N_D p_0p_1 C_{t0}\) 使用 CR-Geom 的 split-reference 单尾率、SR prompt 归一化和负尾边的一个边际换算因子。标题中的 zero-covariance 是假设。B1 单尾输入要求另一层 prompt，原始 joint tails 需要额外闭包。计算在两个格尾均零时一阶方差为零。B2 已将 CR 1-hit excess 映射到 SR，B3 再使用包含同一批 1-hit 的 CR 总 excess 并只扣 B1。两项会在正 excess 时重合。B3 把两个互斥拓扑相加后再截零，单层 GENIE 过预测可抵消双层真正余量。B5 把 \(\max(0,N_{\rm ZA}^{D}-N_{\rm ZA}^{\nu})\) 固定为已知，截断为零时损失分母及模拟的不确定度。组件平方和缺共享 CR、模拟扣除和共同 transfer 的协方差。T4 使用不同 B5 曝光外推和分拓扑 B3，1-hit B2/B3 的分账与 T5 不同。 [t5_scanner.cxx:2551](../AnalysisZipFramework/t5_scanner.cxx#L2551) · [optimize_freeze_t5.py:506](../AnalysisZipFramework/scripts/optimize_freeze_t5.py#L506) · [optimize_freeze_t5.py:574](../AnalysisZipFramework/scripts/optimize_freeze_t5.py#L574) · [optimize_freeze_t5.py:611](../AnalysisZipFramework/scripts/optimize_freeze_t5.py#L611) · [estimate_timing_bkg_abcd.py:1432](../AnalysisZipFramework/scripts/estimate_timing_bkg_abcd.py#L1432)

**证据、影响与复现。** 冻结行的开放 CR 记录 \(n=52=7+45\)，GENIE 预期 \(58.2339\)，\(B_{1,CR}=0.0213\)，故 B3 的中心被截到零。独立 Poisson 计算给出 \(P(N\le52\mid\lambda=58.2552)=0.2282\)。忽略 B1 微小方差，由 \(10.778/\sqrt{52}\) 得 \(T\simeq1.495\)。把模拟扣除和 \(T\) 固定后，B3 条件单边 90%/95% 上界约为 6.37/10.85 个事件。零扣除压力测试的 90% 上界为 93.44。前者已经远大于 \(0.027\)，后者展示对污染先验的依赖。所有数字为 CR 外推算术，完整预算置信上界 **BLOCKED**。一个稀有条件（两路同迟 5 ns，占 \(10^{-6}\)）在方差 \(0.6^2\,\mathrm{ns}^2\) 的独立核心上仅贡献约 \(7\times10^{-5}\) 的全局 Pearson 相关，却给百万个入射 μ 约 1 个共尾事件。四站 split 和负镜像闭包都可在该条件只存在于正尾时通过。需要用互斥 cell/拓扑的 Poisson 联合似然、GENIE 有限样本及模型约束、独立 transfer 与正交正尾检验取代中心值门禁。 [冻结网格](stage216_timing_t5/s0_s1_s2_grid_scan.tsv) · [T4 预算](stage215_timing_t4/t4_background_budget_scan.tsv)

**冻结时间窗的额外实现偏差。** Primary 要求 \(d<18\) ns。B1 和 B5 的合并 histogram 在 16 与 22 ns 之间没有 18 ns 边界，Python 对 18 使用 `searchsorted(..., side="left")` 作切片上界，纳入整个 [16,22) ns。因此在计数前有效上界为 22 ns，21 ns 的合成值进入背景积分。同理，若给定 \(d\) 下界位于 bin 中间，向上找边界可丢失部分目标区。可复现的方向取决于变量和边界，实际事件数未测。要求 binning 与冻结切割完全对应，或在保存合规控制样本上做精确不等式。 [t5_scanner.cxx:465](../AnalysisZipFramework/t5_scanner.cxx#L465) · [optimize_freeze_t5.py:551](../AnalysisZipFramework/scripts/optimize_freeze_t5.py#L551)

### AUDIT-003 · P1 · Electronics / Software · VERIFIED

**位置与根因。** HEAD 的主分析及 T6 对所有 Aux 时期将 exact-zero/raw>30 映射到无效，T5 scanner 仍仅在 2024 处理。T5 Aux 参考有效条件使用允许十进制 16 的 `isGoodWaveformStatus`。RAW dumper 与主分析 `TimingOK` 使用 `status & ~512` 的严格版本，T6 对齐该版本。十进制 16 是 bit 4 的 `GFIT_FAILED`，第二脉冲 `SECONDARY` 是 bit 1，即十进制 2。报告对 16 的解释错误。固定阈值和 exact-zero 保护无法发现小正电荷、负值被 clamp 到零或错误但有限的对时。主 Aux 分支仅检测 NaN。旧 native 和 Aux 的哨兵与物理低电荷均需明确区分。 [TimingCalibration.h:196](../AnalysisZipFramework/include/TimingCalibration.h#L196) · [t5_scanner.cxx:2465](../AnalysisZipFramework/t5_scanner.cxx#L2465) · [t6_scanner.cxx:1706](../AnalysisZipFramework/t6_scanner.cxx#L1706) · [Analyis.cxx:574](../AnalysisZipFramework/source/Analyis.cxx#L574) · [Analyis.cxx:594](../AnalysisZipFramework/source/Analyis.cxx#L594) · [WaveformDefs.h，Calypso 35c4842](../../calypso/xAOD/xAODFaserWaveform/xAODFaserWaveform/WaveformDefs.h#L12)

**证据、影响与复现。** 合成状态 `0,4,16,512,516,528` 代入实际 C++ timing helper 得通过 `1,0,1,1,0,1`，严格条件给 `1,0,0,1,0,0`。合成 80 pC 脉冲在 166–174 ns。正确参考 160 ns 得 80 pC，使用早 40.295 ns 的 PS 偏移得到 0 pC，raw 仍为 80 pC。该输入在 2023 旧逻辑通过 red30，在 HEAD 受保护路径回退并被 raw40 否决。按代码复现了历史失效机制，未重放报告所列真实碰撞事件。T5 冻结表、B5 的 S0 残差、S3 训练和 F7 受影响。修正应统一 charge/timing 两种有效性状态机、记录原因码、校验每个版本的分支 lineage，再按批准的开放控制队列重新生成结果。验收为同队列跨入口的 charge 和 Zone A/B 逐事件零差异，p0013、2023 与饱和分层单独通过。

### AUDIT-004 · P1 · Software / Electronics · VERIFIED（匹配质量指标缺陷）

**位置与根因。** RAW `event_counter` 是 uint64，NTuple `eventID/I` 和主 aux 读取是 32 bit。主查找键通过 uint32 组合 run/event，重复 aux 键可覆盖。dumper 对 PHYS 目标按 eventID 去重，RAW 多文件线程共写同一 target，前提是文件的物理事件键互斥。主线程前置构建 lookup 后仅并发读取，重复覆盖发生在加载期。dumper 选中 PMT 片段后忽略 payload 解析返回值就置 `found=1`。无有效 expected time 也可计入 found。二轮补扫把缺失 ID 路由往首键排序所指的单一文件，依赖区间不交错、计数器无重置或重复。 [NtupleDumperAlg.cxx:414](../AnalysisZipFramework/calypso_port/NtupleDumperAlg.cxx#L414) · [Analysis.h:182](../AnalysisZipFramework/include/Analysis.h#L182) · [Analyis.cxx:539](../AnalysisZipFramework/source/Analyis.cxx#L539) · [raw_reduced_charge_dumper.cxx:474](../AnalysisZipFramework/raw_reduced_charge_dumper.cxx#L474) · [raw_reduced_charge_dumper.cxx:860](../AnalysisZipFramework/raw_reduced_charge_dumper.cxx#L860) · [raw_reduced_charge_dumper.cxx:906](../AnalysisZipFramework/raw_reduced_charge_dumper.cxx#L906)

**证据、影响与复现。** 给出两个代数反例。键 \(e\) 与 \(e+2^{32}\) 在主 lookup 相同。PMT 头部可定位而 payload 不满足 `eventSizeNoHdr % nChActive == 0` 时，函数早退且上游仍将事件计为 found，合法电荷条目预期应缺失。实际运行是否出现回绕、重复和缺失富集 **BLOCKED**。因此 `99.9928%` 只对历史账本定义的匹配率有意义，无法约束波形有效率或事件错配率。补救为 64 bit 端到端身份、可取的 run/segment/BCID 交叉验证、冲突 fail-closed、单独计数 header found、payload valid 和 layer charge valid。验收应含乱序、缺片、重复键、重置及多线程 synthetic fixtures，并以开放 μ 控制的 raw charge 配对和坏条目分层验证物理影响。 [raw_reduced_charge_dumper.cxx:411](../AnalysisZipFramework/raw_reduced_charge_dumper.cxx#L411) · [raw_reduced_charge_dumper.cxx:986](../AnalysisZipFramework/raw_reduced_charge_dumper.cxx#L986)

### AUDIT-005 · P1 · Timing / Electronics · VERIFIED（辨识反例）

**位置与根因。** Data anti-BCID 解包比较来自同一 `localtime` 重建脉冲的两个量。共同的 ±16 ns 通道偏差可在两条输入中一致地通过解包。下游拟合将每通道视为独立，站点失效、两通道同向偏移及簇射只靠变动 `nUsed` 和非 GLS 的 LOO trim。相位、同一 digitizer 误差、共享脉冲选择和同一 Track 外推的协方差没有落实到 (chi^2)。标志 `n_down_used` 数的是逻辑通道，两个并列层或同站端组可使门槛成立。 [TimingCalibration.cxx:500](../AnalysisZipFramework/source/TimingCalibration.cxx#L500) · [TimingCalibration.cxx:715](../AnalysisZipFramework/source/TimingCalibration.cxx#L715) · [TimingCalibration.cxx:792](../AnalysisZipFramework/source/TimingCalibration.cxx#L792)

**证据、影响与复现。** 构造下游两通道 \((-2.49,-2.49)\) ns，逐道 \(\sigma=0.25\) ns，两个同步前向 VN 的校正时间为 \(+2.49\) ns。C++ 输出 \(t_0=-2.490\) ns、\(\sigma_{t_0}=0.176777\) ns、\(\chi^2=0\)、每层 \(\Delta t=4.980\) ns，满足 Primary 的时序条件。加入第三个 \(+2.49\) ns 通道后，trim 移除该通道，结果相同。反向替换成两个 \(+2.49\) ns 会使同一 VN 时间的残差为零。按五年常数注入两个输入共同 (+16) ns 得解包有效且 (t_2=16) ns。只注入 BCID 一侧的 (16) ns 得一致性残差 9 ns 并被拒。已证明可构造性，入射 μ 中发生频率未测。修正为独立站点 reference、run/board covariance、逐拓扑比较两路参考与未 trim 的选择变化。验收应以同队列定量限制该类假正延迟到预先分配的 B1/B3 上界内。

### AUDIT-006 · P1 · Geometry / MC · VERIFIED（执行链分叉与升级外推）

**位置与根因。** 主分析定义 `Preshower0/1_charge_eff`，冻结的三个选点仍切原始重建 `*_charge>2.5`。T6 诊断使用 `passPsEff` 和源分支判别，`p0013` 的有效接受度与主冻结点分叉。Data run 区间、manifest 条件与 native branch 存在性分别控制 broken-PS。T5 冻结时的默认掩码缺 PS2/3，T6 加入后未重算冻结表。MC period 函数对 mc24_noCaloNu 只抽取 2024_pre/post，官方两处惯用 EOS 发布根的 `mc25/mc26` 均无该路径。T6 status 字段由硬编码字符串生成。无法排除其他未发布的生产区域。 [Analyis.cxx:439](../AnalysisZipFramework/source/Analyis.cxx#L439) · [cuts_timing.yaml:87](../AnalysisZipFramework/config/cuts_timing.yaml#L87) · [t6_scanner.cxx:1645](../AnalysisZipFramework/t6_scanner.cxx#L1645) · [TimingCalibration.cxx:128](../AnalysisZipFramework/source/TimingCalibration.cxx#L128) · [TimingCalibration.h:333](../AnalysisZipFramework/include/TimingCalibration.h#L333) · [analyze_timing_t6.py:899](../AnalysisZipFramework/scripts/analyze_timing_t6.py#L899)

**证据、影响与复现。** 合成 p0013 道取 fitted charge=0 pC、raw=4 pC。诊断 `eff=0.928×4=3.712 pC` 过门槛，冻结 YAML 判失败。T6 原表在 broken-p0013 的 v2sat_nomuon 队列记录参考覆盖率 48.725%→97.9255%，LOO Timing01 宽度 0.399→0.484 ns，形式误差 0.21794→0.19705 ns。新增通道有覆盖率增益，形式误差随选中通道和 Σ 权重变化。实际 signal/背景迁移与共交集分辨率未测。缺同几何 MC 时，分别给旧时期结论及显式升级桥接 nuisance。验收为 p0013 修复或批准的排除清单、同事件 A/B 响应、2025–26 PS2/3 和 VetoGm 模拟及数据比对。

### AUDIT-007 · P1 · ML / Statistics · VERIFIED（比较支持域和评估权重）

**位置与根因。** S3 的信号训练先要求 \(\max(d_0,d_1)>1.5\) ns，背景训练包含 prompt 控制以及保留的 FLUKA 子样本，时序量同时是主特征。背景的 `dev_in_zb_dt` 只在之后的 ROC/外推使用。AUC 用 `w_s3`，prompt 权重 20。背景外推使用 2000 的逆抽样权重。S3 的 GBDT importance 最大两项为 dt0=0.49031、dt1=0.37605。信号分组用 run 派生 key 加 eventID，数据和 FLUKA 按 run。源码未证明等同于物理亲本，尤其 alternative run 与 nominal run。名义用 OOF，系统变动分支改对全样本用五模型平均。ROC 选阈值与最终引用用同一套分数。 [optimize_freeze_t5.py:1035](../AnalysisZipFramework/scripts/optimize_freeze_t5.py#L1035) · [optimize_freeze_t5.py:1063](../AnalysisZipFramework/scripts/optimize_freeze_t5.py#L1063) · [optimize_freeze_t5.py:1147](../AnalysisZipFramework/scripts/optimize_freeze_t5.py#L1147) · [optimize_freeze_t5.py:1182](../AnalysisZipFramework/scripts/optimize_freeze_t5.py#L1182) · [optimize_freeze_t5.py:1302](../AnalysisZipFramework/scripts/optimize_freeze_t5.py#L1302)

**证据、影响与复现。** 只用 \(\max d>1.5\) 的二值分类器，若全部正样本过门且背景中 prompt 权重占 \(f\)，理论 AUC 就是 \((1+f)/2\)。例如 \(f=0.99988\) 可给 0.99994，而同一延迟支持域内 AUC 为 0.5。此为独立反例，实际 \(f\) 未测。十大输入是重建量，直接 truth 特征泄漏在公开列表中无证据。信号与背景标签使用了不同的预选择，导致 AUC 包含预选择分离。S3 的 `1426.30` 与尾部竞争本底没有可部署的验证。F7 以 Stage 199 split 为输入，先用 `(canonical_flux,eventID)` 再用舍入的入射四元组查找，最后使用随 `PYTHONHASHSEED` 改变的字符串 hash。每 split 内去重不足以控制跨 split 的同亲本。需按亲本和生产组锁定 splits、在同样 timing support 的 controls 做外层留出、以实际抽样权重评估固定阈值，并闭合 cross-era 及替代 Geant4 的回归响应。 [S3 benchmark](stage216_timing_t5/s3_cv_benchmark.tsv) · [optimize_freeze_t5.py:1693](../AnalysisZipFramework/scripts/optimize_freeze_t5.py#L1693)

**独立 F7 亲本重放。** 已实际检查 2024 nominal/alternative EPOS K 输入和 Stage 199 的两个 MC NPZ 的 run/eventID 行对齐。在 Stage 199 的 360,307 个 `(flux,eventID)` 键和 229,997 个舍入入射四元组键中，原始分区各有 0 个跨角色冲突，排除了在这两个键定义下的 Stage 199 原分区内部冲突。问题在 T5 的二次映射。训练时对缺失的主键会回查入射四元组，G4Alt 测试却只查主键，缺失即默认 test。200164 的 339 个 Primary 事件中有 69 个主键未匹配，32 个入射键标为 train，11 个为 calibration，10 个为 test，16 个未匹配。32 个之中有 7 个与 200094 同 eventID、同入射四矢量，且其名义重建符合 trainS1 切割，形成确定的跨版本训练/测试同源重叠。这个 pilot 未重训模型，无法从 7 对推算完整 202,281 个 G4Alt 报告队列的偏差。F7 的独立测试声明需要按同样父键统一回查并对全部支持域复核。 [optimize_freeze_t5.py:1740](../AnalysisZipFramework/scripts/optimize_freeze_t5.py#L1740) · [optimize_freeze_t5.py:1852](../AnalysisZipFramework/scripts/optimize_freeze_t5.py#L1852) · [Stage 199](2026-11-09_stage199_all-flux-energy-flat-direct62.md)

### AUDIT-008 · P1 · Statistics / MC · VERIFIED（当前预测目标与可审计性）

**位置与根因。** T5 组合的是 \(5\times6\) \(y_\mu,q/p'\) Asimov Fisher 近似。Geant4 条件来自五 sets 的 reco rate 主成分保留前三项，MC 统计按 reco 箱 \(\sum w^2\) 对角处理。Timing 以共同 ±0.15 ns、±15% smear、75 mm cone 和 (chi^2) cut 扰动质量。未对 era/channel offsets、状态、坏窗口和本底 transfer 联合传播。Muon Zone-B 本底的 bin shape 取恢复的 GENIE 信号。固定 MC 加性 nuisance 和人为加 1 的空 truth 箱对角项使弱可辨识箱看似有误差。C++ 的 data kin 下游电荷与 scanner cuts 的实现存在独立分叉。T5 的主点挑选在同一网格使用 \(B_{\rm tot}<0.5\)、\(B/S<1\%\)、截断后的 CR excess=0，再用中心量排序，`10.778` 不进入 `_fom_unc`。 [optimize_freeze_t5.py:976](../AnalysisZipFramework/scripts/optimize_freeze_t5.py#L976) · [optimize_freeze_t5.py:1337](../AnalysisZipFramework/scripts/optimize_freeze_t5.py#L1337) · [optimize_freeze_t5.py:1388](../AnalysisZipFramework/scripts/optimize_freeze_t5.py#L1388) · [optimize_freeze_t5.py:1406](../AnalysisZipFramework/scripts/optimize_freeze_t5.py#L1406) · [optimize_freeze_t5.py:1483](../AnalysisZipFramework/scripts/optimize_freeze_t5.py#L1483)

**证据、影响与复现。** 由存档的 30 箱表独立汇总可求 \(\sum N_k=4904.436\)、\(\sum N_k f_{{\rm lead},k}=369.8154\)，据此算得质量项 1.30162% 及含 2.2% 曝光的共同归一化 \(u_{\rm norm}=2.55621\%\)。使用该项和报告的 \(u_{\rm yield}\) 得 \(6.19588\%\) 与 \(6.22687\%\)，完整 \(Y_{ik},J,V\) 未保留为可用矩阵产物。对称矩阵公式成立仍需实值 PSD 和 condition-number 检验。仓库中的数值似然检查固定所有 \(\mu_k=1.01\)，而 Fisher 总 fiducial 方差允许 30 个箱的相对强度一同 profile。两个 estimand 等价需要额外条件。佐以独立重建的计数误差，增加 72.88 只将 \(1/\sqrt S\) 从 2.7717% 改善到 2.6972%，总截面预测上升 0.031 个百分点。结论涉及强相关的同一个 MC，须用共享亲本的 paired toys/bootstraps 给差的区间。验收需发布可签名的 \(Y,B,J,V\)、对称/PSD/rank 诊断、共享 nuisance、响应和 control 的覆盖试验，并分别为产额、积分截面和微分谱选择 estimand。 [optimize_freeze_t5.py:1524](../AnalysisZipFramework/scripts/optimize_freeze_t5.py#L1524) · [optimize_freeze_t5.py:1583](../AnalysisZipFramework/scripts/optimize_freeze_t5.py#L1583)

### AUDIT-009 · P1 · MC / Geometry · SUPPORTED（物种和空间归因）

**位置与根因。** T3 对可匹配 barcode 的能量沉积取直接粒子及生产顶点的首个入射母粒子。对缺失条目，先在 VetoNu 周围 30 mm 查最近顶点，再用首入射粒子推断。否则用 \(dE/dx\) 将沉积分为 recoil-like 或 MIP/EM-like。重建局部 hit 到世界位置时使用标称 z 加法和无旋转的 xy 比较。多入射顶点、粒子链截断、Geant4 truth reduction、次级中子再散射以及低能碎片可能改变分配。**证据与影响。** 代码能支持「有中子相关沉积」与「一部分高 \(dE/dx\) 沉积未匹配」。T3 所引 46.65% 是该表特定母类和权重的分类结果，无法独立作为全恢复事件的中子纯度或电荷比例。分类证据包含算法推断。束流 μ 的光核反照、上游或侧面相互作用也可激发这些沉积。HITS parent completeness 和 unmatched fraction 的真值重放未测。**复现与补救。** 在同一个 MC parent 事件，分别统计 linked hit、inferred hit、unmatched hit 的 \(\sum E_{\rm dep}\)、hit count、event count、charge fraction 与贡献到触发脉冲前缘的分量。只在完整 transport truth 日志上验证母链、\(p_z<0\)、顶点和时间，并对链接错配率给出上限。 [t3_genie_hits_scanner.cxx:352](../AnalysisZipFramework/t3_genie_hits_scanner.cxx#L352) · [t3_truth_species.tsv](stage214_timing_t3/t3_truth_species.tsv)

### AUDIT-010 · P1 · Geometry / Statistics · VERIFIED（VetoGm 上限的适用范围）

**位置与根因。** T6 对 \(B_4\) 的全 Run 3 直接式使用 \(T=25/N_{\rm edge}\) 及零事件的 Poisson 上限。25 是借用的 Zone-A grazing bound。把 Zone-A 推导迁移到同时含 albedo 的 Zone-B 需要覆盖与速率假设。两个 VetoGm 的测量是 +x、+y 边缘的有限角度子集，效率图条件来自测到的径迹和阈值，b4 中运行覆盖、角度覆盖和打标签效率均为乘法。局部零计数的强度上限满足 \(\mu_{90}=2.303/(\epsilon_{\rm live}\epsilon_{\phi}\epsilon_{\rm tag})\)。若某类擦边 μ 的 \(\epsilon_\phi=0\)，该实验对这一类总数没有有限上限。**证据、复现与影响。** 用已存档的开放 CR-EdgeVN \(0/2502\) 和 \(T=25/2502\) 得 \(0.023007\)，binomial 精确法为 \(0.022997\) 个事件，复现算术。Halo 阳性对照只有 3 个被打标签且均准时，3/3 的精确单边 90% 效率下界仅 46.4%，这是条件在已打标签的准时性，15 个通过工作点中实际只打到 3 个。晚 VetoGm tag 的产生材料和粒子身份无法由自身时序决定。**补救与验收。** 使用有物理覆盖的方位/运行映射，与正交上游 tag 联合构建 \(\epsilon(r,\phi,\theta,p,{\rm run})\)，输出无覆盖率和外推误差，按预先分配的 B4 预算给上限。 [analyze_timing_t6.py:707](../AnalysisZipFramework/scripts/analyze_timing_t6.py#L707) · [analyze_timing_t6.py:870](../AnalysisZipFramework/scripts/analyze_timing_t6.py#L870) · [T6 VetoGm 对照](stage217_timing_t6/vetogm_geometry_and_b4_crosscheck.tsv)

### AUDIT-011 · P1 · MC / Geometry · SUPPORTED（物理列表与几何混杂）

**位置与根因。** T3 明确要求 CaloNu 的 master_dev 4 模型单独比较。T5 对 2024_CaloNu 的 FTFP_BERT 取 200139/140/146，替代列表取 200172–200183，再将差作为五物理列表 spread 和 covariance 输入。文件映射确认 nominal/alternate 属 `s0015/master_dev` 两组。T3 记录前者使用 `caloNu_v3` EVNT 和禁用 emulsion，后者使用 `caloNu` EVNT 和不同乳胶配置。T5 没有在这些模型之间匹配几何、EVNT 或逐父事件解耦。**证据与影响。** 70.033105 \({\rm fb}^{-1}\)，约 20.85% 的冻结 luminosity，落在上述混合比较。列表调节方向、材料、生成与有限 MC 统计混合，无法把包络直接理解为 albedo modelling 误差。BERT/BIC/INCLXX 主要测试级联模型的离散变化，HP JEFF33/ENDFB8 改变低能中子截面与输运。未覆盖 GENIE final-state interactions、材料清单不确定度、PMT/成形、时间相关与升级几何。**复现与补救。** 对每个 triplet 映射查相应 HITS production log 和几何 tag，再生成同一物理 parent、同一几何和 digitization 的五模型响应。分开给相同事件模型对比、统计 bootstrap 与独立几何 nuisance。该批 CaloNu 日志未独立重放。 [T3 几何说明](2026-11-18_stage214_timing-t3-backward-hadrons-and-g4-models.md#L103) · [optimize_freeze_t5.py:98](../AnalysisZipFramework/scripts/optimize_freeze_t5.py#L98) · [file_config_run3.yaml](../AnalysisZipFramework/config/file_config_run3.yaml)

### 其他会影响决策的证据

- **P2 · SUPPORTED。** T1 cell 零点与 time-walk 使用 pass-2 中的单径迹和 LOO 残差拟合，`validate_timing_closure.py` 对同类 pass-2 分层核验，未找到时间/位置校准的独立 run 层 holdout。LOO 排除的是给定事件的一个通道。当同一随机或系统项已被 run/cell 拟合吸收，剩余均值趋近 0，亚 10 ps 均值不衡量独立绝对标尺。分辨率由 \(\sigma^2_{\rm res}-{\rm Var}(t_{\rm ref})\) 推断，遗漏 \(-2\,{\rm Cov}(t_{\rm channel},t_{\rm ref})\) 时会偏。仅凭核心 pull≈1 无法给尾部效率。 [calibrate_scint_timing.py:832](../AnalysisZipFramework/scripts/calibrate_scint_timing.py#L832) · [validate_timing_closure.py:384](../AnalysisZipFramework/scripts/validate_timing_closure.py#L384)
- **P2 · VERIFIED。** 有限输入的 S0/S1 在抽样 MC 精确等价。非有限电荷下，YAML 主链用 `q_raw<40`，NumPy 扫描用 `~(q_raw>=40)`。当 raw=NaN 且 red 无效，前者将该层视为非 A，后者将其视为不激活。C++ 的 \(Q_{\max}\) 非有限值置零，NumPy `nan_to_num` 将无穷大变到数值边界。边界 \(Y_{\rm Trig}=\pm20\) 的 YAML 使用严格 `>|<`，guard 的 central 分支用 `<=`。guard 在此点更保守。新增 nonfinite 边界和 per-file schema/Type 检查后再要求代码等价。 [Analyis.cxx:1222](../AnalysisZipFramework/source/Analyis.cxx#L1222) · [optimize_freeze_t5.py:350](../AnalysisZipFramework/scripts/optimize_freeze_t5.py#L350) · [TimingBlindingGuard.h:47](../AnalysisZipFramework/include/TimingBlindingGuard.h#L47)
- **P2 · VERIFIED。** `ref_offsets_run3.json` 的 715 runs 覆盖 manifest 717 runs 中除 20009、20270 之外的 run。无该条目时 data calibrator 返回无有效时间，无法恢复。manifest 可用性及真曝光是否剔除需在最终账本闭合。period 函数对 2023/24 年界有 13000 和 14000 的两套规则，是否击中有效 run 未逐一回放。 [TimingCalibration.cxx:96](../AnalysisZipFramework/source/TimingCalibration.cxx#L96) · [Analyis.cxx:427](../AnalysisZipFramework/source/Analyis.cxx#L427)
- **P2 · VERIFIED。** 由 T5 grid 的按五模型扫描列到冻结表的 G4 包络，S0 从 2.594% 变成 2.338%，Primary 从 2.4927% 变成 2.300%。前者是各模型全 kinematic/fiducial selected yield，后者位于响应与拟合报告路径。同样是「G4 spread」而支持域未在冻结表列名内标清。五模型共享粒子生成的配对输入已在 EPOS K 子集独立验证。T3 的宽 cut 结果 2.117%→0.839% 无法作为冻结点系统下降的幅度。 [optimize_freeze_t5.py:865](../AnalysisZipFramework/scripts/optimize_freeze_t5.py#L865) · [optimize_freeze_t5.py:1909](../AnalysisZipFramework/scripts/optimize_freeze_t5.py#L1909) · [T3 模型包络](stage214_timing_t3/t3_h5_model_spread.tsv)
- **P2 · SUPPORTED。** 主分析 CaloNu DQ 拒 `Veto20_status==528 || Veto21_status==528`，其余时期的数据质量来自 run/GRL。官方 REAL 数据中 COOL 连接、实际上电状态、PS3 下线、crossing angle 符号、p0013 和相同号 run 的多 tag 未用逐事件记录复核。对 LOS ±12.3 mm 用同一 MC 的迁移对角纯度选符号，符号应由独立束流/对准与几何约定决定。 [definitions_timing.yaml:46](../AnalysisZipFramework/config/definitions_timing.yaml#L46) · [optimize_freeze_t5.py:845](../AnalysisZipFramework/scripts/optimize_freeze_t5.py#L845)

## 第三部分 · 物理假设与可执行工作点

### 飞行时间、参考和探测器条件

取 \(z\) 随粒子从 IP1 指向谱仪递增，一条速度 \(v=\beta c\) 的直轨关联站间的时差为 \(\Delta L/(\beta c)\)。在 25 mrad 内，额外长度比例 \(1/\cos\theta-1\simeq3.13\times10^{-4}\)，7 m 的先验路径修正仅约 7 ps。实际波形时间还含传播光路、PMT transit、差分线缆、同步和拟合误差。

| 逻辑道 | 库的标称 \(z\)（m） | relativistic forward 到达时间，减 Timing01（ns） | 坐标核对强度 |
| --- | ---: | ---: | --- |
| VetoNu0/1 | −3.123 / −3.102 | −10.344 / −10.274 | GeoModel −3.1225/−3.1015 m，NTuple track 在两板之间 |
| Veto10/11 | −1.790 / −1.770 | −5.897 / −5.831 | GeoModel −1.78965/−1.76965 m（03），−1.7904/−1.7689 m（04） |
| Veto20/21 | −1.620 / −1.599 | −5.330 / −5.260 | GeoModel −1.61965/−1.59965 m（03），−1.6204/−1.5989 m（04） |
| Timing01/23 | −0.022 / −0.037 | 0 / −0.050 | GeoModel −0.02175/−0.03665 m，track 面 0。双端平均 |
| Preshower0/1 | 2.583 / 2.658 | +8.689 / +8.940 | GeoModel 04 +2.58258/+2.65758 m，NTuple 与之相符 |
| Preshower2/3 | 2.583 / 2.658 | +8.689 / +8.940 | 新读出 PMT 映射见下，实际 run 的板中心未全部核实 |
| Muon0/1 | 3.825 / 4.005 | +12.832 / +13.433 | 05 tag 的 Muon 容器原点为 +3.7664 m，独立层变换待核实 |
| VetoGm0/1 | 不在 TimingCalibration 逻辑道枚举 | 未测量 | ID 字典定义逻辑道。T6 从 hit map 推断边缘，实际板位置未核实 |
| 靶与 lead | 钨 fid \(z\in(-3.000,-1.950)\)。lead \(z\in(-1.76965,-1.61965)\) | — | 04 emulsion film base 约 −3.02528 至 −1.984995 m，fid 边界是独立选择 |

FASER 探测器论文的原始运行布局支持站点顺序、双端 Timing 读出及约 400 ps 的 core timing 量级（`3.4、`6.5）。它指出 veto/preshower time walk 更大。论文没有为此审计提供升级后逐 run 坐标。NTuple track surface 与 timing z 的差异量级通常数 mm 到数 cm，使用电子学校准吸收能修正零点，但无法证明几何、路径和相关性都正确。 [FASER Detector](https://arxiv.org/abs/2207.11427) · [TimingCalibration.cxx:76](../AnalysisZipFramework/source/TimingCalibration.cxx#L76) · [NtupleDumperAlg.cxx:1956](../AnalysisZipFramework/calypso_port/NtupleDumperAlg.cxx#L1956)

独立查询官方 `geomDB_sqlite` 的 `HVS_TAGCACHE`、placement 和 plate pitch，结合 Calypso C++ 的局部至世界变换，得到表中的 VetoNu、Veto、Timing 和旧 PS 几何数值。VetoNu 活性板宽×长为 \(300\times350\) mm，中心 \((10,-21)\) mm。以源码的横向轴与中心为准，\(r<140\) mm 的同平面直线交点仍落在板内，因此 CR-EdgeVN 的 120–140 mm 本身是理想板内区间。要用两层逐道几何和真实遮挡评估 \(B_4\)。Veto 两站在库中有相反的 ROTZ 字段，本次只复算不受绕 \(z\) 旋转影响的中心位置。

`FASERNU-05` 数据库的 PS 顶层 \(z=2620\) mm 及两个局部 station offsets \(\pm140\) mm，station-general 为 1 plate。已读取的 Calypso factory 只实例化 StationA，StationB block 注释保留，因此不能从此 tag 手算真实 Run 3 的两板 PMT 对应关系。2025 ID 字典给 Preshower 两块板各双 PMT，仓库 port 说明额外读出为低增益 bottom PMT；`TimingCalibration` 将 PS2/3 放到与旧 PS0/1 相同的两处位置是实现假设，需核对实际 production geometry、cable map 及低增益分辨率协方差。数据库 `FASERNU-CALONU` 无 emulsion placement，`FASERNU-04` 与 `-05` 有，同一时间 era 标签本身不足以确定物理材料。Muon 行对应整套 GDML 容器，不能用顶层变换推断两个光电读出中心。VetoGm 没有同名 placement table。官方数据库的可证范围、source 定义和实际上电覆盖的差异必须进入 IOV 账本。 [CVMFS GeoModel 数据库](/cvmfs/faser.cern.ch/repo/sw/database/DBRelease/current/geomDB/geomDB_sqlite) · [Calypso PS GeoModel](../../calypso/Scintillator/ScintDetDescr/PreshowerGeoModel/src/PreshowerDetectorFactory.cxx#L147) · [Calypso ID dictionary](../../calypso/Scintillator/ScintDetDescr/ScintIdDictFiles/data/IdDictScintillator_2025.xml)

Calypso pin `35c484237462284beee31fbd32eedfec4a4c1d70` 的 `WaveformReconstructionTool::setLocalTime` 先取波形前缘 localtime。对 `TIMING_SHIFTED` 置 \(\delta_{\rm d}=-16\) ns，计算
\[
t_{\rm trig}=t_{\rm local}-(T_{\rm nominal}+\delta_{\rm ch}+\delta_{\rm d}),\qquad
t_{\rm BCID}={\cal C}\big(t_{\rm local}-(\delta_{\rm ch}+\delta_{\rm d})\big)
\]
其中 \({\cal C}\) 使用有效 LHC clock。NTuple 保存两者及 `clockPhase`，没有再向 triggertime 加相位。RAW aux 的 +16 ns 用于 localtime 站点参考，与对已校准 BCID 再加 16 ns 的行为不同。T1 Data 执行 \(a_i={\rm wrap}_{25}(t_{{\rm BCID},i}-b_{i,r})\)，\(\tau_i=t_{{\rm trig},i}-g_{i,r}\)，锚点优先 Timing，再选可用的下游高电荷道。令 \(d={\rm wrap}_{25}(a_i-a_{\rm anc})\)，\(n=\mathrm{round}((\tau_i-\tau_{\rm anc}-d)/25)\)，计算 \(t_{2,i}=a_{\rm anc}+d+25n\)，要求 \(|(\tau_i-\tau_{\rm anc})-(d+25n)|\le6.25\) ns。再减位置图与电荷 time-walk。缺 clock、fit/status、分支或 map 可造成拒绝或缺省宽度。固定 25.0 ns、逐通道零点及锚选择是采集与重建条件的一部分。相邻 bunch 的共同整周期延迟在差分中可能完全抵消，复合 bunch 的相对周期可错选。 [Calypso waveform tool](../../calypso/Waveform/WaveRecTools/src/WaveformReconstructionTool.cxx#L317) · [NtupleDumperAlg.cxx:248](../AnalysisZipFramework/calypso_port/NtupleDumperAlg.cxx#L248) · [TimingCalibration.cxx:484](../AnalysisZipFramework/source/TimingCalibration.cxx#L484)

\[
t_{0,\rm down}=\frac{\sum_{i\in D}t_i/\sigma_i^2}{\sum_{i\in D}1/\sigma_i^2},
\qquad d_k=t_{{\rm VN},k}-t_{0,\rm down},\qquad
\mathrm{Var}(d_k)=C_{kk}+\alpha^\top C_{DD}\alpha-2 C_{kD}\alpha .
\]
\(D\) 排除 VetoNu，选择 Timing 上/下棒并最多逐次剔除三个最大 LOO pull \(>3.5\) 的道，保留至少两道。相关项存在时形式误差不等于预测分辨率。±20 mm 区间择高电荷棒引入拓扑依赖。饱和可减小有效站数、令偏移同向的道主导 fit。MIP、PS2/3、同板双结构和多轨的误差应在固定队列上以独立检验核对。S2 的 \(\Delta\chi^2_{\rm back}=\max(z_{\rm comb},0)^2\)，以 VN 相对下游拟合共同延迟为自由量。它是延迟假设统计量，对反向路径长度、层间传播符号和速度没有直接拟合约束。 [TimingCalibration.cxx:758](../AnalysisZipFramework/source/TimingCalibration.cxx#L758) · [TimingCalibration.cxx:819](../AnalysisZipFramework/source/TimingCalibration.cxx#L819)

### 缩减电荷、COOL 与 digitization

RAW dumper 用 \(s_{\rm lo}=\lfloor(T_{\rm nominal}+\delta_{\rm trig})/2\rfloor-20\)（实际 C++ cast 对正值等价），\(s_{\rm hi}=\min(n_{\rm samp}-1,s_{\rm lo}+100)\)，再要求 \(2s<t_{\rm exp}+35\,{\rm ns}\)。baseline 扣除为 \(V_{\rm base}-(\mathrm{range}/16.384)\,\mathrm{ADC}\)（mV），每样本乘 \(2\,{\rm ns}/50\,\Omega=0.04\)。RAW 路径固定 VN channels 4/5，利用 Fragment/Digitizer channel mask；native Ntuple 允许从 mapping 取 VN 两通道，积分 hit 的 time/wave vector，且运行 12000 之前不应用同样的 exact-zero 保护。RAW 在 layer invalid、缺 channel、缺参考时为 NaN；饱和的 ADC 不还原真实振幅，仍可积分。保守判据应说明何时一定要转入 raw fallback 或明确淘汰这个 layer。历史旧版的 null/fallback 和 raw 整窗并无普适的物理等价性。时间 offset 的负值需排除 sentinel，当前 dumper `meanGoodTime` 只要求有限值且 status 合格。 [raw_reduced_charge_dumper.cxx:312](../AnalysisZipFramework/raw_reduced_charge_dumper.cxx#L312) · [raw_reduced_charge_dumper.cxx:395](../AnalysisZipFramework/raw_reduced_charge_dumper.cxx#L395) · [NtupleDumperAlg.cxx:1641](../AnalysisZipFramework/calypso_port/NtupleDumperAlg.cxx#L1641)

独立以只读 SQLite 连接查询了 CVMFS `DBRelease/current/sqlite200/ALLP200.db` 的 run-start IOV（run 左移 32 位）。7918、11613、16023、19415、20012、22489 的 nominal trigger time 分别是 820、220、200、200、200、200 ns，两个 VN offset 都是 −35 ns。19415 在查询点没有两个 VN 的 range IOV，dumper 默认 2 V。其余五个查询点都有显式 2 V。固定 run 起点查询、channel 4 并同用于 4/5 和默认值 200 ns/−35 ns/2 V 的逻辑已确认。真实活动 lumi block 上有无更晚的条件或计数异常，需要开放样本的逐 LB 交接。本次 SQLite 检验只证明当前 DB 状态，不等同于各历史生产版本。 [raw_reduced_charge_dumper.cxx:266](../AnalysisZipFramework/raw_reduced_charge_dumper.cxx#L266)

Calypso 的 `WaveformDigitisationTool` 读取 HITS 的 `meanTime`、能量沉积和局部位置，以 \(z/c\) 对齐，Timing 双 PMT 位移异号，Preshower 用 \(y\) 斜率，再按采样 kernel 生成模拟波形。对匹配输入，T5 使用重建的 localtime 而非直接按 HITS meanTime 替代观测量。MC 与 data 的共同分辨率需要处理电子学相关和缺失，不可用各道独立高斯替代。T2 已公开的 2022–24 CR-Prompt 核内 \(\sigma(d_0)=0.6074/0.6125\) ns（data/FLUKA），但同记录 \(\sigma(t_0)=0.3359/0.1162\) ns，相差 −65.42%，\(\bar t_0=-0.1620/+0.0171\) ns。CR-Geom 的 \(d_0\) 宽度为 0.6356/0.5997 ns（−5.65%）。时序差的核可接近，同时 \(|t_0|\) 与两层共同尾仍需要单独建模。以上 data 比较来自公开控制区汇总，独立事件级拟合未测。 [Calypso digitization](../../calypso/Waveform/WaveDigiTools/src/WaveformDigitisationTool.cxx#L232) · [T2 closure](stage213_timing_t2/t2_data_vs_fluka_closure.tsv)

### 六类传播及隐含假设

对于顶点 \(z_v>z_k\)、前向触发产物约以 \(c\) 传播、向后次级粒子直达 VN 的理想例，\(L=z_v-z_k\)，
\[
d_k\simeq L/c + L/(\beta c)+t_{\rm prod}+t_{\rm transport}-\delta t_{\rm ref}.
\]
式中 \(t_{\rm transport}\) 表示相对于所取直线、恒速路径的附加时延。计算用 VN0，钨靶前端至后端 \(L=0.123\)–\(1.173\) m。

| 过程 | 独立预期 | 重要简并与现有约束 |
| --- | --- | --- |
| 前向相对论 μ | 依据各道 prompt offsets，核心 \(d\simeq0\) ns。公共绝对钟相位有机会相消。 | 重建前缘选错、晚脉冲、差分相位、参考偏早和低电荷 time-walk 可得到正尾。合成反例 4.98 ns。 |
| 后向相对论带电粒子 | \(d=2L/c=0.82\)–\(7.83\) ns。20° 斜路径会略增加这一结果。 | 前端事件可以近 prompt，Primary 单/双层下限约对应轴向 \(L>0.450/0.600\) m。二板相差 21 mm，方向判据相差约 0.14 ns，远小于 VN 核宽。 |
| 后向中子 | \(T=1,10,100,1000\) MeV 约对应 \(\beta=0.046,0.145,0.428,0.875\)，轴向延迟约 9.3–88.7、3.2–30.9、1.4–13.1、0.88–8.39 ns。 | 以上是无散射直达估计。减速、反冲、捕获、衰减和读出窗使观测非线性。慢中子会超出 18 ns 或根本无法触发。 |
| 电磁级联 | 首批光子接近 β=1。二次传输增路径和出现多脉冲，可覆盖相同延迟。 | 吸收体和靶中 χ²/宽度只是拓扑 proxy。一个后向光子可通过正延迟切割。 |
| 高能入射 μ 形成级联 | 直接 MIP 为 prompt，后续反照有相同 \(L\) 物理。主峰宽/多峰改变拟合前缘。 | 拟合若将较大的次峰当作主脉冲，则会产生类似信号的延迟。两层共同延迟可绕过小 Pearson 与独立尾外推。 |
| 相邻 bunch 与 pileup | 一整个 bunch 间隔约 ±25 ns。同 bunch offsets 可抵消，混合事件相差整周期。半周期误差、B1 halo、误触发或错误匹配可落入 3–18 ns。 | `distanceToCollidingBCID==0` 对记录事件定义，与每条波形的物理 bunch 来源是不同层次。必须用开放 noncoll 并匹配 trigger、占据和死时。 |

以典型 \(\sigma_{VN}=0.53\) ns、\(\sigma_{t0}=0.10\)–0.20 ns 的独立高斯模型，核心残差宽度约 0.54–0.57 ns，3/4 ns 约为 5.3–5.6/7.0–7.4 σ。核心可分和稀有本底可估测是两个条件。L≈0.12 m 的快次级仅约 1.5 σ。实际短窗、电荷、计数状态和簇射共同塑形，不能以高斯积分签批背景。T2 对 FLUKA MIP 约束了 core，不提供稀有波形尾。MC 经 aligned localtime 和 deterministic Gaussian smearing，无法由该闭包推断数据 clock 解包、pileup、ADC 饱和 multiplicity 或 late response 正确。带电多粒子、核碎片 photon/neutron 混合、次级 μ、大角度与绕行、lead、周边材料和边缘接收都需在传输和控制区分别核对。

### 工作点的数学定义

- 公共 reco 前置条件为 longTracks>0、双 Veto2 \(Q_{\rm fit}>40\) pC、匹配 Timing 棒的拟合电荷 \(>20\) pC、两层 PS0/1 \(Q_{\rm fit}>2.5\) pC，领先径迹 \(p_z>100\) GeV、至少 7 层、ndof≥9、\(\chi^2/{\rm ndof}<15\)、\(r_{\max},r_{\rm IFT}<95\) mm、\(r_{\rm VN}<120\) mm、\(\theta<25\) mrad。领先径迹按最大 \(p_z\) 取值。Data 前置碰撞 BCID、trigger bit \(\{0x8,0x10,0x20,0x40\}\) 任一、GRL、排除时段、dead HV 与 CaloNu status。Aux 配置要求 `AuxLookupSuccess`。普通 MC 另有 νμ CC、靶/lead、\(r_{\rm vtx}<100\) mm 和 truth \(p_z>100\) GeV。ASIMOV 的普通 MC 真值 cuts 可跳过。T5 scanner 控制区根据前置 track/scint 和互斥几何确定，T6 还有修复 PS 的版本。 [cuts_timing.yaml](../AnalysisZipFramework/config/cuts_timing.yaml) · [t5_scanner.cxx:2401](../AnalysisZipFramework/t5_scanner.cxx#L2401)
- \(A_i=(q_{i,r}<30)\) 若有 \(q_{i,r}\ge0\)，否则 \(A_i=(q_{i,raw}<40)\)。电荷单位 pC。S0 为 \(A_0 A_1\)。令 \(I=\{i:\neg A_i\}\)，\(D=(n_{\rm used}\ge2,\ |t_0|<2.5\,{\rm ns},\chi^2/{\rm ndof}<10)\)，\(W_i(w)=(\text{timing-valid},\,d_i\text{ finite},\,1.5<\mathrm{width}_i<w)\)。对缺时序，S0 可按电荷通过，S1/S2 的活动层必须有效。
- **S1 Primary** 为 S0 或许可的 \(D\land\bigwedge_{i\in I}W_i(16)\) 下单层 \(3<d_i<18\) ns，或双层 \(4<d_0,d_1<18\) ns 加 \(\max q_{\rm raw}<180\) pC。单层无相同的 Q 上限。**Strict** 用单层 \(3.5<d<16\)、双层 \(4.5<d_i<16\)、\(w<12\)、双层 \(Q_{\max}<150\) pC，确实是 Primary 的子集。
- **S2** 为 S0 或 \(D\land\bigwedge W_i(12)\) 下单层 \(0<d<16,\ {\rm pull}>4.5\)，或双层 \(1.5<d_0,d_1<16,\ {\rm pull}_{0,1}>6,\ \Delta\chi^2_{\rm back}>25,\ Q_{\max}<180\)。S2 与 Primary 可互相补充。DATA 的 S1/Strict/S2 恢复均要求由 C++ 定义为 false 的 `Timing_Allow_SR_ZoneB`。 [definitions_timing.yaml:137](../AnalysisZipFramework/config/definitions_timing.yaml#L137)
- **S3** 仅 T5 Python comparator。S0 或 \(D, |I|\ge1, \max_{\rm finite}(d_0,d_1)>1.5\,{\rm ns}\) 和 GBDT 分数阈值。score 特征为 \(q_{\rm raw}^{0,1},d_{0,1},\sigma_{d_{0,1}},w_{0,1},\chi^2/{\rm ndof},r_{\rm VN}\)，未加 Primary 的统一波形/窗口和 Q 上限。某个越门 dt 可对应非活动层。报告阈值约 0.9993，确切值归档在 frozen_wps。主 YAML 未定义 S3 部署。 [optimize_freeze_t5.py:167](../AnalysisZipFramework/scripts/optimize_freeze_t5.py#L167) · [optimize_freeze_t5.py:1325](../AnalysisZipFramework/scripts/optimize_freeze_t5.py#L1325)


## 第四部分 · 独立数值复现

### 样本、分母与分类

三份数据文件由已跟踪 `file_config_run3.yaml` 定位，每份只取 `00000-00009` PHYS 文件。200091 是 mc24 SIBYLL π，200094 是 mc24 EPOS K nominal FTFP_BERT，200164 是同一 flux 的 alternative FTFP_INCLXX。后二者的 input `eventID` 与入射第一粒子 \((\mathrm{PDG},p_x,p_y,p_z)\) 在 10,000/10,000 个键上精确一致。共有 335 个事件同时过两种重建的 VetoNu 前 cut，另有 51/37 个分别只过 nominal/alternative。共同队列的 Primary 保留状态有 18 对只过 nominal、25 对只过 alternative，双侧 exact McNemar \(p=0.3604\)。其检验条件为共同重建队列，不能直接给全谱模型包络。

| run 与模型 | PHYS 行数 | 满足普通 MC 真值 cuts | \(N_{\rm pre}\) | Zone A / Zone B | Primary 总数（1-hit + 2-hit 恢复） | Strict / S2 总数 | \(\epsilon_{\rm rec \mid B}\) 及 95% Clopper–Pearson |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 200091 SIBYLL π | 10,000 | 1,275 | 342 | 306 / 36 | 321 (14+1) | 319 / 319 | 41.67% [25.51,59.24]% |
| 200094 EPOS K FTFP_BERT | 10,000 | 1,089 | 386 | 314 / 72 | 342 (23+5) | 337 / 341 | 38.89% [27.62,51.11]% |
| 200164 EPOS K FTFP_INCLXX | 10,000 | 1,089 | 372 | 315 / 57 | 339 (23+1) | 336 / 337 | 42.11% [29.14,55.92]% |

\(N_{\rm pre}\) 在全部 truth/reco 条件之后而在 VetoNu cut 之前。PHYS 行数可能已包含生产过滤，无法推得生成器全相空间接受度。用 `S0/N_pre` 得 VetoNu 条件接受度 89.47%、81.35%、84.68%，主点相对 S0 增益 4.90%、8.92%、7.62%。用 `Primary/N_truth` 为 25.18%、31.40%、31.13%，包含下游重建和选择。模型拒绝与区间需使用共享父事件，且名义结果只代表单 flux 分量。

逐事件以已校准的通道时间为独立输入，NumPy 重新做 inverse-variance 参考、3.5σ LOO trim 和 \(\Delta t\)，三份 \(N_{\rm pre}\) 的 \(t_0,\chi^2,n_{\rm used},d_0,d_1\) 与主分析观察最大绝对差均为零。用独立 cuts 重算 S0/S1/Strict/S2 与主程序 flags 零差。S1 对三份实际主程序末端事件 ID 的对称差为零。Strict/S2 在 200091/200164 对实际末端输出也为零。200094 以 pre 树 flags 检查。独立重算 `t5_mc_events` 的同样 \(N_{\rm pre}\) 后，T5 scanner 与主分析 S0/S1 分类差为 0，有限 \(d_i\) 最大差 \(7.56\times10^{-6}\) ns，\(t_0\) 最大差 \(5.94\times10^{-8}\) ns，符合 scanner 浮点存储。此试验从输出 calibrated channels 开始，电子学重建与 offset 正确性的物理检验分开。

对原始电荷的比较保留同一 \(N_{\rm pre}\)。200091/094/164 的 raw40 接受 288/282/278，少于 red30 路径 306/314/315，分别有 18/32/37 个文件内事件从 raw40 否决变为 red30 通过，反向为 0/0/0。相对 red30，纯 raw40 在三个样本中少接纳 5.88%、10.19%、11.75%。这证明会改变信号接受度及 Zone-B 条件分母。历史碰撞数据的差异和饱和、charge 尾的配对验证未测。

深度分层的 \((N_{\rm pre},N_{\rm S0},N_{\rm recovered})\) 为：

| 靶深区间（mm） | 200091 | 200094 nominal | 200164 alternative |
| --- | --- | --- | --- |
| [−3000,−2800) | 71,45,10 | 93,42,22 | 90,46,17 |
| [−2800,−2500) | 87,81,2 | 115,98,5 | 109,101,5 |
| [−2500,−1950) | 164,160,3 | 162,158,1 | 159,154,2 |

200164 中按重建 \(p_{z,\mu}\) 分 [100,300) 与 [300,1000) GeV 的同三元组为 (69,60,3)、(170,153,9)。按 \(r_{\rm VN}\) [0,60)、[60,120) mm 为 (152,131,7)、(220,184,17)。按 longTracks=1 与 ≥2 为 (346,293,22)、(26,22,2)。这些是小样本、未加权的条件计数。附录中的脚本可复现 truth \(p_{z,\nu}\) 各箱。真 \(E_\nu\) 的 pilot 分层见下。真 hadron multiplicity、完整五模型、产生器接受度和加权全亮度效率未完整复现。前靶段的 \(S_{\rm rec}/S0\) 明显更大。这一区段的基准 veto 损失更大，分母选择会改变对增益的解读。冻结阈值仍排除近板产生的最短 TOF 事件。

按 `t5_mc_events.truth_E_gev` 在共同键上统计真中微子能量，三个箱的 \((N_{\rm pre},N_{\rm S0},N_{\rm recovered})\) 如下。产生器 \(p_z>100\) GeV 的真值预选已作用在所有分母。

| \(E_\nu\)（GeV） | 200091 | 200094 | 200164 |
| --- | --- | --- | --- |
| [100,300) | (90,83,4) | (15,13,2) | (15,14,0) |
| [300,1000) | (187,168,9) | (157,138,9) | (155,142,6) |
| ≥1000 | (65,55,2) | (214,163,17) | (202,159,18) |

### 校准、历史零电荷与统计账本

| 项目及精确队列 | 原记录 | 独立结果 | 差异 / 证据状态 |
| --- | --- | --- | --- |
| 五个代表 run 的公开 VN0 常数 \((b_r,g_r)\)，ns | T1 run offsets | 7918 (11.1810,2.5035)，11613 (10.5409,2.5665)，16023 (8.3399,−0.3657)，20012 (14.7913,2.3295)，22489 (14.5975,2.2854) | 独立解析 tracked JSON 和 C++ 注入回放。五年共同 +16 ns 皆重建 +16 ns，单边注入被拒，残差为 9 ns。真实 core offsets 与 width 的重拟合未测。 |
| 独立实碰撞控制区重拟合、跨 era 迁移及背景稳定性 | T1/T2/T6 记录全期 core、相关背景比率 | 精确的 T1–T6 批 shard 路径未找到。五年输入没有经验证的、独立留出且在 SR 前受控的快照。 | BLOCKED。直接使用 mixed PHYS 或预切产物验证盲尾属于 BLOCKED BY BLINDING。 |
| 独立 RAW 脉冲 80 pC，采样 2 ns | T5 典型 PS 峰差从 53.6005 到 13.2865 ns | 采用 nominal 常数 \(53.625-13.330=40.295\) ns，把模拟 pulse 从 80 变为 0 pC。期望时间无效产生 NaN。 | 与报告的移位数量级相容。未将这次机制试验视为真实问题率。人工状态16、饱和4、缺失128 和正常0 的路径分别核对。 |
| 200164 `00000-00009` 普通 MC | T3 报 pre 372，S0=320，宽 S1=357 | HEAD pre 372，S0=315、Primary=339 | pre 差 0。S0 −5（−1.56%）。S1 −18（−5.04%）。工作点和版本不同，配对切割归因需要旧事件级产品。 |
| T5 335.92 fb⁻¹ 的 nominal S0、Primary | 1301.73、1374.61 | 从冻结网格的公开加权投影读得 1301.732、1374.6136。独立重算 \(8.9360+63.9456=72.8816\) | 分别差 +0.0020、+0.0036 个事件，均小于报告四舍五入。全样本加权分子未独立重放。 |
| 增量和相对基准 | 72.88，5.60%（基准 S0） | 72.8816，5.59882%。恢复中单层占 87.74% | +0.0016 个，−0.00118 个百分点。舍入相容。 |
| T6 T7 计划 | +34% 相对 S0 | 以 T5 分母算 +5.59882%。T3 nominal 宽窗 \(10653/108933=9.7794\%\) | 相差 28.40 个百分点，34% 为冻结投影的 6.07 倍。没有已归档的同名 +34% 分子和队列。不能用 10% 抽样本身解释。 |
| T5 S3 | 1426.30 / +124.56 | 四舍五入 \(1426.30-1301.73=124.57\)，9.5696% 的相对 S0 增益 | +0.01 相容于原始未舍入值。分类器、分组与尾部产额未独立复现。 |
| T5 Primary 新增 Zone-B 中心本底 | 0.027 / 10.778（events） | B1 公布中心 0.027，其余由表内截零条件得到。分量误差平方和 \(10.778005\)。B3 90%/95% 条件上限 6.37/10.85。 | 中心和误差舍入相容。B1 原始 CR 格分子及完整 B1–B5 置信限 BLOCKED。 |
| 积分截面相对误差 S0、Primary | 6.196%、6.227% | \(\sqrt{5.644^2+2.55621^2}=6.19588\%\)，\(\sqrt{5.678^2+2.55621^2}=6.22687\%\)。计数下限 2.7717%→2.6972%。 | 归一化算术相容。矩阵生成和重复实验覆盖未复现。 |

权重不是未加权 MC 事件数。T5 nominal 对每几何的 EPOS π/K/中心 charm 三个分量等额用 \(w=L_{\rm geom}[{\rm fb}^{-1}]/10000\)，目标为每分量 \(10\,{\rm ab}^{-1}\) 等效生成曝光，样本内的样条是统计分区。对应三几何的 Run 3 名义曝光为 66.045139、199.841462、70.033105 \({\rm fb}^{-1}\)（四舍五入），合计 335.92。完整验证需有每文件生产等效曝光、漏 shard、权重谱及出入控制区域的同模式重放。用 T6 标称 335.92、剔 HV 后约 333.46 或六期 206.07 的数字时必须同时更新用于权重的有效几何曝光。 [optimize_freeze_t5.py:683](../AnalysisZipFramework/scripts/optimize_freeze_t5.py#L683) · [grid](stage216_timing_t5/s0_s1_s2_grid_scan.tsv) · [T6 报告](2026-11-20_stage217_timing-t6-2025-2026-closure-and-vetogm.md#L180)

一个 mc24 FLUKA `210010` file 的前 60,000 条进入独立 MC 控制 pilot。T5 scanner 的保留树有 1 个高电荷双层背景候选，\(d=(1.166,0.573)\) ns、\(Q_{\rm raw}=(872.2,825.4)\) pC，按 Primary 失败。该文件含报告程序原有保存条件，对用作完整背景曝光的有效分母需进一步追溯。零通过时，给这一个有界抽样的 Poisson 强度上限是 2.303 个预期检测事件（90%），无法直接转成 Run 3。2024 专用 cosmic `014587` 的 59 条 NTuple 先核对均无 colliding BCID，再采用严格 waveform status 和 MIP 电荷。三个配对均无有效样本，未得到时序宽度。它不能用来支持非碰撞尾约束。

对 T6 存档的开放 S0 计数和光度，独立拟合共同的 Poisson 速率，再用 \(\chi^2=\sum_i(N_i-\widehat{\lambda}L_i)^2/(\widehat{\lambda}L_i)\) 计算一致性。

| T6 开放 S0 队列及定义 | \(\sum L\)（fb⁻¹） | \(\sum N\) | \(\widehat\lambda\)（events/fb⁻¹） | \(\chi^2/{\rm dof}\)，\(p\) |
| --- | ---: | ---: | ---: | --- |
| 七时期活跃 run，T6 含 p0013 eff | 333.4594 | 1280 | 3.83855 | 154.069/6，\(1.07\times10^{-30}\) |
| 六时期清洁子集，统一 raw40 | 206.0745 | 939 | 4.55660 | 4.94946/5，0.4221 |
| 五时期清洁子集，T6 eff/red30 路径 | 176.3763 | 807 | 4.57544 | 4.27986/4，0.3695 |

从同一公开表中读取，七时期 \(d_0\) 控制区核心宽度范围为 0.61494–0.62990 ns（最大/最小差约 2.43%）。S0 在预定义清洁子集的产额率相容。带 CaloNu 和 p0013 的全组率显著不恒定，这个常数率压力测试不能将几何、滤选、活动光度与重建效应拆开。既无独立重拟合 core，也无以冻结 WP 验证的 Zone-B 背景稳定性。 [T6 period stability](stage217_timing_t6/period_stability_summary.tsv) · [统计入口](../AnalysisZipFramework/scripts/analyze_timing_t6.py#L532)

## 第五部分 · 本底与统计可靠性

### 控制区与数学约束

CR-Prompt 保持 SR 的下游要求，以 guard 定义的活动层 \(d\le1.5\) ns 开放。CR-Geom 使用 \(r_{\rm VN}<120\) mm 并改变径迹边缘/角度，Outer 放开 \(r_{\max}\) 或 \(r_{\rm IFT}\) 至 135 mm，HiTheta 选 25–55 mrad。EdgeVN 则在其他 nominal geometry 下取 \(120\le r_{\rm VN}<180\) mm。Beam1、Unpaired、Empty 是 非碰撞 trigger/BCID 对照。T5 bkg tree 还含确定性 prescale 的 CR prompt、单层、选定尾部等保存语义。可用的负尾闭包与 CR-Geom 的不同部分约束仪器分辨率和传递稳定性，假定支持域必须对应最终 WP。 [TimingBlindingGuard.h:83](../AnalysisZipFramework/include/TimingBlindingGuard.h#L83) · [t5_scanner.cxx:2406](../AnalysisZipFramework/t5_scanner.cxx#L2406) · [t5_scanner.cxx:2666](../AnalysisZipFramework/t5_scanner.cxx#L2666) · [T4 closure TSV](stage215_timing_t4/t4_abcd_closure_tests.tsv)

对 prompt/prompt、late/prompt、prompt/late、late/late 四格，\(N_A=N_BN_C/N_D\) 需要条件 odds ratio \(\kappa=(N_A N_D)/(N_B N_C)=1\)。split 拟合使用互斥通道集。物理共同偏移、共同锚点、条件筛选和混合事件可使 \(\kappa\ne1\)。简例两种时代各占 1/2，单层 rare tail 概率分别 \(10^{-2},10^{-5}\)，每时代内两层独立，混在一起 joint rate 为 \(5.000005\times10^{-5}\)，边缘乘积 \(2.5050025\times10^{-5}\)。时代再分至 r、Q 等并不能控制未观测拓扑。需在同一 \(|t_0|,n_{\rm used},w,Q\)、active-layer、饱和及运行条件下估 \(\kappa\)，且把底层尾部的零计数作为区间输入。使用低阶 Pearson、核心 \(\pm1\) ns 以及负镜像不能验证正尾的 factorization。

| 分量 | 冻结中心 / 误差（events） | 准确的估计定义和独立判断 |
| --- | ---: | --- |
| B1 随机双层尾 | 0.0270 / 0.0091 | CR split 边际双乘积，沿 period/r/Q、波形宽度切，转 common reference。在零格中误差可为零。需每格的 Poisson 区间及 \(\kappa\) 后验或 profile。当前 0.0091 只反映该传播式。 |
| B2 单层漏穿 | 0 / 0.0012 | 把 CR 1-hit delayed 残差除所有留存 CR 1-hit，再乘 SR prompt 1-hit 数。分母实际存储与报告可再追踪，信号污染及 \(w,t_0\) 的同队列对应需核验。零只意味着扣除后的中心。 |
| B3 关联反照/超量 | 0 / 10.778 | CR 52−58.2339−0.0213 截零，transfer 约 1.495，50% × 中心的显式 systematic 在此为 0。观察统计、MC、transfer 和 B2 的联合不确定度尚缺。固定扣除的 90% 条件上界 6.37 个事件。 |
| B4 擦边泄漏 | 0 / 0.0050 | \(25\times\max(0,N^D_{\rm WP,edge}-N^\nu_{\rm WP,edge})/N_{\rm edge,all}\)。T6 0/2502 给条件上界 0.0230，几何外推与运行死时需另带 nuisance。 |
| B5 偶然/束团 | 0 / 0 | Beam1 窗事件概率约 0.0029，乘非负的 data−GENIE Zone-A μ 残差，后者中心为 0。若真实驱动曝光等效多 100 个 muon，中心模型即给 0.29 个事件。宇宙、邻束和高占据造成的条件相关需独立约束。 |

总中心靠 B1 单项。其他分量与 B1 不全互斥。稀有入射 μ 光核/EM 簇射、双脉冲、饱和与 missing layer 的复合机制可同时分到多个分量，含特定 \(\phi\) 的出射材料不一定由 CR-Geom/EdgeVN 约束。若 MC 的参考曝光有有效权重 \(w_i\)，观察级方差至少需 \(\sum_iw_i^2\) 和聚类。未观测 rare tail 还需曝光映射及零事件 Poisson 上限。加权样本的 0 不能从 \(\sum_{\rm pass}w_i^2=0\) 推断强度上界。

### T4 → T5、工作点最优化和能谱

T4 的 3.0/3.0、\(Q<180,w<12\) 得 51.71±14.80，分量 18.14、0.001、27.05、1.29、5.23。进一步到 3.5/3.5 得 14.63±10.91，主要来自 B3 7.69 和 B5 5.09。纯单层 \(3.0,w<12\) 得 5.23±9.87。T5 WP 用 4.0/3.0、\(Q<180,w<16,d<18\)。阈值包含收紧和放宽，不能把 14.63→0.027 全归给阈值。重建/charge 源改变，T5 以 aggregate GENIE 去除 CR excess，\(B_5\) 用新的 Zone-A residual exposure 截到 0，\(B_4\) 改分母。B1 的 T4 explicit marginal GENIE subtraction 没有在 T5 的 B1 histogram calculation 延续。T4 的每格输入 shard、T5 交叉版本同队列收支表与可确认 2023 修复重跑的结果均缺，余下的 per-event 数值归因 **BLOCKED**。误差 10.91→10.778 仅减约 1.2%，与中心下降约 542 倍为不同结论。 [T4 统计](2026-11-19_stage215_timing-t4-blinded-background-estimation.md#L109) · [estimate_timing_bkg_abcd.py:1372](../AnalysisZipFramework/scripts/estimate_timing_bkg_abcd.py#L1372) · [optimize_freeze_t5.py:574](../AnalysisZipFramework/scripts/optimize_freeze_t5.py#L574)

T5 有 875 个候选行，在同一 MC 和控制样本冻结和估计表现。总体 proxy 曾包含 B_err、G4 RMS 和参考 2.5%，最终冻结优先按中心判断。对有有限统计且足够小的背景，局部涨落提供大量「零余量」候选，\(\widehat B\) 的 clipping 不能提供错误率控制。建议的配对目标是在 holdout 上固定 S1/S2，给 \(\Delta S\)、\(B\)、\({\rm Var}(\Delta S)\)、期望截面精度或纯度阈值的联合分布。把背景 90% 限制在 \(0.50\) 个事件是可检验的 T5 冻结原目标的保守替代。以当前条件 B3 上界尚差约 12.7 倍。当前证据**不支持接近零已确立的本底**。

F7 报告的 Zone-B S0-trained mean bias +11.97%、tail50 13.41%，S1 retrained no-VN 的比较和替代模型结果只能作为 MC conditional evidence。F7 特征在 scanner 逐个来自重建或缺失标记，目标是真 \(\log E_\nu\)。VetoNu 是选择的一部分，S0 训练的电荷相关和稀缺拓扑拟合可能外推失败。消融与 S1 重训均需要同父事件独立测试、feature lineage、完整 missingness masks、F7 checkpoint 和替代模型的 β/位置/能量 bin 分层。只用 global median/mean 不能评估响应。30 箱中的 reco \(y_\mu\) 是交会点 LOS 估计的 rapidity，\(q/p'\) 是 signed momentum proxy，和真 \(E_\nu\) 的谱需要单独迁移矩阵。表中 \(M_{kk}=Y_{kk}/\sum_iY_{ik}\) 是真箱归一的对角回收率，reco purity 要用 \(Y_{kk}/\sum_jY_{kj}\) 并含背景贡献。均值 70.89→70.74% 不能单独评价 resolution 和误差放大。对完整统计设计可参考 profile likelihood 的渐近适用条件，并用低统计多箱 toys 验证覆盖。 [F7 复现入口](../AnalysisZipFramework/scripts/optimize_freeze_t5.py#L1787) · [30-bin response](../AnalysisZipFramework/scripts/optimize_freeze_t5.py#L1370) · [Cowan et al.](https://arxiv.org/abs/1007.1727)

存档 30 箱报告的最低效率为 12.296%→12.697%，最小对角回收为 49.134%→48.934%，最大单箱相对总误差 52.277%→51.586%。从 reco 箱相加分别得 1301.734 和 1374.615 个事件，与冻结值舍入相容。少量箱的误差改善和整体 \(+0.031\) 个百分点并存。以这些汇总量无法检查非对角迁移、near-null modes、正则化偏差或联合覆盖。Cowan 渐近近似需在各箱有效计数和边界下验证。 [30 箱明细](stage216_timing_t5/unfolding_30bin_comparison.tsv)

## 第六部分 · 盲法与解盲就绪度

下表是本次审计提出的可核验门槛。阈值属于审计判断，由合作组预注册后才成为签批要求。本次未对任何 SR-ZoneB 碰撞输入执行验证。

| 门禁 | PASS 标准 | 当前裁决 |
| --- | --- | --- |
| 时序校准 | 各 era 独立 holdout，位置、电荷、拓扑分层。参考独立的 core 均值在 0.05 ns 内、pull 68% 宽度 [0.9,1.1] 且正尾在本底预算内闭合。说明删失和 IOV。 | FAIL · 自校准、缺失 run、释放尾部未受控。 |
| 探测器条件 | 入选 run 及 event IOV 100% 与 GRL、HV、reco tag、物理 geometry 对应。升级前后独立 survey、LOS 和 PS2/3 处理闭合。 | FAIL · p0013 及批准曝光的口径有分歧。 |
| 缩减电荷 | 端到端同 RAW/NT 事件 64 bit 键和匹配原因完备，已知脉冲及边界分类与主链、扫描链逐事件一致。 | FAIL · 状态语义和零电荷修正尚未传给 T5。 |
| MC/data | 已批准开放的 prompt 和正交簇射样本，以 charge、width、hit multiplicity/phase 对照。核心宽度 5% 内，稀有尾的不确定度足以支撑工作点目标。升级模拟或带数据约束的单列分析。 | FAIL · 没有匹配的 mc25/26 样本和 rare-tail 稳健性。 |
| 本底闭包 | 与优化独立的开放 CR，联合似然给 B1–B5 估计/界，报告各组件及总背景 90% 上限并满足预注册目标。 | FAIL · 0.027 只是一组中心估计，边界似然和跨拓扑闭包缺失。 |
| 工作点稳定性 | 编译版本、run 账本和 YAML 可签名。留出 run/geometry 维持预期效应且通过统一背景误差目标。Phase 1 预期由同一抽样及曝光重算。 | FAIL · 5.60% 和 34% 计划冲突，T6 响应未回传。 |
| 系统不确定性 | 发布正定性与响应识别诊断，所有 nuisance 有物理来源、协方差及覆盖，包括 shared parent toys 和明确目标函数。 | FAIL · 完整不可复算，0.026% 只为已选扰动下的投影。 |
| 软件再现性 | 干净同 SHA 构建，显式源 YAML/calib/GRL、数据 manifest、最小沙箱产物及验证日志。MC 与合成状态行为可重放。 | FAIL · MC pilot 可重放，冻结拟合用的数据 shards、模型和协方差尚缺。 |
| 盲法完整性 | 统一正交 guard 作用在任何输出及 cache 前，所有 masked synthetic fixtures 从直方图、逐件账本和计数等获批准接口消失，静态及运行验证通过，既有产物由数据保管方管理。 | FAIL · AUDIT-001。 |

T5 提及 \((1.5,4]\) ns 和高电荷作为缓冲区。这个示例含 Primary 单层区间 \(3<d<4\) ns，也与 SR-ZoneB 的盲法边界相交。此检验为 **BLOCKED BY BLINDING**。须经合作组批准并由数据保管方定义严格正交的放行范围。任何直接与真实 SR-ZoneB 时间、波形或最终产额比较，以及事后 checks of access to event content，均保持 **BLOCKED BY BLINDING**。记录中没有把被遮蔽的计数置为观测零。

## 第七部分 · 优先补救计划

| 优先级与问题 | 相关代码与所需输入 | 最小可证伪试验、诊断和定量验收 | 通过后可支持的主张 |
| --- | --- | --- | --- |
| 必须 1 · 盲法动作边界 | `Analyis.cxx`、`TimingBlindingGuard.h`、cuts、waveform timing/aux 工具、合成 MC / mock DATA | 在唯一 guard 下测试各 action。为矛盾 phase、无效 fit、charge 回退、p0013、窄窗和数据类型放入合成事件。所有受保护的持久化产物与相应空输入逐项零差，逐入口同时核对日志和 histogram。 | 分阶段流程的输入/输出具备证明过的盲法覆盖。 |
| 必须 2 · 冻结正尾 B1–B5 | `t4_bkg_scanner`、`t5_scanner`、两个 Python estimator，重建后的开放 CR-Geom/Halo/Edge/NonColl 与替代 flux | 正交 split reference、post-fit common、宽度反转、带饱和高占据和 run 留出。固定同 selection，报告 \(n_A,n_B,n_C,n_D,\kappa\)、按物理原因分量、joint profile 和校准期异质性。若声称 near-zero，90% 上限 <0.50 events，并在 toys 中达到声明覆盖。 | 低本底在批准目标下可防御。 |
| 必须 3 · charge、counter 与 PS epoch | `raw_reduced_charge_dumper.cxx`、`calypso_port`、`Analyis.cxx`、T5/T6 scanner，正常波形、饱和、故障或缺失开放 MU 控制 | 一组最小双脉冲和 RAW counter 重置、重复/缺片 fixtures，再对 2023、2024 CaloNu、2025 p0013/p0014、2026 分段回放。确保已知脉冲积分与独立 2 ns 数值和在阈值附近 <1 pC、分类逐事件零差。分报告 header match、charge validity、run/exposure。 | 跨版本的 veto 和有效曝光具物理含义。 |
| 必须 4 · 下游参考及升级响应 | `TimingCalibration.cxx`、pass1/2、detector survey 和 COOL IOV、两组互斥的 reference，官方升级 MC 或分年处理 | 各期配对 A/B，固定 cohort 上比 core/pull、整周期误配和 \(d>3,4\) 的尾。单独量化 v2sat/nomuon。用独立站点跟踪 ≤0.05 ns core shift，正尾上限应满足任务 2 的分项总预算。协方差非对角项入模型。 | 明确哪一版时间校准和哪段曝光可用于信号预测。 |
| 必须 5 · 冻结及物理测量 | `optimize_freeze_t5.py`、工作点 YAML、GENIE parent 键与 nominal/alternates、盲态 control likelihood | 固定目标及 WP，使用同父事件配对 bootstrap 和充分统计的各 era/能量/位置/多重性，包括新几何。公开 30×30 响应和 profile covariance，检查数值对称误差 <\(10^{-10}\)（相对），条件数、有效秩、95% interval 覆盖在模拟统计误差内。Phase 1 生成同队列的预测区间。 | 积分及有充分支持的微分测量可签批。 |
| 可选，若引用为物理结果则必须 · S3、F7 和祖先机理 | 同 script，生产跨运行 parent split、feature schema、HITS ancestry，holdout detector epoch | 同延迟支持域重训 S3，给固定效率背景上限和相对 analytic WP 增量。F7 分箱独立校准、覆盖和模型 OOD 试验。MC truth 用真实 transport links 对照 inferred categories。 | 分类和能量信息的额外内容，以及可陈述的粒子组成。 |

### 对抗性测试清单

| 场景 | 本次执行结果 |
| --- | --- |
| 1 虚假后向时序 | VERIFIED，合成共偏 reference 通过 \(\chi^2\) 和 \(t_0\) 门并产生 +4.98 ns。真实概率未测。 |
| 2 虚假零电荷 | VERIFIED，+80 pC 真实积分被旧 PS 窗截为 0。历史实际事件未重放。 |
| 3 本底尾低估 | VERIFIED，相关稀尾、分量重复及跨拓扑抵消可通过核心闭包，运行频率未测。 |
| 4 共享校准陷阱 | SUPPORTED，代码共享输入。独立岁段留出和板级偏移实验尚缺。 |
| 5 MC/data 失配 | SUPPORTED，MC 与 data 的输入时钟和 smearing 路径有明确差异。 |
| 6 升级错配 | VERIFIED，p0013 选择和 T6 掩码分叉。真实 Run 3 影响仍 BLOCKED。 |
| 7 选择诱导偏差 | VERIFIED，在名义和替代 EPOS K 小样本出现强深度依赖。谱形影响未测。 |
| 8 乐观 ML | VERIFIED，支持域差异和评估权重失配，实际泛化未测。 |
| 9 系统组合 | VERIFIED，公式遗漏 nuisance 及相关性，完整矩阵与多箱覆盖未测。 |
| 10 测试有效但核心解释不确立 | VERIFIED，反照和相干偏差均可符合现有 gates。三份期望 MC 肯定了物理可行性，留出的真实背景正尾仍缺可用上限。 |

## 第八部分 · 最终科学评估

Timing 原理有真实的飞行时间杠杆。对钨靶里与下游轨迹关联的延迟能量沉积，可在现有芯部时序分辨率下构成物理可解释的信号接受度增量。已有独立 MC 事件级结果表明，冻结代码可以恢复一部分原本由缩减电荷否决的真实 GENIE 事件，且明显依赖顶点深度。

同样的残差能由前向 μ 反照和相干电子学误差产生。测试确认终端选择锁没有覆盖所有主程序输出。这是盲法的独立阻塞。冻结背景估计的联合拓扑和稀疏样本处理存在科学错误，不能用其中心值支持恢复样本的纯度。现有证据没有排除现实本底下的正净增益。它也不足以证明全 Run 3 仍有 5.60% 的净增益，更无法支持 34% 的 Phase 1 验收。

目前可测的潜在收益主要是特定相空间的效率和计数精度。报告自身的全截面预测误差从 6.196% 升至 6.227%，能谱信息或 30 箱精度的改进尚未确立。签批条件是封闭主入口盲法、确定可签名的版本和曝光、用统一状态/电荷和升级响应重算、在独立正尾控制区给出联合本底上限，并用同一冻结点的配对不确定度验证物理效益。**当前裁决为暂缓申请分阶段解盲。**


## 附录 · 可重放证据与资源

在仓库根目录运行，使用 LCG_109 的 ROOT 及工作区的现成 `build/analysis`、`build/t5_scanner`。传入显式源 YAML、calibration JSON 和 GRL，避免依赖 CMake 复制品。源 JSON 版本由 Git 核对，offset/TOF 属 `b8e6d4c`，MC calib 属 `536104a`。T6 的版本差异涉及 manifest 和 C++ 默认掩码。T5 的表及摘要在 `2883a3a..HEAD` 间没有更新。主程序与 scanner 的比较复用已有可执行文件。未找到其编译时嵌入的 source SHA，因此这部分验证指向「当前工作区可执行文件和显式 HEAD 配置的行为」。合成时序探针直接编译 HEAD 内的 `TimingCalibration.cxx`。

### 数据与命令

每个 MC 目录只选择明确的 `00000-00009` PHYS 文件。全部路径来自 `file_config_run3.yaml`，可核对附录命令中的 MC 根目录与 basename。原始可重放脚本与聚合日志在 `/tmp/faser-timing-audit.6aQRqMHw`，节点临时产物约 55 MiB。环境启动后分别使用下列参数。这里的 `mc_only_before_vetonu.yaml` **只用于明确标为 MC 的三个输入和以下命令**。

~~~bash
repo="$PWD"
audit=$(mktemp -d /tmp/faser-timing-review.XXXXXXXX)
cfg="$repo/AnalysisZipFramework/config"
mc_base=/eos/experiment/fasernu-data0/faser/sim/mc24/genie

for run in 200091 200094 200164; do
    tag=s0014
    [[ $run == 200164 ]] && tag=master_dev
    label=${run:3}
    mkdir "$audit/mc$label"
    files=("$mc_base/$run/bck/$tag/"*"-${run}-00000-00009-${tag}-PHYS.root")
    [[ ${#files[@]} == 1 && -f "${files[0]}" ]] || exit 1
    ln -s "${files[0]}" "$audit/mc$label/input.root"
done

python3 - "$cfg/cuts_timing.yaml" "$audit/mc_only_before_vetonu.yaml" <<'PY'
from pathlib import Path
import sys
import yaml

config = yaml.safe_load(Path(sys.argv[1]).read_text())
del config['Cuts']['VetoNu S1 ZoneA or Timing Rescue']
Path(sys.argv[2]).write_text(yaml.safe_dump(config, sort_keys=False))
PY

source "$repo/AnalysisZipFramework/setup.sh"
cd "$audit" || exit 1

for label in 091 094 164; do
    for mode in pre timing timing_strict timing_s2; do
        cuts="$cfg/cuts_$mode.yaml"
        [[ $mode == pre ]] && cuts="$audit/mc_only_before_vetonu.yaml"
        /usr/bin/time -f '%e s %M KiB' \
            "$repo/build/analysis" --isMC --input-dir "$audit/mc$label" \
            --timing-calib "$cfg/timing_calib" \
            --definitions-config "$cfg/definitions_timing.yaml" \
            --cuts-config "$cuts" --output-config "$cfg/output_columns.yaml" \
            --grl-config "$cfg/grl_config_run3_full.yaml" -j 1 \
            -o "$audit/${label}_${mode}.root"
    done
    /usr/bin/time -f '%e s %M KiB' \
        "$repo/build/t5_scanner" --mode genie \
        --input-files "$(readlink -f "$audit/mc$label/input.root")" \
        --timing-calib "$cfg/timing_calib" \
        --threads 1 --output "$audit/${label}_scanner.root"
done
~~~

报告运行中 200094 仅对 Primary 及 pre 调用主程序，Strict/S2 用 pre 的 flag 比较。200091/200164 三个 cut 均实际调用。主程序墙钟 10.09–10.99 s/file，峰值 761,856–778,724 KiB（一个 worker），已核对 RDataFrame 事件循环计数为 1。T5 scanner 3.61–3.89 s/file，峰值 639,092–653,464 KiB。额外对 200164 用 `-j 4` 重放相同输入和主点，339 行按 eventID 排序后，`n_down_used,t0_down,sigma_t0_down,VetoNu{0,1}_dt,passed_S{0,1,2}` 与 `-j 1` 的数值精确一致（NaN 等价）。四 worker 墙钟 10.67 s、峰值 812,756 KiB；单文件固定初始化开销占优，不能作为 production scaling 推断。F7 父键检查 4.91 s、479,532 KiB，FLUKA pilot 4.34 s、627,780 KiB。无批作业提交。

FLUKA 的具体文件为 `/eos/experiment/faser/sim/mc24/fluka/210010/bck/s0013-r0019/FaserMC-MC24_Fluka_2023_exp001_z448p6_d31p4_zsim3p99-210010-00000-00007-s0013-s0012-PHYS.root`，以同一 scanner 使用 `--mode fluka --max-events 60000 --threads 1`。专用 cosmic 路径为 `/eos/experiment/faser/phys/2024_cos/r0022-r0023/014587/Faser-Physics-014587-00000-00006-r0022-r0023-PHYS.root`。进入 waveform 分支前检查该文件 59 条输入的 `distanceToCollidingBCID`，全部为非碰撞。所选三种对道要求双方为有限正 localtime，status 去除 512 后为 0，VN/Veto 原始电荷 >40 pC，PS >4 pC。该 pilot 没有足够统计量。

### 独立检查代码与最小反例

原始 pilot 文件可直接点击，从仓库根运行 `python3 <script>`。脚本读入的是前述 MC 产物、已公布汇总、合成对象或已确认非碰撞的 cosmic。保存新版重放结果到其他 scratch 位置时，须将脚本中报告的绝对 scratch 路径改成新路径。 [MC 分类、拟合和统计](/tmp/faser-timing-audit.6aQRqMHw/qacheck.py) · [scanner/analysis 对照](/tmp/faser-timing-audit.6aQRqMHw/scannercheck.py) · [F7 MC 亲本校验](/tmp/faser-timing-audit.6aQRqMHw/f7splitcheck.py) · [专用 cosmic](/tmp/faser-timing-audit.6aQRqMHw/cosmiccheck.py) · [合成 ROOT 输出](/tmp/faser-timing-audit.6aQRqMHw/blind_fixture.py) · [C++ 盲法和时序探针](/tmp/faser-timing-audit.6aQRqMHw/probe.cpp)

最小 C++ 编译命令如下，使用仓库 include 和编译时 JSON headers。输出包含 guard、mask、三种 reference 和五个 run 的注入回放。已实测探针运行 0.05 s、7392 KiB。

~~~bash
g++ -O2 -std=c++17 -IAnalysisZipFramework/include \
    /tmp/faser-timing-audit.6aQRqMHw/probe.cpp \
    AnalysisZipFramework/source/TimingCalibration.cxx \
    -o /tmp/faser-timing-audit.6aQRqMHw/probe
/tmp/faser-timing-audit.6aQRqMHw/probe AnalysisZipFramework/config/timing_calib
~~~

以下片段可独立复现 B3、B4、共同正尾的反例、18 ns 切片错误和历史积分窗反例。`chi2.ppf` 是 \(\chi^2\) 分布分位数，2 是 Poisson-Garwood 的缩放。输入数值以备查 TSV 的列为准，测试无任何事件数据入口。

~~~python
from math import hypot, log, sqrt

import numpy as np
from scipy.stats import chi2, poisson

n_cr = 52
mu_cr_neutrino = 58.2339
b1_control = 0.0213
transfer = 10.778 / sqrt(n_cr)
for cl in (0.90, 0.95):
    poisson_upper = 0.5 * chi2.ppf(cl, 2 * (n_cr + 1))
    b3_upper = transfer * max(0, poisson_upper - mu_cr_neutrino - b1_control)
    print(cl, b3_upper)
print(poisson.cdf(52, mu_cr_neutrino + b1_control))
print(-log(0.1) * 25 / 2502)
print(hypot(10.778, sqrt(0.0091**2 + 0.0012**2 + 0.0050**2)))

rare = 1e-6
cross_cov = rare * (1 - rare) * 5**2
print(cross_cov / (0.6**2 + cross_cov))
edges = [10, 12, 16, 22]
assert np.searchsorted(edges, 21, side='right') - 1 < np.searchsorted(edges, 18)

t = np.arange(324) * 2
pulse = np.where((t >= 166) & (t <= 174), 400.0, 0.0)
for reference in (160.0, 160.0 - 40.295):
    window = (t >= 124) & (t <= 324) & (t < reference + 35)
    print(0.04 * pulse[window].sum())
~~~

官方几何可独立从具名只读 SQLite 数据库选取顶层变换和板参数。以下 SQL 将给出 Preshower 位置表。把三个 `PRESHOWERTOPLEVEL` 表名词干及 `CHILDNODE` 换为上述明确的 VetoNu、Veto、Trigger、Muon 或 emulsion 表，即可做同样核对。

~~~sql
SELECT tc.ROOTTAG, d.LABEL, d.POSX, d.POSY, d.POSZ, d.ROTZ
FROM PRESHOWERTOPLEVEL_DATA AS d
JOIN PRESHOWERTOPLEVEL_DATA2TAG AS k USING (PRESHOWERTOPLEVEL_DATA_ID)
JOIN HVS_TAGCACHE AS tc ON k.PRESHOWERTOPLEVEL_TAG_ID = tc.CHILDTAGID
WHERE tc.CHILDNODE = 'PreshowerTopLevel'
  AND tc.ROOTTAG IN ('FASERNU-03','FASERNU-04','FASERNU-CALONU','FASERNU-05')
ORDER BY tc.ROOTTAG, d.PRESHOWERTOPLEVEL_DATA_ID
~~~

