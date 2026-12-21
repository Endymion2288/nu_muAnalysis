# Stage 231 阶段报告：零 `reduced_charge` 全独立 `4ST-KF + GeoRotation` 与 Reconstructed Timing $\nu_\mu$ 截面完整分析框架及 Wave-1 全量产验证

- **日期**：2026-12-21
- **阶段编号**：Stage 231
- **核心架构**：独立无偏 `Schema 23101`（`4r16 + 3r16 + Orig_3ST + 5×5 Cov + 16-PMT Timing + Truth`）+ 零 `reduced_charge`（`NoRedQ`）+ 互斥 `2+1` 混合展开方案 `C2`（`Cat-A: 4ST-Clean` $\oplus$ `Cat-B1: 3ST-ShowerFallback` $\oplus$ `Cat-B2: 3ST-PbSideband`）
- **核心锁定量与合规性**：
  - **零 `reduced_charge` 硬锁**：全流程 16 个源码文件、13 个 Wave-1 EOS ROOT 库（`22,627,583` 行）、6 个 64B 对齐二进制 SoA 及全部 39 个下游分析产物（`calib_disc` 12 个 + `bkg_xsec` 27 个）中 `zero_forbidden_charge_verified = true`（`0` 处 `reduced_charge` / 原始波形侧车依赖，`VetoNu0/1_width` 硬隔离）。
  - **零 `3ST` 预选偏差**：完全脱离旧 `Run3PhysicsVault`（`V3..V7`）与 Stage 226 `s226_soa_*.bin`，在单次 Athena 内存通道中对全量无偏样本联合提取 `4r16 + 3r16 + Timing + Truth`。
  - **严格 `2025–2026` 盲化合宪性**：`NoRedQBlindingGuard-v3.0` 五层 fail-closed 盲化在定位器、HTCondor Worker 内存、SoA 构建器及 Module 2/3 分析引擎全程生效；全部 24 个 Stage 231 JSON 文件（20 个提交态研究 JSON + 2 个 SoA/BCID 缓存 JSON + 2 个 Wave-1 定位汇总 JSON）经逐项扫描确认 **`blinding_leaked_data_2526 == 0`**，且 9/9 个含 Era-A 字段的 JSON 均满足 **`data_2526_sr_rows == 0`**（`2025–2026` 信号区严格未解盲、未测量）；仅在参数冻结后对已发表解盲的 `2022–2024` Era-A（`186.175 fb^-1`，`run <= 17230, run != 8248`）执行一次性闭合检验。

---

## 1. 阶段目标

Stage 221–230 分别验证了全 Run-3 精确 Timing 标定与 `NoRedQ` 计时选择（Stage 221–224）、多分类矩形展开与 `Vault-28` MDN（Stage 225–226）、九类背景统一估计与 `3D` Halbach 磁轭场 `v2_ext260`（Stage 227–230），以及小规模 `4ST-KF + GeoRotation`（`4r16`）先导验证（Stage 226 WP4、Stage 230 205 例真实数据重追踪）。然而，上述两条主线此前彼此割裂：历史主样本 `Run3PhysicsVault` 深度绑定 Master-3ST 预选与 `reduced_charge` 路由，而历史 4ST 先导样本规模有限且在后处理中因内连接（inner-join）3ST 库引入了严重选择偏差。

Stage 231 确立了以下五大物理与工程目标：

1. **系统审计 Stage 221–230 并彻底根除历史偏差**：代码级、磁盘级核查 `Run3PhysicsVault`、`s226_soa_*.bin`、Timing 标定表、FLUKA `x50` 键碰撞、随机触发位与 `2025` xAOD 缺失问题，清晰界定“直接复用资产”与“必须从零无偏重建资产”。
2. **构建全独立、无偏、零 `reduced_charge` 的 `4ST + 3ST + Timing + Truth` Run-3 数据基础**：开发单通道 Athena 联合重建与 `135×–200×` 比特级加速管线（`Design A1 + C + D`），在零 EOS xAOD 持久化（`zero_xaods_on_eos = true`）约束下完成 Wave 0 门禁与 Wave 1 全量（13 个持久化 ROOT 库 + 2 份 `19.67B` 事件无偏定位账本，总计 `22,627,583` 行）生产与 `O(1)`-RAM 流式 SoA 构建。
3. **验证既有 Timing 标定在 `4r16` 坐标下的闭合，并完成三方案正面无偏对比与双向迁移物理剖析**：量化 `A0 (Orig-3ST)`、`A1 (Rot-3ST)`、`B (Pure 4ST)` 与 `C1..C4 (Hybrid-43ST)` 在统一无偏分母上的 `M1..M8` 指标、8 类真值 $5\times 4$ 双向迁移矩阵 $\mathbf{T}_{3\leftrightarrow 4}$ 及 `2022–2024` 解盲 7 态迁移。
4. **建立零 `reduced_charge` 的 `4ST` 径迹一致性 + Timing 联合判别框架**：通过 `Gate-2` 5D 光学匹配域偏移审计隔离失配特征，对比白盒数据控制区 `GA2M LLR` 与单调 `ABCDisCo` 网络，并重训含 Station-0 特征的 `Vault-28+St0` 3-Normal MDN。
5. **完成九类背景统一估计、五轴联合重优化、30/35-bin 截面不确定度与 `SAFE-OPEN` 六门限裁决**：在严格 IEEE-754 FP64 GPU/CPU 引擎中实现 `100%` KKT 玩具收敛、6/6 模型外伪数据闭合、Wiener-SVD `A_C` 交叉检验、盲区 `VR1/VR2` 闭合及一次性 `2022–2024` Era-A 闭合，并经全量 16 文件独立 `Gemini Neon (XHigh)` 逐行只读审计后规范提交。

---

## 2. Stage 221–230 系统审计与偏差排查

在正式编码前，团队对 Stage 221–230 全部源码、配置、EOS 磁盘文件与 CVMFS 条件库执行了代码级只读审计，识别出 **7 项决定 Stage 231 架构的硬核偏差与工程陷阱**：

| 编号 | 审计发现（代码/磁盘实证） | 证据位置 | Stage 231 根治措施 |
|---|---|---|---|
| **A1** | **`Run3PhysicsVault`（`29.33 GiB`）存在致命 3ST 预选偏差且缺失全部 4ST/Station-0 分支**：`UnifiedEngineCore.cxx:1538` 强制剔除全部 `longTracks <= 0` 事件（实测 `vault_v7_genie_mc` 中 `0 / 4,435,246` 行为 `long_tracks <= 0`）；`ConsumerVaultAndS0.cxx:599-660` 永久丢弃未过 Master-3ST 运动学与 `passDownScintT456`（导致 `2025/p0013` 损失 `16.2%`）的 Data 事件，且依赖 Aux `reduced_charge < 30 pC` 进行 `V3/V4` 降采样路由。 | `UnifiedEngineCore.cxx:1401,1538`；`ConsumerVaultAndS0.cxx:599-660`；`PhysicsVaultSchema.h` | **严禁事件级内连接 `Run3PhysicsVault` 或 `s226_soa_*.bin`**；仅复用其与径迹无关的 `config/timing_calib/*.json` 及重算后的无偏账本。 |
| **A2** | **Stage 226 WP4 4ST 先导分析存在复合 3ST 偏差且已清理**：`s226_4st_pilot_analyzer.py:424-685` 将 4ST 先导内连接至 3ST 过滤后的 `s226_soa`，导致 **`32.8%` GENIE（`16,194 / 49,368`）与 `38.1%` FLUKA（`860 / 2,257`）未匹配**（含 `250` 例纯 `4ST-only` 径迹），且旧先导 ROOT 已在 S226 清理时删除。 | `s226_vault_extractor.cxx:1343-1375`；`s226_4st_pilot_analyzer.py:424-685` | 单次 Athena 通道内同时输出 `4r16`、`3r16`、`Orig_3ST`、16-PMT 原始 Timing 与 Truth，按 `(t4_valid \|\| t3_valid \|\| orig_valid)` 并集保留，在过滤前记录 `100.0%` 真值分母。 |
| **A3** | **`Track_InStation0` 为布尔 `{0,1}`，非命中层数；`NtupleDumperAlg` 为 `THistSvc` 单例且动量单位为 MeV**：`NtupleDumperAlg.cxx:224,781` 硬编码 `/HIST2/tree`，`Track_p0..pz1` 为 MeV，外推失败哨兵为 `999999.0`。 | `NtupleDumperAlg.cxx:224,781,1745-2150`；`MergeTracksConfig.py:21` | 用 `(Track_hitSet >> 18) & 0x3F` 精确解码 `n_hits_st0 (0..6)` 与 `n_planes_st0 (0..3)`；显式命名 `MergeTrackAlg_4ST`/`3ST` + 单例 `NtupleDumperAlg` + `S231PairedTrackAndCovAlg` 内存提取 `5×5` 协方差并强制 `MeV -> GeV`、`abs >= 1e5 -> NaN`。 |
| **A4** | **FLUKA `x50` `eventID` 重复碰撞陷阱**：`FlukaReaderAlg.py:362` 将同一初级质子 ID 赋给多条次级 $\mu$（Stage 227 实测 `30,099+` 碰撞），按 `(run, eventID)` 连接会静默错配。 | `FlukaReaderAlg.py:362`；`audit_227_230.md §4.4` | 单通道内 `4r16/3r16/Timing/Truth` 严格同事件锁步；分配全局唯一 `uid64 = (dataset_id << 44) \| (file_seq << 26) \| entry_idx`，2 折 OOF CV 严格采用 `uid64 & 1`。 |
| **A5** | **随机触发位修正（`TAP == 16`，而非 `inputBits & 16`）**：源码与实测证实 `inputBits & 0x10` 为物理触发线（`0x8\|0x10\|0x20\|0x40`），真正无偏随机触发为 **`TAP == 16`**（`triggerData->tap() == 16`）；同时 `2025` 存在 `106,470,636` 例 `distanceToCollidingBCID == -3564` 异常哨兵。 | `NtupleDumperAlg.cxx:936,982,990`；`UnifiedEngineCore.cxx:878`；`s231_locator_wave1c_loc_data2526_summary.json` | 全 Run-3 无偏定位器用 `TAP == 16` 实测 `B_cosmic`/`B_beamgas_noncoll` 真实 BCID 活时间比，并硬剔除 `\|dist_coll\| >= 3564`。 |
| **A6** | **CVMFS `ALLP200.db` `[18760, 19635)` IOV 缺口与 `2025` xAOD 缺失**：`rec/2025/p0013` 有 `0/231` GRL xAOD、`p0014` 仅 `9/231`，而 `DBRelease/current/sqlite200/ALLP200.db` 的 `/WAVE/DAQ/Range` 在 `run ∈ [18760, 19635)` 存在 IOV 缺口导致 `RawWaveformDecoderTool` 抛 `map::at` 异常。 | `submit_s231_condor.py:145-147`；`audit_227_230.md §4.3` | `data_raw25` 直读字节流强制 `RAW25_MIN_WAVE_RANGE_RUN = 19635`；用 Wave-0 双 `p0014` run 验证 `RAW <-> xAOD` 零损等价，并在 Wave-1 运行 `20` 路 `raw/2025` 盲化控制区全量重追踪（`247,053` 行）。 |
| **A7** | **无损 Pre-CKF 集群门限修正（`nS1>=1 && nS2>=1 && nS3>=1 && sum>=6`）**：初始 `nS>=2` 方案会损失部分 1+2+3 或 1+3+2 集群组合；改为 `nS1>=1 && nS2>=1 && nS3>=1 && (nS1+nS2+nS3)>=6` 经 Wave-0 实测达到严格 **`0.000%` 径迹损失**。 | `s231_athena_dual_reco.py:1400-1450`；Wave-0 Gate B3 实测 | 应用于全部 `mc_rdo` 与 `data_raw25` 作业（MC 在门限前先记录 `100%` 真值分母）。 |

### 可直接复用资产 vs 必须重建资产汇总

- **直接复用（零 `reduced_charge` 物理依赖，已通过代码核验）**：
  1. 既有 Athena/Calypso 预编译栈：`Athena,24.0.41` + `feat_georotation_tracking_mr/run` + Stage 16B 5 包叠加层 `exp_stage16_kf_merge_fix/run`（`4r16`，`FaserFieldTable_v2.root`）；
  2. 全 Run-3 Timing 标定表：`AnalysisZipFramework/config/timing_calib/{ref_offsets_run3,tof_maps_run3,mc_timing_calib,run3_timing_manifest}.json` + `TimingCalibration.{h,cxx}`（物理标定仅用 `raw_charge` 与时间/坐标，零 `reduced_charge`）；
  3. Stage 223 最优 2D 反散射 TOF 参数 `optimal_bs_tof_params.json`（`F_dual_D2fixed_E2`: $\alpha_x=0.44, \alpha_y=0.35, \mathbf{r}_W=(+10,-21)\ \mathrm{mm}$）、Stage 222 严格 FP64 `TimingBkgLikelihoodCore.hpp` 及 Stage 226 `era_b_p0013_mc_scale = 0.94676 ± 3.54%`、`0.928 × raw_charge` PS 修复常量。
- **从零无偏重建**：
  1. 独立 `Schema 23101` 全量 `4ST+3ST+Orig3ST+5×5Cov+Timing+Truth` EOS 持久化库（`ntuples/s231_noredq_43st_vault_v1/`）与 64B 对齐 SoA 缓存；
  2. `NoRedQBlindingGuard-v3.0`（在 `{4ST, Rot-3ST, Orig-3ST}` 三视图并集上对 `run > 17230` 执行 fail-closed 盲化）；
  3. 重训的 `Vault-28+St0` MDN、零 `reduced_charge` 判别器、互斥 `2+1` 九类背景引擎与 30/35-bin 截面展开/KKT 玩具/Wiener-SVD 框架。

---

## 3. 独立 `4ST+3ST+Timing+Truth` 数据基础与 `135×–200×` 比特级加速生产

### 3.1 单通道 Athena 联合重建与 Wave 0 Gate B3 零偏差验证

[s231_athena_dual_reco.py](../AnalysisZipFramework/scripts/s231_athena_dual_reco.py) 在**单次 Athena `acc.run()` 内存通道**内（`Output.doWritexAOD = False`，零 EOS xAOD 写入）统一支持 `mc_rdo`、`data_xaod`、`data_raw25`、`mfis_gen`、`calonu_nh_gen` 五种模式，同时运行 `MergeTrackAlg_4ST`（`S231_CKFTrackCollectionMerge`）、`MergeTrackAlg_3ST`（`S231_CKFTrackCollectionMergeWithoutIFT`）、保留原生 `Orig_3ST`（`CKFTrackCollectionBackwardWithoutIFT`），并通过 `S231PairedTrackAndCovAlg` 内存提取站点 `S0/S1` 的 `5×5` 协方差（15 浮点上三角 + 局域坐标基）。

Wave 0 共执行 `16` 个 Canary 作业（`wave0/mc` `5` 作业、`wave0/data2224` `4` 作业、`wave0/data2526` `7` 作业），**Gate B3 实盘验证全部通过**：
- **Pre-CKF 门限无损与 `raw/2025` 比特级等价**（直接读取 `w0_p25_raw_gated.root` vs `w0_p25_raw_ungated.root`，runs `19878, 20012`）：
  - `w0_p25_raw_gated` (`222` 行) 与 `w0_p25_raw_ungated` (`222` 行) 达成 **`222 / 222` 精确逐事件重合**；
  - `t4` 有效配对 `210` 对：**`max|Δt4_pz0| = 0.000000000 GeV`**；`t3` 有效配对 `222` 对：**`max|Δt3_pz0| = 0.000000000 GeV`**（严格 `0.0` 无损）；
  - 与官方 `w0_p25_rec.root`（`236` 行，`222` 重合，`210` `t4` 配对）对比：`max|Δt4_pz0| = 0.124115 GeV`（预期原始字节流重聚类微差）；
- **`2025–2026` 盲化实测**：`wave0/data2526` 主动拦截 `9` 例盲化 SR 事件，**`blinding_leaked_data_2526 == 0`**；
- **MC 真值分母一致性**：`w0_mc`（`658` 行）中 GENIE `200082` `n_fid = 239 == sum(bin30) == sum(bin35)`、CaloNu `200139` `n_fid = 191 == sum(bin30) == sum(bin35)`；`w0_calonu_nh_ks` 实测 `22.21 s/event`（`4,441.5 s / 200 ev`），据此在正式 Wave 1B 前将 `40,000` 例 `TI12MCCaloNu` 中性介子/重子枪拆分为 `100` 作业 × `400 ev/作业`，完全避免 `workday` 超时。

### 3.2 `Design A1 + C + D`：`135×–200×` 比特级（`0-ULP`）真实数据重追踪加速

在 `wave1c_retrack/data2224` 生产中，传统顺序 `S231TargetEventFilter` 需逐事件步进 `AthenaEventLoopMgr` 扫描多达 `13,394,273` 例 xAOD 事件（100 文件）仅筛选中位数 `431` 例目标事件（`0.0032%`），单作业耗时 `p50 = 4.94 h`、`p90 = 8.31 h`、长尾达 `9.67–13.75 h`；同时 `2,118` 节点并发加载 `/eos/home-x` FUSE 下的 `3.4 GB` Calypso 目录（含 `>3.1 GB` 无用 `*.dbg`）引发了 `31` 例 `libGeoModelSvc.so` `EIO` 崩溃与 `112` 例 `195 MB` FUSE 活锁。

为此，团队设计并验证了三层正交加速架构 **`Design A1 + C + D`**（详见 `perf_100x_ideation.md` 与 `arch_plan_s231_100x_retrack.md`）：

1. **`Design A1` — 三级自定界 C++ `EventInfoAux.` 索引器 + Athena 原生 `ExplicitROOT`**（[s231_xaod_target_indexer.cxx](../AnalysisZipFramework/s231_xaod_target_indexer.cxx)，`1,022` 行）：
   - 直接读取 `CollectionTree` 中未分裂（`split=0`）`EventInfoAux.` 分支的解压 `TBasket::GetBufferRef()->Buffer()`，通过 4 字节大端 `ROOT` byte-count 自定界偏移 `k = 4 + (rd_be32 & ~0x40000000u) == 60` 零字典解码 `(runNumber, eventNumber)`。
   - **三级检索**：Tier-1A `O(1)` 2-Basket 端点探测与连续步长直寻 $\to$ Tier-1B `O(log B)` Basket 二分 $\to$ Tier-2 `TTreeCache(16 MB)` 全分支 fail-closed 兜底（`100.000%` 召回保障）。
   - 解析 `##Params` GUID 与 `##Links` `POOLContainer(DataHeader)`，以低 64 位直寻偏移 `OID=<OID_HI>-<LOCAL_IDX_16HEX>`（`(oid.second >> 32) == 0` 跳过慢速 `TTreeIndex`）输出 `POOLCollectionTree` + `PoolFileCatalog.xml`，供 Athena `EventSelector.CollectionType = "ExplicitROOT"` + `TREE_CACHE = '0'` 直接按目标精确跳转（**零无效 `execute()` 调用**），并回传精确 `global_idx_map` 保证 `uid64` 与 `uid64 & 1` 折号比特级一致。
2. **`Design C` — `77.83 MiB` 精简 `$SCRATCH` Env C 叠加层运行时包**：
   - 剔除 `237` 个 `*.dbg`（`>3.3 GB`）与 `objects-RelWithDebInfo`，**保留 Cling JIT 必需的 `src/` 与 `include/` 相对符号链接**（`4,880` 文件、`101` 符号链接，实测 `77.832 MiB` `env_c_overlay_runtime.tar.zst`，构建 `26.66 s`、Worker 解压 `0.93 s`）。
   - 验证 Worker 运行期 `LD_LIBRARY_PATH/PYTHONPATH/DATAPATH` 中含 **`0` 条 `/eos/home-x` 路径**，彻底根除 FUSE `EIO` 与 `195 MB` 活锁。
3. **`Design D` — 无碰撞 `K=4`（`<=25` xAOD/子分片）长尾子分片**：
   - 冻结 `1,944` 已完成分片与运行中分片，仅替换死尾作业，分配全新不重叠 `file_seq`（`max_file_seq = 2734 << 2^18`）并在 `longlunch` 队列并发排空；遇到 `0` 匹配子分片时自动跳过 Athena，用 `--write-empty-shard` 在 `< 1 s` 内输出合法 `218` 分支空分片。

**实测加速与比特级（`0-ULP`）一致性验证**：
- **单作业 Canary（`retrack_data2224_r14593_j0966`，`23` xAODs，`3,009,782` 输入事件，`120` 目标事件）**：
  - 索引器耗时 **`12.62 s`**（`120/120` 精确命中，`5/23` 文件 `O(1)` 跳过）；Athena `ExplicitROOT` 耗时 **`311.37 s`**（`5.2 min`，相对顺序基线 `6,550.96 s` / `100` 文件 `6–12 h` 显著加速，`S231TargetEventFilter: 120/120` 零无效步进）；
  - 与已完成的 EOS 生产基线分片逐行逐分支核对：**`74 / 74` 行、`218 / 218` 分支、行序 `100%` 一致、`max|Δ| == 0.0`（`0-ULP` 严格比特等价）、`0` 处 `uid64`/`flags_s231`/`hit_set` 偏差**。
- **生产长尾排空实绩**：
  - Subtail-1（替换 `143` 死尾作业为 **`519`** 子分片）：**`519 / 519` 首次通过率 `100%`（`rc=0`, `subtail_perm=0`），耗时 `45.3 min`**；
  - Subtail-2（主动替换剩余 `29` 个老式慢跑作业为 **`105`** 子分片）：**`105 / 105` 首次通过率 `100%`（`rc=0`, `subtail_perm=0`），耗时 `45.1 min`**；
  - 合计 **`624 / 624`（`100.0%`）一次成功**，将原预计 `12+ h` 的长尾压缩至 `~45 min`（综合有效排空加速 **`135×–200×`**）。

### 3.3 Wave 1 生产总账与 `O(1)`-RAM 流式 SoA 构建

全量 Wave 1 生产在 8 个健康 Tier-1 HTCondor schedd（`bigbird10,11,12,15,16,19,22,26`）上全部完结、合并校验并清理全部 `ntuples/stage231_tmp/` 临时分片（`0` 文件残留、`0 B` xAOD 持久化）。持久化 EOS 库顶层文件总大小 **`15.333 GiB`**（含 13 个 Wave-1 主 ROOT 库 + 2 份全 Run-3 定位账本 + 8 个紧凑 Wave-0 留档；含定位子目录 `du -sb` 总计 `15.356 GiB`）：

| 分组 | EOS 持久化文件名（`ntuples/s231_noredq_43st_vault_v1/`） | Condor 分片数 | 体积（MiB） | `s231_events` 行数 | 伴生表 / 输入规模 | 盲化拦截 / 泄漏 |
|---|---|---:|---:|---:|---|---:|
| **Data (`22–24`)** | `s231_data_2224.root` | `2,570` | `700.04` | `690,582` | `436` runs（`7918..17230`, 除 `8248`）；`540,326` D1 + `150,256` D2 | `0 / 0` |
| **Data (`25–26` CR)** | `s231_data_2526_cr.root` | `607` | `93.00` | `70,420` | `9` `p0014` + `82` `p0015` xAOD 严格非盲 CR | `84 / 0` |
| **Data (`raw/25` CR)** | `s231_data_raw25_cr.root` | `20` | `211.67` | `247,053` | `20` 路 `raw/2025`（`run >= 19635`）字节流非盲 CR | `5,908 / 0` |
| **GENIE 标称 `10 ab^-1`** | `s231_mc_nom10.root` | `144` | `402.19` | `598,239` | `422` RDO（3 时代 `200082/83/89`, `93/94/100`, `139/140/146`） | `0 / 0` |
| **GENIE 高统计 `100 ab^-1`** | `s231_mc_hs100.root` | `168` | `294.19` | `454,545` | `500` RDO Wave-1 切片（`200131–136`, `200184–189`） | `0 / 0` |
| **GENIE 下游 `100 ab^-1`** | `s231_mc_down.root` | `125` | `340.02` | `531,492` | `600` RDO 下游 Pb/磁铁（`200190–212`, `200078–79`） | `0 / 0` |
| **GENIE 替代 G4 物理表** | `s231_mc_altg4.root` | `196` | `531.45` | `783,317` | `36` DSID × 3 时代（`FTF_BIC`, `FTFP_INCLXX`, `JEFF33`, `ENDFB8`） | `0 / 0` |
| **GENIE 通量校验** | `s231_mc_flux_chk.root` | `24` | `22.86` | `33,185` | `24` 通量系统误差 DSID 抽检 | `0 / 0` |
| **FLUKA 岩石 $\mu$** | `s231_mc_fluka.root` | `93` | `35.55` | `50,074` | `34,554,907` 输入 / `5,487,510` 过门（10 DSIDs） | `0 / 0` |
| **中性强子枪 (`TI12MC04`)** | `s231_mc_nh.root` | `52` | `297.26` | `448,949` | `2,600,000` 输入 / `1,441,222` 过门（`100090–101, 130–131`） | `0 / 0` |
| **定制 `CaloNu` NH 枪** | `s231_mc_calonu_nh.root` | `100` | `7.11` | `6,330` | `40,000` 输入 / `21,828` 过门（消除历史 `F3` 缺失！） | `0 / 0` |
| **定向 `lf>0` 3D-Yoke MFIS** | `s231_mc_mfis.root` | `60` | `21.81` | `31,932` | `120,000` 输入 / `66,552` 过门（`TI12MC04` + `TI12MCCaloNu`） | `0 / 0` |
| **$\mu$ 粒子枪** | `s231_mc_muongun.root` | `80` | `12,544.24` | `18,681,465` | `19,950,000` 输入 / `19,569,611` 过门（`100047–50`） | `0 / 0` |
| **定位账本 `22–24`** | `s231_locator_wave1c_loc_data2224_summary.json` (+`.tsv`) | `133` | `170.19` | — | `7,921` PHYS，`17.15B` 总事件，`1,155,628` 目标，精确 `TAP==16` | `0 / 0` |
| **定位账本 `25–26`** | `s231_locator_wave1c_loc_data2526_summary.json` (+`.tsv`) | `45` | `27.06` | — | `2,690` PHYS，`2.52B` 总事件，`201,096` 非盲 CR 目标 | `33,988,414 / 0` |
| **Wave-1 合计** | **13 个 ROOT 主库 + 2 份定位账本** | **`4,417`** | **`15,698.64`** | **`22,627,583`** | **MC 总输入 `77,855,214` / 过门 `39,662,770`；PHYS 扫描 `19.67B`** | **`33,994,406 / 0`** |

**`O(1)`-RAM 流式 `pwrite` SoA 构建实绩**（[s231_fast_soa_builder.cxx](../AnalysisZipFramework/s231_fast_soa_builder.cxx)）：
- 采用 Pass-0 预计数 + `StreamedSoaWriter`（`static_assert(sizeof(off_t) >= 8)` 64 位偏移 `pwrite` 流式写出），经 150,000 行跨块边界测试与非流式版达成 **`100.000%` SHA-256 比特一致**（`6b9b335bd9d9593f2e4a807e436ed7031510128e8f7bac9031fea951bf061d42`）。
- 全量 13 库 + 2 定位账本单核（`OMP_NUM_THREADS=1`）构建耗时 **`23m31.6s`**（`1,411.4 s`，其中 `36.46 GiB` `pwrite` I/O 仅 `33.9 s`），**峰值常驻内存（RSS）仅 `1.40 GiB`**（`1,465,348 KB`，`0` swap，`12.8×` 低于 `18 GiB` 上限），输出 6 个 64B 对齐二进制文件（每样本 `254` 列，`data 1.62 GiB / genie 3.87 GiB / fluka 0.08 GiB / nh 0.73 GiB / muongun 30.10 GiB / mfis 0.05 GiB`，`blinding_leaked_data_2526 = 0`，`uid64` 100% 唯一）。

### 3.4 全量 16 个 Stage 231 文件独立 `Gemini Neon (XHigh)` 逐行只读审计轨迹

为杜绝静默物理或数值缺陷，Stage 231 对全部 **16 个新增/修改源码文件（总计 `33,686` 行代码）** 执行了严格逐行只读独立审计（每次修改均重新派发全新 `Gemini Neon (XHigh)` 审计员，零 CRIT / 零 HIGH / 零未缓解 MED 方可放行）：

| # | 文件路径 | 最终行数 | 最终放行轮次 | 最终审计结论 | 关键拦截与修复摘要 |
|---|---|---:|---|---|---|
| 1 | [S231NoRedQBlindingGuard.h](../AnalysisZipFramework/include/S231NoRedQBlindingGuard.h) | 556 | R2 (`#64`) | `0C/0H/0M` `[PASS]` | 三视图联合盲化边界、`run<=0`/`8248`/`-3564`、`p0013` 排除 `19878/20012`、双 `r_max` 同步 |
| 2 | [s231_data_unbiased_locator.cxx](../AnalysisZipFramework/s231_data_unbiased_locator.cxx) | 2,285 | R6 (`#248`) | `0C/0H/0M/3L` `[PASS]` | 修正时间走离（time-walk）符号与 T1/T2 余量、`kMaxSagY=16 mm`、`sampling_probs` 11 键校验 |
| 3 | [s231_fast_soa_builder.cxx](../AnalysisZipFramework/s231_fast_soa_builder.cxx) | 2,583 | R4 (`#454`) | `0C/0H/0M/3L` `[PASS]` | `O(1)`-RAM 64 位 `pwrite` 流式重构、`EINTR` 重试、异常 RAII 清理、`1.40 GiB` RSS 实测 |
| 4 | [s231_xaod_target_indexer.cxx](../AnalysisZipFramework/s231_xaod_target_indexer.cxx) | 1,022 | R2 (`#412`) | `0C/0H/0M/3L` `[PASS]` | `TBasket::GetBufferRef()` 防回收、Tier-2 截断 fail-closed、`##Params` 优先与 `OID_LO` 过滤 |
| 5 | [build_s231_cpp.sh](../AnalysisZipFramework/scripts/build_s231_cpp.sh) | 419 | R3 (`#396`) | `0C/0H/0M/1L` `[PASS]` | 统一 `LCG_109` 严格 IEEE-754（零 `-ffast-math`）、`-j 1` 顺序编译与 55/55 C++ 盲化单测 |
| 6 | [s231_athena_dual_reco.py](../AnalysisZipFramework/scripts/s231_athena_dual_reco.py) | 1,808 | R6 (`#397/#420`) | `0C/0H/0M/5L` `[PASS]` | `ExplicitROOT` + `PFN:` + `TREE_CACHE='0'`、`nS>=1 && sum>=6` 无损门、GeoRotation 逆变换与召回断言 |
| 7 | [s231_worker_compact_shard.py](../AnalysisZipFramework/scripts/s231_worker_compact_shard.py) | 2,725 | R5 (`#399/#420`) | `0C/0H/2M-mit/2L` `[PASS]` | `--write-empty-shard` 218 分支契约、Worker 侧 `TimingCalibration` 1:1 镜像与 `0.928` p0013 修复 |
| 8 | [submit_s231_condor.py](../AnalysisZipFramework/scripts/submit_s231_condor.py) | 3,123 | R17 (`#420`) | `0C/0H/0M/2L` `[PASS]` | Design C `77.8 MiB` 叠加层符号链接校验、Design D 无碰撞子分片、`allow_partial_slice` 坏文件隔离 |
| 9 | [test_s231_prod_blinding.py](../AnalysisZipFramework/scripts/test_s231_prod_blinding.py) | 1,633 | R6 (`#410/#420`) | `0C/0H/0M/3L` `[PASS]` | `22/22` 单测全覆盖（含 4 个 C++ 文件 AST/正则 Gate-A1、叠加层与 Design D 子分片单测） |
| 10 | [s231_pairing_and_timing_closure.py](../AnalysisZipFramework/scripts/s231_pairing_and_timing_closure.py) | 3,215 | R10 (`#507`) | `0C/0H/0M/3L` `[PASS]` | 拦截倒置 FLUKA `n_in` 均衡（修正为实现 `sum_gw` 均衡，Kish `N_eff` 提升 `7.2×`）、`Orig_3ST` 视图 D2 HT 链与 36-run 匹配 Alt-G4 |
| 11 | [s231_schemes_and_migration.py](../AnalysisZipFramework/scripts/s231_schemes_and_migration.py) | 1,828 | R8 (`#497`) | `0C/0H/0M/2L` `[PASS]` | 连续 Kish-$N_{\mathrm{eff}}$ Clopper-Pearson 置信区间、`by_dataset_run` 无偏真值分母与 5×5 RK4 SPD 校验 |
| 12 | [s231_track_timing_discriminants.py](../AnalysisZipFramework/scripts/s231_track_timing_discriminants.py) | 2,237 | R9 (`#498`) | `0C/0H/0M/4L` `[PASS]` | 修复 `MonoABCDisCo` 在 `83,333×` HT 权重下的小批量坍缩（PPS 采样 + U-居中 Székely-Rizzo `dCor²`）与权重分层 `compute_dcor_np64` |
| 13 | [s231_unified_43st_bkg_engine.py](../AnalysisZipFramework/scripts/s231_unified_43st_bkg_engine.py) | 5,501 | R16 (`#529`) | `0C/0H/0M/0L` `[PASS]` | 修复 `B_acc_timing` D1 正提示翼 + `c_t0` 重参数化、`mc_gamma_poisson_ul` 精确 Garwood、`VR1/VR2` Kish 误差与 NH `Lambda/nbar` PDG 映射 |
| 14 | [s231_multi_axis_opt_and_xsec.py](../AnalysisZipFramework/scripts/s231_multi_axis_opt_and_xsec.py) | 2,848 | R11 (`#508/#515`) | `0C/0H/0M/2L` `[PASS]` | 完整 3 分量匹配时代 Alt-G4 三元组、无缩放真值分母 + Era-A 零 `p0013` 泄漏、`era_a_sig` 剥离泊松统计与背景 MC 方差传播 |
| 15 | [s231_make_plots_and_tables.py](../AnalysisZipFramework/scripts/s231_make_plots_and_tables.py) | 759 | R5 (`#537`) | `0C/0H/0M/5L` `[PASS]` | R4 严格 fail-closed 盲化与 NaN 保护；R5 复查通过 `fig02` 双轴标签重叠与 `0 pass` 文本裁切修复 |
| 16 | [test_s231_engines.py](../AnalysisZipFramework/scripts/test_s231_engines.py) | 1,144 | R6 (`#254/#256`) | `0C/0H/0M/3L` `[PASS]` | `9/9` 模块 3 单元与 GPU/CPU FP64 `<1e-12` 回归测试全过 |

---

## 4. 4ST Timing 闭合、无偏三方案正面对比与双向迁移物理

Module 2 在完整 Wave-1 SoA 缓存上以严格单核 + Tesla T4 FP64（显存上限 `3.5 GiB`）运行完成，产出 [calib_summary.json](stage231_study/calib_disc/calib_summary.json)、[schemes_migration_summary.json](stage231_study/calib_disc/schemes_migration_summary.json) 及 8 张结构化 TSV 表。全样本 `22.4M` 有效 `t4` 行中 `Track_hitSet` 比特解码零错配（`0` 处），`MeV -> GeV` 单位闭合验证 `Data CR-Prompt` 芯区 `3r16/Orig_3ST` 中位比值 `1.0060`（中位相对差 `3.03% < 5%`），GENIE `t4/truth_p_lep` 中位比值 `0.9867`。

### 4.1 4ST `(x, y)` Timing 标定闭合（Gate-C1）、IFT 对准与辐射 $\theta_{4\leftrightarrow 3}$ 标定

1. **Gate-C1（4ST vs 3ST 外推坐标 Timing 闭合）= `PASS`**：
   - 在全部 `7 / 7` 个 Run-3 时期（`2022`, `2023`, `2024_preCaloNu`, `2024_CaloNu`, `2024_postCaloNu`, `2025`, `2026`，联合 `CR_Prompt_or_LowPz` `n_t0 = 381,258`、`n_dt_comb = 210,852`）上对比既有 `TimingCalibration.cxx` 标定表评估于 `4r16` 与 `3r16` 坐标的残差（[timing_4st_closure.tsv](stage231_study/calib_disc/timing_4st_closure.tsv)）：
     - **`max |Δμ(t0_down)| = 0.00 ps`**（门限 `< 5 ps`，全局 `CR_Prompt_W1` 均值偏移 `+0.056 ps`，`dt_comb` 中位偏移 `-0.00055 ps`）；
     - **`max |Δσ(dt_VN)| = 0.530%`**（出现于 `2025` `dt0`，全局 `CR_Prompt_W1` `dt_comb` 仅 `+0.031%`：`0.43087 ns` vs `0.43074 ns`，门限 `< 1%`）。
   - **物理结论**：Stage 221 全 Run-3 Timing 标定表可直接无偏复用于 `4ST-KF + GeoRotation` 几何，无需重做 Timing 标定扫描。
   - **2D Timing 闪烁体桨叶边缘验证（`4r16` 坐标，[timing_2d_edges_4st.tsv](stage231_study/calib_disc/timing_2d_edges_4st.tsv)）**：全局 Data（`393,408` 例）测得 `y_mid0 = +12.125 mm`, `m_mid = -7.73 mrad`, `overlap = 3.057 mm`（对比 FLUKA `49,456` 例 `y_mid0 = -5.019 mm`, `m_mid = -0.68 mrad`, `overlap = 4.211 mm`），与 Stage 226 测量高度一致。
2. **IFT 8 象限残差对准（`4r16`）与逐层 T&P 效率**：
   - 8 象限傅里叶谐波拟合（[ift_8octant_4r16.tsv](stage231_study/calib_disc/ift_8octant_4r16.tsv)）测得 `Data - FLUKA` 残差为 **`dx = -0.024 mm`**、**`dy = +0.009 mm`**、**`dR = -0.056 mm`**（`a2 = -0.146 mm` vs `-0.025 mm`），保守锁定 Model II 对准系统误差 $\sigma_{dx/dy} = 1.00\ \mathrm{mm}, \sigma_{dR} = 0.50\ \mathrm{mm}$。
   - 留一法逐层（`Track_hitSet` bits `18..23`）Tag-and-Probe 效率（[ift_layer_eff_tp.tsv](stage231_study/calib_disc/ift_layer_eff_tp.tsv)）：全局 Data 各层效率位于 **`96.79% – 98.04%`**（FLUKA **`97.63% – 98.32%`**），但 **`2022` 时期第 4、5 层存在明显低效**（`88.66%` 与 `91.03%`，相对 MC `data/mc = 0.9037 / 0.9306`），已编码为 `7×6` 逐时期逐层二项稀疏化系统误差模板。
3. **辐射簇射 `4ST-Clean` 条件效率标定（$\theta_{4\leftrightarrow 3}$ 先验，[theta_43_radiative_calib.tsv](stage231_study/calib_disc/theta_43_radiative_calib.tsv)）**：
   - 在无盲 `W1` 提示 $\mu$ 控制区（`11,686` Data vs `23,340` FLUKA）中，实测 Data 的 $\epsilon_{4|3}$ 系统性低于 FLUKA：全样本 `0.8031 vs 0.9160`（`ratio = 0.8767`）；高集群 `ncl0 > 30` 降为 `0.7255 vs 0.8837`（`0.8210`）；辐射簇射且 `ncl0 > 15` 降为 `0.6919 vs 0.7327`（`0.9443`）。
   - 结合 36-run 精确匹配 `Alt-G4` 离散度 `alt_g4_spread = 0.0308`，导出 6 个正交 `(层位, 时代)` 零和迁移先验 `prior_delta`：Era A `{S0: 0.1518, S1: 0.1719, S2: 0.0941}`，Era B `{S0: 0.1066, S1: 0.0906, S2: 0.1332}`。**这一实测的 Data 相对 MC `~10%–18%` `4ST-Clean` 效率折损，为第 6 节中 `2022–2024` Era-A 数据里 `Cat-A -> Cat-B1` 显著迁移提供了直接的独立控制区物理解释！**

### 4.2 无偏 8 类真值 $5\times 4$ 双向迁移矩阵 $\mathbf{T}_{3\leftrightarrow 4}$

在包含 `100.0%` 预门限前真值分母的无偏配对 MC 上，全部 8 类物理过程的 $5\times 4$ 联合拓扑迁移矩阵均满足概率严格归一（`sum_check = 1.000000000000`，详见 [transition_matrix_5x4.tsv](stage231_study/calib_disc/transition_matrix_5x4.tsv)）：

| 真值物理类别 | 加权真值分母 `w_denom` | 双方均通过 (`frac_both`) | 纯 `4ST-only` 恢复 (`frac_4st_only`) | 纯 `3ST-only` 簇射挽救 (`frac_3st_only`) | 均未通过 (`frac_neither`) | 关键物理结论 |
|---|---:|---:|---:|---:|---:|---|
| **`FidW_lt1TeV`**（钨靶 $\nu_\mu$ $<1\ \mathrm{TeV}$） | `3,524.29` | `24.80%` | `0.194%` | **`4.96%`** | `70.04%` | `3ST-Fallback` 挽救约 `16.7%` 有效信号 |
| **`FidW_ge1TeV`**（钨靶 $\nu_\mu$ $\ge 1\ \mathrm{TeV}$） | `1,386.19` | `35.61%` | `0.146%` | **`7.69%`** | `56.55%` | 高能 DIS 簇射导致 `17.8%` 信号离开 `4ST-Clean`，必须由 `Cat-B1` 挽救 |
| **`FidW_Backscatter`**（含反散射钨靶 $\nu_\mu$） | `894.00` | `50.68%` | `0.345%` | **`7.14%`** | `41.84%` | 反散射与前向 IFT 簇射正相关，`C2` 挽救高 $y_{\mathrm{inel}}$ 接受度 |
| **`B_nu_nf_RadW`**（钨靶径向外非基准 $\nu_\mu$） | `5,975.16` | `3.59%` | `0.054%` | `0.836%` | `95.52%` | 径向外环仍过 IFT，由几何边界与多类拟合约束 |
| **`B_nu_nf_PbMag`**（下游 Pb/磁铁非基准 $\nu_\mu$） | `19,134.92` | **`0.0020%`** | `0.00007%` | `0.137%` | `99.86%` | **`4ST-Clean` 压制下游 `Pb/Dipole0` 达 `99.974%`（相对 `3ST` 抑制 `~68×`）！** |
| **`B_nu_ot`**（$\nu_e/\nu_\tau$ CC + 全味 NC） | `17,584.06` | `0.122%` | `0.0019%` | `0.113%` | `99.76%` | 强子/电子簇射高 `dchi2_ift` 被 `4ST-Clean` 显著抑制 |
| **`FLUKA_mu`**（岩石穿越 $\mu$） | `27.58`（归一化） | `31.20%` | `0.095%` | `3.40%` | `65.30%` | 提示 $\mu$ 在 `>=1 TeV` 电荷翻转几乎归零（`5.6×10^-6`） |
| **`B_nh`**（中性强子枪） | `455,279`（原始） | `4.09%` | `0.076%` | `5.53%` | `90.30%` | 次级强子衰变/大角散射优先被 `4ST-Clean` 剔除 |

### 4.3 七套重建与分类方案（`A0/A1/B/C1..C4`）`M1–M8` 正面无偏对比

下表汇总全部 7 套方案在同一无偏 `Schema 23101` 数据集上的 8 项核心物理指标（直接取自 [schemes_8metrics.tsv](stage231_study/calib_disc/schemes_8metrics.tsv)）：

| 方案 | `m_eff` | `M1` 无偏效率 | `M2` $\sigma_{q/p}^{\ge 1\mathrm{TeV}}$ | `M3` $>50\%$ 尾 ($\ge 1\mathrm{TeV}$) | `M3` $Q_{95}$ 相对动量误差 | `M4` $P_{\mathrm{misID}}^{\ge 1\mathrm{TeV}}$ `[68% CI]` | `M5` 反散射接受度 | `M6` Pb/Dip0 拒止 (`Cat-B2` 捕获) | `M7` $r_{\mathrm{tgt}}$ IQR68 [mm] | `M8` FLUKA $\ge 1\mathrm{TeV}$ 电荷翻转 | `4ST-Clean` 占比 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`A0` (Orig-3ST)** | 30 | `0.2846` | `0.1563` | `5.28%` | `0.523` | `1.84% [1.76, 1.92]%` | `0.3247` | `99.65%` (—) | `2.031` | `0.020%` | `0.0%` |
| **`A1` (Rot-3ST)** | 30 | `0.2846` | `0.1563` | `5.28%` | `0.523` | `1.84% [1.76, 1.92]%` | `0.3247` | `99.65%` (—) | `2.031` | `0.020%` | `0.0%` |
| **`B` (Pure 4ST)** | 35 | `0.2404` | **`0.0528`** | **`1.35%`** | **`0.146`** | **`1.13% [1.07, 1.21]%`** | `0.2907` | **`99.97%`** (—) | **`1.633`** | **`0.0006%`** | `100.0%` |
| **`C1` (Merged Hyb)** | 35 | `0.2921` | `0.0661` | `2.96%` | `0.303` | `1.82% [1.74, 1.90]%` | `0.3314` | `99.03%` (—) | `1.892` | `0.0037%` | `82.29%` |
| **`C2` (Flagship 2+1)** | **75** | **`0.2887`** | **`0.0656`** | **`2.89%`** | **`0.299`** | **`1.79% [1.71, 1.87]%`** | **`0.3313`** | **`99.37%` (`0.34%`)** | **`1.862`** | **`0.0037%`** | **`83.26%`** |
| **`C3` (Adaptive)** | 75 | `0.2887` | `0.0663` | `2.93%` | `0.303` | `1.79% [1.71, 1.87]%` | `0.3313` | `99.37%` (`0.34%`) | `1.862` | `0.0037%` | `82.29%` |
| **`C4` (Era-Split C2)** | 150 | `0.2887` | `0.0656` | `2.89%` | `0.299` | `1.79% [1.71, 1.87]%` | `0.3313` | `99.37%` (`0.34%`) | `1.862` | `0.0037%` | `83.26%` |

- *(注：在 MC 中 `orig_valid == 0`，因此 `A0` 与 `A1` 在 MC 指标上均采用 `3r16` 给出一致的 3ST 基准；在真实数据 `Era-A` 中 `A0` 使用原 `Orig_3ST`、`A1` 使用 `3r16`，区分 `877` vs `896` 例实测候选。)*
- **核心发现**：相对 `3ST (A0/A1)`，`Pure 4ST (B)` 将 $\ge 1\ \mathrm{TeV}$ 曲率分辨率锐化 **`2.96×`**（`0.1563 -> 0.0528`；$\ge 2\ \mathrm{TeV}$ 锐化 **`3.17×`**，`0.2510 -> 0.0793`）、将 `>50%` 灾难性误测尾压低 **`3.93×`**（`5.28% -> 1.35%`）、将电荷误判率压低 **`1.62×`**（`1.84% -> 1.13%`），但代价是无偏信号效率损失 **`-15.55%` 相对值**（`0.2846 -> 0.2404`）。而旗舰互斥 `2+1` 混合方案 **`C2`** 在将效率提升至 **`0.2887`**（高于 `A0` **`+1.43%`**、高于 `B` **`+20.11%`**）的同时，保持 $\ge 1\ \mathrm{TeV}$ 分辨率 **`2.38×` 锐化**（且 `Cat-A` 独享 `0.0528` 分辨率与 `1.13%` 电荷误判，不被 `Cat-B1` 的 3ST 电荷翻转污染！）。

### 4.4 `2022–2024` 解盲真实数据 7 态径向迁移（[data_2224_7state_migration.tsv](stage231_study/calib_disc/data_2224_7state_migration.tsv)）

在全部无偏 `2022–2024` `NoRedQ` 数据（`D1`，最大 run `17230`）上追踪 `Orig_3ST -> 4r16` 7 态互斥迁移（每组之和严格 `100.0%`）：
- **核心区 `R_0_95`（`n = 884`）**：**`878 / 884`（`99.32%`）** 留在 `M1 (r_max < 100 mm)`，仅 `1` 例 `M2`、`2` 例 `M3 (pz <= 100)`、`3` 例 `M5` 品质失败——确认真实核心区信号近乎 `100%` 稳健留存。
- **过渡环 `R_95_100`（`n = 69`）**：**`69 / 69`（`100.00%`）** 全部留在 `M1 (r_max < 100 mm)`。
- **外环壳层 `R_100_105`（`n = 92`）**：仅 `44` 例（`47.83%`）通过全部壳层守卫且同号存活（`M7`），而 **`27` 例（`29.35%`）被 4ST 壳层守卫剔除（`M4`）、`12` 例（`13.04%`）动量坍塌至 `<= 100 GeV`（`M3`）、`5` 例（`5.43%`）基础品质失败（`M5`）、`3` 例（`3.26%`）发生电荷翻转（`M6`）、`1` 例（`1.09%`）回迁至 `< 100 mm`（`M1`）**——再次在无偏全量 `NoRedQ` 数据上独立复现了 Stage 230 的外环擦壁误测净化机制。

---

## 5. 4ST 径迹一致性与 Timing 联合判别（零 `reduced_charge`）

基于 [s231_track_timing_discriminants.py](../AnalysisZipFramework/scripts/s231_track_timing_discriminants.py)（输出 [discriminants_summary.json](stage231_study/calib_disc/discriminants_summary.json) 与 [gate2_domain_shift_audit.tsv](stage231_study/calib_disc/gate2_domain_shift_audit.tsv)），在零 `reduced_charge` 下构建并审计了 `4ST` 径迹一致性、反散射 2D TOF 及能量回归模型：

### 5.1 Gate-2 5D 光学匹配域偏移审计（`CR-Prompt`: `166,746` Data vs `44,492` FLUKA，`N_eff = 3,751.0`）

强制执行严格域偏移门限（`KS < 0.10` 且 `|AUC - 0.5| < 0.06`），`16` 项候选特征中 **`8` 项清洁通过、`8` 项被隔离**（含强制硬隔离的 `VetoNu0/1_width`）：

| 特征名 | `KS`（5D 匹配） | 1D `AUC`（5D 匹配） | 审计状态 | 物理根因与处理 |
|---|---:|---:|---|---|
| `rf_comb_dist_k6_4st` | `0.0295` | `0.4987` | **CLEAN** | 精确 `k=1..6` RF 梳齿距，Data/MC 完美一致 |
| `dt_comb_bs_4st` | `0.0346` | `0.4937` | **CLEAN** | `F_dual_D2fixed_E2` 2D BS-TOF 延迟时间 |
| `dchi2_back_2x2_4st` | `0.0371` | `0.4824` | **CLEAN** | `2×2` 镜像 WLS 反散射检验统计量 |
| `dchi2_ift` | `0.0424` | `0.5088` | **CLEAN** | 卡尔曼增量创新 $\tilde{\Delta\chi^2}_{\mathrm{IFT}}$ |
| `z_kink` | `0.0606` | `0.4850` | **CLEAN** | 铅墙 Highland MCS 归一化折线扭折拉偏 |
| `D2_ift` | `0.0678` | `0.4915` | **CLEAN** | 精确 `5×5` RK4 状态兼容性马氏距离 |
| `R_ps_v2` | `0.0822` | `0.4658` | **CLEAN** | 下游 Preshower/Veto2 簇射比 |
| `Z_ift` | `0.0985` | `0.4433` | **CLEAN** | 高斯-马尔可夫曲率子集拉偏 |
| `q_max_mip_vn` | `0.1260` | `0.5624` | **QUARANTINED** | `VetoNu` 原始电荷朗道尾 MC 失配 |
| `R_v1_v2` | `0.1430` | `0.5646` | **QUARANTINED** | `Veto1/Veto2` 电荷尺度微差 |
| `delta_p10_4st` | `0.1452` | `0.4517` | **QUARANTINED** | 端面动量漂移尾 Data/MC 差异 |
| `S_vtx` | `0.1498` | `0.5607` | **QUARANTINED** | 环状空间点簇射活性 MC 建模差 |
| `N_ift_excess` | `0.1913` | `0.4346` | **QUARANTINED** | IFT 额外噪声集群数在真实数据中显著高于 MC |
| `tim_q_offhem_clean_4st` | `0.7201` | `0.7978` | **QUARANTINED** | 仅限 MDN 辅助特征，不进入分类器切分 |
| `VetoNu0_width` / `VetoNu1_width` | `0.7764` / `0.7963` | `0.7982` / `0.8184` | **HARD QUARANTINED** | 硬件脉冲宽度建模严重失配，永久禁止进入选择/ML |

5 个核心清洁特征上的 DCTR 重加权审计给出 `dctr_fluka_cr = 1.0030 ± 0.1745`，证明清洁特征子空间具有优异的 Data/MC 一致性。

### 5.2 白盒数据控制区 `GA2M LLR` vs 单调 `MonoABCDisCo` 及 `Vault-28+St0` MDN

所有模型均严格在 `uid64 & 1` 2 折折外（OOF）交叉验证下训练评估（零信息泄漏）：
1. **白盒数据控制区 `GA2M LLR`**：在 8 个清洁特征上以**实测非盲 Data 控制区**作为背景分母，实现 **`OOF ROC AUC = 0.9993`**（`0.999292`），完全避免 FLUKA 尾端建模偏差，且每个 1D 响应曲线可完全可视化审计。
2. **单调约束 + U-居中 `MonoABCDisCo` 路由网络**（仅使用无 Timing 特征 `dchi2_ift, D2_ift, z_kink, R_ps_v2` 以保障与 Timing 背景传输正交）：
   - 经 R9 修复为类平衡 PPS 采样 + 精确 Székely-Rizzo U-居中 `dCor²` 后，取得 **`OOF ROC AUC = 0.7623`**（背景 CR Kish `N_eff = 51,572.7`）；
   - 去相关门限检验：`dCor(score, r_vn) = 0.0158 < 0.02 [PASS]`、`dCor(score, dt_vn) = 0.0172 < 0.02 [PASS]`、`dCor(score, (dt, q)) = 0.0173 < 0.02 [PASS]`（仅 `dCor(score, q_vn_raw) = 0.0258` 略高于 `0.02`；单控制区 `W1_Prompt2H` `dCor(r_vn) = 0.00056`）。
   - 遵循 Stage 225/226 铁律与架构采纳门限：不采用任何单类硬 ML 截断，以透明解析 `C2` 多类展开作为主路线。
3. **顶点簇射条件化的反散射拯救**：在 `73,707` 例活跃反散射 GENIE 事件中，条件化阈值将中位 `t2_min` 从 Data CR 的 `4.50 ns` 降至 GENIE 反散射的 `4.14 ns`，反散射效率由 `56.19%` 提升至 `56.28%`。
4. **重训 `Vault-28+St0` 3-Normal 平先验能量 MDN**（`29` 维特征，纳入 `n_hits_st0, n_planes_st0, dchi2_ift, D2_ift, N_ift_excess, S_vtx, S_q_4st`；`233,128` GENIE OOF 行）：
   - **`PIT KS = 0.00898 < 0.025 [PASS]`**（比 Stage 226 的 `0.01808` 提升 **`2.01×`**！）；
   - **`cov68 = 68.77%`、`cov90 = 91.06%`**（Stage-99 温度/偏置标定 `t_cal = 1.057 / 1.035, b_cal = -0.0027 / -0.0002`）。

---

## 6. 九类背景统一估计、五轴重优化与 30/35-bin 截面总不确定度

Module 3（[s231_unified_43st_bkg_engine.py](../AnalysisZipFramework/scripts/s231_unified_43st_bkg_engine.py)、[s231_multi_axis_opt_and_xsec.py](../AnalysisZipFramework/scripts/s231_multi_axis_opt_and_xsec.py)、[s231_make_plots_and_tables.py](../AnalysisZipFramework/scripts/s231_make_plots_and_tables.py)）在 `LCG_109_cuda` Env B（单核 CPU + Tesla T4 严格 IEEE-754 FP64，零 `import ROOT`）上完成全部 7 套九类背景估计、8 套 30/35-bin 展开（累计 `8,000` 例 KKT 玩具）及 6 张 300-dpi 出版级图表导出。

### 6.1 九类背景统一估计（全 Run-3 `335.92 fb^-1`，严格 `charge_mode = "q_raw"`）

下表完整列出 `A0`, `A1`, `B`, `C1`, `C2`（含 `Cat-A / Cat-B1 / Cat-B2` 逐类别分解）, `C3`, `C4` 九类背景中心值与 `UL90`（直接取自 `s231_bkg_9cat_{A0..C4}.json` 与 [s231_bkg_9cat_summary.tsv](stage231_study/bkg_xsec/s231_bkg_9cat_summary.tsv)）：

| 背景类别 | `A0` (`3ST`) | `A1` (`Rot3ST`) | `B` (`Pure 4ST`) | `C1` (`Merged`) | **`C2` 总计 (`UL90`)** | `C2: Cat-A` | `C2: Cat-B1` | `C2: Cat-B2` | `C3` (`Adap`) | `C4` (`EraSplit`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`B_geom`** | `0.00` | `0.00` | `0.00` | `0.00` | **`0.00` (`0.00`)** | `0.00` | `0.00` | `0.00` | `0.00` | `0.00` |
| **`B_ineff`** | `2.11e-6` | `2.16e-6` | `1.84e-6` | `2.35e-6` | **`2.35e-6` (`3.59e-6`)** | `1.84e-6` | `5.04e-7` | `0.00` | `2.35e-6` | `2.35e-6` |
| **`B_nh`** | `0.0398` | `0.0398` | `0.0280` | `0.0684` | **`0.0684` (`0.664`)** | `0.0280` | `0.0387` | `0.0018` | `0.0685` | `0.0684` |
| **`B_nu_nf`** | `56.08` | `56.08` | `114.10` | `162.97` | **`162.97` (`185.96`)** | `114.10` | `43.76` | `5.11` | `162.94` | `162.97` |
| **`B_nu_ot`** | `34.24` | `34.24` | `19.01` | `36.85` | **`36.85` (`43.32`)** | `19.01` | `15.92` | `1.92` | `36.84` | `36.85` |
| **`B_cosmic`** | `0.00` | `0.00` | `0.00` | `0.00` | **`0.00` (`31.78`)** | `0.00` | `0.00` | `0.00` | `0.00` | `0.00` |
| **`B_beamgas_noncoll`** | `0.00` | `0.00` | `0.00` | `0.00` | **`0.00` (`6,947`)** | `0.00` | `0.00` | `0.00` | `0.00` | `0.00` |
| **`B_acc_timing`** | `8.66` | `8.88` | `2.55` | `4.51` | **`4.51` (`160.09`)** | `2.55` | `1.95` | `0.00` | `4.47` | `4.51` |
| **`B_fake_sec`** | `0.00` | `0.00` | `0.00` | `91.10` | **`91.10` (`330.08`)** | `0.00` | `83.55` | `7.56` | `95.21` | `91.10` |
| **总背景 `B_tot`** | **`99.02`** | **`99.24`** | **`135.69`** | **`295.50`** | **`295.50`** | **`135.69`** | **`145.22`** | **`14.59`** | **`299.53`** | **`295.50`** |

**九类背景关键物理与程序机制解析**：
1. **`B_fake_sec = 91.10`（`Cat-A = 0.00`, `Cat-B1 = 83.55`, `Cat-B2 = 7.56`）**：在无降采样 `2022–2024` 实测数据上独立拟合局域 ATLAS GMM（反飞行时间侧带 `n_rev_tof_raw = 0`）：`Cat-A` 通过严格 `4ST-Clean` 一致性后组合假径迹比率 `f_fake_4st = 0.000`；而在 `Cat-B1` 与 `Cat-B2`（排除了 `4ST-Clean` 后的 3ST 回退样本，天然富集高多重数/次级/失配径迹！）中，局部数据拟合测得 `f_fake_3st_fb = 0.3203 ± 0.3255`（`f_eff = 0.8382`, `r_eff = 0.999`），因此全部 `91.10` 例均集中在 `Cat-B1 (83.55)` 与 `Cat-B2 (7.56)`，并成为 `C2` 中 `Background = 1.606%` 第一大系统误差的主要驱动源（已列入 Stage 232 优先收紧项）。
2. **`B_nu_nf = 162.97`（两分量精确拆解于 $z = -1920\ \mathrm{mm}$）与 `Cat-B2` 隔离**：
   - `Cat-A`：`RadW = 113.72` + `PbMag = 0.38`（`4ST-Clean` 几乎完全剔除下游 `Pb/Dipole0`！）；
   - `Cat-B1`：`RadW = 34.83` + `PbMag = 8.92`；
   - `Cat-B2`（`3ST-PbSideband`）：`RadW = 0.00` + `PbMag = 5.11`（`100%` 下游纯净控制通道，总计 `RadW = 148.56`、`PbMag = 14.41`）。
   - `B_nu_ot = 36.85` 在 4 组完整 3 分量匹配时代 Alt-G4 三元组（`FTF_BIC`, `FTFP_INCLXX`, `JEFF33`, `ENDFB8`）上计算配对包络（`Cat-A` 比值 `0.871–1.058`，`Cat-B1` `1.031–1.088`，`Cat-B2` `0.688–0.960`）。
3. **`B_acc_timing = 4.51`（D1 正提示翼 + `c_t0` 重参数化）**：
   - 经 R16 审计升级为 `d1_pos_wing_reparam`（在 `2022–24 D1 [62, 70)` 完整区采用 `dt >= 0.9 ns & q < 200 pC` 正提示翼，并在 `D2 W1` 标定 `(f_pos0, f_pos1) = (6.54%, 7.58%)` [`Cat-A`] / `(6.08%, 8.54%)` [`Cat-B1`]，将 Kish 二项方差传播入 `sigma_ln_c_t0`），在 `cupy` 后端上与冻结 `timing_bkg_likelihood.py` 达成 **`5.54×10^-11 – 7.22×10^-9 < 10^-6`** 严格精度一致，给出 **`Cat-A = 2.55`、`Cat-B1 = 1.95`、`Cat-B2 = 0.00`**。
4. **`B_cosmic = 0.00` 与 `B_beamgas_noncoll = 0.00`（精确 `TAP == 16` 活时间 CLT 上限）**：
   - 在 `19,666,814,300` 例 PHYS 事件中剔除 `106,470,636` 例 `-3564` 异常哨兵后，利用 `6,961,311` 例对撞与 `1,576,324` 例空束团 `TAP == 16` 随机触发（`460` 好 run，Era-B 因 `2025/2026` 物理流 `TAP==16` 稀疏仅 `31` 例而回退至 Era-A 实测活时间比）测得真实活时间比 $\tau_{\mathrm{empty}}^{\mathrm{true}} = 0.22644$、$\tau_{\mathrm{unp,B1}}^{\mathrm{true}} = 0.001490$、$\tau_{\mathrm{unp,B2}}^{\mathrm{true}} = 0.001441$。
   - 严格 `q_raw` 下非对撞观测数为严格 `0 / 0`，`C2` 三类别合并 CLT 上限为 `B_cosmic UL90 = 31.78`、`B_beamgas_noncoll UL90 = 6,947`（较 Stage 227–230 依赖触发计数代理 $\tau_{\mathrm{empty}}^{\mathrm{trig}} = 0.0178$ 的 `UL90 = 189.2` 收紧 **`6.0×`–`10.3×`**，彻底根除了 `Q_red` 下的 `848,417` 波形崩溃伪背景！）。
5. **`B_geom = 0.00`（`0 / 31,932` 定向 `lf>0` MFIS 通过）与 `VR1/VR2` 3/3 严格 `[0.80, 1.20]` 盲区闭合**：
   - `120,000` 例 `lf>0` 定向 3D-Yoke MFIS 中 `31,932` 例重建径迹在全部 SR 与 `[100, 105) mm` 壳层中 **`0` 例通过**（`UL90_shell = 0.0 < 12` 门限，故 `PSIS k_hat` 为 `N/A`）；
   - 独立盲区 `VR1/VR2` 晕 $\mu$ 闭合（W1 锚定相对误差 `2.41%`）**3/3 通过最严格 `[0.80, 1.20]` 目标带**：
     - **`VR1_SubA`**（`[150, 200) mm` 外环）：**`1.162 ± 0.137`** `[PASS]`
     - **`VR1_SubB`**（`[100, 150) mm` 壳层）：**`0.905 ± 0.034`** `[PASS]`
     - **`VR2`**（`[25, 70) GeV` 低动量区）：**`1.067 ± 0.069`** `[PASS]`
6. **`B_ineff = 2.35 × 10^-6`**（`W7` `705,651,304` 双层提示 $\mu$ 瀑布：`k_miss0 = 37, k_miss1 = 23`, $\epsilon_{\mathrm{direct}} = 1.71 \times 10^{-15}$）与 **`B_nh = 0.0684`**（纳入定制 `40,000` 例 `TI12MCCaloNu` NH 枪，永久消除历史 `F3` 缺失底线）。

![图 1：九类背景在 C2/A0/A1/B 方案下的中心值与 90% CL 上限对比](stage231_study/bkg_xsec/fig01_bkg_9cat_breakdown_schemes.png)

![图 2：120k lf>0 3D-Yoke MFIS 稳定性与盲区 VR1/VR2 3/3 [0.80, 1.20] 闭合](stage231_study/bkg_xsec/fig02_mfis3d_bgeom_vr_closure.png)

### 6.2 五轴联合重优化与 `SAFE-OPEN` 六门限裁决（`LOCK_R_MAX_LT_100MM`）

在 `s231_multi_axis_opt_and_xsec.py` 中，采用 **Stage I（5D CuPy FP64 Summed-Area Table 筛选 `50,000` 个工作点）$\to$ Stage II（Optuna MOTPE + $C^\infty$ `neos`-INFERNO V2，`FD4 < 1e-8` 双折全通过）$\to$ Stage III（严格嵌套 `uid64 % 2` 2 折 OOF 交叉验证）** 对五轴参数 `(pz_min, r_max_s123, dchi2_ift_max, dt_t2_min, q_t2_max_mip)` 执行端到端截面不确定度优化：
- 候选折外位移（`r_max=97.5 mm, dchi2_ift=4.5, dt_t2=5.6 ns, q_t2=2.0 MIP`）展现极高稳定性：**`fold0 Δ = -0.0539 pp`、`fold1 Δ = -0.0512 pp`、`|OOF Gap| = 0.00269 pp << 0.08 pp`**（微分 `Δ_diff = -0.318 pp`），但因总包容改善 `-0.0525 pp` 温和且未满足双折严格净移门限（`accepted_move = false`），保守保持冻结物理基准参数（`pz >= 100 GeV, r_max_S123 < 100.0 mm, dchi2_ift < 4.0, dt_t2 > 4.5 ns, q_t2 < 1.6 MIP`）。
- **六门限 `SAFE-OPEN`（`[100, 105) mm` 外壳裁决，[s231_safe_open_6gates.tsv](stage231_study/bkg_xsec/s231_safe_open_6gates.tsv)）**：

| 门限 | 状态 | 实测指标 / 原因 |
|---|---|---|
| **G1**（OOF 净收益与防过拟合） | **FAIL** | `oof_delta_inc = -0.0525 pp`、`oof_delta_diff = -0.318 pp`、`oof_gap = 0.0027 pp`（优化器自主偏好 `<= 100 mm`，未打开 `[100, 105) mm`） |
| **G2**（3D-Yoke MFIS `UL90_shell < 12`） | **PASS** | `ul90_shell_hf = 0.0 < 12`（`0 / 31,932` 通过） |
| **G3**（`VR` 闭合 + `[100,105)` 错号率） | **FAIL** | `vr_closure_passed = true`（3/3 `[0.80,1.20]`），但因外壳未开启，`wrong_sign_pct_100_105` 标注为未测量（`null`） |
| **G4**（`22–24` 外壳实测闭合） | **FAIL** | 因 `shell_opened = false`，`n_obs_2224_shell = -1`（未测量，fail-closed） |
| **G5**（$\cos 2\phi$ 方位角对称性） | **FAIL** | 外壳未开启（`null`，fail-closed） |
| **G6**（4ST 数据存活率一致性） | **FAIL** | 外壳未开启（`null`，fail-closed） |
| **最终裁决** | **`LOCK_R_MAX_LT_100MM`** | **仅 `1 / 6` 通过，严格锁定 `r_max_S123 < 100.0 mm`！** |

![图 3：五轴 FP64 SAT 帕累托前沿与严格嵌套 2 折 OOF 验证（Gap = 0.0027 pp）](stage231_study/bkg_xsec/fig03_5axis_opt_pareto_oof.png)

### 6.3 35-bin 与 30-bin 截面总不确定度、EW 比值、KKT 收敛、6/6 伪数据与 Wiener-SVD

下表汇总 4 套核心方案在 **35-bin（拆开 `> 1 TeV` $\nu_\mu$ / $\bar{\nu}_\mu$）** 与 **30-bin（合并 `> 1 TeV`）** 下的完整精度、条件数、KKT 玩具、伪数据、Wiener-SVD 及一次性 `2022–2024` Era-A 闭合结果（直接取自 8 个 `s231_xsec_{A0,A1,B,C2}_{35,30}bin.json`）：

| 方案 & 分箱 | 全 Run-3 信号 $S_{\mathrm{tot}}$ | `Stat` [%] | **`M1_Cons`** [%] | **`M1_5D`** [%] | **`M2_Cons`** [%] | **`M2_5D`** [%] | 微分 `Tikh` RMS (`M2_5D`) | $\mathrm{cond}(M)$ | KKT 玩具 (`bias / cov68 / cov95`) | 6/6 伪数据 `max\|pull\|` | Wiener-SVD `max\|pull\|` | **Era-A `22–24` 观测 / 预期 (`pull`)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---|
| **`C2` 35-bin (旗舰)** | **`1,396.59`** | `3.209` | **`5.292`** | **`5.234`** | **`5.189`** | **`5.130`** | **`22.80%`** | **`2.506`** | `1000/1000` (`+0.183% / 69.4% / 94.3%`) | `0.416σ` | `6.97e-13σ` | **`971 / 890.4 ± 35.6` (`+1.71σ` PASS)** |
| **`C2` 30-bin** | `1,396.59` | `3.211` | `5.405` | `5.348` | `5.304` | `5.246` | `21.81%` | `2.444` | `1000/1000` (`+0.099% / 68.4% / 95.2%`) | `0.371σ` | `7.67e-13σ` | `971 / 890.4 ± 36.9` (`+1.68σ` PASS) |
| **`B` 35-bin (`Pure 4ST`)** | `1,149.00` | `3.428` | `5.330` | `5.272` | `5.227` | `5.169` | `23.48%` | `2.438` | `1000/1000` (`+0.313% / 67.7% / 95.4%`) | `0.372σ` | `6.20e-13σ` | **`457 / 668.3 ± 25.8` (`-6.13σ` FAIL!)** |
| **`B` 30-bin (`Pure 4ST`)** | `1,149.00` | `3.424` | `5.221` | `5.163` | `5.117` | `5.057` | `22.37%` | `2.390` | `1000/1000` (`+0.177% / 67.9% / 94.4%`) | `0.350σ` | `6.22e-13σ` | `457 / 668.3 ± 24.9` (`-6.26σ` FAIL!) |
| **`A0` 35-bin (`Orig-3ST`)** | `1,360.86` | `3.126` | `5.027` | `4.964` | `4.917` | `4.851` | `28.96%` | **`1.19e30` (奇异!)** | `1000/1000` (`+0.155% / 68.6% / 95.1%`) | `0.444σ` | `7.15e-13σ` | `877 / 762.3 ± 28.3` (`+2.84σ`) |
| **`A0` 30-bin (`Orig-3ST`)** | `1,360.86` | `3.104` | `4.997` | `4.936` | `4.888` | `4.825` | `21.66%` | `2.648` | `1000/1000` (`+0.116% / 67.2% / 94.9%`) | `0.337σ` | `5.78e-13σ` | `877 / 762.3 ± 28.2` (`+2.84σ`) |
| **`A1` 35-bin (`Rot-3ST`)** | `1,360.86` | `3.126` | `5.028` | `4.964` | `4.917` | `4.852` | `28.96%` | **`1.19e30` (奇异!)** | `1000/1000` (`+0.108% / 68.8% / 94.8%`) | `0.444σ` | `4.04e-13σ` | `896 / 762.4 ± 28.3` (`+3.29σ`) |
| **`A1` 30-bin (`Rot-3ST`)** | `1,360.86` | `3.104` | `4.998` | `4.936` | `4.889` | `4.826` | `21.66%` | `2.648` | `1000/1000` (`+0.171% / 69.1% / 94.1%`) | `0.337σ` | `4.44e-13σ` | `896 / 762.4 ± 28.2` (`+3.30σ`) |

**旗舰 `C2` 35-bin 系统误差分解（`M2_5D` 总不确定度 `5.130%`，总系统 `4.002%`，统计 `3.209%`）**：
- `Background`: **`1.606%`**（第一大系统误差，受 `Cat-B1` `B_fake_sec = 83.55` 与 `B_nu_nf = 162.97` 驱动）
- `Detector_Scale`（亮度/靶质量/p0013 等）: **`1.578%`**
- `Flux`（4D 精确重加权 24 DSIDs）: **`1.500%`**
- `Alignment`（Model II；Model I 为 `1.200%`）: **`0.600%`**
- `Theta43_Migration`（6 正交零和迁移冗余参数）: **`0.482%`**（因 `Cat-A`/`Cat-B1` 一阶对消被压至 `< 0.5%`！）
- `MC_Stat`（BB-Lite，含全部九类背景 MC 方差）: **`0.384%`**
- `Magnetic_Field`（5D 光学匹配 Halbach；保守模式 `0.804%`）: **`0.187%`**
- `Geant4`（4 物理表完整 3 分量匹配时代配对三元组）: **`0.156%`**
- `Timing`（含 `Timing_4ST_Extrap` 实测 `0.00 ps`）: **`0.100%`**
- `Tracking_4ST`（7×6 IFT 逐层效率二项稀疏化）: **`0.073%`**

**旗舰 `C2` 35-bin 电弱反中微子/中微子截面比 $R_{\bar{\nu}/\nu}$（`M2_5D`，[s231_ew_ratios_summary.tsv](stage231_study/bkg_xsec/s231_ew_ratios_summary.tsv)）**：

| 能量区间 | 比值 $R_{\bar{\nu}/\nu}$ | 统计相对误差 [%] | 系统相对误差 [%] | **总相对误差 [%]** | 系统误差对消率 [%] |
|---|---:|---:|---:|---:|---:|
| **`100–300 GeV`** | `0.3477` | `22.62%` | `2.90%` | **`22.80%`** | `88.15%` |
| **`300–1000 GeV`** | `0.2892` | `11.10%` | `2.41%` | **`11.35%`** | `83.68%` |
| **`100–1000 GeV`** | `0.3079` | `9.21%` | `1.80%` | **`9.39%`** | `91.75%` |
| **`> 1000 GeV`（4ST 解锁！）** | **`0.2378`** | **`15.14%`** | **`1.99%`** | **`15.27%`** | **`87.87%`** |
| **`全部 > 100 GeV`** | **`0.2873`** | **`7.28%`** | **`1.20%`** | **`7.38%`** | **`95.74%`** |

- **KKT 主动集投影牛顿法彻底治愈 Stage 226 `12/1000` 稀疏箱停滞**：全部 8 套运行累计 **`8,000 / 8,000`（`100.0%`）** 玩具在 `max ||g_KKT||_∞ <= 1.00 × 10^-8`（实测最大 `9.991 × 10^-9`）下收敛（`C2` 35-bin 耗时 `1.74 s`，`34` 例触及下界 $\mu_{\min}=10^{-6}$ 均稳定求解）。
- **6/6 模型外伪数据闭合全部通过**：`C2` 35-bin 六模型拉偏为 `M1 (+10% logE 倾斜) = -0.052σ`、`M2 (-10% 倾斜) = -0.053σ`、`M3 (+15% 曲率) = -0.416σ`、`M4 (SIBYLL 通量) = -0.034σ`、`M5 (Alt-G4 形状) = -0.098σ`、`M6 (高能比值 +20%) = -0.064σ`，全部远优于 `±0.6σ` 门限。
- **Wiener-SVD `A_C` 导出**：已按理论家可直接卷积的格式持久化 `35×35` 附加展宽矩阵 [s231_wiener_svd_ac_export.json](stage231_study/bkg_xsec/s231_wiener_svd_ac_export.json)，在 `+8% lnE` 非 Asimov 倾斜伪数据上与 KKT PLU 最大拉偏仅 `6.97 × 10^-13 σ << 0.5σ`。

![图 4：M1/M2 × Cons/5D 截面不确定度与 Wiener-SVD A_C vs PLU 逐箱一致度](stage231_study/bkg_xsec/fig04_xsec_30_35bin_plu_vs_wiener.png)

![图 5：1,000/1,000 KKT 玩具偏差与覆盖率及 6/6 模型外伪数据闭合](stage231_study/bkg_xsec/fig05_kkt_1000toys_and_closures.png)

### 6.4 深度物理与程序剖析：为何 `Pure 4ST (B)` 在 Era-A 溃败（`-6.13σ`）而 `C2` 完美修复（`+1.71σ`）且根治 `3ST` 奇异性？

一次性 `2022–2024` Era-A（`186.175 fb^-1`）解盲闭合给出了 Stage 231 最具说服力的实验物理解剖：

| Era-A (`186.175 fb^-1`) 类别分解 | 实测观测 `N_obs` | MC+背景预期 `S + B`（`S` / `B`） | 观测 − 预期 | 观测 / 预期 | 物理与程序诊断 |
|---|---:|---:|---:|---:|---|
| **`C2: Cat-A` (`4ST-Clean`, 等价方案 `B`)** | **`457`** | **`668.28`** (`593.08` / `75.20`) | **`-211.28`** | **`0.684`** | 单独考察（即方案 `B`）拉偏 **`-6.13σ` 严重不闭合**！ |
| **`C2: Cat-B1` (`3ST-ShowerFallback`)** | **`507`** | **`205.12`** (`124.64` / `80.48`) | **`+301.88`** | **`2.472`** | 精确承接了从 `Cat-A` 迁出的真实 DIS 事例！ |
| **`C2: Cat-B2` (`3ST-PbSideband`)** | **`7`** | **`17.02`** (`8.93` / `8.08`) | **`-10.02`** | **`0.411`** | 下游 Pb/磁铁控制区洁净低背景 |
| **`C2` 合计 (`Cat-A + Cat-B1 + Cat-B2`)** | **`971`** | **`890.42 ± 35.63`** (`726.65` / `163.77`) | **`+80.58`** | **`1.091`** | **拉偏 `+1.71σ`（`< 2σ` 闭合 PASS！）** |

1. **为什么 `Pure 4ST (B)` 出现 `-6.13σ` 溃败（物理原因 + 程序原因双重核验）**：
   - **程序排查（排除代码/单位/盲化 Bug）**：Module 2 已确认 `R_0_95` 核心区 `878/884 (99.32%)` 与 `R_95_100` `69/69 (100%)` 均成功重建出 `4r16` 径迹、`MeV -> GeV` 中位比 `1.006`、且 `Cat-A + Cat-B1 + Cat-B2 = 971` 与 `A0/A1 (877/896)` 数量级完全自洽，证明并非重建丢事例或软件缺陷。
   - **物理与探测器根因**：钨靶 $\nu_\mu$ CC 深度非弹性散射（DIS）在 IFT（Station 0）内产生密集强子/电磁次级簇射（`nClusters0` 远高于单一穿射 $\mu$）。真实探测器中，IFT 硅条噪声/簇合并、微小残余对准失配（`a2 = -0.146 mm`）以及 `2022` 第 4–5 层硬件低效（`88.7% / 91.0%`）共同导致真实 DIS 事例更容易触碰 `4ST-Clean` 的严格一致性切分（`dchi2_ift < 4.0`, `D2_ift`, `|Z_ift| < 3.5`, `nHitsSt0 >= 4, nPlanesSt0 >= 2`）——这一效应此前已在无盲 `W1` 辐射 $\mu$ 控制区被独立测得（Era-A Data/MC $\epsilon_{4|3}$ 比值 `0.820–0.904`），并在高簇射 DIS 信号中被进一步放大为 `~31.6%` 相对迁移（`-211` 例离开 `Cat-A` 并全部落入 `Cat-B1`！）。**单纯硬截断的 `Pure 4ST (B)` 丢弃了这批被迁出的真实信号，因而产生 `-6.13σ` 灾难性偏差。**
2. **为什么 `3ST (A0/A1)` 在 35-bin 中数学奇异（`cond(M) = 1.19 × 10^30`）**：
   - 35-bin 真值将 `> 1 TeV` 拆为 $\nu_\mu$（`3-`）与 $\bar{\nu}_\mu$（`3+`），但 `3ST` 重建因 `> 1 TeV` 曲率误差大、电荷分辨不足而按设计合并了 `> 1 TeV` 重建电荷箱（`30` 重建箱 $\to$ `35` 真值箱），响应矩阵必然秩亏（rank-deficient），$\mathrm{cond}(M) = 1.19 \times 10^{30}$，根本无法物理分离高能中微子与反中微子（其 35-bin 下 `R(>1 TeV)` 看似 `5.08%` [`M2_5D`] / `5.15%` [`M1_5D`] 纯粹是 Tikhonov 先验锁定所致，不具测量意义！）。
3. **为什么 `C2`（互斥 `2+1` 混合展开 + $\theta_{4\leftrightarrow 3}$ 零和冗余参数）同时赢下两场硬仗**：
   - `Cat-A` 提供高纯 `4ST-Clean` `> 1 TeV` 电荷分辨，将 35-bin 条件数从 `1.19 × 10^30` 降至 **`2.51`（`<< 4.5`）**，真正物理测得 `R(>1 TeV) = 0.2378 ± 15.27%`；
   - `Cat-B1` 完整回收 `4ST -> 3ST` 迁移的 DIS 簇射事例（并将 `> 1 TeV` 电荷合并以防污染 `3-/3+`），令 $\theta_{4\leftrightarrow 3}$ 迁移误差在总截面中一阶对消至 **`0.482%`**，同时将 Era-A 总闭合拉回 **`971 / 890.4`（`+1.71σ`）**！

![图 6：六门限 SAFE-OPEN（锁定 r_max < 100 mm）与冻结 Era-A 一次性闭合（+1.71σ）](stage231_study/bkg_xsec/fig06_safe_open_6gates_and_eraA.png)

---

## 7. 相关文献调研与方法可行性评估

Stage 231 广泛调研了 40 篇高能物理、统计学、机器学习与高性能计算文献（详见 `lit_review.md`），核心采纳与实证验证结论如下：

| 领域 | 代表性文献与引用 | Stage 231 采纳方案 | 可行性与实测验证结果 |
|---|---|---|---|
| **FASER/前向中微子实验基准** | FASER PRL **134**, 211801 (`arXiv:2412.03186`); PRL **133**, 021802 (`2403.12520`); JINST **19**, P05066 (`2207.11427`); NN$\nu$flux (`2507.06022`); SND@LHC PRL **131**, 031802 (`2305.09383`) | 确立零 `reduced_charge` 反散射计时替代范式与 `>1 TeV` $\nu_\mu/\bar{\nu}_\mu$ 35-bin 目标 | **已验证**：`C2` 在无原始波形下解锁 `R(>1 TeV) = 0.2378 ± 15.27%` |
| **多站卡尔曼一致性与散射物理** | Frühwirth, NIM A **262** (1987); Kleinwort GBL (`arXiv:1201.4320`); Lynch & Dahl (1991); ACTS (`2106.13593`) | 定义 $\tilde{\Delta\chi^2}_{\mathrm{IFT}}$、精确 `5×5` RK4+铅墙 MCS $D^2_{\mathrm{IFT}}$、$z_{\mathrm{kink}}$ 与 $Z_{\mathrm{IFT}}$ | **已验证**：4 项物理变量全部通过 Gate-2（`KS = 0.042–0.098`） |
| **抗 MC 失配判别与去相关 ML** | Cranmer et al. LLR (`1506.02169`); Lou/Nori GA²M/EBM (`1909.09223`); Kasieczka et al. ABCDisCo (`2007.14400`); Andreassen & Nachman DCTR (`1907.08209`); Székely & Rizzo U-居中 dCor (2014) | 白盒 Data-CR `GA2M LLR` + PPS 采样单调 `MonoABCDisCo` + `DCTR` 域偏移包络 | **已验证**：`GA2M AUC = 0.9993`；`MonoABCDisCo` U-居中 `dCor(r_vn)=0.0158, dCor(dt)=0.0172 < 0.02`；`DCTR = 1.003 ± 0.175` |
| **多分类剖面似然与 Wiener-SVD 展开** | Brenner et al. (`1910.14654`); Cowan et al. (`1007.1727`); Conway BB-Lite (`1103.0354`); Tang et al. Wiener-SVD (`1705.03568`) | 互斥 `2+1` 矩形响应矩阵 + $\theta_{4\leftrightarrow 3}$ 零和冗余参数 + KKT 投影牛顿 + Wiener-SVD `A_C` 导出 | **已验证**：`cond(M)=2.51`、`8000/8000` KKT 收敛、Wiener-SVD vs PLU `7.0e-13σ` |
| **端到端总不确定度优化** | de Castro & Dorigo INFERNO (`1806.04743`); Simpson & Heinrich `neos` (`2203.05570`); Akiba et al. Optuna (`1907.10902`) | 5D GPU FP64 SAT 预筛 + Optuna MOTPE + $C^\infty$ `neos`-INFERNO V2 嵌套 2 折 OOF CV | **已验证**：`50,000` 工作点 `< 1 s` 筛选、`FD4 < 1e-8`、`OOF Gap = 0.0027 pp` |
| **高性能 ROOT / 列式 / GPU 工程** | Piparo et al. RDataFrame (`1807.03904`); Okuta et al. CuPy (2017); Athena `ExplicitROOT` POOL Collection | C++ 自定界 2-Basket `EventInfoAux.` 索引器 + `ExplicitROOT` + `$SCRATCH` 叠加层 + `O(1)`-RAM 64 位 `pwrite` SoA | **已验证**：重追踪 `135×–200×` 加速（`0-ULP`）、`36.46 GiB` SoA 构建峰值 RSS 仅 `1.40 GiB` |

---

## 8. 执行命令、验证记录、性能与存储统计

### 8.1 核心执行命令与验证摘要

所有本地命令均严格遵循 `OMP_NUM_THREADS=1` / `-j 1` 及三环境隔离（`Env A: LCG_109`、`Env B: LCG_109_cuda` 零 `import ROOT`、`Env C: Calypso 4r16` 仅限 HTCondor Worker）：

```bash
# 1. Env A 单核编译 4 个 C++ 工具 + 55/55 盲化单测
source /cvmfs/sft.cern.ch/lcg/views/LCG_109/x86_64-el9-gcc15-opt/setup.sh
OMP_NUM_THREADS=1 bash AnalysisZipFramework/scripts/build_s231_cpp.sh

# 2. Module 1 生产前 22/22 盲化/契约/叠加层/子分片单测与 Wave 0/1 HTCondor 调度
OMP_NUM_THREADS=1 python3 AnalysisZipFramework/scripts/test_s231_prod_blinding.py
OMP_NUM_THREADS=1 python3 AnalysisZipFramework/scripts/submit_s231_condor.py \
  --wave wave1c_retrack --dataset-split data2224 --action submit \
  --resume --subshard-max-xaods 25 --exclude-live-condor --job-flavour-override longlunch

# 3. Env A 单核 O(1)-RAM 流式全量 Wave-1 SoA 构建（显式传入 13 主库 + 2 定位账本）
OMP_NUM_THREADS=1 ./build_s231/s231_fast_soa_builder \
  --out-dir /tmp/xcheng_s231_cache \
  --locator-summary ntuples/s231_noredq_43st_vault_v1/s231_locator_wave1c_loc_data2224_summary.json \
  --locator-summary ntuples/s231_noredq_43st_vault_v1/s231_locator_wave1c_loc_data2526_summary.json \
  <13 Wave-1 ROOT vaults>

# 4. Env B 单核 + Tesla T4 FP64：Module 2 全量校准、三方案迁移与判别器
source /cvmfs/sft.cern.ch/lcg/views/LCG_109_cuda/x86_64-el9-gcc13-opt/setup.sh
OMP_NUM_THREADS=1 python3 AnalysisZipFramework/scripts/s231_pairing_and_timing_closure.py --soa-dir /tmp/xcheng_s231_cache
OMP_NUM_THREADS=1 python3 AnalysisZipFramework/scripts/s231_schemes_and_migration.py --soa-dir /tmp/xcheng_s231_cache
OMP_NUM_THREADS=1 python3 AnalysisZipFramework/scripts/s231_track_timing_discriminants.py --soa-dir /tmp/xcheng_s231_cache --device cuda

# 5. Env B 单核 + Tesla T4 FP64：Module 3 9/9 单测、7 套九类背景、8 套 30/35-bin 展开与 6 张出版级图表
OMP_NUM_THREADS=1 python3 AnalysisZipFramework/scripts/test_s231_engines.py -v
OMP_NUM_THREADS=1 python3 AnalysisZipFramework/scripts/s231_unified_43st_bkg_engine.py --soa-dir /tmp/xcheng_s231_cache --scheme <A0..C4> --timing-backend cupy --verify-frozen
OMP_NUM_THREADS=1 python3 AnalysisZipFramework/scripts/s231_multi_axis_opt_and_xsec.py --soa-dir /tmp/xcheng_s231_cache --scheme <A0,A1,B,C2> --n-truth-bins <35,30> --n-toys 1000 --device cuda
OMP_NUM_THREADS=1 python3 AnalysisZipFramework/scripts/s231_make_plots_and_tables.py --in-dir workbook/stage231_study/bkg_xsec --out-dir workbook/stage231_study/bkg_xsec --schemes C2,A0,A1,B --n-truth-bins 35
```

### 8.2 实测性能、资源占用与存储统计

| 执行阶段 / 产物 | 耗时（Wall） | 峰值 RSS / VRAM | 规模与吞吐 / 验证结论 |
|---|---:|---:|---|
| C++ 盲化单测（`test_s231_cpp_blinding`） | `< 1 s` | `< 0.1 GiB` | `55 / 55 PASS`（`checked_2526=36, blocked=29, leak=0`） |
| Module 1 单测（`test_s231_prod_blinding.py`） | `6.38 s` | `< 0.2 GiB` | `22 / 22 PASS`（4 个 C++ + 4 个 Python 零禁用 token） |
| Design A1+C+D 624 子分片长尾生产 | `45.3 m` + `45.1 m` | `~2.2 GiB` / Worker | `624 / 624`（`100%` 首次成功），`74/74 × 218/218` `0-ULP` 等价 |
| Wave-1 `s231_data_2224.root` 合并（`2,570` 分片） | `11m06s` | 单核 `hadd -f509` | `690,582` 行，`700.04 MiB`，`0` 重复键，`0` 泄漏 |
| 全量 Wave-1 流式 SoA 构建（`22,627,583` 行） | `23m31.6s`（`1,411.4 s`） | **`1.40 GiB` RSS** | `36.46 GiB` 写出（`pwrite` I/O `33.9 s`），`100%` SHA-256 比特一致 |
| Module 2.1（`s231_pairing_and_timing_closure.py`） | `14.58 s`（核内 `11.58 s`） | `2.41 GiB` RSS | Gate-C1 `0.00 ps` / `0.53%`、`0 / 22.4M` 比特错配 |
| Module 2.2（`s231_schemes_and_migration.py`） | `476.38 s`（核内 `473.47 s`） | `5.68 GiB` RSS | 8 类 `5×4` 矩阵归一 `1.000000000000`、7 方案 `M1–M8` |
| Module 2.3（`s231_track_timing_discriminants.py`） | `1,141.58 s`（核内 `1,134.18 s`） | `9.76 GiB` RSS / `<= 3.5 GiB` T4 | `GA2M 0.9993`、`MonoABCDisCo 0.7623`、`MDN PIT KS = 0.0090` |
| Module 3 单元回归（`test_s231_engines.py`） | `216.82 s` | `1.84 GiB` RSS / `<= 3.5 GiB` T4 | `9 / 9 PASS`（GPU/CPU FP64 `< 1e-12`、KKT `1000/1000`） |
| Module 3.1（`C2` 九类背景 + `VR1/VR2`） | `154.86 s` | `<= 4.61 GiB` RSS / `<= 3.5 GiB` T4 | 7/7 方案完成，`cupy` 精度 `5.5e-11`，`VR1/VR2` 3/3 `[0.80,1.20]` |
| Module 3.2（`C2` 35-bin / 30-bin 展开 + 1,000 玩具） | `417.26 s` / `426.07 s` | `<= 5.69 GiB` RSS / `<= 3.5 GiB` T4 | 8/8 方案 `8,000 / 8,000` KKT 收敛（单组 `0.9–21.0 s`） |
| Module 3.3（6 张 300-dpi PNG + 4 TSV + 2 JSON） | `~4 s` | `< 0.5 GiB` RSS | 6/6 PNG 经视觉核查零重叠/零裁切；24/24 JSON（20 研究 + 2 缓存 + 2 定位）`leak == 0` 且 9/9 Era-A `sr == 0` |
| **持久化 EOS 存储**（`ntuples/s231_noredq_43st_vault_v1/`） | — | **`15.333 GiB`** 顶层（`du -sb` `15.356 GiB`） | `ntuples/stage231_tmp/` 已清空（`0` 文件）；`0 B` xAOD 在 EOS |
| **AFS HTCondor 提交目录**（`~/condor/nu_muAnalysis/stage231_study/`） | — | `193 MiB`（`wave1c_retrack` `183 MiB` 日志/清单） | `bundle*.tar.gz` 均已清理 |
| **本地 `/tmp` 瞬态缓存**（`/tmp/xcheng_s231_cache/`） | — | `37 GiB`（`36.46 GiB` SoA + `309 MiB` NPZ） | 最终独立审计 `[PASS]` 后、Git 提交前已删除释放 |

- **明确标注“未测量”项**：
  1. **`2025–2026` 信号区实测产率与闭合**：因严格执行五层盲化政策，**未测量（严格盲化，`data_2526_sr_rows == 0`）**；
  2. **`SAFE-OPEN` `G3–G6` 的 `[100, 105) mm` 壳层实测指标**：因优化器未开启外壳（`shell_opened = false`），**未测量（fail-closed 锁定 `r_max < 100.0 mm`）**；
  3. **全量 `221` 个 `raw/2025` run 的 4ST 字节流重建、Wave-2 剩余 `100 ab^-1` RDO（`1,604` 信号 + `2,378` 下游）及 15 组 SIM-only GENIE FSI 调参**：本阶段按计划聚焦 Wave-1 完备交付，上述增量样本**未测量（留待 Wave 2 / 解盲后部署）**。

---

## 9. 阶段性结论与 Stage 232 下一步计划

### 9.1 阶段性物理与工程结论

1. **首次建成 FASER Run-3 零 `reduced_charge`、零 `3ST` 预选偏差的全独立 `4ST-KF + GeoRotation + Timing` 分析闭环**：通过 `135×–200×` 比特级（`0-ULP`）加速重追踪与 `1.40 GiB` RSS 流式 SoA 管线，在 `15.333 GiB` 顶层（`du -sb` `15.356 GiB`）紧凑 EOS 空间内完成 `22,627,583` 行全 Run-3 Wave-1 生产，并经全量 `16 / 16` 文件独立 `Gemini Neon (XHigh)` 逐行只读审计与 `24 / 24` JSON（20 研究 + 2 缓存 + 2 定位）零盲化泄漏验证（`9/9` Era-A JSON `data_2526_sr_rows == 0`）。
2. **明确证明了互斥 `2+1` 混合展开方案 `C2` 的不可替代性**：
   - 相对纯 `3ST (A0/A1)`，`C2` 根治了 35-bin 响应矩阵的数学奇异性（`cond(M)` 从 `1.19 × 10^30` 降至 **`2.51`**），真正物理测得 `> 1 TeV` 电弱比值 **`R(>1 TeV) = 0.2378 ± 15.27%`**（系统误差对消 `87.87%`）与全能区 **`R(>100 GeV) = 0.2873 ± 7.38%`**（对消 `95.74%`），并实现 `M2_5D = 5.130%`（`M1_Cons = 5.292%`）总截面精度；
   - 相对纯 `4ST (B)`，`C2` 通过 `Cat-B1 (3ST-ShowerFallback)` 回收高多重数 DIS 簇射迁出事例并由 $\theta_{4\leftrightarrow 3}$ 实现一阶对消（`0.482%`），将 `2022–2024` Era-A 闭合从 `B` 的灾难性 **`-6.13σ`（`457 / 668.3`）** 完整恢复至 **`+1.71σ`（`971 / 890.4`）**，同时在 `Cat-B2` 隔离下游 `Pb/Dipole0` 非基准中微子背景。
3. **建立物理闭合的九类 `NoRedQ` 背景与数值无瑕的统计引擎**：盲区 `VR1/VR2` 3/3 落入最严 `[0.80, 1.20]` 带；`TAP == 16` 精确随机触发活时间取代触发计数代理，消除 `Q_red` 波形崩溃伪背景；KKT 主动集投影牛顿法实现 `8,000 / 8,000` 玩具 `100%` 收敛；`SAFE-OPEN` 六门限 fail-closed 锁定 `r_max_S123 < 100.0 mm`。

### 9.2 Stage 232 下一步具体计划

| 优先级 | 具体任务 | 所需输入 | 量化验收标准 |
|---|---|---|---|
| **P1（最高物理优先）** | **定量解剖并标定 `2022–2024` 实测 DIS 靶区簇射 `Cat-A (457 vs 668.3)` $\to$ `Cat-B1 (507 vs 205.1)` 迁移超额**：在 `s231_data_2224.root`（解盲 Era-A）上逐切分项分解 `Cat-B1` 的 507 例事件分别因何种判据（`nHitsSt0 < 4`、`nPlanesSt0 < 2`、`dchi2_ift >= 4`、`D2_ift`、`|Z_ift| >= 3.5`、`2022` L4–5 效率）未进 `Cat-A`，并在高 `nClusters0` 辐射 $\mu$ 控制区与 `2022/2023/2024` 分年对比中分离“IFT 簇射噪声模型误差”与“真实 `B_fake_sec`”。 | `ntuples/s231_noredq_43st_vault_v1/s231_data_2224.root`、`s231_mc_{nom10,altg4,fluka}.root` | 给出 6 项 `4ST-Clean` 失败原因的精确占比表；按 `nClusters0` 分箱校准 `θ_{4<->3}` 中心值（而非仅对称先验），使 Era-A **分品类** `Cat-A` 与 `Cat-B1` 各自满足 `|pull| < 2.0σ`（消除 `0.684` / `2.472` 反对称偏移）。 |
| **P2（第一大系统误差攻关）** | **收紧 `Cat-B1` 中 `B_fake_sec = 83.55` 与 `B_nu_nf = 162.97`（主导 `Background = 1.606%`）**：(a) 利用 `Cat-B1` 内部 `n_layers/ndof/chi2/r_max/IFT` 孤立度细化局部 GMM 分箱与正交假径迹控制区，降低 `f_fake_3st_fb = 0.320 ± 0.326` 的统计不确定度；(b) 在 `C2` 联合似然中激活 `Cat-B2 (3ST-PbSideband)` 原位拟合与 `Cat-3a [95, 112) mm` 径向外环约束 `B_nu_nf_RadW`。 | `s231_data_2224.root`、`s231_mc_{nom10,hs100,down,muongun}.root` | `Background` 系统误差由 `1.606%` 降至 **`< 1.00%`**；旗舰 `C2` 35-bin `M2_5D` 总不确定度由 `5.130%` 压降至 **`< 4.80%`**，且无任何 CR 分母枯竭。 |
| **P3（外环安全评估）** | **闭环 `[100, 105) mm` 外壳 `SAFE-OPEN` 门限 `G1/G3–G6`**：在 P1 校准 `4ST-Clean` 后，专门评估仅对高纯 `Cat-A`（`4ST-Clean` + 壳层守卫）开放 `[100, 105) mm` 时的全部 6 项门限及 `4r16` 机械法兰/SCT 死边建模。 | P1 校准后模型 + `s231_mc_mfis.root` + `s231_data_2224.root` | 6/6 门限均产出明确量化实测值（零 `null`），仅当 6/6 全部通过时方可解锁 `[100, 105) mm`，否则永久锁定 `r_max < 100.0 mm`。 |
| **P4（Wave-2 高统计与解盲前完备化）** | **Wave-2 完整 `100 ab^-1` + FSI 调参 + 解盲授权后 `raw/2025` `221`-run `A1+C+D` 部署**：在 HTCondor 上完成剩余 `1,604` `100 ab^-1` 信号 RDO、`2,378` 下游 RDO 与 `15` 组 SIM-only GENIE FSI 调参（`200300–311, 200213–215`），并在获得合作组 `2025–2026` 解盲批准后运行全量 `221`-run `raw/2025`（先解决 `ALLP200.db` `[18760, 19635)` IOV 补丁或仅对 `>=19635` 启用直读）。 | EOS `100 ab^-1` RDO、`sim/master_dev` HITS、`raw/2025` | `MC_Stat` 由 `0.384%` 压降至 **`< 0.15%`**；量化 FSI 对 `θ_{4<->3}` 与 `nClusters0` 的系统误差贡献（`< 0.5%`）；全 Run-3 `335.92 fb^-1` 解盲前盒冻结就绪且全程 `blinding_leaked_data_2526 == 0`。 |
