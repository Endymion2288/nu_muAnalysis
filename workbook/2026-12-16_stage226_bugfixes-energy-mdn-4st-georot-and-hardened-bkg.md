# Stage 226 阶段报告：全硬件标定与六项引擎缺陷修复、Vault-28 平先验 MDN 与联合截面展开、真实 4 站几何旋转先导研究及多控制区加固本底框架

- **日期**：2026-12-16
- **阶段编号**：Stage 226
- **数据样本与积分亮度**：FASER Run 3 全周期（2022–2026，7 个物理运行期，总积分亮度 $335.92\ \mathrm{fb}^{-1}$，其中 Era A 2022–2024 为 $186.07\ \mathrm{fb}^{-1}$，Era B 2025–2026 为 $149.85\ \mathrm{fb}^{-1}$），100% 源自已构建的 `Run3PhysicsVault`（无全量 30.8 TB 原始 PHYS 重扫）；4 站几何旋转先导研究采用受控 MC24 GENIE（`s0014`）与 FLUKA（`s0013`）RDO 样本经 HTCondor 实时重建并与 Vault 逐事件精确对齐。
- **核心约束与合规红线**：
  - `zero_reduced_charge_global_enforced = true`（全局零 `reduced_charge` 依赖，仅在历史基准 `S0` / `WP_Primary` 复现中保留只读对照）；
  - 四层盲化防火墙（Layer 1–4）零泄漏：`blinding_leaked_data = 0`，`syn_blind_s226_envelope_overlap = 0`，`overlap(CR-Geom-Far, E_max) = 0`，`overlap(CR-LowPz, E_max) = 0`；
  - 全部历史冻结路径及上一阶段脚本保持 `0-diff`（`git diff --name-only` 仅含 `.gitignore` 追加的 Stage 226 忽略条目）；
  - 严格执行单核交互式纪律（`OMP/OPENBLAS/MKL/NUMEXPR/VECLIB/NUMBA=1`）与 HTCondor 批处理分离，EOS 无任何 xAOD 或临时分片残留。

---

## 1. 阶段目标

Stage 225 首次在零 `reduced_charge` 约束下实现了 490 通道矩形展开，将全 Run 3 $\nu_\mu$ CC 包含截面总误差推进至 $4.975\%$（Model I）/ $4.782\%$（Model II），但同时暴露出多项亟待根治的物理标定偏差、本底统计脆弱点与算法瓶颈。Stage 226 围绕五大支柱展开系统性攻坚：

1. **全面修复 Stage 225 硬件标定缺陷与六项本底/引擎软件错误**：
   - 解决 Timing 闪烁体上下叶片硬件安装偏移（Data $+11.9\ \mathrm{mm}$ + 滚转倾角 vs MC $-5.0\ \mathrm{mm}$）引发的 1D 拟合 $\chi^2/\mathrm{ndof}=220{,}035$ 与 `tim_q_offhem` 严重数据-模拟域偏移（KS $>0.71$）；
   - 厘清 Station-3 Halbach $38.45\%$ 非闭合误差究竟源于磁体孔径还是 2024 LHC 束流光学差异，并通过 5D 入射相空间重加权压低至真实探测器残差水平；
   - 针对 `2025/p0013`（设计亮度 $50.01\ \mathrm{fb}^{-1}$，Vault 有效运行 $49.97\ \mathrm{fb}^{-1}$）中因 Vault 写入期 `passDownScint` 预切造成的 $-5.32\%$ Era-B（$-2.38\%$ 全 Run 3，精确值 $-2.375\%$）潜在解盲偏差，利用无预切的 `V5 CR-LowPz` 与正交 `PS2/PS3` 标签完成无偏效率标定，同时消除 `Upgrade_2025_2026_Bridge` 中的 `np.abs(...)` 蒙特卡洛噪声整流膨胀；
   - 修复 `B0_quiet` 因混入 `REG_CR_LOWPZ_OUTER`（$r_{\mathrm{vn}}\in[120,180)\ \mathrm{mm}$）导致的虚高（Stage 225 `8.426 / 9.867 UL90` 经修复压低 `1,820×–3,213×` [中心] 与 `408×–554×` [UL90] 至 `0.00262–0.00463 / 0.01782–0.02419 UL90`）、修复 BDT 工作点 `eta_2d=1.0` 硬编码错误（$20.7\times$ 虚高）、移除二元 `b1_rvn_pooled` 悬崖、修复 `Neg-Mirror` 缺失负向 RF 梳状滤波导致的 $\kappa=8{,}767.7$ 伪峰、并将多通道缪子本底分布由错误的 GENIE 信号模板替换为数据驱动实测缪子模板与解耦三系统误差源。
2. **基于 `Vault-28` 平先验 MDN、Stage-140 联合分箱与 `neos`-INFERNO V2 推进截面与电弱比值精度**：
   - 将特征空间由 `Vault-14` 扩展至经 Gate 2 严格域偏移审计的 `Vault-28`（引入对齐并去噪后的 `tim_q_offhem_clean`、纵向簇射比 $\mathcal{R}_{\mathrm{V1/V2}}=\ln[(Q_{\mathrm{V1}}+0.3)/(Q_{\mathrm{V2}}+0.3)]$ 与预簇射斜率 $\mathcal{R}_{\mathrm{PS/V2}}, \mathcal{R}_{\mathrm{PS1/PS0}}$）；
   - 训练平先验 3-正态残差混合密度网络（Flat-Prior 3-Normal Residual MDN），以解析高斯混合积分构建无偏能量后验，并结合 Stage-140（`S_lowY / S_midY / S_disp`）与 `Cat 3a (W-Outer) / Cat 3b (Pb-Wall Control)` 在 `m_eff = 336` 紧凑网格下通过 `neos`-INFERNO V2 实现端到端可微剖面似然优化与四矩阵双口径报告（`Model I / II` $\times$ `Conservative / 5D-Matched`）。
3. **真实 4 站几何旋转（`IFT+S1+S2+S3`）MC 先导研究与全新 4ST 选择体系**：
   - 使用预编译 Stage 16B 旋转几何版本 `exp_stage16_kf_merge_fix` 在 HTCondor 上对 44 组受控 MC24 GENIE 与 FLUKA RDO 执行真实完整重建（同时输出 `3st_merge` 与 `4st_merge`），逐事件精确关联至 `Run3PhysicsVault`；
   - 定量评估高能 TeV $\sigma(q/p)$、电荷误判率 $P_{\mathrm{misID}}$、靶区顶点 $r_{\mathrm{tgt}}$ 分辨率及下游铅墙/偶极铁非基准中微子本底 $B_{\nu,\mathrm{nf}}$ 的纵向抑制能力，设计并消融验证针对高多重度簇射的 `Hybrid-43ST` 自适应回退策略，并投影至全 Run 3 30-bin 与 35-bin（首次拆分 $>1\ \mathrm{TeV}$ $\nu_\mu/\bar{\nu}_\mu$ 电弱比值）截面分析，给出带工程量与前置依赖的 Go/No-Go 建议。
4. **全面加固多控制区经验贝叶斯本底估计（`B0..B5` + 2-分量 $B_{\nu,\mathrm{nf}}$ / $B_{\nu,\mathrm{ot}}$）**：
   - 通过 $3\times 3$ 非盲诊断矩阵彻底查明 Stage 225 `CR-Geom-Far` 中 $5$ vs $20.32$（$3.8\sigma$）亏缺与 `t0_quiet` 异常的物理根源；
   - 构建同时联合 `CR-Geom-Far`、`CR-LowPz-InEmax`（`V5` 未抽样 2-hit 延迟事例）、RF 梳状滤波 `Neg-Mirror`、`CR-Edge/Halo-VN`（启用 `2025–2026 VetoGm`）与 `NonColl` 的多控制区泊松-伽马似然与分层经验贝叶斯（EB）收缩引擎，并以 3 项非循环闭环检验（`CR-LowPz 4-Corner`、奇偶 Run `Neg-Mirror`、`FLUKA MC`）严格自证。
5. **零 `reduced_charge`、严格盲化与完整可复现数值审计**：
   - 所有新增分析代码在编译与执行前均接受独立只读审计（`A-WP1` 至 `A-WP4`），并在真实 SoA 上强制通过历史锚点一致性（`S0 / WP_Primary / S224 / S225`）、Woodbury 机器精度校验（$<10^{-15}$）、6/6 模型外伪数据闭环与 1,000-Toy Cash-Poisson + BB-Lite 覆盖率检验。

---

## 2. 工作内容与独立审查审计记录

### 2.1 四工作包架构与三环境 ABI 隔离

为杜绝 C++ ROOT/Calypso/CUDA 运行库冲突，Stage 226 严格维持三套正交软件栈（Env A / B / C）并划分为 4 个文件完全解耦的工作包（WP1–WP4），总计新增 10 个核心代码模块（`26,682` 行，零修改既有冻结文件）：

| 工作包 | 核心职责与运行环境 | 新增代码产物（仓库相对路径） | 代码行数 |
|---|---|---|---:|
| **WP1：硬件断层与 Vault 提取** | Env A（`LCG_109` gcc15）34 作业 Condor 提取；Env B（`LCG_109_cuda` gcc13）构建 Schema `22601` 64B 对齐 SoA 与硬件断层分析 | [`s226_vault_extractor.cxx`](../AnalysisZipFramework/s226_vault_extractor.cxx)、[`submit_s226_vault_condor.py`](../AnalysisZipFramework/scripts/submit_s226_vault_condor.py)、[`s226_fast_soa_builder.cxx`](../AnalysisZipFramework/s226_fast_soa_builder.cxx)、[`s226_hardware_tomography.py`](../AnalysisZipFramework/scripts/s226_hardware_tomography.py) | 7,289 |
| **WP2：加固多控制区本底与截面引擎 V2** | Env B（`LCG_109_cuda`，严格 FP64 + 单核 CPU + T4 GPU）实现多控制区 EB 本底、30/35-bin 矩形展开、336-bin 布局、`neos`-INFERNO V2 与 1,000-Toy GPU 引擎 | [`s226_hardened_bkg_engine.py`](../AnalysisZipFramework/scripts/s226_hardened_bkg_engine.py)、[`s226_xsec_engine.py`](../AnalysisZipFramework/scripts/s226_xsec_engine.py)、[`test_s226_xsec_and_bkg.py`](../AnalysisZipFramework/scripts/test_s226_xsec_and_bkg.py) | 9,270 |
| **WP3：Vault-28 MDN 与联合截面套件** | Env B（独占本地 T4 GPU + 单核 CPU）执行 Gate 1–5 端到端流程：特征隔离、平先验 MDN、ABCDisCoTEC、`neos`-INFERNO V2、7 步消融、4 矩阵评估与电弱比值 | [`s226_energy_mdn_and_joint_xsec.py`](../AnalysisZipFramework/scripts/s226_energy_mdn_and_joint_xsec.py) | 5,702 |
| **WP4：4 站几何旋转 MC 先导研究** | Env C（Calypso `exp_stage16_kf_merge_fix` 叠加层）44 作业 Condor 重建 + Env A 精简归并 + Env B 单核原生后端分析与 Run-3 30/35-bin 投影 | [`submit_s226_4st_pilot_condor.py`](../AnalysisZipFramework/scripts/submit_s226_4st_pilot_condor.py)、[`s226_4st_pilot_analyzer.py`](../AnalysisZipFramework/scripts/s226_4st_pilot_analyzer.py) | 4,421 |

### 2.2 独立代码审查（`A-WP1` 至 `A-WP4`）拦截的重大缺陷汇总

在任何大规模编译、HTCondor 提交或全量 GPU 运行启动之前，Stage 226 对每个工作包及每次关键修订均执行了完全只读的独立逐行源码审查（共 12 轮审查）。下表汇总在运行前或首轮试运行中成功拦截的关键物理与数值缺陷：

| 审计编号 | 目标模块 | 拦截的关键缺陷与根因 | 量化风险（若未拦截） | 实施的精确修复与复审结果 |
|---|---|---|---|---|
| **`A-WP1` (R1–R3)** | `s226_vault_extractor.cxx`、`s226_hardware_tomography.py` | ① `vn_cart` 缺失与 `V4` 对称的几何截断（`rMax<135, rIFT<135, theta<55`）；② 混合权重零通过格点方差坍缩与 `ge100 y_top` 下界 `130 mm` 截断物理边缘；③ `V4 p0013` 闭环校验误用无 `PS2/PS3` 标签的包容单 MIP 事例（`0.2759`）导致 `era_b_p0013_rel_unc` 虚高至 `20.19%` | FLUKA 宽角不对称、WLS 权重虚高 $100\times$、Era-B 桥接不确定度虚高 $5.7\times$ | 补齐对称几何切、引入全局特征权重下界与自适应边缘边界、改用匹配 `ps2_q_raw>2.5 && ps3_q_raw>2.5` 标签（`V4` 闭合率 `1.0324`，`rel_unc` 降至 `3.54%`）；**R3 PASS** |
| **`A-WP2` (R1–R3)** | `s226_hardened_bkg_engine.py`、`s226_xsec_engine.py` | ① `raw_s225` 扁平键解析失配导致 `B2/B4/B5` 被静默置零；② 盲化守卫漏检 `kExtBlindedNoPs23`（bit 13）；③ `CR-Geom-Far` 预缩放因子 `100×` 错配；④ `VetoGm B4` 界限维度错误与 `B5` 仍沿用扁平缩放 | `B2/B4/B5` 归零、No-PS23 盲化缺口、`B3` 失真 | 按 `components` 字典显式提取全部分量、补齐 bit 13 校验、区分 `V4` `p_eff=1.0` 与 `V5` `p_eff=0.005`、改用真实 `VetoNu`-quiet `VetoGm` 计数与逐 WP `Zone-A` 分母；**R3 PASS** |
| **`A-WP2-R4/R5`** | `s226_hardened_bkg_engine.py`（`b1_strata_s225`） | 传入 `n_sr_prompt = d_wp_q * eta_q, n_cr_prompt = d_far_q` 虽保持 `B1_SR` 不变，但使冻结似然中的 `cr_ratio = n_cr / n_sr` 将 `B1_CR` 放大 $1/\eta_q \approx \mathbf{526\times}$，并在 `B3_2hit` 中被错误扣除；同时直接跳过稀疏 `d_far_q < 100` 层 | `stage225_cr_geom_far_only` 零-GENIE `B3_2h` 极限被非保守低估 `-33.7%` | 恢复精确对偶参数化 `n_sr_prompt = d_wp_q / eta_q, n_cr_prompt = d_far_q / eta_q`（兼顾 `B1_SR` 与 `B1_CR`）并对非空稀疏层实施最近邻电荷层合并；**R5 PASS** |
| **`A-WP2-R6/R8`** | `s226_xsec_engine.py`（`neos`-INFERNO V2） | 真实 157,924 GENIE 事例上调用冻结 `s225._inferno_soft_gates_view` 内的硬截断 `torch.clamp(..., max=124.9)` 在 $p_0=127.36\ \mathrm{GeV}$ 处触发 $C^0$ 折点，使 4 阶中心差分梯度校验跳变至 `1.168e-4` | 可微优化器梯度在真实能谱边界失真、违反 `< 1e-8` 精确梯度门禁 | 在 `s226_xsec_engine.py` 内实现严格 $C^\infty$ 局部软上界 `_neos_soft_gates_view_v2`：`cap - beta * torch.logaddexp(0, (cap - x)/beta)`（$\beta=0.20\ \mathrm{mm}$，无 `softplus` 分段切换，`hard=True` 位等价于 `clamp`），真实数据 FD4 梯度误差降至 **`1.337e-9`**；**R8 PASS** |
| **`A-WP3` (R1–R2)** | `s226_energy_mdn_and_joint_xsec.py` | ① GPU 张量与无界缓存泄漏；② `S0/WP_Primary` 误入 `uses_redq=False` 本底引擎；③ `Expert M / 1B` 类别先验失衡；④ `_bdt_eta2d_scorer` 缺少 `E_max` 空间上下文；⑤ 消融 Step 3 未保留 Stage 225 `Vault-14 7-Class` 以孤立 Step 4 MDN 贡献 | T4 显存溢出风险、历史基准失配、消融归因混淆 | 全流程分块推理与 `finally:` 帧外释放显存、冻结锚点独立赋值、1:1/1:1:1 折内均衡、重构 `5×6` 分层上下文池、补全 `m336_s225_vault14` 中间态；**R2 PASS** |
| **`A-WP4` (R1–R3)** | `submit_s226_4st_pilot_condor.py`、`s226_4st_pilot_analyzer.py`、`s226_xsec_engine.py` | ① **`Track_InStation0` 实为布尔值**（`0/1`），不可直接判断 $\ge 4$ 击中，必须按 Stage 16B 协议解码 `Track_hitSet` 高 6 位 `((hs >> 18) & 0x3F)`；② FLUKA `x50` 复用导致 `(run, eventID)` 非唯一；③ **336-bin `105/336` 幽灵分箱坍缩**：`apply_external_response_override_nt` 直接向 `is_disp=(p0>=800)` 结构性空箱写入信号却不缩放 `J_nuis`，在恒等 `T0` 映射下伪造 `10.93% -> 3.59%`（$3.05\times$ 虚假增益）！④ 金丝雀作业中 PyROOT `ROOT.ROOT.kZSTD` 命名空间报错 | 4ST 拓扑截断失效、FLUKA 匹配崩溃、Run-3 4ST 投影完全失真 | 逐位解码 `Track_hitSet` 生成 `nHitsSt0_4st`；实现 FLUKA 分桶 1-to-1 最近邻匹配；改造覆盖挂钩为仅在活跃行实施相对迁移比缩放并同步缩放 `J_nuis` 与 `d_mc`（实测 `T0` 恒等校验误差 **`3.55e-15`**，零幽灵箱）；修正 `RCompressionSetting.EAlgorithm.kZSTD`；**R2/R3 PASS** |

---

## 3. 详细数据与物理结果

### 3.1 WP1：全 Vault 特征提取与四项硬件断层标定

#### 3.1.1 输入配置、执行命令与 34 作业 Vault 提取吞吐

- **输入**：`ntuples/run3_physics_vault_v1`（295 个 Data 文件、10 个 GENIE 文件、10 个 FLUKA 文件、12 个 Cosmic 文件，合计 `30 GB`）。
- **执行命令**：
  1. HTCondor 34 作业并行提取（Env A `LCG_109`）：`python3 AnalysisZipFramework/scripts/submit_s226_vault_condor.py --submit --schedd auto`（`30` Data + `2` GENIE + `1` FLUKA + `1` Cosmic），单核归并并立即清理 EOS 临时目录；
  2. 本地单核 Schema `22601` 64B 对齐 SoA 打包（Env B `LCG_109_cuda`）：`s226_fast_soa_builder`（`132` 基础列 / `154` GENIE 列，含全部 `tomo_*` 与 `_w2` 直方图）；
  3. 硬件断层分析（Env B 单核）：`python3 AnalysisZipFramework/scripts/s226_hardware_tomography.py --soa-dir <local_soa_cache> --out-dir workbook/stage226_study/hardware_tomo`（实测墙钟 **`283.26 s`**，`rc=0`）。

| 样本 | Condor 作业数 | 输入 Vault 文件数 | 提取事例总数 (`saved`) | SoA 载入行数 | 盲化泄漏 (`blinding_leaked_data`) | 总 CPU 时间 [s] | 最长单作业墙钟 [s] |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Run 3 Data (`V3/V4/V5`)** | 30 | 295 | **56,144,076** | 22,392,449 | **0** | 3,260.0 | 822.1 |
| **GENIE MC (`V7`)** | 2 | 10 | **3,093,449** | 3,093,449 | 0 | 213.1 | 135.7 |
| **FLUKA MC (`V6`)** | 1 | 10 | **384,752** | 384,752 | 0 | 23.2 | 23.2 |
| **Cosmic (`V3`)** | 1 | 12 | 0 | 0 | 0 | 4.2 | 4.2 |
| **合计** | **34** | **327** | **59,622,277** | — | **0** | **3,500.5** | **822.1** |

> 盲化审计确认：`syn_blind_sr_12_30 = 167`、`syn_blind_s226_envelope = 5,715,075` 均被 Layer 1 严格隔离，`syn_blind_s226_envelope_overlap = 0`，`zero_reduced_charge_global_enforced = true`；保留的未盲控制区行数为 `n_cr_prompt_soa = 2,407,970`、`n_cr_lowpz_soa = 3,803,039`。详细数据见 [`hardware_tomo/summary.json`](stage226_study/hardware_tomo/summary.json)。

#### 3.1.2 2D Timing 闪烁体叶片边缘断层（根治 $\chi^2/\mathrm{ndof}=220{,}035$）

通过在 `Veto2 && PS_eff`（无 Timing 预切）标记的高纯 MIP 径迹上分别独立拟合下叶片上边缘 $y_{\mathrm{bot,hi}}(x)=y_{b0}+m_b x$ 与上叶片下边缘 $y_{\mathrm{top,lo}}(x)=y_{t0}+m_t x$ 的 2D 高斯误差函数效率面，彻底解开了 Stage 225 单一 1D Sigmoid 拟合中将双叶片物理重叠平台与滚转倾角混淆的难题（[`timing_2d_edges.tsv`](stage226_study/hardware_tomo/timing_2d_edges.tsv)）：

| 样本 / 周期 | 下叶上沿 $y_{b0}$ [mm] | 上叶下沿 $y_{t0}$ [mm] | 中心分界 $y_{\mathrm{mid},0}$ [mm] | 滚转斜率 $m_{\mathrm{mid}}$ [rad] | 重叠宽度 $W_{\mathrm{ov}}$ [mm] | $\chi^2/\mathrm{ndof}$ (下 / 上) |
|---|---:|---:|---:|---:|---:|---:|
| **Data 全 Run 3（Raw Q）** | $+13.348 \pm 0.007$ | $+10.474 \pm 0.011$ | **$+11.911 \pm 0.007$** | **$-0.00713 \pm 0.00011$** | **$2.875 \pm 0.013$** | $8.24\ /\ 17.62$ |
| Data 全 Run 3（Fit Q 交叉核对） | $+13.390 \pm 0.009$ | $+10.395 \pm 0.014$ | $+11.892 \pm 0.008$ | $-0.00714 \pm 0.00014$ | $2.996 \pm 0.017$ | $10.84\ /\ 25.07$ |
| **FLUKA MC 全样本** | $-2.928 \pm 0.009$ | $-7.045 \pm 0.009$ | **$-4.986 \pm 0.006$** | $+0.00008 \pm 0.00010$ | **$4.117 \pm 0.013$** | **$1.44\ /\ 1.57$** |
| Data `2022` | $+13.383 \pm 0.008$ | $+10.520 \pm 0.011$ | $+11.952 \pm 0.007$ | $-0.00676 \pm 0.00011$ | $2.863 \pm 0.013$ | $0.63\ /\ 1.33$ |
| Data `2023` | $+13.365 \pm 0.009$ | $+10.500 \pm 0.010$ | $+11.933 \pm 0.007$ | $-0.00703 \pm 0.00012$ | $2.865 \pm 0.014$ | $0.47\ /\ 1.01$ |
| Data `2024_preCaloNu` | $+13.350 \pm 0.008$ | $+10.461 \pm 0.012$ | $+11.906 \pm 0.007$ | $-0.00714 \pm 0.00012$ | $2.890 \pm 0.014$ | $1.90\ /\ 3.96$ |
| Data `2024_CaloNu` | $+13.345 \pm 0.008$ | $+10.465 \pm 0.012$ | $+11.905 \pm 0.007$ | $-0.00717 \pm 0.00011$ | $2.880 \pm 0.014$ | $3.42\ /\ 7.07$ |
| Data `2024_postCaloNu` | $+13.372 \pm 0.010$ | $+10.460 \pm 0.012$ | $+11.916 \pm 0.008$ | $-0.00738 \pm 0.00013$ | $2.911 \pm 0.015$ | $0.61\ /\ 1.04$ |
| Data `2025` | $+13.343 \pm 0.007$ | $+10.486 \pm 0.010$ | $+11.915 \pm 0.006$ | $-0.00698 \pm 0.00010$ | $2.857 \pm 0.012$ | $1.10\ /\ 2.34$ |
| Data `2026` | $+13.336 \pm 0.009$ | $+10.479 \pm 0.010$ | $+11.908 \pm 0.007$ | $-0.00738 \pm 0.00012$ | $2.858 \pm 0.014$ | $0.60\ /\ 1.14$ |

- **物理结论**：单周期 $\chi^2/\mathrm{ndof}$ 从 Stage 225 的 **$220{,}035$ 骤降至 $0.47\text{–}3.96$**（仅统计量最大的 `2024_CaloNu` 上叶因 $0.01\ \mathrm{mm}$ 级亚像素非高斯微结构为 $7.07$）；全 7 周期的 $y_{\mathrm{mid},0}$ 稳定在 $+11.905\text{–}+11.952\ \mathrm{mm}$（极差 $<0.05\ \mathrm{mm}$），证实 $+16.90\ \mathrm{mm}$ 的 Data-MC 偏移是纯机械安装的静态 Timing 闪烁体位移加 $-7.13\ \mathrm{mrad}$ 滚转角，而非 Station-1 束流轴偏移。

![Timing 2D 叶片边缘与滚转倾角断层测量](stage226_study/hardware_tomo/fig1_timing_2d_paddle_edges.png)

#### 3.1.3 IFT 八分圆与 VetoNu 四边笛卡尔断层（诚实披露保留 `1.50 mm` 保守先验）

- **IFT 8 分圆 5-谐波全局拟合**（[`ift_8octant_alignment.tsv`](stage226_study/hardware_tomo/ift_8octant_alignment.tsv)）：全部 7 个周期均 `8/8` 分圆有效收敛，全局刚体偏移 $\Delta x_{\mathrm{IFT}}=-0.072 \pm 0.162\ \mathrm{mm}$、$\Delta y_{\mathrm{IFT}}=-0.076 \pm 0.181\ \mathrm{mm}$、径向缩放 $\Delta R=-0.328 \pm 0.122\ \mathrm{mm}$（$\chi^2/\mathrm{ndof}=1.46$），7 周期径向 RMS 为 $0.535\ \mathrm{mm}$，给出 Model II 实测先验 $\sigma_{dx,\mathrm{IFT}}=\sigma_{dy,\mathrm{IFT}}=1.00\ \mathrm{mm}$、$\sigma_{dR,\mathrm{IFT}}=0.886\ \mathrm{mm}$。
- **VetoNu 4 边笛卡尔断层**（[`vetonu_4edge_cart.tsv`](stage226_study/hardware_tomo/vetonu_4edge_cart.tsv)）：脱离自触发偏置并改用纯下游标记后，右侧边缘 $x_{\mathrm{right}}$ 在 `lowpz_all` 上清晰拟合出 Data $+169.74 \pm 1.56\ \mathrm{mm}$（FLUKA $+166.37 \pm 16.56\ \mathrm{mm}$），且 VN0（$168.58 \pm 1.51\ \mathrm{mm}$）与 VN1（$169.18 \pm 1.58\ \mathrm{mm}$）板间相对一致性达 $\max|\Delta_{01}|=0.605\ \mathrm{mm}$。**然而**，受对称上游几何截断（$r_{\max}<135, r_{\mathrm{IFT}}<135, \theta<55\ \mathrm{mrad}$）与低动量多次散射展宽（$\sigma\approx 16\text{–}24\ \mathrm{mm}$）限制，左侧边缘 $x_{\mathrm{left}}$ 在 Data 中触及 $-180.0\ \mathrm{mm}$ 下边界，而上下边缘 $y_{\mathrm{bot}}, y_{\mathrm{top}}$ 因远离束流轴、有效边缘统计不足未能收敛（`NaN`）。因此系统严格遵循 fail-closed 原则，输出 **`valid_4edges = false`**，在 Model II 刚体模型中**保守保留 $\sigma_{dx,\mathrm{VN}}=\sigma_{dy,\mathrm{VN}}=\sigma_{dR,\mathrm{VN}}=1.50\ \mathrm{mm}$**，绝不人为压低未实测闭环的对齐不确定度。

![VetoNu 四边笛卡尔断层扫描与 VN0/VN1 一致性诊断](stage226_study/hardware_tomo/fig2_vetonu_4edge_cartesian.png)

#### 3.1.4 5D 入射相空间 Halbach 闭合（S2 系统误差从 `38.45%` 压缩至 `8.93%`）

针对 Station-3 外部磁体环带（$r_{\max}\in[95,125)\ \mathrm{mm}$ 相对 $[0,95)\ \mathrm{mm}$ 的双比值 DR），使用仅依赖上游入口状态 $\mathbf{z}_{\mathrm{in}}=(x_{\mathrm{IFT}}, y_{\mathrm{IFT}}, t_{x0}, t_{y0}, \ln p_0)$ 的 5 折 OOF XGBoost 密度比权重（并对照 4D 分位数网格），分电荷与运行期重新评估 Data/FLUKA 闭合度（[`halbach_5d_closure.tsv`](stage226_study/hardware_tomo/halbach_5d_closure.tsv)）：

| 电荷与运行期 | 方法 | FLUKA 有效样本 $N_{\mathrm{eff}}$ | 重加权后最大边际 KS | Data 环带占比 | FLUKA 环带占比 | 双比值 DR (`95–125 mm`) | 绝对非闭合 $|DR-1|$ |
|---|---|---:|---:|---:|---:|---:|---:|
| $\mu^-$ 全 Run 3 | 原始未重加权（Stage 225） | 146,756 | 0.2352 | 0.6146 | 0.4442 | **$1.3836 \pm 0.0083$** | **38.36%** |
| $\mu^-$ 全 Run 3 | 4D 分位数网格 | 75,182 | — | 0.6146 | 0.5417 | $1.1345 \pm 0.0092$ | 13.45% |
| $\mu^-$ 全 Run 3 | **5D OOF XGBoost** | **64,610** | **0.0381** | 0.6146 | 0.5825 | **$1.0550 \pm 0.0090$** | **5.50%** |
| $\mu^-$ Era A / Era B | 5D OOF XGBoost | 62,828 / 60,658 | — | 0.6601 / 0.4941 | 0.6162 / 0.4893 | $1.0712$ / **$1.0099$** | 7.12% / 0.99% |
| $\mu^+$ 全 Run 3 | 原始未重加权（Stage 225） | 48,365 | 0.1394 | 0.5000 | 0.6584 | **$0.7594 \pm 0.0073$** | **24.06%** |
| $\mu^+$ 全 Run 3 | 4D 分位数网格 | 29,719 | — | 0.5000 | 0.4833 | $1.0346 \pm 0.0122$ | 3.46% |
| $\mu^+$ 全 Run 3 | **5D OOF XGBoost** | **31,521** | **0.0407** | 0.5000 | 0.5425 | **$0.9217 \pm 0.0110$** | **7.83%** |
| $\mu^+$ Era A / Era B | 5D OOF XGBoost | 30,683 / 25,383 | — | — | — | $0.9044$ / $1.0383$ | 9.56% / 3.83% |

- **双口径输出**：有效统计量均远超门禁（$N_{\mathrm{eff}}=64{,}610$ / $31{,}521 \gg 5{,}000$），$\sigma_{\mathrm{st3,Halbach}}$ 由 Stage 225 保守口径 **`38.45%`** 降至 5D 光学匹配口径 **`8.93%`**（即 $\max_q(|DR_{5\mathrm{D}}-1|+1\sigma_{\mathrm{stat}})=0.07832+0.01101=8.933\%$，压低 **$4.3\times$**），验证了 Stage 225 中反号的非闭合（$\mu^-$ `1.384` vs $\mu^+$ `0.759`）绝大部分来自 LHC 束流光学相空间差异而非 Halbach 磁体孔径缺失。下游截面分析同时报告 `conservative (38.45%)` 与 `5d_matched (8.93%)` 两套口径。

![Station-3 Halbach 5D 入射相空间重加权闭合诊断](stage226_study/hardware_tomo/fig3_halbach_5d_optics_closure.png)

#### 3.1.5 `V5` 正交 `PS2/PS3` 标记的 `2025/p0013` 效率标定（消除 `-2.38%` 潜在解盲偏差）

在无 `passDownScint` 预切的 `V5 CR-LowPz` 样本上，以正交 `PS2/PS3`（$Q_{\mathrm{raw}}>2.5\ \mathrm{pC}$）+ `Veto2` + `Timing` 标记干净穿越径迹，精确测定了 `2025/p0013`（Vault 有效运行亮度 $49.97\ \mathrm{fb}^{-1}$，占 Era B $149.85\ \mathrm{fb}^{-1}$ 的 $33.35\%$；公式权重采用设计总亮度 $50.01 / 149.85 = 33.37\%$）相对正常 `2025/p0014`（$65.36\ \mathrm{fb}^{-1}$）与 `2026` 的 Vault 预切存活效率（[`p0013_v5_eff_calib.tsv`](stage226_study/hardware_tomo/p0013_v5_eff_calib.tsv)）：

| 运行分组 | 电荷区间 $Q_{\mathrm{PS23}}$ [pC] | 分母有效数 $N_{\mathrm{eff}}$ | 仅 Fit-Q 效率 | **Vault `T456` 效率** | `max(qFit, qRaw)` 修复后效率 |
|---|---|---:|---:|---:|---:|
| **`2025_p0013`** | **全区间 (`all`)** | **1,351** | $71.65\% \pm 1.23\%$ | **$83.79\% \pm 1.00\%$** | **$98.82\% \pm 0.29\%$** |
| `2025_p0013` | `5–25`（类 MIP） | 1,112 | $69.42\% \pm 1.38\%$ | $81.83\% \pm 1.16\%$ | $98.56\% \pm 0.36\%$ |
| `2025_p0013` | `25–60` / `60–150` / `>150`（类簇射） | 143 / 62 / 34 | $82.5\%$ / $83.9\%$ / $76.5\%$ | **$93.01\%$ / $93.55\%$ / $91.18\%$** | $100.0\%$ / $100.0\%$ / $100.0\%$ |
| **`2025_p0014`** | **全区间 (`all`)** | **1,632** | $99.69\% \pm 0.14\%$ | **$99.69\% \pm 0.14\%$** | $99.94\% \pm 0.06\%$ |
| **`2026`** | **全区间 (`all`)** | **344** | $100.00\% \pm 0.29\%$ | **$100.00\% \pm 0.29\%$** | $100.00\% \pm 0.29\%$ |

- **关键交叉验证与 MC 修正因子**：
  - `V5` 实测效率比 $\epsilon_{\mathrm{p0013}}/\epsilon_{\mathrm{p0014}} = \mathbf{0.8405 \pm 0.0101}$；由于高电荷簇射区间（$Q_{\mathrm{PS23}}>25\ \mathrm{pC}$）效率高于单 MIP 区间（`91.2%–93.6%` vs `81.8%`），实测簇射电荷斜率残差 `shower_slope_rel = 9.61%` 被完整纳入不确定度预算；
  - 在 `V4`（$p_{z0}>100\ \mathrm{GeV}$）上执行**匹配 `ps2_q_raw > 2.5 && ps3_q_raw > 2.5` 标签**的亮度归一化通量比闭环核对，实测 `v4_lumi_rate_ratio = 0.8677`，与 `V5` 标定比闭合至 **`v4_rate_closure_ratio = 1.0324`**（$+3.24\%$，残差 $\sigma_{\mathrm{V4}} = 2.72\%$）；而未加 `PS2/PS3` 标签的包容单 MIP `V4` 速率比仅为 `0.2759`（混入了 `p0013` 期间触发/束流条件不同的边缘低电荷径迹，已作为透明诊断记录在案）；
  - 最终按 Era B 亮度加权导出精确 MC 修正因子 **`era_b_p0013_mc_scale = 0.94676`**（修正 `-5.32%` Era-B 损失，彻底消除 `-2.38%` [$(0.94676-1)\times 149.85/335.92=-2.375\%$] 全 Run 3 潜在解盲偏差）与综合相对不确定度 **`era_b_p0013_rel_unc = 3.54%`**（较此前无匹配标签口径 `20.19%` 压缩 $5.7\times$）。

![2025/p0013 V5 PS2/PS3 效率标定与 V4 匹配标签闭合验证](stage226_study/hardware_tomo/fig4_p0013_v5_ps23_calib.png)

---

### 3.2 WP2：多控制区经验贝叶斯本底加固与截面引擎 V2

#### 3.2.1 输入配置、执行命令与运行性能

- **执行命令**（Env B `LCG_109_cuda`，严格单核 CPU + 独占本地 Tesla T4 GPU）：
  1. 13/13 合成验证套件：`python3 AnalysisZipFramework/scripts/test_s226_xsec_and_bkg.py --synthetic-only`（实测墙钟 **`38.67 s`**，1,000-Toy 336-bin GPU BB-Lite 仅 `0.766 s`）；
  2. 全量真实 SoA 验证与产物生成：`python3 AnalysisZipFramework/scripts/test_s226_xsec_and_bkg.py --soa-dir <local_soa_cache> --hardware-tomo workbook/stage226_study/hardware_tomo/summary.json --out-dir workbook/stage226_study/bkg_and_engine`（实测墙钟 **`388.47 s`**，其中 1,000-Toy 336-bin GPU 覆盖率仅 **`1.89 s`**，`rc=0`，全部 5/5 门禁 PASS，详细数据见 [`bkg_and_engine/summary.json`](stage226_study/bkg_and_engine/summary.json)）。

#### 3.2.2 六项本底与引擎核心修复汇总

1. **`B0_quiet` $r_{\mathrm{vn}}<120\ \mathrm{mm}$ 与几何匹配修复（中心值压低 `1,820×–3,213×`，UL90 压低 `408×–554×`）**：剔除 `REG_CR_LOWPZ_OUTER` 中位于 $r_{\mathrm{vn}}\in[120,180)\ \mathrm{mm}$ 的越界擦边缪子，严格在目标 WP 几何内部结合 `V5` 未抽样/抽样精确泊松似然（$p_{\mathrm{eff}}=0.005$ 原始整数计数，严禁 `round(200*k)`）评估单板漏检与双板直接静默上限，`B0_quiet` 从 Stage 225 的 `8.426 / 9.867 UL90` 骤降至 **`0.00316 / 0.01913 UL90`**（`WP_S226_MultiCat_336`）、**`0.00463 / 0.02419 UL90`**（`WP_Global_BDTDistilled`）与 **`0.00262 / 0.01782 UL90`**（WP3 Flagship）。
2. **`CR-Geom-Far` $3\times 3$ 诊断矩阵与 `t0_quiet` `4,408 vs 112.19` 擦边缪子 `27×` 径向证明**：
   - 在完全非盲的 `CR-Geom-Far` 区域（[`cr_geom_far_3x3_audit.tsv`](stage226_study/bkg_and_engine/cr_geom_far_3x3_audit.tsv)），延迟区 `z1` 观测 `5` vs GENIE `14.39`（$p_{\mathrm{lower}}=0.00424$），`z2` 观测 `1` vs GENIE `5.93`（$p_{\mathrm{lower}}=0.01850$），合计 `6 vs 20.32`（$p_{\mathrm{lower}}=2.03\times 10^{-4}$）；而静默区 `t0_quiet` 竟观测到 **`4,408` vs GENIE `112.19`**（$39.29\times$，`W_rmax` 为 `3,469 vs 104.74`，`W_rift_excl` 为 `936 vs 7.44`）。
   - **关键物理发现**：清理临时缓存前在实时 SoA 上对 `CR-Geom-Far t0_quiet` 进行的 $r_{\mathrm{vn}}$ 径向切片诊断显示，Data/GENIE 比值随 $r_{\mathrm{vn}}$ 呈现高达 **`27×`** 的单调陡升（$r_{\mathrm{vn}}\in[0,60)\ \mathrm{mm}$ 仅 `76/20.6 = 3.7×`，而在 $r_{\mathrm{vn}}\in[115,120)\ \mathrm{mm}$ 飙升至 `1,874/18.8 = 99.7×`，且 `71.5%` 聚集于 $r_{\mathrm{vn}}\ge 105\ \mathrm{mm}$ 及 $x_{\mathrm{vn}}\in[+86,+117]\ \mathrm{mm}$ 磁偏转外缘），铁证如山地说明磁盘记录的 `grazing_muon_excess_t0q = 4,295.8` 个超额 `t0_quiet` 事例是**擦过 VetoNu 边缘的漏检缪子**（$\mu_{\mathrm{graz}}\ge 0$），而非 $39\times$ 中微子过量！通过在 `solve_profiled_lambda_nf_far` 中解析剖面掉非负擦边分量 $\hat{\mu}_{\mathrm{graz}}\ge 0$，得到精确无偏外区尺度 $\hat{\lambda}_{\mathrm{nf,far}}=1.000 \pm 0.500$，将 `CR-LowPz 4-Corner` 闭环拉偏从异常的 `-25.7σ` 直接修正至 **`-1.26σ`（PASS）**。

![CR-Geom-Far 3×3 非盲诊断矩阵与擦边缪子径向分离](stage226_study/bkg_and_engine/fig1_cr_geom_far_3x3_deficit.png)

3. **RF 梳状滤波 `Neg-Mirror` 与 2-MIP 早到堆积物理解析**：
   - 在 `Neg-Mirror` 负时间侧补齐与正向对称的负向 RF 束团梳状剔除（$-k\cdot 24.950741\ \mathrm{ns}, k=1..6, \pm 2.5\ \mathrm{ns}$）及 `-140 ns` 下界，并强制执行与信号区一致的下游时间质量 `FLAG_DOWN_OK & FLAG_DOWN_A/B_VALID`。
   - **实测净化效果**：磁盘持久化记录（[`energy_mdn_joint_xsec/summary.json`](stage226_study/energy_mdn_joint_xsec/summary.json)）显示，在施加 `FLAG_DOWN_OK` 之后，负向 RF 梳状滤波将 `unnotched_legacy.nm_A` 从 **`843 -> 16`**（压低 **`52.7×`**，RF 峰区内 `nm_A_rf = 569`）；叠加 `FLAG_DOWN_OK` 前后的实时 SoA 诊断对比显示，RF 峰区由 `6,338 -> 569`、梳状外双边负时间区 `nm_A` 由 `3,680 -> 16`（总压低 **`230×`**）！逐事例核查证实剩余 `16/16` 个事例全部是双板高电荷 **2-MIP 早到堆积缪子**（$q_0\ge 145\ \mathrm{pC}, q_1\ge 158\ \mathrm{pC}$，因前沿叠加以致时间系统偏早、不可能偏移至正延迟区）；在单 MIP 区（$q_{\max}<1.35\ \mathrm{MIP}$）实测 **`nm_A = 0`**，关联因子 $c_{t0,\mathrm{eff}}=1.05$（同时透明保留包容口径 `kappa_negmirror_notched = 999.73`，由 Stage 225 的 `40,673` 下降 $40.7\times$）。
4. **分层经验贝叶斯（EB）`r_vn` 收缩 + 同时多控制区泊松-伽马本底引擎（`UL90` 收紧 `3.0×–3.6×`）**：
   - 以平滑分层 Gamma-Poisson 经验贝叶斯模型替代 Stage 225 的二元 `b1_rvn_pooled` 悬崖（合成门禁实测边界跃变仅 `0.0219%`）；
   - 将稀疏 `CR-Geom-Far`（$T\approx 19.4$）与 `E_max` 内部未抽样 `CR-LowPz-InEmax`（磁盘持久化的 WP3 D2-TOF Flagship 口径实测 `V5` 2-hit 延迟 **`k_raw = 8 vs 7.540` GENIE，$+0.17\sigma$ 高度一致，$T = 2.729 \pm 35\%$**；WP2 原始 `dt` 口径下实时诊断为 `9 vs 7.53`，$+0.5\sigma$）联合纳入同时泊松-伽马似然，并启用 2025–2026 `VetoGm` 擦边上限（`881,496` 原始低动量事例中 `0` 例静默擦边，$p_{\mathrm{graz}}^{\mathrm{UL90}}=2.61\times 10^{-6}$）与逐 WP 直接计算的 `B5` `Zone-A` 分母。
   - **实测对比**（[`bkg_multicr_vs_s225.tsv`](stage226_study/bkg_and_engine/bkg_multicr_vs_s225.tsv) 与 WP3 [`wp_4matrix_master.tsv`](stage226_study/energy_mdn_joint_xsec/wp_4matrix_master.tsv)）：

| 工作点 | 评估套件 | `B0_quiet` 中心 / UL90 | `B1` (EB) | `B3_1h` / `B3_2h` UL90 | **Stage 226 Multi-CR `B_tot` / `UL90`** | **Stage 225 Far-Only `B_tot` / `UL90`** | UL90 收紧倍率 | `fast` vs 冻结似然最大差 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `WP_Global_BDTDistilled` | WP2 套件 | `0.00463 / 0.02419` | `0.0509` | `1.372 / 7.155` | **`1.245 / 7.400`** | `0.0625 / 26.894` | **$3.63\times$** | **`3.28e-11`** |
| `WP_S226_MultiCat_336` | WP2 套件 | `0.00316 / 0.01913` | `0.0823` | `1.788 / 9.323` | **`1.635 / 9.660`** | `0.0940 / 34.874` | **$3.61\times$** | **`1.89e-11`** |
| `WP_S225_RectUnfold_BB` | WP3 套件 | `0.00350 / 0.02308` | — | — | **`0.108 / 12.128`** | `— / 36.310` | **$2.99\times$** | `3.42e-08` |
| `WP_S226_MDN_JointUnfold_Flagship` | WP3 套件 | `0.00262 / 0.01782` | `0.108` (`B14`) | `3.110 / 11.897` | **`0.111 / 12.453`** | `— / 37.267` | **$2.99\times$** | `4.01e-08` |

![Stage 226 多控制区经验贝叶斯本底与 Stage 225 单控制区 UL90 对比](stage226_study/bkg_and_engine/fig2_bkg_multicr_comparison.png)

5. **三项非循环闭环检验（3/3 PASS）**（[`multicr_closure.tsv`](stage226_study/bkg_and_engine/multicr_closure.tsv)）：

| 非循环闭环检验项 | 观测值 (`obs`) | 预测值 (`pred`) | 预测总误差 (`err`) | Pull ($\sigma$) | 门禁结论 |
|---|---:|---:|---:|---:|:---:|
| **`CR-LowPz 4-Corner`**（低动量双角外推预测高动量 `CR-Geom-Far`） | `6.0` | `20.32`（全由剖面 GENIE 贡献） | `11.35` | **`-1.26σ`** | **PASS** |
| **`Neg-Mirror` 奇偶 Run 拆分**（偶数 Run 测 $\kappa=1{,}195.7$ 预测奇数 Run） | `7.0` | `10.14` | `5.61` | **`-0.56σ`** | **PASS** |
| **`FLUKA MC` 端到端闭环**（MC 内 $T_{\mathrm{SR/CR}}=24.48$ 预测信号区延迟） | `0.0` | `0.00` | `24.50` | **`0.00σ`** | **PASS** |

6. **引擎 V2 六项结构升级与全部数学验证门禁（100% PASS）**：
   - 将多通道缪子本底模板替换为实测 `CR-LowPz / 5D-FLUKA / NonColl` 数据驱动模板，并解耦为 `B0_quiet_Norm`、`B14_Muon_Norm/Shape`、`B5_Acc_Norm` 三个独立系统误差；
   - 拆分 `B_nu_nf` 为上游径向钨靶（`RadialW`）与下游铅墙/磁铁（`DownstreamPbMag`）2-分量，并为 `B_nu_ot` 增加非弹性度形状自由度；
   - 修复 `Upgrade_2025_2026_Bridge` 中的 `np.abs(calonu_vec_base)` 为**有符号父类别平滑模板**（合成检验确认细化分箱求和差为 **`7.11e-15`**，完全消除 `478.03` 的噪声整流膨胀），并在保持 S3 亮度雅可比（`1.95959%` 相关 + `1.00%` 不相关 = `2.200%`）的前提下精确注入 WP1 `era_b_p0013_mc_scale = 0.94676`（`rel_unc = 3.54%`）；
   - **历史锚点一致性与机器精度**（[`parity_and_1000toy_coverage.tsv`](stage226_study/bkg_and_engine/parity_and_1000toy_coverage.tsv)）：`S0` (`S_tot=1317.739`, `6.250%` vs 参考 `6.242%`, 差 `0.0075%`)、`WP_Primary` (`S_tot=1377.336`, `6.248%` vs `6.266%`, 差 `0.0178%`)、`S224 WP_Global_BDTDistilled` (`6.213%` vs `6.217%`, 差 `0.0046%`)、`S225 RectUnfold`（引入 `p0013` 3.54% 与 5D Halbach 后 `M1=5.373% > M2=5.079%`）；Woodbury vs 显式逆矩阵最大绝对偏差 **`2.50e-16`**，BB-Lite Asimov 零偏误差 **`0.0`**；
   - **WP2 `m_eff=336` 1,000-Toy 覆盖率与 6/6 模型外伪数据闭环**（[`fake_data_6x6_closure.tsv`](stage226_study/bkg_and_engine/fake_data_6x6_closure.tsv)）：
     - 1,000-Toy Cash-Poisson + BB-Lite（GPU 耗时 **`1.89 s`**）：**`1,000/1,000` 全收敛**（$\max\|\nabla\|_\infty = 9.97\times 10^{-9}$），**`cov68 = 69.4%`**、**`cov95 = 95.2%`**、30-bin 均值覆盖 `68.08% / 95.30%`，玩具偏差 **`+0.104%`**（全部命中目标门禁）；
     - 6/6 伪数据闭环（覆盖 `FTF_BIC/FTFP_INCLXX`、`SIBYLL/QGSJET`、$\pm 25\%$ 反号 `RadialW/Pb` 扰动、`IFT +2 mm`、`Halbach +1.5σ`）：**`6/6` 收敛通过**，总截面拉偏 $|\mathrm{pull}| \in [0.0003, 0.336]$，30-bin 中位绝对拉偏 `0.048–0.087`，$\chi^2/\mathrm{ndof} \in [0.014, 0.028]$。

![WP2 336-bin 1,000-Toy Cash-Poisson + BB-Lite 覆盖率与零偏检验](stage226_study/bkg_and_engine/fig3_1000toy_bblite_coverage.png)

---

### 3.3 WP3：`Vault-28` 平先验 MDN、联合选择展开与四矩阵精度总表

#### 3.3.1 执行命令与时间账本

- **执行命令**（Env B `LCG_109_cuda`，严格单核 CPU + 独占本地 Tesla T4 GPU，零代码修改）：
  `python3 AnalysisZipFramework/scripts/s226_energy_mdn_and_joint_xsec.py --soa-dir <local_soa_cache> --hardware-tomo workbook/stage226_study/hardware_tomo/summary.json --out-dir workbook/stage226_study/energy_mdn_joint_xsec`
- **端到端耗时账本**（总墙钟 **`8,670.56 s`** = `2.41` CPU-h，`ExitCode=0`，详见 [`energy_mdn_joint_xsec/summary.json`](stage226_study/energy_mdn_joint_xsec/summary.json)）：SoA 加载 `0.05 s`、D2-TOF `74.95 s`、Gate 1 盲化与锚点 `339.87 s`、Gate 2 特征审计 `160.58 s`、Gate 3A 平先验 MDN `668.31 s`、Gate 3B 3-Class/ABCDisCoTEC/TreeSHAP `1,270.77 s`、Gate 4 `neos`-INFERNO V2 (`192.33 s`) + 多控制区本底冻结 `2,558.71 s`、Gate 5 四矩阵评估 `2,199.39 s` + 1,000-Toy `12.56 s` + 6/6 伪数据 `257.60 s`（总 `3,575.91 s`）、5 幅高清绘图 `6.49 s`。

#### 3.3.2 Gate 2 特征域偏移隔离与 `tim_q_offhem_clean` 突破

- **历史顽疾根治**：经 WP1 2D 叶片分界对齐（$\Delta y_{\mathrm{tim}} = y_{\mathrm{trig}} - y_{\mathrm{mid}}^{\mathrm{sample}}(x_{\mathrm{trig}})$）、重叠区置零（$|\Delta y_{\mathrm{tim}}|\le 3.0\ \mathrm{mm}$ 不再取 `min(bot,top)`）及 `q98` 基底噪声死区校准后，`log1p_tim_q_offhem_clean_mip` 在 5D 重加权 `CR-Prompt` 上的 Data vs FLUKA 域偏移：
  - **KS 距离**：从 Stage 225 旧版的 **`0.73575`** 暴降至 **`0.03380`**（下降 **$21.8\times$**，远低于 `< 0.05` 严格门禁！）；
  - **域分类器 AUC**：从旧版的 **`0.79356`** 收敛至 **`0.48249`**（$|\mathrm{AUC}-0.5|=0.0175 < 0.03$ PASS！）。
- **Gate 2 全特征隔离清单**：`Vault-28` 中 **`24 / 28`** 个特征通过双区审计进入 CLEAN 集合（`4` 个在 `CR-Prompt` 5D KS $\ge 0.12$ 处自动 fail-closed 隔离：`lead_q [0.2448]`、`q_over_p0 [0.2457]`、`lead_chi2_ndf [0.1244]`、`bend_y_ps0_ift [0.2035]`，其中电荷符号 `lead_q` 仅用于正负中微子精确划分，不进入能量/簇射回归）；`Expert M` 中 `13` 个 CLEAN、`9` 个自动隔离（含波形宽度 `w0/w1/w_max/w_min` 及 `dq_pileup_max_mip`）。

#### 3.3.3 `Vault-28` 平先验 3-正态残差 MDN、ABCDisCoTEC 与 `B_nf` 纵向分离

在全 `S1` 信号（`N_S1 = 157,924`，`Zone-A + Zone-B` 条件化输入 `is_zone_b` 与 `log1p_vn_q_max_mip_zb`）上训练 5 折 Run 分组 OOF 平先验 3-正态残差 MDN（Stage 199 平 $\ln E_\nu$ 权重 + Stage 99 温度校准 $b=-0.00362, T=0.98933$），全部关键指标如下（[`mdn_calibration_and_g4.tsv`](stage226_study/energy_mdn_joint_xsec/mdn_calibration_and_g4.tsv)）：

| 物理/机器学习指标 | 实测值 | 对照基准 / 门禁目标 | 判定 |
|---|---:|---:|:---:|
| **PIT 均匀性 KS（平先验主口径 / 自然能谱）** | **`0.01808`** / `0.01198` | `< 0.02` | **PASS** |
| **OOF 后验覆盖率 `cov68` / `cov90`（平先验）** | **`66.93%`** / **`89.70%`** | `~68.0% / ~90.0%` | PASS |
| **OOF 后验覆盖率 `cov68` / `cov90`（自然能谱）** | `67.76%` / `90.36%` | `~68.0% / ~90.0%` | PASS |
| **6-bin 宏平均 $\mathrm{RMSE}(\ln E_\nu)$** | **`0.35622`** | $p_{z0}/0.8$ 基线 `0.53746`（**$-33.7\%$**） | PASS |
| `100–300 GeV` 能量均值偏置 $\Delta\ln E_\nu$ | `+0.03454` | 无向上收缩偏置（$\sim 0$） | PASS |
| **6-bin 对角线纯度 (`diag6`)** | **`73.94%`** | Stage 225 `Vault-14 7-Class` `72.84%`（**$+1.10\ \mathrm{pp}$**） | PASS |
| **Stage-140 三分层纯度 (`S_lowY / S_midY / S_disp`)** | **`83.94% / 81.90% / 53.95%`** | 清晰隔离高纯低-$y$ 与高色散尾部 | INFO |
| **物理通量加权 G4 模型不变性（`FTF_BIC`）** | **`74.173%`**（$\Delta = +0.237\%$） | $|\Delta| < 0.25\%$ | **PASS** |
| **物理通量加权 G4 模型不变性（`FTFP_INCLXX`）** | **`74.105%`**（$\Delta = +0.170\%$） | $|\Delta| < 0.25\%$ | **PASS** |
| **Model 1A (`Expert M` / `Expert G`) 与 Model 1B 宏 AUC** | `0.9981` / `0.9523` / `0.9890` | 3-分类联合判别 | INFO |
| **ABCDisCoTEC 判别 AUC / 实测 $\kappa_{\mathrm{BDT}}$** | **`0.9993`** / **`0.1506`** | 高判别力但硬切割时仍存在 ABCD 关联 | INFO |
| **`B_nf` 上游径向钨靶 vs 下游铅墙/磁铁分离 AUC（$\mathcal{R}_{\mathrm{V1/V2}}$）** | **`0.9167`** | `> 0.65`（`Cat 3a thr=0.35`, `R_v1_v2 thr=-0.838`） | **PASS** |
| **全偏移视图动态重评分审计（14 M1 + 22 M2 视图）** | 100% 有限（`0` NaN） | `max|dy_hat(scint_up - scint_dn)| = 0.32169` | **PASS** |

![Vault-28 平先验 3-正态残差 MDN PIT 校准、Stage-140 纯度与 G4 不变性](stage226_study/energy_mdn_joint_xsec/fig1_mdn_pit_and_purity.png)

#### 3.3.4 `neos`-INFERNO V2 梯度验证、冻结工作点与 `3ClassBDT_Cut_Fixed` 诚实失败证明

- **`neos`-INFERNO V2 端到端优化**（墙钟 `192.33 s`，完整参数见 [`frozen_s226_wps.yaml`](stage226_study/energy_mdn_joint_xsec/frozen_s226_wps.yaml)）：在全部 157,924 真实 GENIE 事例上，采用 $C^\infty$ 软上界 `_neos_soft_gates_view_v2` 后，解析自动微分与 4 阶中心差分梯度最大偏差仅为 **`1.337e-9 << 1e-8`**（PASS）。优化并对齐至物理网格后的边界全部严格位于 $E_{\max}$ 内部：$r_{\mathrm{tgt}}=(68.0, 101.5, 117.0)\ \mathrm{mm}$、$r_{\max,\mathrm{core}}=98.0\ \mathrm{mm}$、$r_{\max,0}=108.0\ \mathrm{mm}$、$\kappa_{\mathrm{flare}}=4{,}000.0\ \mathrm{mm\cdot GeV}$、$\theta_{\max}=35.0\ \mathrm{mrad}$、$r_{\mathrm{trig}}<102.5\ \mathrm{mm}$、$r_{\mathrm{IFT}}<117.0\ \mathrm{mm}$。
- **诚实失败证明（`WP_S226_3ClassBDT_Cut_Fixed`）**：即使修复了 Stage 225 的 `eta_2d=1.0` 硬编码错误并引入 `ABCDisCoTEC`，单一硬截断 1-Cat BDT 工作点（$p_{\mathrm{sig}}\ge 0.40 \land p_{\mathrm{abcd}}\ge 0.45$）在真实数据上仍会拒绝 `100%` 的合成 $B\times C$ 对（`eta_2d_mean = 0.0`）并使 `CR-LowPz` 内正时缪子分母几乎坍缩为零，导致 `B0_quiet_UL90 = 301,638`（总截面误差爆表至 `13,102%`）。这一 fail-closed 诊断以实测数据证明：**硬切割 BDT 选择会摧毁数据驱动本底控制区与信号区之间的几何传递分母**，而基于解析几何分区的多类别矩形展开能将 `B0_quiet_UL90` 稳定锁死在 `<= 0.023`。

#### 3.3.5 四矩阵完整对照总表（`Model I / II` $\times$ `Conservative / 5D-Matched`）

下表完整汇总 [`wp_4matrix_master.tsv`](stage226_study/energy_mdn_joint_xsec/wp_4matrix_master.tsv) 中 6 个核心工作点在全部 4 套系统误差矩阵下的实测结果（`uses_redq=0` 适用于所有现代工作点）：

| 工作点（`M_reco`, `S_tot`） | 矩阵口径 | `B_tot` / `B_UL90` (S225 Far) | `stat` [%] | **包含截面总误差 [%]** | `Det_Sel` [%] | `Upgrade_Br` [%] | `ZoneB_Bkg` [%] | `mean30` 无正则 [%] | `mean30` Tikhonov [%] | $\mathrm{cond}(M)$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `S0` (`30`, `1283.15`, `redq=1`) | M1-Cons / M2-5D | `0.0 / 0.0` | 3.221 | `6.268` / `5.392` | `4.353` / `2.956` | 1.106 | — | `31.99` / `31.79` | `21.46` / `21.16` | 3.020 |
| `WP_Primary` (`30`, `1341.08`, `redq=1`) | M1-Cons / M2-5D | `1.65 / 3.93` | 3.174 | `6.246` / `5.364` | `4.361` / `2.962` | 1.090 | 0.142 | `31.64` / `31.43` | `21.28` / `20.97` | 3.038 |
| `WP_Global_BDTDistilled` (`30`, `1321.76`) | M1-Cons / M2-5D | `0.058 / 8.19` (`24.74`) | 3.181 | `6.249` / `5.384` | `4.331` / `2.947` | 1.060 | 0.495 | `31.55` / `31.34` | `21.26` / `20.96` | 3.029 |
| **`WP_S225_RectUnfold_BB`** (`980`, `1604.17`) | **M1-Cons** | `0.108 / 12.13` (`36.31`) | 2.719 | **`4.921`** | 2.528 | 1.415 | 0.374 | **`23.64`** | **`17.83`** | **2.761** |
| **`WP_S225_RectUnfold_BB`** (`980`, `1604.17`) | **M1-5D** | `0.108 / 12.13` (`36.31`) | 2.719 | **`4.908`** | 2.523 | 1.415 | 0.374 | **`23.62`** | **`17.81`** | 2.761 |
| **`WP_S225_RectUnfold_BB`** (`980`, `1604.17`) | **M2-Cons** | `0.108 / 12.13` (`36.31`) | 2.719 | **`4.724`** | 2.147 | 1.415 | 0.374 | **`23.56`** | **`17.70`** | 2.761 |
| **`WP_S225_RectUnfold_BB`** (`980`, `1604.17`) | **M2-5D** | `0.108 / 12.13` (`36.31`) | 2.719 | **`4.697`** | **2.135** | 1.415 | 0.374 | **`23.54`** | **`17.68`** | 2.761 |
| `WP_S226_MultiCat_Analytic` (`480`, `1749.20`) | M1-Cons / M1-5D | `0.111 / 12.45` (`37.27`) | 2.685 | `5.144` / `5.078` | `2.903` / `2.846` | 1.397 | 0.375 | `27.59` / `27.57` | `18.72` / `18.70` | 3.238 |
| `WP_S226_MultiCat_Analytic` (`480`, `1749.20`) | M2-Cons / M2-5D | `0.111 / 12.45` (`37.27`) | 2.685 | `4.931` / `4.858` | `2.427` / `2.378` | 1.397 | 0.375 | `27.51` / `27.49` | `18.59` / `18.56` | 3.238 |
| **`WP_S226_MDN_JointUnfold_Flagship`** (`336`, `1749.20`) | **M1-Cons** | `0.111 / 12.45` (`37.27`) | **2.630** | **`5.321`** | 2.960 | 1.545 | **0.358** | `25.00` | `18.45` | 3.570 |
| **`WP_S226_MDN_JointUnfold_Flagship`** (`336`, `1749.20`) | **M1-5D** | `0.111 / 12.45` (`37.27`) | **2.630** | **`5.243`** | 2.884 | 1.545 | **0.358** | `24.97` | `18.42` | 3.570 |
| **`WP_S226_MDN_JointUnfold_Flagship`** (`336`, `1749.20`) | **M2-Cons** | `0.111 / 12.45` (`37.27`) | **2.630** | **`5.088`** | 2.508 | 1.545 | **0.358** | `24.90` | `18.31` | 3.570 |
| **`WP_S226_MDN_JointUnfold_Flagship`** (`336`, `1749.20`) | **M2-5D** | `0.111 / 12.45` (`37.27`) | **2.630** | **`5.001`** | 2.441 | 1.545 | **0.358** | `24.87` | `18.27` | 3.570 |
| `WP_S226_3ClassBDT_Cut_Fixed` (`30`, `1783.57`) | M1-Cons / M2-5D | `38.65 / 301,695` | 2.658 | `13,102` (fail-closed) | `10.55` / `3.41` | 1.727 | `13,102` | `14,282` | `29.59` / `27.50` | 3.601 |

![Stage 226 四矩阵综合对比总览](stage226_study/energy_mdn_joint_xsec/fig4_4matrix_summary.png)

#### 3.3.6 精确 7 步消融瀑布（揭示 `Step 3` vs `Step 4` 的真实物理权衡）

为了厘清为何施加 Stage 226 修复后的 `WP_S225_RectUnfold_BB`（980-bin）达到历史最佳 **`4.697%`（M2-5D）** 与 `17.68%` Tikhonov，而紧凑的 `WP_S226_MDN_JointUnfold_Flagship`（336-bin）为 **`5.001%`（M2-5D）** 却创下最佳统计误差（`2.630%`）与历史最佳 `100–1000 GeV` 电弱比值（`7.694%`），下表给出逐项累加的 7 步消融瀑布（[`ablation_waterfall_s225_to_s226.tsv`](stage226_study/energy_mdn_joint_xsec/ablation_waterfall_s225_to_s226.tsv)）：

| 步序 | 累计升级内容 | 模型 | 统计误差 [%] | 包含截面总误差 [%] | 增量 $\Delta_{\mathrm{inc}}$ [pp] | `mean30` 无正则 [%] | 增量 $\Delta_{30}$ [pp] | `mean30` Tikhonov [%] | $\mathrm{cond}(M)$ |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| **0** | `Step0_S225_Anchor_RectUnfold_BB`（980b, 旧本底, 无 `p0013`） | M1 | 2.683 | **4.961** | `0.000` | 23.374 | `0.000` | 17.683 | 2.748 |
| **1** | `+ Hardened Multi-CR Bkg + B0_quiet Fix` | M1 | 2.683 | **4.900** | **`-0.061`** | 23.352 | **`-0.022`** | 17.657 | 2.748 |
| **2** | `+ Unbiased Bridge + p0013 V5 Scale (0.94676 ± 3.54%)` | M1 | 2.719 | **4.921** | `+0.020` | 23.639 | `+0.287` | 17.827 | 2.761 |
| **3** | **`+ Consolidated m_eff=336 (160 Era-Merged) + Cat3a/3b`（仍用 V14 7C）** | M1 | 2.730 | **5.367** | **`+0.447`** | **25.539** | **`+1.900`** | **19.089** | 2.875 |
| **4** | **`+ Vault-28 Flat-Prior MDN + Stage-140 (S_lowY/S_midY/S_disp)`** | M1 | 2.728 | **5.288** | **`-0.079`** | **25.151** | **`-0.387`** | **18.604** | 2.942 |
| **5** | `+ neos-INFERNO V2 Bounds (S_tot = 1749.2)` | M1 | **2.630** | **5.321** | `+0.032` | **24.998** | **`-0.154`** | **18.453** | 3.570 |
| **6** | `+ Halbach 5D-Matched (38.45% -> 8.93%)` | M1 | 2.630 | **5.243** | **`-0.077`** | 24.972 | **`-0.026`** | 18.417 | 3.570 |
| **7** | `+ Model II Rigid Alignment` | **M2** | **2.630** | **5.001** | **`-0.243`** | 24.873 | **`-0.099`** | 18.269 | 3.570 |

> **关键物理洞察**：消融瀑布清晰揭示了两大反向效应的叠加——
> 1. **净增益明确为正的物理升级**：Multi-CR 本底加固（`-0.061 pp`）、**`Vault-28` 平先验 MDN + Stage-140**（在完全相同 `m_eff=336` 布局下净降包含误差 **`-0.079 pp`**、净降无正则 30-bin **`-0.387 pp`**、净降 Tikhonov 30-bin **`-0.485 pp`**！）、5D Halbach（`-0.077 pp`）与 Model II（`-0.243 pp`）全部贡献确定性精度收益；`p0013` 标定（`Step 2`）虽然因如实计入 `-5.32%` Era-B 效率损失与 `3.54%` 桥接误差而付出 `+0.020 pp` 名义成本，但根除了 `-2.38%`（精确值 `-2.375%`）的真实解盲偏差。
> 2. **为何 `Step 3` 合并 Era 付出 `+0.447 pp`**：将 `m_eff` 从 `980` 压缩至 `336` 时，为控制分箱数而把 160 个分箱（包括 `S_disp`、`Cat 2b`、`Cat 3a/3b` 与 `Delayed`）的 Era A / Era B 进行了合并；这虽将总箱数压缩 $2.9\times$，却损失了 Era A（无 `p0013` 损失）与 Era B（含 `p0013` 损失与 `Upgrade_Bridge`）之间的交叉原位剖面约束（使 `Upgrade_Bridge` 从 `1.415%` 升至 `1.545%`、`Detector_Selection` 从 `2.528%` 升至 `2.960%`）。这也直接指明了 Stage 227 的最优解：**在 `~500–600` 分箱的 Era-split 网格上叠加 `Vault-28 MDN + Stage-140`，将兼得两者的全部优势，有望一举突破 `4.6%` 包含误差与 `17.0%` Tikhonov！**

![Stage 225 到 Stage 226 七步累计消融瀑布](stage226_study/energy_mdn_joint_xsec/fig2_ablation_waterfall.png)

![30-bin 无正则与 Tikhonov 逐箱误差对比（Stage 226 vs Stage 225）](stage226_study/energy_mdn_joint_xsec/fig3_30bin_unreg_vs_s225.png)

#### 3.3.7 闭环、1,000-Toy 覆盖率、电弱比值与计算加速

- **6/6 模型外伪数据闭环**（[`fake_data_closure.tsv`](stage226_study/energy_mdn_joint_xsec/fake_data_closure.tsv)）：`WP_S226_MDN_JointUnfold_Flagship` 在全部 6 个极端失配伪数据用例下 **`6/6` 收敛通过**，总截面拉偏依次为 `+0.011, +0.359, +0.085, +0.330, +0.012, +0.362`（最大 $|\mathrm{pull}|=0.362 < 1.0$），30-bin 中位绝对拉偏 `0.055–0.082`，$\chi^2/\mathrm{ndof}\in[0.016, 0.026]$。
- **WP3 1,000-Toy 覆盖率透明披露**（`m_eff=336`，`seed=20261441`，GPU `12.56 s`）：
  - **覆盖率精准命中名义值**：**`cov68 = 67.80%`**（目标 `[66.5%, 69.5%]`）、**`cov95 = 95.00%`**（目标 `[93.8%, 96.2%]`），30-bin 均值覆盖 **`68.61% / 95.14%`**；
  - **透明披露收敛与偏置边界现象**：`988 / 1,000` 玩具严格收敛，另有 **`12 / 1,000`** 个极端低计数边界玩具未达严格梯度容差（`max_grad_inf = 2.60`），致使整体 `toy_bias_pct = +0.408%`（略高于 `< 0.20%` 门禁，导致 `cov_1000.gate_passed = false`）。这一现象源于 `Flagship` 的 Stage-140 极稀疏尾部格点与牛顿步长边界碰撞（而 WP2 无稀疏 MDN 尾箱的 336-bin 套件实现 `1,000/1,000` 全收敛与 `+0.104%` 偏置），列为 Stage 227 优先优化器修复项。
- **电弱螺旋度比值 $\sigma(\bar{\nu}_\mu)/\sigma(\nu_\mu)$**（[`ew_ratios.tsv`](stage226_study/energy_mdn_joint_xsec/ew_ratios.tsv)）：

| 工作点（`M2-5D` 口径） | 能量区间 | 中心比值 | 统计误差 [%] | 系统误差 [%] | **总相对误差 [%]** | 系统误差抵消率 [%] |
|---|---|---:|---:|---:|---:|---:|
| `S0` (30-bin) | `100–1000 GeV` | 0.3079 | 9.486 | 3.741 | `10.197` | 76.58% |
| `WP_Global_BDTDistilled` (30-bin) | `100–1000 GeV` | 0.3079 | 9.349 | 3.752 | `10.074` | 76.26% |
| `WP_S225_RectUnfold_BB` (30-bin) | `100–1000 GeV` | 0.3079 | 7.634 | 1.699 | `7.820` | 93.27% |
| **`WP_S226_MDN_JointUnfold_Flagship` (30-bin)** | `100–300 GeV` | 0.3478 | 16.577 | 2.905 | **`16.829`** | **91.29%** |
| **`WP_S226_MDN_JointUnfold_Flagship` (30-bin)** | `300–1000 GeV` | 0.2891 | 9.360 | 2.413 | **`9.666`** | **86.55%** |
| **`WP_S226_MDN_JointUnfold_Flagship` (30-bin)** | **`100–1000 GeV`** | **0.3079** | **7.443** | **1.947** | **`7.694`（历史最佳！）** | **92.70%** |
| `WP_S226_MDN_JointUnfold_Flagship` (35-bin, 3ST) | **`> 1 TeV`** | **0.2930** | 20.960 | 12.590 | **`24.451`** | 1.48% |
| `WP_S226_MDN_JointUnfold_Flagship` (35-bin, 3ST) | `全 > 100 GeV` | 0.3036 | 7.124 | 3.574 | **`7.971`** | 71.92% |

![电弱螺旋度比值 σ(ν̄μ)/σ(νμ) 精度与系统误差抵消对比](stage226_study/energy_mdn_joint_xsec/fig5_ew_ratios.png)

- **计算效率基准（相对 Stage 221 基线）**（[`speedup_table.tsv`](stage226_study/energy_mdn_joint_xsec/speedup_table.tsv)）：

| 阶段 / 任务 | 对照基线口径 | 墙钟时间 [s] | 累计 CPU 核时 [CPU-h] | 相对对应 S221 基线墙钟加速 | 相对对应 S221 基线 CPU 核时加速 |
|---|---|---:|---:|---:|---:|
| `Stage221_E2E_Baseline` | E2E 全流程基线（`15,840.0 s / 722.04 CPU-h`） | 15,840.0 | 722.04 | $1.0\times$ | $1.0\times$ |
| `Stage225_WP3_E2E` | 相对 `Stage221_E2E_Baseline` | 885.0 | 0.2458 | $17.9\times$ | $2{,}937.1\times$ |
| `Stage226_Flagship_Eval_SingleWP`（单旗舰 WP 评估） | 相对 `Stage221 t5+t6` 单 WP 基线（`1,240.0 s / 4.50 CPU-h`）\* | 251.22 | 0.0698 | $4.9\times$ | $64.5\times$ |
| **`Stage226_WP3_Full_E2E_Gates1_5`**（全套 Gates 1–5 + MDN + ABCDisCoTEC + INFERNO + 4 矩阵 + 1k Toys + 6/6 FD） | 相对 `Stage221_E2E_Baseline` | **8,670.56** | **2.4085** | **$1.8\times$** | **`299.8×`** |

> \*注：`Stage226_Flagship_Eval_SingleWP` 在 [`speedup_table.tsv`](stage226_study/energy_mdn_joint_xsec/speedup_table.tsv) 中采用同类单 WP 基线 `Stage221 t5+t6`（`1,240.0 s / 4.50 CPU-h`）作为分母，给出 $4.9\times$ 墙钟 / $64.5\times$ CPU-h 加速；若按全流程 `Stage221_E2E_Baseline`（`15,840.0 s / 722.04 CPU-h`）折算，则对应 $63.1\times$ 墙钟 / $10{,}347\times$ CPU-h。

---

### 3.4 WP4：真实 4 站几何旋转（`exp_stage16_kf_merge_fix`）MC 先导研究与全新 4ST 切割体系

#### 3.4.1 HTCondor 44/44 真实重建、逐事件对齐与零 xAOD 纪律

- **执行配置与命令**：
  - 使用 Stage 16B 预编译旋转几何叠加层 `exp_stage16_kf_merge_fix`（`GeometryRotation = true`，`material-maps-fasernu04-complete-rotated-rowmajor.json`），在单次作业内运行 `faser_reco.py --isMC --geom TI12MC04` 并同步导出 `3st_merge` 与 `4st_merge` 两套径迹集合，随后经精简器按 Stage 16B 位协议解码 `Track_hitSet` 高 6 位得到精确的 Station 0（IFT）击中数 `nHitsSt0_4st`，并在 worker 退出前彻底删除所有中间 xAOD/PHYS 文件（`zero_xaods_on_eos = true`）。
  - **提交与归并命令**：`python3 AnalysisZipFramework/scripts/submit_s226_4st_pilot_condor.py --full --schedd auto` $\to$ `--merge` $\to$ `--cleanup-eos-tmp`；
  - **离线分析与 Run-3 投影命令**（Env B 单核 + `CUDA_VISIBLE_DEVICES=""` 原生后端，实测墙钟 **`410.63 s`**）：`python3 AnalysisZipFramework/scripts/s226_4st_pilot_analyzer.py --pilot-root <merged_pilot_root> --soa-dir <local_soa_cache> --hardware-tomo workbook/stage226_study/hardware_tomo/summary.json --out-dir workbook/stage226_study/georot_4st_pilot --backend native --halbach-mode 5d_matched`。
- **样本与匹配统计**（[`georot_4st_pilot/summary.json`](stage226_study/georot_4st_pilot/summary.json)）：
  - **44/44 作业全部 `ExitCode=0`**（34 个 GENIE `s0014` 作业覆盖 6 个运行号 `200082/83/89/93/94/100`，`340,000` 输入事例，保存 `49,368` 条，归并前共 `6.782 MB`；10 个 FLUKA `s0013` 作业覆盖 `210012/13/16`，`500,000` 输入事例，保存 `2,257` 条，`0.433 MB`；单作业平均墙钟 `2,780.4 s`，均值单片体积 `0.164 MB`，峰值内存 `422–702 MB`，EOS 残留 xAOD 为 **0**）；
  - **逐事件关联至 `Run3PhysicsVault`**：GENIE 精确 `(run, eventID)` 1-to-1 匹配 **`33,174 / 49,368`（`67.20%`，零重复键）**，FLUKA 分桶 1-to-1 匹配 **`1,397 / 2,257`（`61.90%`）**；
  - **MeV$\to$GeV 单位一致性审计**（`33,143` 匹配对）：$\mathrm{median}(p_{\mathrm{3st,S16}}/p_{\mathrm{vault}})=\mathbf{1.00038}$，$\mathrm{median}(|p_{\mathrm{3st,S16}}/p_{\mathrm{vault}}-1|)=\mathbf{3.064\%} < 10\%$（PASS）。

#### 3.4.2 动量曲率分辨率 $\sigma(q/p)$、电荷误判率 $P_{\mathrm{misID}}$ 与靶区顶点 $r_{\mathrm{tgt}}$ 提升

在完全相同的 `18,493` 个 GENIE Class 1 基准事例与 `1,284` 个 FLUKA 穿越缪子事例上，对比四级重建口径：`(T0) Official Master 3ST (Vault)`、` (T1) Stage 16B Rot 3ST`、`(T2) Naive Stage 16B Rot 4ST` 与 `(T3) Hybrid-43ST`（[`pilot_matched_metrics.tsv`](stage226_study/georot_4st_pilot/pilot_matched_metrics.tsv)）：

| 样本与能量区间 | 重建层级 | 匹配通过数 (`eff_vs_T0`) | 曲率分辨率 $\sigma(q/p)$ (`IQR68`) | 相对 `T0` / `T1` 锐化倍率 | 电荷误判率 $P_{\mathrm{misID}}$ [%] | 靶区顶点 $r_{\mathrm{tgt}}$ `IQR68` [mm] | 未分辨电荷占比 ($|S_q|<2$) | `4ST-Clean` 占比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **GENIE `All >=100 GeV`** | `T0 Master 3ST` | 15,431 (`1.000`) | 15.27% | `1.00×` / — | `3.415%` | 2.307 | 1.72% | 0.0% |
| **GENIE `All >=100 GeV`** | `T1 Rot 3ST` | 15,604 (`1.011`) | 10.49% | `1.46×` / `1.00×` | `2.057%` | 2.225 | 0.97% | 0.0% |
| **GENIE `All >=100 GeV`** | `T2 Naive 4ST` | 15,894 (`1.030`) | 5.04% | `3.03×` / `2.08×` | `1.831%` | 2.104 | 0.06% | 100.0% |
| **GENIE `All >=100 GeV`** | **`T3 Hybrid-43ST`** | **15,617 (`1.012`)** | **5.41%** | **`2.82×` / `1.94×`** | **`2.049%`** | **2.107** (`-8.7%`) | **0.36%** | **79.16%** |
| **GENIE `>= 1 TeV`** | `T0 Master 3ST` | 5,584 (`1.000`) | 28.33% | `1.00×` / — | **`5.301%`** (`296/5584`) | 1.767 | 4.30% | 0.0% |
| **GENIE `>= 1 TeV`** | `T1 Rot 3ST` | 5,668 (`1.015`) | 16.89% | `1.68×` / `1.00×` | `2.117%` (`120/5668`) | 1.627 | 2.26% | 0.0% |
| **GENIE `>= 1 TeV`** | `T2 Naive 4ST` | 5,766 (`1.033`) | 6.87% | `4.12×` / `2.46×` | `1.752%` (`101/5766`) | 1.462 | 0.10% | 100.0% |
| **GENIE `>= 1 TeV`** | **`T3 Hybrid-43ST`** | **5,671 (`1.016`)** | **7.28%** | **`3.89×` / `2.32×`** | **`2.098%`**（`4ST-Clean` **`0.883%`**） | **1.434** (**`-18.9%`**) | **0.60%** | **81.86%** |
| **GENIE `>= 2 TeV`** | `T0 Master 3ST` | 1,598 (`1.000`) | 46.89% | `1.00×` / — | **`8.198%`** (`131/1598`) | 1.540 | 9.89% | 0.0% |
| **GENIE `>= 2 TeV`** | `T1 Rot 3ST` | 1,625 (`1.017`) | 26.37% | `1.78×` / `1.00×` | `2.277%` (`37/1625`) | 1.335 | 6.40% | 0.0% |
| **GENIE `>= 2 TeV`** | **`T3 Hybrid-43ST`** | **1,625 (`1.017`)** | **10.00%** | **`4.69×` / `2.64×`** | **`2.277%`** | **1.140** (**`-26.0%`**) | **1.11%** | **83.38%** |
| **FLUKA `>= 1 TeV`（相对 T1）** | `T0` / `T2 Naive 4ST` / **`T3 Hybrid-43ST`** | `341` / `348` / **`338`** | `10.71%` / `20.62%` / `14.67%` | — | `3.81%` / **`2.30%`** / **`0.000%`** (`0/338`) | — | `2.35%` / `0%` / `1.18%` | `0%` / `100%` / **`85.80%`** |

- **高簇射多重度下 `Hybrid-43ST` 的不可替代性**：
  - 在 FLUKA 穿越缪子（`>= 1 TeV`）上，`T2 Naive 4ST` 盲目拉入 IFT 溅射簇后与参考 `T1` 发生 **`2.30%`（`8/348`）** 电荷翻转，而 **`T3 Hybrid-43ST` 将其彻底清零至 `0.000%`（`0/338`）**，且保持 `85.80%` `4ST-Clean` 覆盖率！
  - 在 GENIE `>= 1 TeV` CC DIS 事例按 IFT 簇多重度 `nClusters0` 分层检验中：`nClusters0 <= 12` 时 `T0=6.26% -> T3=0.99%`（`T2=0.44%`），`13–30` 时 `T0=3.62% -> T3=1.22%`，高簇射 `>30` 时 `T0=5.51% -> T3=2.72%`，说明强子簇射溅射确实是 IFT 误挂主因，必须通过卡尔曼子集拉偏 $|Z_{\mathrm{IFT}}|<3.5$ 与 $\Delta\chi^2_{\mathrm{IFT}}/\Delta\mathrm{ndof}<4.0$（`nClusters0>15` 收紧至 `<3.0`）过滤。

![4 站几何旋转 T0/T1/T2/T3 曲率分辨率与电荷误判率对比](stage226_study/georot_4st_pilot/fig1_4st_vs_3st_qop_and_misid.png)

#### 3.4.3 全新 4ST 切割体系与 12 步消融（证明 `Hybrid-43ST` 回退在物理上的必然性）

下表展示 [`hybrid_43st_ablation.tsv`](stage226_study/georot_4st_pilot/hybrid_43st_ablation.tsv) 中逐层施加全新 4ST 切割后的效率与分辨率演进：

| 消融步骤 | `All >=100 GeV` 通过数 (`eff_vs_T0`) | `All` $\sigma(q/p)$ / $P_{\mathrm{misID}}$ | `>= 1 TeV` 通过数 (`eff_vs_T0`) | `>= 1 TeV` $\sigma(q/p)$ / $P_{\mathrm{misID}}$ | 物理说明 |
|---|---:|---:|---:|---:|---|
| `01_T0_master_3st` | 15,431 (`1.0000`) | `15.27%` / `3.415%` | 5,584 (`1.0000`) | `28.33%` / `5.301%` | 现行 Vault 基准 |
| `02_T1_s16_rot_3st` | 15,604 (`1.0112`) | `10.49%` / `2.057%` | 5,668 (`1.0150`) | `16.89%` / `2.117%` | 仅开启旋转几何的 3ST 收益 |
| `03_T2_naive_4st_rmax4st` | 15,894 (`1.0300`) | `5.04%` / `1.831%` | 5,766 (`1.0326`) | `6.87%` / `1.752%` | 朴素 4ST（易受 IFT 溅射与单晶片噪声劫持） |
| `04_decoupled_rmaxS123_rIFT117` | 15,891 (`1.0298`) | `5.04%` / `1.825%` | 5,766 (`1.0326`) | `6.87%` / `1.734%` | 解耦磁体孔径 `r_max(S1..S3)` 与 `r_IFT<117` |
| `05_plus_nHitsSt0_ge4_z0_lt_m1500` | 14,475 (`0.9380`) | `4.59%` / `1.133%` | 5,438 (`0.9739`) | `6.31%` / `1.361%` | 要求 $\ge 4$ IFT 击中（$\ge 2$ 立体晶片）与 $z_0<-1500\ \mathrm{mm}$ |
| `06_plus_nLayers_ge10_nDoF_ge15` | 14,000 (`0.9073`) | `4.57%` / `1.050%` | 5,263 (`0.9425`) | `6.25%` / `1.273%` | 补齐 4ST 质量门禁（防 `nDoF>=9` 稀释） |
| `07_plus_abs_Z_IFT_lt_3p5` | 13,305 (`0.8622`) | `4.27%` / `0.947%` | 5,099 (`0.9131`) | `5.93%` / `1.098%` | 高斯-马尔可夫子集曲率一致性 $|Z_{\mathrm{IFT}}|<3.5$ |
| **`08_4ST_Clean_HardDrop`** | **12,363 (`0.8012`)** | **`4.08%` / `0.768%`** | **4,642 (`0.8313`)** | **`5.67%` / `0.883%`** | **纯硬截断：`P_misID` 压低 $6.0\times$ 但损失 `-19.9%` 信号效率！** |
| **`09_T3_Hybrid43ST_Fallback`** | **15,617 (`1.0121`)** | **`5.41%` / `2.049%`** | **5,671 (`1.0156`)** | **`7.28%` / `2.098%`** | **`79.2%` 4ST-Clean + `20.8%` 无缝 `+0.19 GeV` 3ST 回退：零效率损失且保持 $3.89\times$ 曲率锐化！** |
| `10_T3_plus_Sq_ge_2p0_SignGuard` | 15,561 (`1.0084`) | `5.37%` / `1.915%` | 5,637 (`1.0095`) | `7.21%` / `1.898%` | 叠加曲率显著性保护 $|S_q|\ge 2.0$，拦截零曲率异常值 |

![Hybrid-43ST 12 步消融与高簇射多重度 nClusters0 保护特性](stage226_study/georot_4st_pilot/fig2_hybrid_43st_nclusters0_guard.png)

#### 3.4.4 `B_nu_nf` 纵向顶点否决（下游铅墙/偶极磁铁抑制 `99.3%` / `100.0%`）

利用 IFT 位于铅块与 Dipole0 上游（$z=-1890\ \mathrm{mm}$）的天然纵向几何位置，4ST 拓扑质量门禁实现了对下游非基准中微子本底的近乎彻底的物理隔离（[`b_nu_nf_z_veto.tsv`](stage226_study/georot_4st_pilot/b_nu_nf_z_veto.tsv)）：

| 真实相互作用顶点分区 | 匹配总数 | `T0` 通过 | `T3` 总通过 | `inSt0>0`（含反散射） | `4ST-Topo` 通过 | **`4ST-Clean` 通过（占比）** | **`3ST-Fallback` 归类（占比）** | `4ST-Clean / T0` 保留率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Class1_Fiducial_W`（钨靶信号）** | 18,493 | 15,431 | 15,617 | 14,584 (93.39%) | 14,194 (90.89%) | **12,363 (`79.16%`)** | 3,254 (`20.84%`) | `0.8012` |
| `B_nf_RadialW`（$z\le -1920, r\ge 100$） | 10,451 | 2,810 | 2,820 | 2,607 (92.45%) | 2,478 (87.87%) | 1,768 (`62.70%`) | 1,052 (`37.31%`) | `0.6292` |
| **`B_nf_DownstreamPbMag`（$z>-1920$ 全下游）** | 1,878 | 291 | 290 | 11 (3.79%) | 6 (2.07%) | **2 (`0.69%`)** | **288 (`99.31%`)** | **`0.0069`（`99.3%` 抑制！）** |
| $\quad\hookrightarrow$ `PbBlock (-1920, -1650]` | 792 | 156 | 153 | 11 (7.19%) | 6 (3.92%) | 2 (`1.31%`) | 151 (`98.69%`) | `0.0128` |
| $\quad\hookrightarrow$ `Veto/Dipole0 (-1650, -500]` | 1,082 | 135 | 135 | **0 (`0.000%`)** | **0 (`0.000%`)** | **0 (`0.000%`)** | **135 (`100.0%`)** | **`0.0000`（`100.0%` 抑制！）** |
| `B_nu_ot`（NC + $\nu_e$ + $\nu_\tau$） | 542 | 159 | 163 | 140 (85.89%) | 130 (79.75%) | 83 (`50.92%`) | 80 (`49.08%`) | `0.5220` |

![基于 Station-0 (IFT) 击中数与 z0 的下游 Pb/Dipole0 非基准本底纵向否决](stage226_study/georot_4st_pilot/fig3_b_nu_nf_instation0_veto.png)

#### 3.4.5 全 Run 3（30-bin / 35-bin）截面与 `> 1 TeV` 电弱比值投影及 `CONDITIONAL_GO` 结论

将先导样本标定的 7×7 曲率迁移矩阵（[`transfer_tensors_4st.json`](stage226_study/georot_4st_pilot/transfer_tensors_4st.json)，7-bin 曲率对角均值从 `T0=70.11%` 跃升至 `T1=72.77%`、`T3=73.56%`，其中 `numu_gt1000` 对角纯度从 `62.74% -> 70.63%`，`numubar_gt1000` 从 `68.00% -> 76.60%`）、效率比、$B_{\nu,\mathrm{nf}}$ 抑制因子与 $r_{\mathrm{tgt}}$ 系统误差缩减因子注入 `MultiCatXsecEngineV2`（`5d_matched`, 336-bin），严格验证 `T0` 恒等覆盖一致性达到 **`t0_identity_override_max_diff = 3.55e-15 << 1e-12`**（PASS，零幽灵箱），得到全 Run 3（$335.92\ \mathrm{fb}^{-1}$）精确投影（[`run3_4st_projection_30_35bin.tsv`](stage226_study/georot_4st_pilot/run3_4st_projection_30_35bin.tsv)）：

| 系统误差模型 | 重建层级 | 30-bin 包含总误差 [%] | 30-bin `mean30` 无正则 / Tikhonov [%] | 35-bin `mean35` 无正则 / Tikhonov [%] | `>1 TeV` $\nu_\mu$ (`3-`) [%] | `>1 TeV` $\bar{\nu}_\mu$ (`3+`) [%] | **`>1 TeV` 电弱比值 $\sigma(\bar{\nu}_\mu)/\sigma(\nu_\mu)$ [%]** |
|---|---|---:|---:|---:|---:|---:|---:|
| **Model I (`5D`)** | `T0 Master 3ST` | 5.347 | `28.30` / `19.20` | `30.68` / `21.27` | 10.163 | 18.497 | **`23.721`** |
| **Model I (`5D`)** | `T1 Rot 3ST` | 5.328 | `27.85` / `19.08` | `29.85` / `20.90` | 9.821 | 17.191 | **`21.896`** (`-7.7%` rel) |
| **Model I (`5D`)** | `T2 Naive 4ST` | 5.049 | `26.85` / `18.65` | `28.86` / `20.43` | 9.439 | 16.583 | `20.964` |
| **Model I (`5D`)** | **`T3 Hybrid-43ST`** | **`5.034`** (`-0.313 pp`) | **`27.30` / `18.86`** | **`29.29` / `20.67`** | **9.433** | **16.675** | **`21.028` (`-11.36%` rel!)** |
| **Model II (`5D`)** | `T0 Master 3ST` | 5.028 | `28.19` / `19.03` | `30.56` / `21.10` | 9.880 | 18.361 | **`23.340`** |
| **Model II (`5D`)** | `T1 Rot 3ST` | 5.010 | `27.75` / `18.91` | `29.73` / `20.74` | 9.543 | 17.088 | **`21.559`** |
| **Model II (`5D`)** | `T2 Naive 4ST` | 4.879 | `26.79` / `18.55` | `28.78` / `20.32` | 9.242 | 16.434 | `20.597` |
| **Model II (`5D`)** | **`T3 Hybrid-43ST`** | **`4.881`** (`-0.148 pp`) | **`27.25` / `18.77`** | **`29.22` / `20.58`** | **9.259** | **16.526** | **`20.682` (`-11.39%` rel!)** |

- **工程化 Go/No-Go 正式决议**：**`CONDITIONAL_GO`（有条件推进）**。
  - **物理收益显著**：`Hybrid-43ST` 在零效率损失下实现 `>= 1 TeV` 曲率锐化 **`3.89×`**（`>= 2 TeV` **`4.69×`**）、下游 `Pb/Dipole0` 非基准本底抑制 **`99.3%`（`100.0%`）**、全 Run 3 包含截面下降 `-0.313 pp`（M1）/ `-0.148 pp`（M2，未舍入差 `4.88085 - 5.02842 = -0.14757 pp`），并将**首次 `> 1 TeV` 电弱比值精度大幅压缩 `-11.4%` 相对误差**（M1 `23.72% -> 21.03%`，M2 `23.34% -> 20.68%`）。
  - **前置工程门禁与资源预算**：全量部署前必须向 `exp_stage16_kf_merge_fix` 补齐两项缺失提交——`MR3_0051_redq`（确保历史对照兼容）与 `MR4c_calonu_blinding`（**严禁在未合入 CaloNu 盲化补丁前对真实盲化碰撞数据运行重建**）；按先导实测 `2,780.4 s/job` 与 `0.164 MB/job` 线性外推，全量 Run 3 Data+MC 精简重建预计消耗 **`9,720 Condor CPU-h`**，最终精简分片仅占用 **`2.02 GB`** EOS 空间。

![全 Run 3 30-bin/35-bin 截面与 >1 TeV 电弱比值 4 站几何旋转投影](stage226_study/georot_4st_pilot/fig4_run3_30_35bin_and_tev_ew_projection.png)

---

### 3.5 产物清单、存储与实时配额审计

Stage 226 全部作业结束后，已执行强制队列核查、临时缓存清理与实时配额审计：

| 审计检查项 | 实测结果 / 实时读数 | 状态 |
|---|---|---|
| **HTCondor 活跃队列**（`bigbird15` 默认 + `bigbird11` + `bigbird12`） | `0` 运行 / `0` 排队 / `0` 挂起（`xcheng@cern.ch` 零 Stage 226 残留作业） | **PASS** |
| **本地临时缓存（`xcheng_s226_cache`）** | 已彻底删除（`No such file or directory`，`0 B`） | **PASS** |
| **EOS 临时目录（`ntuples/stage226_vault_tmp` & `ntuples/stage226_4st_pilot_tmp`）** | 均不存在（`0 B`，零 xAOD 残留） | **PASS** |
| **基础数据仓库（`ntuples/run3_physics_vault_v1`）** | 完整无损（`30 GB`） | **PASS** |
| **Condor 提交日志与清单（`~/condor/nu_muAnalysis/stage226_study/`）** | 全部 6 个 `bundle.tar.gz` 已删除，仅保留紧凑审计记录（`vault_extract` `312 KB` + `georot_4st_pilot` `352 KB` = **`664 KB`**） | **PASS** |
| **EOS 实时配额（`eos root://eoshome-x.cern.ch quota`）** | 逻辑已用 **`532.80 GB / 1.00 TB` (`53.28%`)**，物理已用 `1.07 TB / 2.00 TB`，文件数 `1.13 M / 5.00 M`（`vol-status: ok`, `ino-status: ok`） | **健康** |
| **AFS 实时配额（`fs lq ~`）** | 已用 **`6,737,830 KB / 10,485,760 KB` (`64%`)**，分区 `65%` | **健康** |
| **本阶段分析产物总量（`workbook/stage226_study/`）** | 合计 **`5.3 MB`**（`hardware_tomo` `1.3 MB`、`bkg_and_engine` `469 KB`、`energy_mdn_joint_xsec` `2.5 MB`、`georot_4st_pilot` `1.1 MB`，含 4 份 JSON、1 份 YAML、1 份迁移张量、20 张 TSV 表与 16 幅 300-dpi PNG） | **紧凑合规** |
| **仓库卫生检查（`git diff --name-only`）** | 仅 `.gitignore`（所有冻结文件 `0-diff`） | **PASS** |

---

## 4. 未测量项、Stage 225 勘误与系统性局限透明披露

### 4.1 严格标注“未测量”的项目

依据分析纪律，以下项目在本阶段受盲化政策、软件前置依赖或算力范围限制尚未开展实测，明确标注为**未测量**，严禁以推测替代结果：

1. **盲化 Run-3 真实数据信号区（Zone-A / Zone-B SR）截面中心值、实测产额与拟合后拉偏**：**未测量**（四层盲化防火墙强制 `blinding_leaked_data = 0`，全部包含/微分截面及电弱比值精度均为 Asimov / 1,000-Toy 预期灵敏度）。
2. **真实碰撞数据上的 4 站几何旋转重建及旋转几何下的 IFT Data-vs-MC 实测对准误差**：**未测量**（因 `exp_stage16_kf_merge_fix` 尚未合入 `MR4c_calonu_blinding`，WP4 严格限定为 MC24 GENIE/FLUKA 先导研究；真实数据在旋转几何下的 IFT 残差与簇射溅射率尚待 Stage 227 合入补丁后在非盲 `CR-Prompt` 上实测）。
3. **全 Era-split（`~500–600` 通道）混合网格上的 `Vault-28 MDN + Stage-140` 联合截面拟合**：**未测量**（本阶段 WP3 仅评估了 `980` 通道 Stage 225 V14 布局与 `336` 通道 160-bin Era 合并 MDN 布局；消融瀑布已精确量化两者的正负贡献，但二者合体后的实测精度需在 Stage 227 完成）。
4. **全统计量 MC24 4 站几何旋转生产（覆盖全部运行号与替代 G4/强子模型样本）**：**未测量**（本阶段基于 44 作业先导样本标定迁移张量并外推至全 Run 3，尚未对 `FTF_BIC`/`FTFP_INCLXX` 全量 MC24 样本进行全统计量 4ST 重建）。
5. **VetoNu 四边完整亚毫米标定（$x_{\mathrm{left}}, y_{\mathrm{bot}}, y_{\mathrm{top}}$）**：**未测量 / 未收敛**（实测仅 $x_{\mathrm{right}}$ 收敛且 VN0/VN1 一致至 `0.605 mm`；受对称上游几何截断与低动量散射限制，$y_{\mathrm{bot}}/y_{\mathrm{top}}$ 无法拟合，`valid_4edges = false`，已保守维持 Model II `1.50 mm` 先验）。

### 4.2 Stage 225 $\to$ Stage 226 重要勘误与系统性局限

- **Stage 225 勘误 1（`2025/p0013` 隐藏偏差）**：Stage 225 未对 `2025/p0013`（设计亮度 $50.01\ \mathrm{fb}^{-1}$，Vault 有效 $49.97\ \mathrm{fb}^{-1}$）中 Vault 写入期 `passDownScint` 预切造成的 $16.2\%$ 效率损失（`83.79%` vs `99.69%`）施加 MC 缩放修正，若直接解盲将导致 Era B `-5.32%`、全 Run 3 `-2.38%`（精确值 `-2.375%`）的真实负偏差；Stage 226 已通过 `era_b_p0013_mc_scale = 0.94676 ± 3.54%` 彻底根除。
- **Stage 225 勘误 2（`B0_quiet` 与 `3ClassBDT_Cut`）**：Stage 225 报告中 `WP_S225_RectUnfold_BB` 的 `B0_quiet = 8.426 / 9.867 UL90` 实为 `REG_CR_LOWPZ_OUTER` 越界泄漏导致的严重伪膨胀（Stage 226 修复后压低 `1,820×–3,213×` [中心] 与 `408×–554×` [UL90]，真实值 `< 0.024 UL90`）；而 `WP_S225_3ClassBDT_Cut` 的 `B1 = 92.91` 源自 `eta_2d = 1.0` 误写，但即使在 Stage 226 修复 `eta_2d` 后，硬截断 1-Cat BDT 仍因压垮 `CR-LowPz` 传递分母而宣告 fail-closed 失败，证实**多类别解析几何展开优于单一硬截断 BDT**。
- **Stage 225 勘误 3（`CR-Geom-Far` 与 `Neg-Mirror`）**：Stage 225 的 `kappa_negmirror = 8,767.7 / 40,673` 由缺失负向 RF 梳状滤波和异常 `t0_down` 造成（净化后单 MIP `nm_A = 0`）；`CR-Geom-Far t0_quiet` 的 `4,408 vs 112.19` 证实为外缘擦边缪子（$27\times$ 径向增长），而非中微子产额低估。
- **本阶段遗留局限**：WP3 `Flagship`（`m_eff=336`）在 1,000-Toy 检验中虽然覆盖率精准命中 `67.80% / 95.00%`，但有 `12/1000` 个极端稀疏尾部边界玩具未达严格梯度容差，引起 `+0.408%` 偏置（超过 `0.20%` 门禁）；同时 `m_eff=336` 对 160 个分箱的 Era 合并付出了 `+0.447 pp` 的截面剖析代价。两项局限均将在 Stage 227 直接解决。

---

## 5. 文献调研与跨学科方法评估

为突破常规截断与单控制区本底框架的瓶颈，本阶段系统调研了 2018–2026 年高能物理、统计学与机器学习领域的前沿文献，并基于实测验证给出落地可行性结论：

| 方向 | 文献引用（作者、标题、arXiv / 期刊） | 核心方法 | 本分析应用与可行性实测结论 |
|---|---|---|---|
| **去相关 ML-ABCD** | CMS Collaboration, *ABCDisCoTEC*, **arXiv:2506.08826**, *MLST* **7** (2026) 045071；G. Kasieczka et al., *ABCDisCo*, **arXiv:2007.14400**, *PRD* **103** (2021) 035021 | 通过可微距离相关与显式非闭合惩罚强制双分支统计独立 | **高可行性（部分验证）**：WP3 实测 `AUC=0.9993`，但在单类别硬截断下仍破坏控制区传递分母（`kappa_BDT=0.1506`）；最适合作为多类别软分区辅助特征而非硬切割 |
| **多控制区同时剖面似然与 BB-Lite** | CMS Collaboration, *Combine*, **arXiv:2404.06614**, *CSBS* **8** (2024) 19；L. Heinrich et al., *pyhf*, **arXiv:2010.04453**, *JOSS* **6** (2021) 2823；R. Barlow & C. Beeston (*CPC* **77**, 1993) / J. S. Conway (**arXiv:1103.0354**) | 以同时泊松-伽马似然与 `rateParam` 耦合多控制区及有限 MC 方差 | **极高可行性（Stage 226 核心突破）**：直接落地为 `HardenedMultiCRBkgEngine` + GPU BB-Lite，使 `B_UL90` 收紧 **`3.0×–3.6×`**，1,000-Toy 耗时压至 `1.89 s` |
| **广义多角 ABCD 外推** | S. Choi, J. Lim, H. Oh, *Improved Extrapolation Methods of Data-driven Background Estimations in HEP*, **arXiv:1906.10831** | 引入桥接控制区检验外推轴上的 $\kappa$ 漂移 | **极高可行性（已落地）**：构建 `CR-LowPz 4-Corner` 非循环闭环（`-1.26σ` PASS），消除高能外推盲区 |
| **端到端可微剖面似然优化** | N. Simpson & L. Heinrich, *neos*, **arXiv:2203.05570** (2022)；P. de Castro & T. Dorigo, *INFERNO*, **arXiv:1806.04743**, *CPC* **244** (2019)；L. Layer et al., **arXiv:2301.10358** (2023) | 通过隐式微分 / 严格 FP64 自动微分直接最小化含系统误差的剖面方差 | **极高可行性（已落地）**：升级为 $C^\infty$ `neos`-INFERNO V2（`logaddexp` 消除 $C^0$ 折点，真实数据 FD4 梯度精度 **`1.337e-9`**），统一 WP2/WP3 边界并压低统计误差至 `2.630%` |
| **神经密度比与混合密度网络** | ATLAS Collaboration, *NSBI*, **arXiv:2412.01600**, *RPP* **88** (2025) 067801；C. M. Bishop, *Mixture Density Networks* (1994) | 高维密度比重加权与解析高斯混合连续后验回归 | **极高可行性（已落地）**：① 5D 入射相空间密度比重加权将 Halbach S2 从 `38.45%` 压至 `8.93%`；② `Vault-28` 平先验 3-Normal MDN 将 `macroRMSE` 降低 `33.7%`、`PIT_KS=0.018` 且通过 G4 `<0.25%` 不变性检验 |
| **前向中微子实验与展开方法** | FASER Collaboration (**arXiv:2412.03186**, *PRL* **134**, 2025; **arXiv:2602.17575**; **arXiv:2606.18517**); SND@LHC (**arXiv:2606.14669**; **arXiv:2602.23412**; **arXiv:2508.10964**); *NNνflux* (**arXiv:2507.06022**, *JHEP* **11**, 2025); *Profile/Neutrino OmniFold* (**arXiv:2409.10421**, **arXiv:2504.06857**, **arXiv:2512.07074**) | 闪烁体+簇射能量重建、多否决层缪子标定与后验条件密度展开 | **中高可行性**：吸收后验条件分箱思想（Stage-140）直接贡献 `-0.39/-0.49 pp` 30-bin 收益；无分箱 Profile OmniFold 因小样本（`~1.7k`）下频繁主义覆盖率要求暂列为次级交叉检验而非主展开器 |

---

## 6. 阶段性物理结论

针对本阶段全部四大核心物理问题，Stage 226 给出有完备数据证据支撑的明确结论：

1. **Stage 225 硬件标定与软件缺陷全部根治，潜在解盲偏差已清零**：
   - Timing `+16.90 mm`（Data $+11.911\pm 0.007\ \mathrm{mm}$, 倾角 `-7.13 mrad`, 重叠 `2.875 mm` vs MC `-4.986 mm`, 重叠 `4.117 mm`）已确证为纯机械安装偏移而非束流偏移，2D 独立边缘拟合将 $\chi^2/\mathrm{ndof}$ 从 `220,035` 压低至 `0.47–3.96`，对齐去噪后的 `tim_q_offhem_clean` 在 `CR-Prompt` 上将 Data/FLUKA KS 距离压低 **`21.8×`**（`0.73575 -> 0.03380`，`AUC=0.4825`）。
   - Station-3 Halbach 反号非闭合（$\mu^-$ `1.384` vs $\mu^+$ `0.759`）经 5D 入射相空间重加权压低至 `1.055 / 0.922`（S2 系统误差从 **`38.45% -> 8.93%`**，压低 $4.3\times$），证实主因是 2024 LHC 束流光学差异。
   - `2025/p0013` 的 Vault 预切效率通过无预切 `V5` 正交 `PS2/PS3` 标签标定为 `0.8405`（匹配 `V4` 闭合 `1.0324`），导出 **`era_b_p0013_mc_scale = 0.94676 ± 3.54%`**，根除了 `-2.38%`（精确值 `-2.375%`）全 Run 3 解盲负偏差，同时有符号平滑 `Upgrade_Bridge` 消除了 MC 噪声整流膨胀。
2. **在零 `reduced_charge` 约束下，`Vault-28` 平先验 MDN + Stage-140 净增益明确，且揭示了通往 `<4.6%` 的清晰路径**：
   - `Vault-28` 平先验 3-Normal MDN 达到 `PIT_KS=0.01808`、`macroRMSE -33.7%`、`diag6=73.94%`（高于 V14 7-Class `+1.10 pp`）及 `FTF_BIC / FTFP_INCLXX < 0.25%` G4 不变性；纵向簇射比 $\mathcal{R}_{\mathrm{V1/V2}}$ 以 **`AUC=0.9167`** 实现 3 站数据内钨靶 vs 铅墙 $B_{\nu,\mathrm{nf}}$ 分离。
   - 施加 Stage 226 全部修复的 `WP_S225_RectUnfold_BB`（980-bin Era-split）将包含截面误差推进至历史最低 **`4.697%`（M2-5D）/ `4.908%`（M1-5D）**（Tikhonov `17.68%`）；而 `WP_S226_MDN_JointUnfold_Flagship`（`m_eff=336`）尽管因合并 160 个 Era 分箱在 Step 3 付出 `+0.447 pp` 代价导致包含误差为 `5.001%`（M2-5D），但 MDN+Stage-140 本身在同网格下净贡献 `-0.079 / -0.387 / -0.485 pp`，并创下最佳统计误差（`2.630%`）与**历史最佳 `100–1000 GeV` 电弱比值精度 `7.694%`（`92.7%` 系统误差抵消）**。
3. **真实 4 站几何旋转 + `Hybrid-43ST` 展现出显著 TeV 物理突破，正式给出 `CONDITIONAL_GO`**：
   - 在 `44/44` 真实重建与 `33,174` GENIE + `1,397` FLUKA 逐事件对齐样本上，`T3 Hybrid-43ST` 兼具零效率损失（`eff_vs_T0 = 1.0121`，避免硬切割 `-19.9%` 损失）与高簇射安全保护（FLUKA `>=1 TeV` 电荷误判率从 `T2` `2.30%` 归零至 **`0.000%`**），实现 `>=1 TeV` 曲率锐化 **`3.89×`**（`>=2 TeV` **`4.69×`**）、`4ST-Clean` `>=1 TeV` $P_{\mathrm{misID}}$ 从 `5.301% -> 0.883%`（`6.0×`）、$r_{\mathrm{tgt}}$ 顶点锐化 `-18.9% / -26.0%`、下游铅墙/偶极磁铁 $B_{\nu,\mathrm{nf}}$ 纵向抑制 **`99.3%`（Veto/Dipole0 `100.0%`）**。
   - 精确无幽灵箱（`T0` 恒等误差 `3.55e-15`）全 Run 3 投影显示：`Hybrid-43ST` 将包含截面进一步压低至 `5.034%`（M1）/ `4.881%`（M2），并将**首次 `>1 TeV` 电弱比值 $\sigma(\bar{\nu}_\mu)/\sigma(\nu_\mu)$ 总误差大幅压缩 `-11.4%` 相对误差**（`23.72% -> 21.03%` M1 / `23.34% -> 20.68%` M2）。待补齐 `MR3_0051_redq` 与 `MR4c_calonu_blinding` 后即具备全量生产条件（`9,720 Condor CPU-h`、`2.02 GB` 产物）。
4. **多控制区经验贝叶斯本底框架彻底加固，非盲闭环全部自洽**：
   - `B0_quiet` 较 Stage 225（`8.426 / 9.867`）压低 **`1,820×–3,213×`（中心）与 `408×–554×`（UL90）**（`<0.024 UL90`）；多控制区同时似然将 `B_tot UL90` 较 Stage 225 单区方案收紧 **`3.0×–3.6×`**（`WP_S226_MultiCat_336` `9.66 vs 34.87`；Flagship `12.45 vs 37.27`），与冻结似然数值一致至 **`1.89e-11`**；`CR-Geom-Far t0_quiet` `4,408 vs 112.19` 的 `27×` 径向增长（实时 SoA 诊断）证实为外缘擦边缪子，RF 滤波 `Neg-Mirror`（磁盘 `843 -> 16`，叠加 `FLAG_DOWN_OK` 前后 `3,680 -> 16`）澄清了 2-MIP 早到堆积且单 MIP `nm_A=0`；`3/3` 非循环闭环（`-1.26σ, -0.56σ, 0.00σ`）与 `6/6` 模型外伪数据闭环（$|\mathrm{pull}|\le 0.36$）全部稳健通过。

---

## 7. 下一步计划（Stage 227）

| 优先级 | 具体任务 | 所需输入与前置依赖 | 量化验收标准 |
|---:|---|---|---|
| **P0（核心精度突破与覆盖率清零）** | **构建 Era-Split 混合布局（`~500–600` 通道）+ `Vault-28` 平先验 MDN + Stage-140 + `neos`-INFERNO V2，并修复 12 个边界玩具收敛问题** | Stage 226 `Run3PhysicsVault` 抽取架构、WP1 `hardware_tomo/summary.json`、`s226_xsec_engine.py` | ① 在保持 `m_eff <= 640` CUDA 上限内恢复核心/色散/外环 Era A/B 拆分，目标包含截面总误差突破 **`< 4.60%`（M2-5D）/ `< 4.80%`（M1-5D）**、Tikhonov 30-bin 突破 **`< 17.0%`**、`100–1000 GeV` EW 比值 `< 7.6%`；② 优化边界正则/阻尼牛顿步长，在旗舰网格上实现 **`1,000/1,000` 全收敛**、`cov68 ∈ [66.5%, 69.5%]`、`cov95 ∈ [93.8%, 96.2%]`、**`|toy_bias| < 0.20%`**；③ `6/6` 伪数据闭环 $|\mathrm{pull}| < 0.40$ |
| **P1（4 站几何旋转生产准入）** | **向 `exp_stage16_kf_merge_fix` 移植 `MR3_0051_redq` 与 `MR4c_calonu_blinding`，并在真实非盲 `CR-Prompt` 数据与全量 MC24 上验证 4ST 重建** | Stage 16B `exp_stage16_kf_merge_fix` 源码、MR3/MR4c 补丁、非盲 `CR-Prompt` Data RDO 与全量 MC24 RDO（HTCondor 提交，严禁本地多核） | ① 编译后在盲化守卫单元测试中 `100%` 拦截全部盲化情形（`blinding_leaked_data == 0`）；② 真实非盲 Data `CR-Prompt` 上实测 `4ST-Clean` 占比、$Z_{\mathrm{IFT}}$ 分布与旋转几何 IFT Data/MC 对准闭合 `< 0.5 mm`；③ 评估 `9,720 CPU-h` 全量 MC24 + Data 4ST 生产并生成实测 35-bin（`>1 TeV` $\sigma(\bar{\nu}_\mu)/\sigma(\nu_\mu)$）响应矩阵 |
| **P2（VetoNu 四边补充标定与解盲准备评审）** | **放宽非盲 `CR-LowPz` / `CR-Halo-VN` 几何窗口复测 VetoNu 四边对齐，并完成全链路解盲前冻结审查** | `Run3PhysicsVault` (`V3/V4/V5`)、Stage 227 最终冻结 YAML 与全部控制区闭环报告 | ① 若 `VetoNu` 四边在放宽外围几何后 `4/4` 收敛且 VN0/VN1 一致 `< 0.6 mm`，将 Model II $\sigma_{\mathrm{VN}}$ 由 `1.50 mm` 更新为实测值（否则继续保守保留 `1.50 mm`）；② 输出完整解盲就绪检查清单（Blinding Firewall、3/3 控制区闭环、1,000/1,000 覆盖率、6/6 伪数据、Era A vs Era B 一致性预检），为正式解盲提供最终审批依据 |
