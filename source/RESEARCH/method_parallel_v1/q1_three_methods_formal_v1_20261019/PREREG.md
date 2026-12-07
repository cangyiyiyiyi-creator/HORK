# OSLR / COKR / HOKR 正式验证预注册

状态：正式运行前冻结。本文件与同目录 `FREEZE.json` 一起锁定；任何评分规则、案例、预算或比较族的改动都必须新建版本，不能在看到 2024 开发分数或 2025 结果后原地修改。

## 1. 目的与固定对象

用户已确定保留三种方法并停止找新结构：

- **OSLR**：无 CAMS、低频子空间约束的残差修正，对应 `satellite_coarse`。
- **COKR**：观测条件核校准 + 细尺度特征修正，对应 `cams_fit`；保留既定 `hidden+insample` 目标。
- **HOKR**：hidden-MAE-only 分层局部校准，对应 `cams_hidden`。

本阶段回答四个问题，分别判定，不互相替代：

1. 三种方法相对可靠基线是否改善；
2. COKR/HOKR 中 CAMS 是否有独立、可重复的贡献；
3. OSLR 的低频约束、HOKR 的局部校准是否分别有结构贡献；
4. 收益是否只是额外优化预算或额外输入信息。

## 2. 数据、顺序与隔离

- 训练：2022-01-01 至 2023-12-31；2024 年用于开发选 checkpoint；2025 仅在全部方法/权重/案例/评分冻结后做一次时间外评价。
- 基础案例沿用 `q1_cams_innovation_full_s0_v1_20261019/cache` 的既有 donor 协议、覆盖阈值和保护日期守卫；本包不重建、不改动训练/开发案例清单。
- CAMS 使用 `q1_cams_gee_full_20261019/full` 的 GEE 全量日数据；变量为 `total_column_nitrogen_dioxide_surface`，严格前一日 12UTC +18h，不做插值。ADS 对照与严格/放宽阈值已在归档中分开记录。
- 核输入沿用 `q1_c3k_cams_s0_v1_20261019/kernel_inputs`，其为当前观测值无关的固定特征；本包不修改。
- 所有桥接系数、气候态、特征标准化、潜特征标准化只在 2022/2023 训练案例上拟合。
- 保护日期（PRD、fenwei、已看日期）由 `locked_date_guard_v2` 强制；任何案例/供体命中保护日期即失败。
- 2025 在 `FREEZE_SELECTED.json` 存在前不得读取或评分；不得用 2025 隐藏分数选方法、种子或调参。自然缺口没有内部真值，禁止用占位 0 进入误差。

## 3. 种子与绑定

- 基础主干三种子：0/1/2，均为 `unet`（卫星信息，无 CAMS），训练 4800 步。
- **种子 0 采用已核验归档的精确重放，不重训**：主干、强 U-Net、OSLR `satellite_coarse`、COKR `cams_fit`/`climate_fit`、HOKR `cams_hidden`/`climate_hidden` 直接绑定归档权重与归档缓存；新增对照（`satellite_fine`、`cams_unconditioned`、`cams_no_aux`、HOKR 全局版）在种子 0 归档缓存上训练。种子 1/2 的主干、强 U-Net、缓存和全部臂从零训练。这样既保留完整三种子分布，又避免跨实现的一个 float32 ULP 差异污染归档重放。
- 种子 0 的组合缓存由归档 OSLR 缓存 + 归档 FICA 24 通道潜特征逐文件组成，统计量沿用归档；禁止把主干 0 的缓存用于主干 1/2。
- 种子 1/2 的原始预测 `p0`、硬复制前残差 `raw`、24 通道潜特征、特征标准化和潜特征标准化均由该种子的主干重新生成；禁止把主干 0 的缓存用于主干 1/2 后声称完整多种子。
- 同一种子内 OSLR、COKR、HOKR 及其对照共用该种子的主干和缓存。
- 三套主干视为三次独立训练复现，不把种子当作独立日期样本扩大样本量。
- 强 U-Net `unet_coords`（CAMS + 坐标）和继续训练 U-Net 也按种子 0/1/2 分别训练；强 U-Net 从头训练 7200 步（种子 0 为归档重放），继续训练从对应 4800 步主干的 `selected.pt` 再训练 2400 步。

## 4. 实验臂与预算

| 臂 | 结构 | 输入 | 损失 | 预算 | 作用 |
|---|---|---|---|---|---|
| `unet` | 完整 U-Net | 卫星信息，无 CAMS | hidden MAE | 4800 | 卫星信息基线/主干 |
| `unet_coords` | 完整 U-Net | CAMS + 坐标 | hidden MAE | 7200 | 同信息强基线 |
| `unet_continue` | 完整 U-Net | 卫星信息 | hidden MAE | 4800 + 2400 | 额外优化对照 |
| `satellite_coarse` (OSLR) | 低频 DCT 约束修正器 | 无 CAMS | hidden MAE | 2400 | 方法 |
| `satellite_fine` | 同参数全分辨率修正器 | 无 CAMS | hidden MAE | 2400 | 低频约束机制对照 |
| `cams_fit` (COKR) | 全局核校准 + 特征修正 | CAMS | hidden + insample | 2400 | 方法 |
| `climate_fit` | 同结构、同参数 | 精确气候态替代 | hidden + insample | 2400 | COKR 精确无 CAMS 对照 |
| `cams_unconditioned` | 核校准输出不进入修正器 | CAMS | hidden + insample | 2400 | 核校准机制对照；报告无效参数 |
| `cams_no_aux` | 同 COKR 结构 | CAMS | hidden only | 2400 | 可见点辅助损失对照 |
| `cams_hidden` (HOKR) | 全局 + 16 局部窗口 | CAMS | hidden MAE | 2400 | 方法 |
| `climate_hidden` | 同结构、同参数 | 精确气候态替代 | hidden MAE | 2400 | HOKR 精确无 CAMS 对照 |
| `cams_hidden_global` | 去局部窗口的全局版 | CAMS | hidden MAE | 2400 | 局部校准机制对照 |
| `climate_hidden_global` | 去局部窗口的全局版 | 精确气候态替代 | hidden MAE | 2400 | 全局版无 CAMS 对照 |

- 精确对照保持结构、参数量、损失、初始化、优化器、采样和验证频率一致，只按既定数据流把 CAMS 替换为气候态；不把 OSLR 当作 COKR/HOKR 的 CAMS 对照。
- 所有臂固定训练预算，不因开发分数提前停止；每 200 步验证一次。选择规则为 2024 开发集区域×月份等权 log10-MAE 的最小值；同时报告最后一步指标、最佳步、全部验证点。
- 学习率 1e-3，Adam，batch 4，确定性算法；实际 GPU 时间、参数量、训练/开发案例数写入每个 run 的 `manifest.json`。
- OSLR 的 8× 自适应平均池化用与归档 COKR/HOKR 相同的精确线性窗口算子实现，以满足 CUDA 确定性要求；池化窗口、参数量和低频 DCT 约束不变。种子 0 归档 OSLR 仍以归档权重/评分行精确重放。
- 相同更新次数不等于相同计算量；报告时不把预算差异归因于机制。

## 5. 指标与主要比较

主指标：区域×月份等权的 log10-MAE（先算每个案例隐藏像元的 MAE，再对区域内月份等权，再对三区等权）。所有比较使用相同案例配对；逐种子、逐区域、逐月报告，不合并种子。

每个种子预注册 8 个主要比较（共 24 个检验）：

1. COKR：`cams_fit` vs `climate_fit`（CAMS 独立贡献）
2. HOKR：`cams_hidden` vs `climate_hidden`（CAMS 独立贡献）
3. HOKR：`cams_hidden` vs `cams_hidden_global`（局部校准贡献）
4. OSLR：`satellite_coarse` vs `satellite_fine`（低频约束贡献）
5. COKR：`cams_fit` vs `unet_coords`（相对同信息强基线）
6. HOKR：`cams_hidden` vs `unet_coords`（相对同信息强基线）
7. OSLR：`satellite_coarse` vs `unet`（相对卫星信息基线）
8. 继续训练：`unet_continue` vs `unet`（额外优化预算对照）

多重比较：对 24 个主要比较使用 Holm-Bonferroni，家族错误率 α=0.05。主要 p 值由固定日历权重的 7 天循环块 bootstrap 计算（B=4000，种子 20261019）；28 天块区间作为敏感性分析同时报告，但不用于挑选显著结果。区间和 p 值均以开发集为条件，不声称是首次独立确认。

次要/机制比较（不进入 Holm 家族，明确标为探索性）：COKR 的 `cams_unconditioned`、`cams_no_aux`；HOKR 全局版的 CAMS vs 气候态；各 CAMS 臂 vs OSLR；逐区域/逐月差异。所有结果无论方向均报告，不按开发排名删除臂。

## 6. 2025 时间外评价

- 只有在 `FREEZE_SELECTED.json` 写入并核验后，才允许构建 2025 案例和评分入口。
- 2025 使用与开发阶段相同的 donor 协议、保护日期、气候/桥接系数、标准化和评分函数；案例清单在评分前一次性冻结。
- 所有已注册臂、所有种子均评分并报告；不因 2025 结果挑选方法、种子或改结构。2025 只评价一次。
- 2025 年份此前已被项目其他方法使用；本阶段披露这一点，不称团队首次从未接触的盲测。
- 若 2025 出现自然缺口或不可评价案例，保留缺失并报告，不以占位值进入误差。

## 7. 自检与失败处理

正式训练前必须通过：

- 参数量检查：`unet` 525818、`unet_coords` 526250、OSLR 修正器 3857、COKR 修正器 4874、HOKR 分层修正器 4884、HOKR 全局修正器 4874。
- 种子 0 重放：归档主干/强 U-Net/OSLR/COKR/HOKR 的 2024 开发逐案例 MAE 与其归档值完全一致（同一权重/同一缓存）；新增种子 0 对照必须在归档缓存上通过零修正不变量。若不一致，停止并诊断，不带病进入多种子。
- 种子 1/2 的 p0 缓存绑定自检允许 1e-6 的 float32 累积差（实测 1e-9..1e-8；错误主干的差异会 >1e-3）；该阈值只用于确认缓存对应主干，不参与评分、选模或对照。种子 0 归档重放仍为精确 0 差异。
- 零修正不变量：修正器第 0 步必须逐案例复现其冻结主干的 `teacher_dev.json`。
- 种子绑定：每个种子缓存的 `teacher_sha256` 必须等于该种子主干 `selected.pt` 的 SHA；修正器 manifest 必须绑定同一 SHA。
- 无 2025：所有训练/开发缓存和 manifest 的 `no_2025` 为真，日期守卫通过。
- CAMS 替换不变量：气候态对照的模型输入端不得使用 `prior_cams`/CAMS 特征；核输入保持当前观测值无关。

负结果照实保留；不删除失败臂，不事后提高/降低门槛。若种子 0 重放失败，正式运行暂停，修复后必须新建包版本并重新冻结。

## 8. 资源估算与交付

- 种子 0 为归档重放，新增计算为 2×4800 步主干（约 5 分钟）、2×7200 步强 U-Net（约 8 分钟）、3×2400 步继续训练（约 4 分钟）、2 套新种子缓存（约 6–8 分钟）、种子 1/2 的 10 臂与种子 0 的 5 个新对照修正器（约 22 分钟）；开发评分/报告数分钟。总计约 45 分钟（RTX 5080，实际以 manifest 为准）。
- 交付：`FREEZE.json`、`DEV_RESULTS.json`、`REPORT_DEV.md`、每个 run 的 `manifest.json`/`selected.pt`/`selected_dev.json`/`history.json`；冻结后 `FREEZE_SELECTED.json`；2025 入口与一次性报告。
- 本文件不授权在看到 2024 分数后新增结构、改损失或改主要比较族。

## 9. 冻结后修订记录

### 修订 1（报告统计 bug，仅影响区间，不影响权重）

- 发现：`report.py::block_bootstrap` 的点估计重采样索引在循环外生成一次，4000 次
  bootstrap 抽到同一组块，`ci95` 上下界恒等且不等于点估计（2024 首次生成
  `DEV_RESULTS.json` 时暴露：24/24 个主要比较的 `ci95[0] == ci95[1]`）。
- 影响范围：仅 `ci95`（7 天与 28 天区间）。零分布按重复各自抽取，`p_two_sided`
  本来就是正确的；该修复重排 RNG 消费顺序会改变 p，因此修改后仍先消费一次旧的
  首抽样，使 p 逐位不变，可直接对照。
- 修复：区间与零分布共用同一组按重复生成的循环块抽样矩阵；新增退化区间断言；
  `selftest.py` 增加 `bootstrap` 自检（区间非退化、包含点估计、量级合理）。
  `evaluation_2025/evaluate.py::block_2025` 同一 bug 同步修复。
- 未受影响：模型、损失、数据、缓存、训练预算、checkpoint、选模规则、主要比较族、
  Holm 家族、主指标。修复后不重训任何臂；39 个 run 的 checkpoint/teacher/seed-cache
  SHA 必须保持不变，仅 `source_freeze` 字段随重新冻结更新。
- 报告口径：区间改为与相对增益同尺度（`ci95` 绝对改进 ÷ 对照宏平均 MAE），
  `DEV_RESULTS.json` 同时保留绝对与相对两种读数。
- 时机：发生在 `FREEZE_SELECTED.json` 与任何 2025 评分之前；2025 仍未读取。
