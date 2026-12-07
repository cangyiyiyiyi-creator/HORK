# 甘宁（nw_ganning）冻结迁移预注册 v1

**状态：在甘宁任何分数产生之前写定。** 本文件冻结后才允许运行 `run_arms.py`。
版本：20261021。目录：`RESEARCH/method_parallel_v1/q1_gansu_transfer_v1_20261021/`。

## 1. 问题（只此两条）

1. **HOKR 换到甘宁后是否仍优于同输入强 U-Net？** 比较 `cams_hidden` ↔ `unet_coords`。
2. **同一结构下 CAMS 是否仍比气候态提供额外收益？** 比较 `cams_hidden` ↔ `climate_hidden`。

只在 2024、2025 两个目标年分别回答，共 4 个检验。

## 2. 冻结对象

| 项 | 内容 |
|---|---|
| 模型 | 正式冻结的 3 个 backbone、3 个强 U-Net、3×(cams_hidden, climate_hidden) 校正器，**直接复用 `FREEZE_SELECTED.json` 校验的 checkpoint，不训练、不微调** |
| 输入缓存 | `RESEARCH/data/q1_spatial_transfer_v2/nw_ganning/`（1826 连续日历行，90×210，36.5–41.0N / 101.0–111.5E） |
| 气候态 | `fit_harmonic_climatology` 仅在 **2022–2023** 拟合，保护日先置空 |
| 桥接系数 | `cams_data.bridge_fit` 仅在 **2022–2023** 拟合（同一岭估计器、同一 rng 种子 20261019）；`climate_bridge_beta` 同函数返回 |
| 案例 | `make_multiyear_case`，与三区、2024、2025 完全同一函数 |
| 保护日 | PRD/fenwei 等 15 个保护日期在建设案例前拒绝；目标日与 donor 都不得是保护日 |

**必须披露的口径**：这是"使用当地历史信息（2022–2023 本地气候态与桥接系数）的冻结模型迁移"，不是零样本迁移。CAMS 网格北界 40.8N、西界 101.2E，甘宁 36.5–41.0N / 101.0–111.5E 有 **6.26%** 的格点落在插值边界外（裁剪到边界值），需在结果中注明。

## 3. 案例规则（先定，后不看分数）

对 2024 与 2025 分别：

1. 目标日：`coverage = mean(isfinite(field_linear) & field_linear > 0) >= 0.08` 且非保护日。
2. donor：`donor_dates(dates, coverage, year, month, 1)` —— 每月一个固定 donor，与三区/2024/2025 协议一致；donor 等于目标日则跳过该目标日。
3. `make_multiyear_case` 返回 `None`（keep<50 或 miss<50）即排除。
4. CAMS 日文件缺失或校验失败即排除（记录原因，不静默跳过）。
5. **月份支持度**：某年某月被接受的案例 <5 个，则该月**不进入宏平均**；其案例仍逐条报告，不删除。

排除原因逐条写入 `GANSU_CASES.json` 的 `exclusions`，并统计计数。

## 4. 数值模式（先定）

新区域推理不是归档复现，因此统一采用正式确定性配方：`torch.set_num_threads(2)`、
`torch.use_deterministic_algorithms(True)`、`cudnn.benchmark=False`、
`cudnn.allow_tf32=False`、`cuda.matmul.allow_tf32=False`（`CUBLAS_WORKSPACE_CONFIG=:4096:8`）。
三个臂、三个种子、两个年份全部使用同一模式；不做模式搜索或择优。2025 三区归档复现所用
的 `cudnn TF32 on` 只属于复现，不用于本区域评分。

## 5. 端点与统计

- 每案例指标：`MAE = mean(|10^pred − 10^y|)`（log10 空间预测，线性空间误差，与正式三区口径一致）。
- 每案例对 3 个种子取**平均**（种子是重复，不作为选择依据）；另报逐种子结果作为敏感性。
- 年水平宏平均：先算每月案例均值，再对**进入宏平均的月份**取平均（month-balanced）。
- 配对差：`Δ = macro(arm1) − macro(arm2)`（同一案例集合、同一种子平均）。
- 区间：**月份分层移动块自助法**，块长 7 天（主），28 天（敏感性），4000 次重复，百分位 95% CI。
- p 值：自助分布双侧（`2·min(P(Δ*≤0), P(Δ*≥0))`，截断到 1）。
- 多重比较：对预注册的 4 个检验（2 比较 × 2 年）做 **Holm**，α=0.05。

## 6. 判定

- 只有 `ready_for_scoring` 为真（缓存/模型/依赖/案例全部哈希校验通过）才允许产生分数。
- 结果全部保留：不因不显著、不达门槛而删除案例或年份。
- 不依据甘宁分数改动模型、阈值、案例规则或统计协议；如需改动，另立 v2 预注册并把 v1 标记为 superseded。

## 7. 依赖冻结

`GANSU_FREEZE.json` 记录：缓存文件与 manifest 的 sha256、`FREEZE_SELECTED.json` 的 sha256、本目录源码 sha256、`research_v2/multiyear_method.py` 与 `train_multiyear_fusion.py` 的 sha256、案例索引的 sha256、拟合得到的 beta 数值。
