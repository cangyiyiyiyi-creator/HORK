# 数据与模型资产

变量为 TROPOMI NO₂ **对流层柱量**。历史字段 `no2_total_column` 命名有误导性。线性指标单位为 `10^15 molecules/cm²`；实现中还包含对数变换，按构造脚本的单位换算执行。

前期预处理数据由谢宇或其课题组直接提供，相关来源论文 DOI：`10.3390/rs18101470`。来源文献的筛选规则与每一批本地文件实际执行规则需要区分；早期数据和 2026 产品完全统一 QA 的结论尚未核实。2026 网格化实现明确使用 QA≥0.75。

| 材料 | 本目录状态 | 对应位置 |
|---|---|---|
| 正式训练 1,861 例、2024 开发 903 例 | 名单与统计量已附 | `source/RESEARCH/method_parallel_v1/q1_three_methods_formal_v1_20261019/cache_s*/manifest.json` |
| 2025 941 例 | 名单已附 | 同目录的 `evaluation_2025/cache_2025/s*/manifest.json` |
| 全部实验成员和 A/B 布局索引 | 已附，共 6,844 行，存在实验重叠 | `reproducibility/SAMPLE_MANIFEST_COMPLETE.csv` |
| 三种子输入和潜在特征统计量 | 已附，保留原 manifest SHA | `configs/normalization_by_seed.json` |
| 原始 TROPOMI、CAMS 与派生缓存 | 需要单独提供 | 下表所列历史位置 |
| 模型检查点 | 本目录只附 SHA、选中步及运行元数据 | `reproducibility/audit_v1/FROZEN_ASSET_LEDGER.csv` |
| 气候态/CAMS 桥接系数 | 系数与拟合年份已附；完整气候态数组另行提供 | `reproducibility/audit_v1/BRIDGE_PARAMETERS.json` |
| 主比较逐案例误差与物理尺度结果 | 已附，可标准库复算 | `reproducibility/audit_v1/inputs/` |
| 完整逐像元预测 | 需要单独提供 | 历史评价输出 |

上表的“本目录状态”描述 GitHub 源码目录。2024–2025 检查点、输入缓存和本轮验证预测现已通过 [Zenodo 固定版本 DOI](https://doi.org/10.5281/zenodo.25742316) 和 GitHub Release 附件发布，2026H1 主比较另有带 SHA-256 的输入附件。Zenodo 的实际数据文件已逐块下载并核验，恢复格式见下方归档说明。各年份与图表的具体归档覆盖、访问方式及剩余缺口见 [归档与访问说明](ARCHIVE_AND_ACCESS_CN.md)。

投稿前归档资产的逐文件路径、大小和 SHA-256 见 `reproducibility/audit_v1/SUBMISSION_ASSET_FILE_MANIFEST.csv`。清单包含 9,368 个文件、27,495,139,879 字节（约 27.5 GB），不包含稿件文件。它只是校验清单，不包含资产本身。可在包含 `RESEARCH/` 目录的工作区根目录运行 `python scripts/verify_submission_assets.py --workspace-root /path/to/workspace`，逐文件核对本地材料。

以 `source/` 为历史工作区根，历史数据代码引用：

| 路径 | 内容 |
|---|---|
| `RESEARCH/data/q1_multiregion_point_v1/` | 三区每日网格、日期、经纬度、计数、QA、云量 |
| `RESEARCH/method_parallel_v1/q1_cams_gee_full_20261019/full/` | CAMS 原始/对齐输入 |
| `RESEARCH/method_parallel_v1/q1_cams_innovation_full_s0_v1_20261019/cache/` | 基础 `xs/xt/xc/extra/y/miss` 缓存 |
| `RESEARCH/method_parallel_v1/q1_c3k_cams_s0_v1_20261019/kernel_inputs/` | 核输入、坐标与先验 |
| `RESEARCH/method_parallel_v1/q1_fica_cams_s0_v1_20261019/` | seed0 潜在特征及其冻结资产 |
| `RESEARCH/method_parallel_v1/q1_three_methods_formal_v1_20261019/cache_s*/` | 种子特定特征缓存 |
| `RESEARCH/runs/q1_formal_*/selected.pt` | 正式选中模型，逐文件 SHA 见资产清单 |

资产清单中的 39 个运行标签对应 36 个不同检查点 SHA；部分对照为别名复用。检查点与数据发布时应保留这种关系。运行元数据已复制到 `source/RESEARCH/runs/`，不表示权重文件已存在，也不应仅凭 `manifest.json` 判定新的训练任务已完成。

## 入口与迁移边界

正式算法入口为 `q1_three_methods_formal_v1_20261019/pipeline.py`，训练配置、优化器、选模与早停逻辑保留于 `common.py/train.py`，主比较统计位于 `report.py`。这些是历史研究入口，需要恢复其输入资产后再运行。

2026-12-10 清理后，早期 C3K/FICA/粗校正目录仅保留输入构造与历史说明；其独立替代模型和训练入口已删除。掩膜对照改用 `E14_FUSION/gapfill_cache.py` 读取相同缓存；F7 独立入口为 `E14_FUSION/fusion_f7.py`。提取只涉及发布副本，未改动正式 HOKR 核心或重拟合任何参数。HBP 独立代码与资产保留。

原正式 `FREEZE.json` 有 131 项全仓来源检查；2026-11-27 核查为 124 项一致、7 项变化。本次复制正式核心源码，保留原冻结记录，不改写旧 SHA。部分未用到的下载器未纳入本次源码子集；共享依赖 `fusion_kit/fuse.py` 仍为核查时的当前版本，与旧冻结不同。完整端到端重放需要恢复匹配版本并重新审计依赖；本次模型导入检查不证明历史全部计算等价。

R3 旧几何规划工具含原机器绝对路径，融合辅助注册表也保留历史目录地址。本次未为执行这些历史入口自动创建链接或绕过冻结检查。`provenance/HARDCODED_PATHS.csv` 列出需要迁移的路径所在位置。

已经独立验证的两条入口为根目录逐案例误差复算和 `scripts/check_models.py`。这两条不依赖原工作区或未随附的模型资产。
