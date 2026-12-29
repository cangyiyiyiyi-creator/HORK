# HOKR：NO₂ 对流层柱量重建代码

本目录整理自论文《周四已修改稿》（本地文件名为 `周四已修改版.docx`），包含正式 HOKR 实现、卫星主干、强 U-Net、消融、样本构造、评价统计，以及可独立运行的核心结果复算。

稿件 SHA256：`9de756a4760711f04f302f5535dda89d72db94713a2b7d3be8e90f37e2f1b662`。代码整理日期：2026-12-07。

仓库：<https://github.com/cangyiyiyiyi-creator/HORK>（仓库名 HORK；方法名 HOKR）。

2026-12-10 清理了 21 个旧替代模型、重复训练入口、旧汇总与演示文件。论文的正式 HOKR、主干、消融、对照和复算材料继续保留。HBP 的代码、权重与复现包在独立桌面目录中保留，本次清理未改动；具体范围见 [CODE_SCOPE_CN.md](docs/CODE_SCOPE_CN.md)。

## 直接运行：复算已有结果

在本目录打开终端，使用 Python 3.9 或更新版本执行：

```bash
python -B scripts/verify_release.py
python -B reproduce_core_tables.py --audit reproducibility/audit_v1 --out outputs/core_v1
```

以上命令只需要 Python 标准库。第二条命令从随附的逐案例误差重新计算核心点估计，并核对 **967 项**结果；`outputs/core_v1` 必须是尚不存在的目录，再次运行时换一个输出目录名称。

覆盖内容包括 216 个区域—月份—种子单元、2024/2025 主比较、线性 MAE/RMSE/偏差及 2026H1 三种子主指标。它不运行模型，不重新训练，也不重抽置信区间。全部表图的覆盖范围见 [TABLE_FIGURE_COVERAGE.csv](docs/TABLE_FIGURE_COVERAGE.csv)。

## 模型代码与依赖

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell 使用：.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -B scripts/check_models.py
```

`check_models.py` 在 CPU 上导入正式模型，沿用原自检核对 11 种模型的参数数量，不加载观测或权重，不做推理。层次 HOKR 为 **4,884 参数**，全局版本为 4,874 参数。

`requirements.txt` 对应本次代码检查环境的版本，不是原始训练环境锁文件。CUDA 版 PyTorch 请按设备和 PyTorch 官方安装说明安装；本次检查环境的 PyTorch 为 `2.8.0+cu128`。历史训练程序包含 Linux 的 `fcntl` 与符号链接操作，建议在 Linux 或 WSL 中使用。

## 文件内容

| 路径 | 用途 |
|---|---|
| `source/RESEARCH/method_parallel_v1/q1_three_methods_formal_v1_20261019/` | 正式模型、训练、缓存构造、日期块自助法、Holm 校正与 2025 评价 |
| `source/RESEARCH/method_parallel_v1/q1_cams_innovation_full_s0_v1_20261019/` | CAMS 对齐、历史气候态、基础样本构造 |
| `source/RESEARCH/method_parallel_v1/q1_c3k_cams_s0_v1_20261019/` | 核求解输入 |
| `source/RESEARCH/method_parallel_v1/q1_fica_cams_s0_v1_20261019/` | 潜在特征构造 |
| `source/RESEARCH/method_parallel_v1/q1_r3_hokr_v1_20261020/` | A/B 布局、共同评分集 T、HOKR 压力测试 |
| `source/RESEARCH/method_parallel_v1/mask_synth_v2/` | 值盲连片缺测布局算法 |
| `source/RESEARCH/method_parallel_v1/q1_hokr_mechanism_v1_20261020/` | 机制消融 |
| `source/RESEARCH/method_parallel_v1/q1_gansu_transfer_v1_20261021/` | 甘宁迁移脚本与冻结名单 |
| `source/RESEARCH/method_parallel_v1/q1_external_baselines_v4_20261020/` | 变分网络与最优插值的 NO₂ 适配实现及出处 |
| `source/RESEARCH/innovation_loop_v4_20261104/E14_FUSION/` | 掩膜网络、独立缓存读取与 F7 分歧融合；2024 入口为 `fusion_f7.py` |
| `source/research_v2/`、`source/research_v3/`、`source/fusion_kit/` | 以上实现导入的共享依赖；整个模块随原代码保留，不代表其中所有方法均用于本稿 |
| `configs/` | 三种子归一化统计量、本次检查环境 |
| `reproducibility/` | 样本名单、逐案例误差、掩膜元数据、资产和冻结核对表 |
| `provenance/` | 复制来源、文件 SHA256 和检查记录 |
| `docs/` | 样本集合对应表、实现说明、数据与资产需求、上传步骤 |

## 完整训练与模型推理所需材料

模型权重、2024–2025 输入缓存、预测和验证结果已发布到 [固定版本 GitHub Release](https://github.com/cangyiyiyiyi-creator/HORK/releases/tag/hokr-gmd-20261227)。2026H1 主比较的网格、历史输入、CAMS 日场和检查点另附 `HOKR_2026_H1_SUPPLEMENT_20261229.tar.zst`。持久归档版本 DOI 为 [10.5281/zenodo.25742316](https://doi.org/10.5281/zenodo.25742316)，覆盖原 2024–2025 归档及 2026H1 主比较附件，云端下载副本已逐块核验 SHA-256。访问条件、恢复命令和各年份覆盖范围见 [归档与访问说明](docs/ARCHIVE_AND_ACCESS_CN.md)。

本目录提供**源码与核心结果复算材料**。大型 NPZ/NPY 输入缓存、模型权重和 2024–2025 验证预测通过上述 Release 提供；源码目录内保留样本清单、路径、选中步数和 SHA256。原始遥感数据的获取及其余图表的资产需求见 [DATA_AND_ASSETS_CN.md](docs/DATA_AND_ASSETS_CN.md)。

`source/` 保留历史目录关系。正式 HOKR 核心与保留的历史来源文件维持原字节，掩膜对照依赖和 F7 从旧探针中单独提取，变更记录见 `provenance/CLEANUP_20261210.json`。历史训练入口依赖外部资产，部分旧工具还保留原机器路径；历史全仓冻结清单不等于本次源码子集的清单。因此请先完成资产恢复及路径迁移，再使用历史训练入口。当前已验证的独立入口是上面的核心结果复算和模型参数检查；未在本次发布中验证端到端重训和全部图表重放。

重要口径：样本索引共有 6,844 条实验成员/布局记录，含重叠，不能当成独立样本总数；融合开发 436 例仅含 NCP/YRD，主开发 903 例为三区；F7 的 `0.06067332625389099` 是历史 JSON 最后保留折的尺度值。详细说明见 [MANUSCRIPT_INSERTS_CN.md](docs/MANUSCRIPT_INSERTS_CN.md)。

## 上传 GitHub

上传本目录中的文件和子目录即可，步骤见 [GITHUB_UPLOAD_CN.md](docs/GITHUB_UPLOAD_CN.md)。文件夹已包含 `.gitignore` 和完整性清单；原论文与大型二进制资产未放入源码目录。代码采用 MIT License，许可范围和第三方说明见 [LICENSE](LICENSE) 与 [LICENSE_STATUS.md](docs/LICENSE_STATUS.md)。
