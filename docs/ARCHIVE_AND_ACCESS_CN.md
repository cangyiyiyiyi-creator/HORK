# 投稿归档、访问条件与 2026 年覆盖范围

本次公开发布的固定源码版本为 `32071b430c56537f47491ad40ab8a6d01f3eac4b`，标签为 `hokr-gmd-20261227`。根目录代码许可证为 MIT。后续归档说明文档的修改另记 Git 提交。

## 已公开的材料

| 材料 | 位置及版本 | 访问条件与许可记录 |
|---|---|---|
| 项目代码 | GitHub 标签 `hokr-gmd-20261227` | 公开读取，项目自有代码采用 MIT，第三方材料保留各自条款 |
| 三种子模型权重 | 2024–2025 完整归档的 `workspace/RESEARCH/runs/`，2026 附件也包含主比较用到的 9 个检查点 | 公开下载，无需登录、个人申请或审稿人身份。权利人已授权公开分发，权重单独的下游复用许可证尚未选定 |
| 2024–2025 基础、核输入及种子参照缓存 | 原归档的 `workspace/RESEARCH/method_parallel_v1/`，逐文件 SHA 见归档内清单 | 公开下载，无需登录或申请。派生缓存单独的下游复用许可证尚未选定，上游产品条款与来源署名继续适用 |
| 2026H1 网格输入、历史网格和 CAMS 日场 | `HOKR_2026_H1_SUPPLEMENT_20261229.tar.zst`，逐文件 SHA 见 `reproducibility/submission_20261229/ASSETS_2026.csv` | 公开下载，无需登录或申请。项目权利人已授权公开分发，派生数据单独的下游复用许可证尚未选定，上游产品保留其提供方条款 |
| 2026 冻结名单、逐案例误差、分析代码和核对结果 | 2026 附件和 `reproducibility/submission_20261229/` | 随公开附件提供，当前核对的范围与缺口见下表 |

持久归档已发布：[Zenodo 版本 DOI：10.5281/zenodo.25742316](https://doi.org/10.5281/zenodo.25742316)，版本 `hokr-gmd-20261227+2026H1-20261229`，作者为代程宇。该记录包含实际权重、输入缓存和 2026H1 主比较附件。额外源码快照 `HOKR_source_e345820.tar.gz` 对应提交 `e34582016eb84caf390d8581e130e49b89aac2b3`，在固定科学源码之上补入归档访问说明及 2026 覆盖核对。

GitHub 保留 13 个原归档分卷和独立的 2026 附件，其下载、合并与验证命令见 [GitHub 发布页](https://github.com/cangyiyiyiyi-creator/HORK/releases/tag/hokr-gmd-20261227)。Zenodo 为传输可靠性采用 81 个数据文件：原分卷 04 和 06 保留整卷，其余分卷及 2026 附件进一步分块。请从 Zenodo 下载 `ZENODO_CHUNKS.json`、`restore_zenodo_chunks.py` 和清单列出的全部数据文件，在同一目录运行：

```sh
python3 restore_zenodo_chunks.py /path/to/downloads --manifest /path/to/downloads/ZENODO_CHUNKS.json
```

该脚本逐块核验 SHA-256，恢复 13 个原分卷和 2026 附件，再合并并核验原 24.9 GB 归档。保留下载分块时，恢复过程约需额外 50 GB 空间。随后分别使用 `tar --zstd -xf` 解压原归档和 2026 附件，恢复其中的 `workspace/` 目录。

TROPOMI 原始产品按 Copernicus Sentinel Data Legal Notice 提供，派生数据应保留 Sentinel 数据及修改来源的署名。前期网格输入来自作者获供的处理档案，其提供者与处理出处见 `DATA_AND_ASSETS_CN.md`。原始产品条款和获供派生数据的许可记录应一并保留。[Copernicus 数据条款](https://dataspace.copernicus.eu/terms-and-conditions)

CAMS 文件的原始元数据标识数据集为 `ECMWF/CAMS/NRT`。该产品目录说明允许使用、复制和再分发，并要求对 Copernicus Atmosphere Monitoring Service 信息及修改进行署名。本研究的 CAMS 日场和桥接输入应引用该来源，并保留每日日场的来源与时间元数据。[ECMWF/CAMS/NRT 产品及使用条款](https://developers.google.com/earth-engine/datasets/catalog/ECMWF_CAMS_NRT)

MIT 的适用范围和第三方代码出处见 `LICENSE_STATUS.md`。以上访问条件按当前公开发布状态记录；权重和派生缓存的单独复用许可证仍需由相应权利人选定。

## 2026 年结果的覆盖核对

| 稿件结果 | 原归档覆盖 | 本次补充及核验 | 仍待完成 |
|---|---|---|---|
| 2026H1 HOKR 与强 U-Net 主比较、保存的高值层误差 | 已附源代码和三种子逐案例评分 | 补入三区 2026 网格、构造气候态及历史输入所需的历史网格、冻结名单对应目标日的 CAMS 数组和原校验元数据、9 个检查点、分析与冻结记录。原 2026 清单 11 项 SHA、主比较 6 个检查点 SHA 与既有冻结一致，主干 3 个权重与原归档清单一致 | 本次未重新前向推理或重抽区间；2026 历史冻结未记录逐网格文件 SHA，本次网格字节身份以新清单为准，与历史推理输入逐字节相同尚未证实 |
| 1,028 条冻结名单至 1,027 个评分案例 | 已保存逐案例评分 | 每个种子均排除 YRD、目标日 2026-06-22、供体日 2026-06-27 的同一条记录，三个种子合计 3,081 行、174 个目标日期；六个宏平均点估计与原评分核对一致 | 维持冻结名单及排除说明 |
| 2026 条件融合 | 已附评价实现和固定阈值的源码 | 列出额外权重需求，确认主比较材料已随附 | 本地 `RESEARCH/` 未找到 `l1_seed0_st7200_last.pt`、`nll_seed0_st7200_last.pt` 和 `STACK_2026.json`。取得这些文件、核对其原始身份并归档后，才能说明该结果的材料齐备 |
| 原始 L2 至网格全流程 | 已附部分网格化实现 | 本次发布从现有网格输入起跑所需的材料 | 原始轨道文件和获供点产品的完整来源、许可与处理记录，以及全链重建核验仍需另行落实 |

## 稿件中的固定版本引用

稿件的 Code and data availability 应引用上述真实版本 DOI，并区分固定科学源码提交与后续归档文档提交。可使用以下文字：

> The HOKR source code and archived validation materials are available from Zenodo (代程宇, 2026, version hokr-gmd-20261227+2026H1-20261229, https://doi.org/10.5281/zenodo.25742316). The frozen scientific source is GitHub release `hokr-gmd-20261227`, commit `32071b430c56537f47491ad40ab8a6d01f3eac4b`, under the MIT License. The archive also includes source snapshot `e34582016eb84caf390d8581e130e49b89aac2b3`, which adds access documentation and the 2026 coverage audit. The 2024–2025 archive contains frozen model checkpoints, input caches, validation scripts, predictions and scoring outputs. The separately checksummed 2026 H1 supplement provides regional grids, historical inputs, CAMS daily fields, nine checkpoints, the frozen case list and saved case scores for the main HOKR versus strong U-Net comparison. All attached files are publicly downloadable without authentication or an individual access request. Model weights and derived caches retain their existing rights status; no separate downstream reuse licence has been assigned. TROPOMI inputs retain the Copernicus Sentinel Data legal notice and attribution requirements, and CAMS inputs retain the provider terms and attribution requirements. The cloud copies of all 81 data files were downloaded and verified using SHA-256; reconstruction reproduces the original archive SHA-256 `f91900c94f799b33c5c183fb192cce1805348d9bff9f35bc9bb693f137534259`. The 2026 conditional-fusion assets remain incomplete, and historical grid-file byte identity is unverified because the historical freeze lacks individual grid hashes; the published coverage audit specifies these limits.

原 24.9 GB 归档的 SHA-256 为 `f91900c94f799b33c5c183fb192cce1805348d9bff9f35bc9bb693f137534259`。2026 附件的文件名、大小和 SHA-256 见 `reproducibility/submission_20261229/ARCHIVE_2026.json`。全部 81 个 Zenodo 数据文件已从云端下载并逐块验证 SHA-256，重组后的原归档及 2026 附件也与上述 SHA-256 一致。发布与校验回执见 `reproducibility/submission_20261229/ZENODO_PUBLICATION.json` 和 `ZENODO_CHUNK_VERIFICATION.json`。
