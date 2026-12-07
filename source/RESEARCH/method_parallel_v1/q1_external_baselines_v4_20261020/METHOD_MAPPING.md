# 文献核查与实现映射

## 选择依据

1. Beauchamp et al. (2025), *Multiscale neural assimilation scheme for high-resolution sea surface temperature reconstruction from satellite observations*, Scientific Reports 15,39928. DOI: https://doi.org/10.1038/s41598-025-23682-9
2. Beauchamp et al. (2023), *4DVarNet-SSH: end-to-end learning of variational interpolation schemes for nadir and wide-swath satellite altimetry*, GMD 16,2119–2147. https://gmd.copernicus.org/articles/16/2119/2023/
3. Reynolds et al. (2007), *Daily High-Resolution-Blended Analyses for Sea Surface Temperature*, Journal of Climate. https://doi.org/10.1175/2007JCLI1824.1 — 成熟 OI 思路的来源；不是声称重现 NOAA 全球 OISST 产品。

4DVarNet 与 HOKR 都利用可见观测约束空间重建，但前者学习先验与迭代求解，后者作逐案例闭式校准；OI 则是观测创新空间传播的经典对照。选择看机制相关性，不按名称新旧或预计输赢挑选。

## 作者代码核查

https://github.com/maxbeauchamp/4dvarnet-sst
核定 commit：`1df2e422907195b3443675a65afb10349c33ce0c`。
核查文件：`contrib/solver.py`、`config/xp/anom/dmi_sst_all_baltic_wcoarse_wgeo.yaml`。

该提交的入口引用 `contrib.DMI.SST.*`，仓库实际目录没有对应层级；`contrib/solver.py` 的 VAE 分支引用缺失的 `contrib.DMI.SST.VAE`，`src/models.py` 还引用缺失的 BCDUNet。不能原样声称“一键复现2025最强VAE分支”。本包不使用它的SST预训练checkpoint。

**本包可执行项为双线性分支的显式适配 `varnet_bilin_no2`；2025 attention-VAE 分支仍未复现。** 这能补一个文献方法家族的对照，但不能消除所有“最新方法比较”缺口。论文需把这一限制写明，不能写“击败2025原模型”。本包数学实现为独立精简实现，非作者背书。

| 项 | 作者可核对机制 | 本包处理 |
|---|---|---|
| 先验 | BilinAEPriorCost_wgeo：线性卷积支路 + 两支路乘积 | 保留双线性形式；输入为当前异常+48条件通道 |
| 观测成本 | 仅有限/可见观测参与MSE | keep布尔掩膜，空观测成本为0 |
| 求解 | ConvLSTM处理梯度；15步 | 保留；初始梯度RMS加1e-8下限防0/0 |
| 更新 | learned_update/(k+1) + lr_grad*(k+1)/N*gradient | 保留；lr_grad取类默认0.2而非SST配置1000，单位/归一化不同 |
| 条件 | SST经纬度/地形等 | 同strong U-Net的48通道，含CAMS、历史、季节、掩膜、坐标 |
| 时间状态 | 多时次联合重建 | 当日状态；历史作为固定条件，不称完整4D轨迹复现 |
| 外层损失 | SST有自监督/重建/梯度等配置 | 统一本任务hidden MAE；改变损失必须披露 |
| 特定变量 | SST海陆掩膜、海洋平滑、VAE预训练 | 不迁移海洋专有设置；不伪造缺失VAE分支 |

OI 同样为 NO₂ 适配：CAMS 已桥接到目标 log10 空间；高斯核、32近邻、训练期选相关尺度和方差比。不是 HOKR 换名，也不是原论文的完整多传感器SST系统。

## 不能写的结论

- “最新文献方法已全部覆盖”“HOKR首次融合模式与卫星”“一区录用有保证”。
- 把 OI-CAMS 的重复配对当三个随机种子证据。
- 把本包 VarNet 适配结果当作者原论文报告值或VAE分支结果。
- 没有收敛证据就把固定预算差距说成方法上限。
