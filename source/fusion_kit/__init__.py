"""
fusion_kit —— 从双视角医学影像代码中抽离出的「领域无关」多源融合工具包。

来源与出处
----------
本包是从作者自己的两个医学影像项目里抽取、去耦合并做了领域翻译的产物：

  1. UniformFusion_code_submission (双视角胸部 X 光多标签识别)
     - core/models/modules/fusions.py          -> fuse.py  (GatedFuse / XAttnFuse /
                                                   InterventionStableFuse /
                                                   RegionEvidenceFuse)
     - core/models/modules/cross_view_consistency.py
                                               -> consistency.py
                                                  (cache 机制 + CrossSourceConsistency)

  2. MCB-U-Xray (难度感知注意力调制)
     - models/modules/custom_losses/mcb_loss.py -> losses.py
     - 该仓库里的长尾损失库 (focal/ASL/LDAM/... 见其 baselines.py) 可直接引用

做了哪些「领域翻译」
------------------
  - "视角 (view / OL / SD)"   -> "数据源 (source)"：TROPOMI / OMI / 地面站 / 模式
  - "类 (class)"              -> "排放源类型" 或 "热点类别"
  - "跨视角一致性"            -> "跨源物理一致性"（见 consistency.IntegralConservationLoss）
  - 去掉了所有医学数据管线依赖（_OL/_SD 文件命名、DvXray 类别名单、ImageNet 归一化）

未做任何改动的地方
----------------
融合算子的数学形式与超参默认值与原实现保持一致，代码里逐处标注了出处。
"""

from .fuse import (
    GatedFuse,
    XAttnFuse,
    InterventionStableFuse,
    RegionEvidenceFuse,
)
from .consistency import (
    CrossSourceConsistency,
    IntegralConservationLoss,
    push_consistency,
    pop_consistency,
    reset_consistency_cache,
)
from .losses import MCBDWLoss, SignalBus

__all__ = [
    "GatedFuse",
    "XAttnFuse",
    "InterventionStableFuse",
    "RegionEvidenceFuse",
    "CrossSourceConsistency",
    "IntegralConservationLoss",
    "push_consistency",
    "pop_consistency",
    "reset_consistency_cache",
    "MCBDWLoss",
    "SignalBus",
]
