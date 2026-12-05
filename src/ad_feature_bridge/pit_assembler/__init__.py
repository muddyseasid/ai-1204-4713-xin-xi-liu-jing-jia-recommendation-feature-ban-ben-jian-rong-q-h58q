"""严格时间点（Point-in-Time）CTR/CVR 统计特征拼装模块。"""

from ad_feature_bridge.pit_assembler.contracts import (
    AdEventRecord,
    PitFeatureBundle,
    PitQueryRequest,
    PitWindowStats,
)
from ad_feature_bridge.pit_assembler.service import PitAssemblerService

__all__ = [
    "AdEventRecord",
    "PitAssemblerService",
    "PitFeatureBundle",
    "PitQueryRequest",
    "PitWindowStats",
]
