"""跨特征版本字段映射、缺失回填与摘要缓存管理模块。"""

from ad_feature_bridge.compat_adapter.contracts import (
    AdaptedFeatureVector,
    CacheAuditRecord,
    RawBidFeatureRequest,
)
from ad_feature_bridge.compat_adapter.service import CompatAdapterService

__all__ = [
    "AdaptedFeatureVector",
    "CacheAuditRecord",
    "CompatAdapterService",
    "RawBidFeatureRequest",
]
