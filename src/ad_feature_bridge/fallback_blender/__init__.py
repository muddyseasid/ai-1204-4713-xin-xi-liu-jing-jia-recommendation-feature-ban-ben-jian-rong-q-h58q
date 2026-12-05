"""特征缺失与分布漂移三级降级兜底与熔断持久化模块。"""

from ad_feature_bridge.fallback_blender.contracts import (
    TIER_ORDER,
    BlendedFeaturePlan,
    FallbackSwitchState,
)
from ad_feature_bridge.fallback_blender.service import FallbackBlenderService

__all__ = [
    "BlendedFeaturePlan",
    "FallbackBlenderService",
    "FallbackSwitchState",
    "TIER_ORDER",
]
