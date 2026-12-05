"""特征版本血缘摘要、降级决策单与训练-在线一致性核验模块。"""

from ad_feature_bridge.feature_digest.contracts import (
    ConsistencyAuditReport,
    FallbackDecisionReceipt,
    FeatureDiffItem,
    FeatureLineageSummary,
)
from ad_feature_bridge.feature_digest.service import FeatureDigestService

__all__ = [
    "ConsistencyAuditReport",
    "FallbackDecisionReceipt",
    "FeatureDiffItem",
    "FeatureDigestService",
    "FeatureLineageSummary",
]
