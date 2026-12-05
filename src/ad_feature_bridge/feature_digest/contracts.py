"""特征版本血缘摘要、降级兜底决策单与训练-在线一致性核验契约定义。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class FeatureLineageSummary:
    """单次竞价特征流转的完整版本与摘要血缘记录。"""

    namespace: str
    source_version: str
    target_version: str
    schema_digest: str
    config_digest: str
    pit_lineage_signature: str
    blocked_future_events: int
    cache_status: str
    invalidated_stale_entries: int
    fallback_lock_version: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FallbackDecisionReceipt:
    """持久化落库的跨版本兼容特征向量与降级兜底决策单。"""

    receipt_id: str
    request_id: str
    ad_id: str
    category: str
    lineage: FeatureLineageSummary
    selected_tier: str
    degraded: bool
    trigger_reasons: list[str]
    missing_fields: list[str]
    missing_ratio: float
    ood_rejected: bool
    ood_reasons: list[str]
    decision_action: str
    raw_logit: float
    calibrated_prob: float
    effective_prob: float
    bid_ecpm: float
    digest_hash: str
    created_at: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "receipt_id": self.receipt_id,
            "request_id": self.request_id,
            "ad_id": self.ad_id,
            "category": self.category,
            "lineage": self.lineage.to_dict(),
            "selected_tier": self.selected_tier,
            "degraded": self.degraded,
            "trigger_reasons": list(self.trigger_reasons),
            "missing_fields": list(self.missing_fields),
            "missing_ratio": self.missing_ratio,
            "ood_rejected": self.ood_rejected,
            "ood_reasons": list(self.ood_reasons),
            "decision_action": self.decision_action,
            "raw_logit": self.raw_logit,
            "calibrated_prob": self.calibrated_prob,
            "effective_prob": self.effective_prob,
            "bid_ecpm": self.bid_ecpm,
            "digest_hash": self.digest_hash,
            "created_at": self.created_at,
        }


@dataclass(frozen=True)
class FeatureDiffItem:
    """训练侧与在线侧单个特征的偏差核验项。"""

    feature_name: str
    training_value: float | None
    online_value: float | None
    abs_diff: float
    within_tolerance: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ConsistencyAuditReport:
    """训练-在线特征一致性核验台账报告。"""

    request_id: str
    namespace: str
    schema_digest_matched: bool
    training_schema_digest: str
    online_schema_digest: str
    passed: bool
    max_abs_diff: float
    mismatched_fields: list[str] = field(default_factory=list)
    diff_items: list[FeatureDiffItem] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "namespace": self.namespace,
            "schema_digest_matched": self.schema_digest_matched,
            "training_schema_digest": self.training_schema_digest,
            "online_schema_digest": self.online_schema_digest,
            "passed": self.passed,
            "max_abs_diff": self.max_abs_diff,
            "mismatched_fields": list(self.mismatched_fields),
            "diff_items": [item.to_dict() for item in self.diff_items],
        }
