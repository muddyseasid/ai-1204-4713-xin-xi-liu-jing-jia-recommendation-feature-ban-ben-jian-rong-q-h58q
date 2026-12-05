"""特征血缘摘要与降级决策单台账对外服务门面。"""

from __future__ import annotations

from typing import Any

from ad_feature_bridge.bid_evaluator.contracts import BidEvaluationResult
from ad_feature_bridge.compat_adapter.contracts import AdaptedFeatureVector
from ad_feature_bridge.core.feature_store import FeatureStore
from ad_feature_bridge.fallback_blender.contracts import BlendedFeaturePlan
from ad_feature_bridge.feature_digest.contracts import (
    ConsistencyAuditReport,
    FallbackDecisionReceipt,
)
from ad_feature_bridge.feature_digest.ledger_engine import FeatureDigestEngine
from ad_feature_bridge.pit_assembler.contracts import PitFeatureBundle


class FeatureDigestService:
    """对外提供决策单签发、台账汇总与训练-在线一致性核验服务。"""

    def __init__(self, store: FeatureStore) -> None:
        self._store = store
        self._engine = FeatureDigestEngine(store)

    def record_decision(
        self,
        adapted: AdaptedFeatureVector,
        pit_bundle: PitFeatureBundle,
        plan: BlendedFeaturePlan,
        evaluation: BidEvaluationResult,
    ) -> FallbackDecisionReceipt:
        return self._engine.issue_receipt(
            adapted=adapted,
            pit_bundle=pit_bundle,
            plan=plan,
            evaluation=evaluation,
        )

    def get_receipt(self, receipt_id: str) -> dict[str, Any] | None:
        return self._engine.get_receipt(receipt_id)

    def list_receipts(self, namespace: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        return self._engine.list_receipts(namespace=namespace, limit=limit)

    def summarize_ledger(self, namespace: str = "feed_rtb_core") -> dict[str, Any]:
        return self._engine.summarize_ledger(namespace)

    def verify_train_serving_consistency(
        self,
        request_id: str,
        namespace: str,
        training_features: dict[str, float],
        online_features: dict[str, float],
        training_schema_digest: str,
        online_schema_digest: str,
        abs_tolerance: float = 1e-4,
    ) -> ConsistencyAuditReport:
        return self._engine.audit_train_serving_consistency(
            request_id=request_id,
            namespace=namespace,
            training_features=training_features,
            online_features=online_features,
            training_schema_digest=training_schema_digest,
            online_schema_digest=online_schema_digest,
            abs_tolerance=abs_tolerance,
        )


__all__ = ["FeatureDigestService"]
