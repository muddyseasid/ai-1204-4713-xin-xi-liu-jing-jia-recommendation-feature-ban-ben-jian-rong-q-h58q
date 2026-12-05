"""同请求同位置联合清出与幂等回执对外服务门面。"""

from __future__ import annotations

from typing import Any

from ad_feature_bridge.auction_gate.auction_engine import AuctionGateEngine
from ad_feature_bridge.auction_gate.contracts import AuctionCandidate, AuctionReceipt
from ad_feature_bridge.bid_evaluator.contracts import BidEvaluationResult
from ad_feature_bridge.compat_adapter.contracts import AdaptedFeatureVector
from ad_feature_bridge.core.feature_store import FeatureStore
from ad_feature_bridge.fallback_blender.contracts import BlendedFeaturePlan


class AuctionGateService:
    """对上游编排层暴露候选构建、联合过底价清出与回执查询能力。"""

    def __init__(self, store: FeatureStore, policy: dict[str, Any]) -> None:
        self._store = store
        self._policy = policy
        self._engine = AuctionGateEngine(store, policy)

    def build_candidate(
        self,
        adapted: AdaptedFeatureVector,
        plan: BlendedFeaturePlan,
        evaluation: BidEvaluationResult,
        slot_id: str,
        floor_ecpm: float,
        cold_start_eligible: bool = False,
    ) -> AuctionCandidate:
        """将七阶段评估输出装配为清出候选；底价由请求级广告位统一给出。"""
        return AuctionCandidate(
            request_id=adapted.request_id,
            ad_id=adapted.ad_id,
            slot_id=str(slot_id),
            bid_ecpm=float(evaluation.bid_ecpm),
            floor_ecpm=float(floor_ecpm),
            selected_tier=plan.selected_tier,
            degraded=bool(plan.degraded or evaluation.ood_rejected),
            ood_rejected=bool(evaluation.ood_rejected),
            ood_reasons=list(evaluation.ood_reasons),
            quality_score=float(plan.active_features.get("ad_quality_score", 0.0)),
            effective_prob=float(evaluation.effective_prob),
            cold_start_eligible=bool(cold_start_eligible),
        )

    def build_candidate_from_dict(self, raw: dict[str, Any]) -> AuctionCandidate:
        return AuctionCandidate.from_dict(raw)

    def clear_request(
        self,
        candidates: list[AuctionCandidate],
        namespace: str | None = None,
    ) -> AuctionReceipt:
        ns = namespace or str(self._policy.get("schema_namespace", "feed_rtb_core"))
        return self._engine.clear_request(candidates, namespace=ns)

    def get_receipt(self, request_id: str) -> dict[str, Any] | None:
        return self._engine.get_receipt(request_id)


__all__ = ["AuctionGateService", "AuctionCandidate", "AuctionReceipt"]
