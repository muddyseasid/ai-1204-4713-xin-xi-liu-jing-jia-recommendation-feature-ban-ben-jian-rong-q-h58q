"""竞价预估、温度缩放校准与批推理不变性对外服务门面。"""

from __future__ import annotations

from typing import Any

from ad_feature_bridge.bid_evaluator.contracts import (
    BidEvaluationInput,
    BidEvaluationResult,
    CalibrationFitResult,
)
from ad_feature_bridge.bid_evaluator.scoring_engine import (
    BidEvaluatorEngine,
    compute_ece,
    stable_logsumexp,
    stable_sigmoid,
    stable_softmax,
)
from ad_feature_bridge.compat_adapter.contracts import AdaptedFeatureVector
from ad_feature_bridge.core.feature_store import FeatureStore
from ad_feature_bridge.fallback_blender.contracts import BlendedFeaturePlan


class BidEvaluatorService:
    """衔接特征降级执行方案与竞价评分模型，提供稳定预估、校准与批不变推理。"""

    def __init__(self, store: FeatureStore, policy: dict[str, Any]) -> None:
        self._store = store
        self._policy = policy
        self._engine = BidEvaluatorEngine(store, policy)

    def build_input(
        self,
        adapted: AdaptedFeatureVector,
        plan: BlendedFeaturePlan,
        l2_z_norm: float = 0.0,
        max_abs_z: float = 0.0,
        raw_logit_override: float | None = None,
    ) -> BidEvaluationInput:
        return BidEvaluationInput(
            request_id=adapted.request_id,
            ad_id=adapted.ad_id,
            category=adapted.category,
            namespace=adapted.namespace,
            selected_tier=plan.selected_tier,
            active_features=dict(plan.active_features),
            hist_tags=list(adapted.hist_tags),
            static_prior_ctr=plan.static_prior_ctr,
            static_prior_cvr=plan.static_prior_cvr,
            static_prior_ecpm=plan.static_prior_ecpm,
            l2_z_norm=float(l2_z_norm),
            max_abs_z=float(max_abs_z),
            raw_logit_override=raw_logit_override,
        )

    def evaluate_single(
        self,
        item: BidEvaluationInput,
        temperature_override: float | None = None,
    ) -> BidEvaluationResult:
        return self._engine.evaluate_single(item, temperature_override=temperature_override)

    def evaluate_batch(
        self,
        items: list[BidEvaluationInput],
        temperature_override: float | None = None,
    ) -> list[BidEvaluationResult]:
        return self._engine.evaluate_batch(items, temperature_override=temperature_override)

    def fit_calibration(
        self,
        raw_logits: list[float],
        labels: list[int],
        namespace: str | None = None,
    ) -> CalibrationFitResult:
        ns = namespace or str(self._policy.get("schema_namespace", "feed_rtb_core"))
        return self._engine.fit_and_save_calibration(ns, raw_logits, labels)

    def get_temperature(self, namespace: str | None = None) -> float:
        ns = namespace or str(self._policy.get("schema_namespace", "feed_rtb_core"))
        return self._engine.get_temperature(ns)


__all__ = [
    "BidEvaluatorService",
    "compute_ece",
    "stable_logsumexp",
    "stable_sigmoid",
    "stable_softmax",
]
