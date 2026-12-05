"""降级策略切换与熔断状态持久化对外服务门面。"""

from __future__ import annotations

from typing import Any

from ad_feature_bridge.compat_adapter.contracts import AdaptedFeatureVector
from ad_feature_bridge.core.feature_store import FeatureStore
from ad_feature_bridge.drift_sentinel.contracts import DriftReport, StandardizedFeatureResult
from ad_feature_bridge.fallback_blender.blender_engine import FallbackBlenderEngine
from ad_feature_bridge.fallback_blender.contracts import (
    BlendedFeaturePlan,
    FallbackSwitchState,
)


class FallbackBlenderService:
    """对外提供降级熔断开关乐观锁维护、漂移联动熔断与单请求特征混合裁决。"""

    def __init__(self, store: FeatureStore, policy: dict[str, Any]) -> None:
        self._store = store
        self._policy = policy
        self._engine = FallbackBlenderEngine(store, policy)

    def get_switch_state(self, namespace: str | None = None) -> FallbackSwitchState:
        ns = namespace or str(self._policy.get("schema_namespace", "feed_rtb_core"))
        return self._engine.get_switch_state(ns)

    def toggle_switch(
        self,
        target_tier: str,
        expected_lock_version: int,
        tripped_by: str = "operator",
        reason: str = "manual_toggle",
        namespace: str | None = None,
        psi_snapshot: float = 0.0,
        missing_ratio_snapshot: float = 0.0,
    ) -> FallbackSwitchState:
        ns = namespace or str(self._policy.get("schema_namespace", "feed_rtb_core"))
        return self._engine.update_switch_with_lock(
            namespace=ns,
            expected_lock_version=expected_lock_version,
            target_tier=target_tier,
            tripped_by=tripped_by,
            reason=reason,
            psi_snapshot=psi_snapshot,
            missing_ratio_snapshot=missing_ratio_snapshot,
        )

    def apply_drift_report(
        self,
        report: DriftReport,
        actor: str = "drift_sentinel",
    ) -> FallbackSwitchState:
        return self._engine.apply_drift_report(report, actor=actor)

    def blend_request(
        self,
        adapted: AdaptedFeatureVector,
        standardized: StandardizedFeatureResult | None = None,
    ) -> BlendedFeaturePlan:
        return self._engine.blend_for_request(adapted, standardized=standardized)


__all__ = ["FallbackBlenderService"]
