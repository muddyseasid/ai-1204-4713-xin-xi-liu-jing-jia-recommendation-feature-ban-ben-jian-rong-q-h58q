"""特征缺失超阈与分布漂移自动降级混合引擎（全特征 → 轻特征 → 类目先验兜底）。"""

from __future__ import annotations

from typing import Any

from ad_feature_bridge.compat_adapter.contracts import AdaptedFeatureVector
from ad_feature_bridge.core.feature_store import FeatureStore
from ad_feature_bridge.drift_sentinel.contracts import DriftReport, StandardizedFeatureResult
from ad_feature_bridge.fallback_blender.contracts import (
    TIER_ORDER,
    BlendedFeaturePlan,
    FallbackSwitchState,
)


def validate_tier(tier: str) -> str:
    normalized = str(tier).strip().upper()
    if normalized not in TIER_ORDER:
        raise ValueError(f"Invalid fallback tier '{tier}'; expected one of {sorted(TIER_ORDER)}")
    return normalized


def pick_stricter_tier(tier_a: str, tier_b: str) -> str:
    a = validate_tier(tier_a)
    b = validate_tier(tier_b)
    return a if TIER_ORDER[a] >= TIER_ORDER[b] else b


class FallbackBlenderEngine:
    """管理持久化熔断开关的乐观锁推进，并按三档降级梯队裁剪/兜底特征向量。"""

    def __init__(self, store: FeatureStore, policy: dict[str, Any]) -> None:
        self.store = store
        self.policy = policy

    def get_switch_state(self, namespace: str) -> FallbackSwitchState:
        row = self.store.ensure_fallback_switch(namespace)
        return FallbackSwitchState.from_row(row)

    def update_switch_with_lock(
        self,
        namespace: str,
        expected_lock_version: int,
        target_tier: str,
        tripped_by: str,
        reason: str,
        psi_snapshot: float = 0.0,
        missing_ratio_snapshot: float = 0.0,
    ) -> FallbackSwitchState:
        """通过乐观锁更新降级开关状态，拒绝基于陈旧 lock_version 的并发覆盖。"""
        validated = validate_tier(target_tier)
        self.store.ensure_fallback_switch(namespace)
        row = self.store.compare_and_swap_fallback(
            namespace=namespace,
            expected_lock_version=expected_lock_version,
            active_tier=validated,
            tripped_by=tripped_by,
            reason=reason,
            psi_snapshot=psi_snapshot,
            missing_ratio_snapshot=missing_ratio_snapshot,
        )
        return FallbackSwitchState.from_row(row)

    def apply_drift_report(
        self,
        report: DriftReport,
        actor: str = "drift_sentinel",
    ) -> FallbackSwitchState:
        """根据 PSI/CSI 漂移报告自动推进全局降级熔断开关。"""
        current = self.get_switch_state(report.namespace)
        thresholds = self.policy.get("fallback_thresholds", {})
        psi_trip = float(thresholds.get("psi_trip_threshold", 0.25))

        if report.max_psi >= psi_trip * 2.0:
            desired = "STATIC_CATEGORY_PRIOR"
            reason = f"critical_drift_psi={report.max_psi:.4f}"
        elif report.should_trip_fallback or report.max_psi >= psi_trip:
            desired = "LIGHT_FEATURES"
            reason = f"drift_psi_exceeded={report.max_psi:.4f}"
        else:
            return current

        target = pick_stricter_tier(current.active_tier, desired)
        if target == current.active_tier and current.psi_snapshot >= report.max_psi:
            return current
        return self.update_switch_with_lock(
            namespace=report.namespace,
            expected_lock_version=current.lock_version,
            target_tier=target,
            tripped_by=actor,
            reason=reason,
            psi_snapshot=report.max_psi,
            missing_ratio_snapshot=current.missing_ratio_snapshot,
        )

    def _category_prior(self, category: str) -> tuple[float, float, float]:
        priors = self.policy.get("category_priors", {})
        entry = priors.get(category) or priors.get("default") or {}
        return (
            float(entry.get("ctr", 0.025)),
            float(entry.get("cvr", 0.030)),
            float(entry.get("ecpm", 24.0)),
        )

    def blend_for_request(
        self,
        adapted: AdaptedFeatureVector,
        standardized: StandardizedFeatureResult | None = None,
    ) -> BlendedFeaturePlan:
        """综合命名空间熔断状态与单次请求特征缺失/异常信号，生成可执行特征包。"""
        switch = self.get_switch_state(adapted.namespace)
        thresholds = self.policy.get("fallback_thresholds", {})
        light_thresh = float(thresholds.get("light_missing_ratio", 0.25))
        static_thresh = float(thresholds.get("static_missing_ratio", 0.60))
        z_norm_thresh = float(thresholds.get("ood_z_norm_threshold", 8.0))
        max_abs_z_thresh = float(thresholds.get("ood_max_abs_z_threshold", 6.0))

        request_tier = "FULL_FEATURES"
        reasons: list[str] = []

        if switch.active_tier != "FULL_FEATURES":
            reasons.append(f"global_switch={switch.active_tier}({switch.reason})")

        if adapted.missing_ratio >= static_thresh:
            request_tier = pick_stricter_tier(request_tier, "STATIC_CATEGORY_PRIOR")
            reasons.append(f"missing_ratio={adapted.missing_ratio:.3f}>={static_thresh:.2f}")
        elif adapted.missing_ratio >= light_thresh:
            request_tier = pick_stricter_tier(request_tier, "LIGHT_FEATURES")
            reasons.append(f"missing_ratio={adapted.missing_ratio:.3f}>={light_thresh:.2f}")

        if standardized is not None:
            if standardized.l2_z_norm >= z_norm_thresh or standardized.max_abs_z >= max_abs_z_thresh:
                request_tier = pick_stricter_tier(request_tier, "STATIC_CATEGORY_PRIOR")
                reasons.append(
                    f"ood_z_spike(l2={standardized.l2_z_norm:.2f},max={standardized.max_abs_z:.2f})"
                )

        selected_tier = pick_stricter_tier(switch.active_tier, request_tier)
        prior_ctr, prior_cvr, prior_ecpm = self._category_prior(adapted.category)

        full_map = dict(adapted.canonical_features)
        light_keys = set(
            self.policy.get(
                "light_feature_keys",
                [
                    "pit_ctr_24h",
                    "bid_floor_yuan",
                    "ad_quality_score",
                    "creative_ctr_prior",
                    "slot_position_decay",
                ],
            )
        )

        if selected_tier == "FULL_FEATURES":
            active_features = full_map
            dropped: list[str] = []
        elif selected_tier == "LIGHT_FEATURES":
            active_features = {k: v for k, v in full_map.items() if k in light_keys}
            dropped = sorted(k for k in full_map if k not in light_keys)
        else:
            active_features = {
                "category_prior_ctr": prior_ctr,
                "category_prior_cvr": prior_cvr,
                "category_prior_ecpm": prior_ecpm,
            }
            dropped = sorted(full_map.keys())

        return BlendedFeaturePlan(
            request_id=adapted.request_id,
            namespace=adapted.namespace,
            category=adapted.category,
            selected_tier=selected_tier,
            switch_tier=switch.active_tier,
            request_tier=request_tier,
            fallback_lock_version=switch.lock_version,
            degraded=selected_tier != "FULL_FEATURES",
            trigger_reasons=reasons,
            active_features=active_features,
            dropped_features=dropped,
            static_prior_ctr=prior_ctr,
            static_prior_cvr=prior_cvr,
            static_prior_ecpm=prior_ecpm,
        )
