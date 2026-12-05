"""Welford 在线标准化与分布漂移监测对外服务门面。"""

from __future__ import annotations

from typing import Any

from ad_feature_bridge.compat_adapter.contracts import AdaptedFeatureVector
from ad_feature_bridge.core.feature_store import FeatureStore
from ad_feature_bridge.drift_sentinel.contracts import (
    DriftReport,
    StandardizedFeatureResult,
    WelfordFeatureStats,
)
from ad_feature_bridge.drift_sentinel.welford_drift import (
    DriftSentinelEngine,
    WelfordAccumulator,
    compute_psi_and_csi,
)


class DriftSentinelService:
    """对外提供 Welford 在线统计更新、安全 Z-Score 标准化与 PSI/CSI 漂移检测。"""

    def __init__(self, store: FeatureStore, policy: dict[str, Any]) -> None:
        self._store = store
        self._policy = policy
        self._engine = DriftSentinelEngine(store, policy)

    def fit_baseline(
        self,
        samples: list[dict[str, float]],
        namespace: str | None = None,
    ) -> dict[str, WelfordFeatureStats]:
        ns = namespace or str(self._policy.get("schema_namespace", "feed_rtb_core"))
        return self._engine.update_feature_stats(ns, samples)

    def standardize_adapted(self, adapted: AdaptedFeatureVector) -> StandardizedFeatureResult:
        return self._engine.standardize_vector(adapted.namespace, adapted.canonical_features)

    def standardize_features(
        self,
        features: dict[str, float],
        namespace: str | None = None,
    ) -> StandardizedFeatureResult:
        ns = namespace or str(self._policy.get("schema_namespace", "feed_rtb_core"))
        return self._engine.standardize_vector(ns, features)

    def evaluate_drift(
        self,
        baseline_samples: list[dict[str, float]],
        current_samples: list[dict[str, float]],
        schema_version: str = "v2",
        namespace: str | None = None,
    ) -> DriftReport:
        ns = namespace or str(self._policy.get("schema_namespace", "feed_rtb_core"))
        return self._engine.evaluate_drift(
            namespace=ns,
            schema_version=schema_version,
            baseline_samples=baseline_samples,
            current_samples=current_samples,
        )

    def get_stats(self, namespace: str | None = None) -> dict[str, WelfordFeatureStats]:
        ns = namespace or str(self._policy.get("schema_namespace", "feed_rtb_core"))
        return self._engine.get_feature_stats(ns)

    def list_alerts(self, namespace: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        ns = namespace or str(self._policy.get("schema_namespace", "feed_rtb_core"))
        return self._store.query_all(
            """
            SELECT alert_id, namespace, feature_name, psi_val, csi_val,
                   severity, schema_version, created_at
            FROM drift_alerts
            WHERE namespace = ?
            ORDER BY created_at DESC
            LIMIT ?
            """,
            (ns, int(limit)),
        )


__all__ = ["DriftSentinelService", "WelfordAccumulator", "compute_psi_and_csi"]
