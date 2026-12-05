"""Welford 在线标准化与 PSI/CSI 特征分布漂移告警契约定义。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class WelfordFeatureStats:
    """单个特征的 Welford 在线一阶/二阶统计量快照。"""

    namespace: str
    feature_name: str
    count: int
    mean: float
    m2: float
    variance: float
    std: float
    min_val: float
    max_val: float
    is_constant: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class StandardizedFeatureResult:
    """经 Welford 在线统计标准化后的特征向量及零方差护栏信息。"""

    namespace: str
    z_scores: dict[str, float]
    zero_variance_guarded: list[str]
    l2_z_norm: float
    max_abs_z: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FeatureDriftMetric:
    """单个特征的 PSI / CSI 分布漂移指标与告警等级。"""

    feature_name: str
    psi: float
    csi: float
    severity: str
    baseline_mean: float
    current_mean: float
    baseline_std: float
    current_std: float
    constant_guarded: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DriftReport:
    """批次特征分布漂移综合评估报告。"""

    namespace: str
    schema_version: str
    max_psi: float
    max_csi: float
    overall_severity: str
    should_trip_fallback: bool
    feature_metrics: list[FeatureDriftMetric] = field(default_factory=list)
    alert_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "namespace": self.namespace,
            "schema_version": self.schema_version,
            "max_psi": self.max_psi,
            "max_csi": self.max_csi,
            "overall_severity": self.overall_severity,
            "should_trip_fallback": self.should_trip_fallback,
            "feature_metrics": [m.to_dict() for m in self.feature_metrics],
            "alert_ids": list(self.alert_ids),
        }
