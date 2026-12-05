"""特征缺失降级策略切换与熔断开关契约定义。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

TIER_ORDER: dict[str, int] = {
    "FULL_FEATURES": 0,
    "LIGHT_FEATURES": 1,
    "STATIC_CATEGORY_PRIOR": 2,
}


@dataclass(frozen=True)
class FallbackSwitchState:
    """持久化在 SQLite 中的命名空间级降级熔断开关状态。"""

    namespace: str
    active_tier: str
    tripped_by: str
    reason: str
    psi_snapshot: float
    missing_ratio_snapshot: float
    lock_version: int
    updated_at: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_row(cls, row: dict[str, Any]) -> "FallbackSwitchState":
        return cls(
            namespace=str(row["namespace"]),
            active_tier=str(row["active_tier"]),
            tripped_by=str(row["tripped_by"]),
            reason=str(row["reason"]),
            psi_snapshot=float(row.get("psi_snapshot", 0.0)),
            missing_ratio_snapshot=float(row.get("missing_ratio_snapshot", 0.0)),
            lock_version=int(row["lock_version"]),
            updated_at=float(row.get("updated_at", 0.0)),
        )


@dataclass(frozen=True)
class BlendedFeaturePlan:
    """结合全局熔断状态与单请求缺失/漂移信号生成的最终特征执行方案。"""

    request_id: str
    namespace: str
    category: str
    selected_tier: str
    switch_tier: str
    request_tier: str
    fallback_lock_version: int
    degraded: bool
    trigger_reasons: list[str] = field(default_factory=list)
    active_features: dict[str, float] = field(default_factory=dict)
    dropped_features: list[str] = field(default_factory=list)
    static_prior_ctr: float = 0.025
    static_prior_cvr: float = 0.030
    static_prior_ecpm: float = 24.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
