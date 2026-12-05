"""跨特征版本兼容适配、单位变换与摘要缓存契约定义。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class RawBidFeatureRequest:
    """线上实时竞价请求携带的原始特征包（可能来自 v1/v2/v3 不同版本）。"""

    request_id: str
    ad_id: str
    user_id: str
    category: str
    source_version: str
    request_ts: int
    raw_features: dict[str, Any] = field(default_factory=dict)
    namespace: str = "feed_rtb_core"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any], default_namespace: str = "feed_rtb_core") -> "RawBidFeatureRequest":
        return cls(
            request_id=str(raw["request_id"]),
            ad_id=str(raw["ad_id"]),
            user_id=str(raw["user_id"]),
            category=str(raw.get("category", "default")),
            source_version=str(raw["source_version"]),
            request_ts=int(raw["request_ts"]),
            raw_features=dict(raw.get("raw_features") or {}),
            namespace=str(raw.get("namespace", default_namespace)),
        )


@dataclass(frozen=True)
class AdaptedFeatureVector:
    """经跨版本映射、单位归一化、缺失回填与 PIT 融合后的标准特征向量。"""

    request_id: str
    ad_id: str
    user_id: str
    category: str
    namespace: str
    source_version: str
    target_version: str
    schema_digest: str
    config_digest: str
    canonical_features: dict[str, float]
    hist_tags: list[str]
    missing_fields: list[str]
    invalid_fields: list[str]
    imputed_fields: dict[str, float]
    missing_ratio: float
    cache_key: str
    cache_status: str
    invalidated_stale_entries: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CacheAuditRecord:
    """特征转换缓存命中与陈旧失效审计记录。"""

    cache_key: str
    entity_key: str
    source_version: str
    target_version: str
    schema_digest: str
    config_digest: str
    status: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
