"""特征 Schema 注册与版本管理契约定义。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class FieldTransformRule:
    """单个源字段到标准特征字段的映射与仿射变换规则。"""

    target: str
    scale: float = 1.0
    offset: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {"target": self.target, "scale": float(self.scale), "offset": float(self.offset)}

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "FieldTransformRule":
        return cls(
            target=str(raw["target"]),
            scale=float(raw.get("scale", 1.0)),
            offset=float(raw.get("offset", 0.0)),
        )


@dataclass
class FeatureSchemaSpec:
    """特征 Schema 版本定义与生效时间窗契约。"""

    namespace: str
    version: str
    effective_from: int
    effective_to: int | None
    status: str = "DRAFT"
    required_fields: list[str] = field(default_factory=list)
    optional_fields: list[str] = field(default_factory=list)
    defaults: dict[str, float] = field(default_factory=dict)
    field_mappings: dict[str, FieldTransformRule] = field(default_factory=dict)
    schema_digest: str = ""
    lock_version: int = 1
    conflict_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "namespace": self.namespace,
            "version": self.version,
            "effective_from": int(self.effective_from),
            "effective_to": int(self.effective_to) if self.effective_to is not None else None,
            "status": self.status,
            "required_fields": list(self.required_fields),
            "optional_fields": list(self.optional_fields),
            "defaults": {k: float(v) for k, v in self.defaults.items()},
            "field_mappings": {k: v.to_dict() for k, v in self.field_mappings.items()},
            "schema_digest": self.schema_digest,
            "lock_version": int(self.lock_version),
            "conflict_reason": self.conflict_reason,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "FeatureSchemaSpec":
        mappings_raw = raw.get("field_mappings") or {}
        mappings = {
            key: val if isinstance(val, FieldTransformRule) else FieldTransformRule.from_dict(val)
            for key, val in mappings_raw.items()
        }
        return cls(
            namespace=str(raw["namespace"]),
            version=str(raw["version"]),
            effective_from=int(raw["effective_from"]),
            effective_to=int(raw["effective_to"]) if raw.get("effective_to") is not None else None,
            status=str(raw.get("status", "ACTIVE")),
            required_fields=[str(item) for item in raw.get("required_fields", [])],
            optional_fields=[str(item) for item in raw.get("optional_fields", [])],
            defaults={str(k): float(v) for k, v in (raw.get("defaults") or {}).items()},
            field_mappings=mappings,
            schema_digest=str(raw.get("schema_digest", "")),
            lock_version=int(raw.get("lock_version", 1)),
            conflict_reason=str(raw.get("conflict_reason", "")),
        )


@dataclass(frozen=True)
class WindowConflictReport:
    """生效时间窗重叠检测报告。"""

    has_conflict: bool
    conflicting_versions: list[str]
    overlap_details: list[dict[str, Any]]
    message: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SchemaPromotionResult:
    """特征 Schema 版本推进结果及下游缓存联动记录。"""

    namespace: str
    promoted_version: str
    previous_version: str | None
    schema_digest: str
    lock_version: int
    invalidated_cache_rows: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
