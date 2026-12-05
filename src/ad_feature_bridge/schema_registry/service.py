"""特征 Schema 注册与版本管理对外服务门面。"""

from __future__ import annotations

from typing import Any

from ad_feature_bridge.core.feature_store import FeatureStore
from ad_feature_bridge.schema_registry.contracts import (
    FeatureSchemaSpec,
    FieldTransformRule,
    SchemaPromotionResult,
    WindowConflictReport,
)
from ad_feature_bridge.schema_registry.registry_engine import (
    SchemaRegistryEngine,
    SchemaWindowConflictError,
    detect_window_conflicts,
)


class SchemaRegistryService:
    """对外提供特征 Schema 注册、重叠检测、乐观锁更新与版本推进服务。"""

    def __init__(self, store: FeatureStore) -> None:
        self._store = store
        self._engine = SchemaRegistryEngine(store)

    def register_schema(
        self,
        payload: FeatureSchemaSpec | dict[str, Any],
        mark_conflict_on_overlap: bool = True,
    ) -> tuple[FeatureSchemaSpec, WindowConflictReport]:
        spec = payload if isinstance(payload, FeatureSchemaSpec) else FeatureSchemaSpec.from_dict(payload)
        return self._engine.register_schema(spec, mark_conflict_on_overlap=mark_conflict_on_overlap)

    def ensure_schemas(self, schemas: list[dict[str, Any]]) -> list[FeatureSchemaSpec]:
        """幂等初始化一批基础 Schema 版本，已存在则跳过。"""
        results: list[FeatureSchemaSpec] = []
        for raw in schemas:
            spec = FeatureSchemaSpec.from_dict(raw)
            existing = self._engine.get_schema(spec.namespace, spec.version)
            if existing is not None:
                results.append(existing)
            else:
                saved, _ = self._engine.register_schema(spec, mark_conflict_on_overlap=True)
                results.append(saved)
        return results

    def update_schema(
        self,
        namespace: str,
        version: str,
        expected_lock_version: int,
        defaults_patch: dict[str, float] | None = None,
        field_mappings_patch: dict[str, dict[str, Any] | FieldTransformRule] | None = None,
        effective_to: int | None = None,
        update_effective_to: bool = False,
        status: str | None = None,
    ) -> FeatureSchemaSpec:
        parsed_mappings: dict[str, FieldTransformRule] | None = None
        if field_mappings_patch is not None:
            parsed_mappings = {
                k: v if isinstance(v, FieldTransformRule) else FieldTransformRule.from_dict(v)
                for k, v in field_mappings_patch.items()
            }
        return self._engine.update_schema_with_lock(
            namespace=namespace,
            version=version,
            expected_lock_version=expected_lock_version,
            defaults_patch=defaults_patch,
            field_mappings_patch=parsed_mappings,
            effective_to=effective_to,
            update_effective_to=update_effective_to,
            status=status,
        )

    def promote_version(
        self,
        namespace: str,
        target_version: str,
        expected_lock_version: int,
        cutoff_ts: int | None = None,
    ) -> SchemaPromotionResult:
        return self._engine.promote_schema_version(
            namespace=namespace,
            target_version=target_version,
            expected_lock_version=expected_lock_version,
            cutoff_ts=cutoff_ts,
        )

    def check_overlap(self, payload: FeatureSchemaSpec | dict[str, Any]) -> WindowConflictReport:
        spec = payload if isinstance(payload, FeatureSchemaSpec) else FeatureSchemaSpec.from_dict(payload)
        existing = self._engine.list_schemas(spec.namespace)
        return detect_window_conflicts(spec, existing)

    def get_schema(self, namespace: str, version: str) -> FeatureSchemaSpec | None:
        return self._engine.get_schema(namespace, version)

    def resolve_active_schema(self, namespace: str, at_ts: int | None = None) -> FeatureSchemaSpec | None:
        return self._engine.resolve_active_schema(namespace, at_ts=at_ts)

    def list_schemas(self, namespace: str) -> list[FeatureSchemaSpec]:
        return self._engine.list_schemas(namespace)


__all__ = ["SchemaRegistryService", "SchemaWindowConflictError"]
