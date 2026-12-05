"""特征 Schema 版本注册、生效窗重叠检测与乐观锁推进引擎。"""

from __future__ import annotations

import json
import math
import time
from typing import Any

from ad_feature_bridge.core.feature_store import (
    FeatureStore,
    OptimisticLockConflict,
    compute_canonical_digest,
)
from ad_feature_bridge.schema_registry.contracts import (
    FeatureSchemaSpec,
    FieldTransformRule,
    SchemaPromotionResult,
    WindowConflictReport,
)


class SchemaWindowConflictError(ValueError):
    """生效时间窗发生重叠且不允许带冲突激活时抛出。"""

    def __init__(self, report: WindowConflictReport) -> None:
        self.report = report
        super().__init__(report.message)


def compute_schema_digest(spec: FeatureSchemaSpec) -> str:
    """基于字段定义、默认值与映射规则生成确定性 Schema 摘要。"""
    payload = {
        "namespace": spec.namespace,
        "version": spec.version,
        "required_fields": sorted(spec.required_fields),
        "optional_fields": sorted(spec.optional_fields),
        "defaults": {k: round(float(v), 8) for k, v in sorted(spec.defaults.items())},
        "field_mappings": {k: v.to_dict() for k, v in sorted(spec.field_mappings.items())},
    }
    return compute_canonical_digest(payload)


def half_open_overlap(
    start_a: int,
    end_a: int | None,
    start_b: int,
    end_b: int | None,
) -> tuple[bool, int | None, int | None]:
    """检测两个半开区间 [start, end) 是否重叠；end=None 表示正无穷。"""
    upper_a = math.inf if end_a is None else end_a
    upper_b = math.inf if end_b is None else end_b
    if upper_a <= start_a:
        raise ValueError(f"Invalid effective window: effective_to ({end_a}) <= effective_from ({start_a})")
    if upper_b <= start_b:
        raise ValueError(f"Invalid effective window: effective_to ({end_b}) <= effective_from ({start_b})")
    overlap_start = max(start_a, start_b)
    overlap_end = min(upper_a, upper_b)
    if overlap_start < overlap_end:
        resolved_end = None if math.isinf(overlap_end) else int(overlap_end)
        return True, int(overlap_start), resolved_end
    return False, None, None


def detect_window_conflicts(
    candidate: FeatureSchemaSpec,
    existing: list[FeatureSchemaSpec],
) -> WindowConflictReport:
    """检查候选 Schema 生效窗与同命名空间现役版本是否存在重叠。"""
    conflicts: list[str] = []
    details: list[dict[str, Any]] = []
    for item in existing:
        if item.version == candidate.version:
            continue
        if item.status not in {"ACTIVE", "CONFLICT_OVERLAP"}:
            continue
        overlaps, ov_start, ov_end = half_open_overlap(
            candidate.effective_from,
            candidate.effective_to,
            item.effective_from,
            item.effective_to,
        )
        if overlaps:
            conflicts.append(item.version)
            details.append(
                {
                    "with_version": item.version,
                    "existing_window": [item.effective_from, item.effective_to],
                    "candidate_window": [candidate.effective_from, candidate.effective_to],
                    "overlap_interval": [ov_start, ov_end],
                }
            )
    if conflicts:
        msg = (
            f"Effective window overlap in namespace '{candidate.namespace}' "
            f"for {candidate.version} against {', '.join(conflicts)}"
        )
        return WindowConflictReport(
            has_conflict=True,
            conflicting_versions=conflicts,
            overlap_details=details,
            message=msg,
        )
    return WindowConflictReport(
        has_conflict=False,
        conflicting_versions=[],
        overlap_details=[],
        message="No effective window conflict detected",
    )


class SchemaRegistryEngine:
    """管理 SQLite 持久化特征 Schema 版本、冲突标记与乐观锁推进。"""

    def __init__(self, store: FeatureStore) -> None:
        self.store = store

    def _row_to_spec(self, row: dict[str, Any]) -> FeatureSchemaSpec:
        raw_mappings = json.loads(row["field_mappings_json"])
        mappings = {k: FieldTransformRule.from_dict(v) for k, v in raw_mappings.items()}
        return FeatureSchemaSpec(
            namespace=str(row["namespace"]),
            version=str(row["version"]),
            effective_from=int(row["effective_from"]),
            effective_to=int(row["effective_to"]) if row["effective_to"] is not None else None,
            status=str(row["status"]),
            required_fields=list(json.loads(row["required_fields_json"])),
            optional_fields=list(json.loads(row["optional_fields_json"])),
            defaults={k: float(v) for k, v in json.loads(row["defaults_json"]).items()},
            field_mappings=mappings,
            schema_digest=str(row["schema_digest"]),
            lock_version=int(row["lock_version"]),
            conflict_reason=str(row.get("conflict_reason") or ""),
        )

    def list_schemas(self, namespace: str) -> list[FeatureSchemaSpec]:
        rows = self.store.query_all(
            "SELECT * FROM schema_versions WHERE namespace = ? ORDER BY effective_from ASC, version ASC",
            (namespace,),
        )
        return [self._row_to_spec(row) for row in rows]

    def get_schema(self, namespace: str, version: str) -> FeatureSchemaSpec | None:
        row = self.store.query_one(
            "SELECT * FROM schema_versions WHERE namespace = ? AND version = ?",
            (namespace, version),
        )
        return self._row_to_spec(row) if row is not None else None

    def register_schema(
        self,
        spec: FeatureSchemaSpec,
        mark_conflict_on_overlap: bool = True,
    ) -> tuple[FeatureSchemaSpec, WindowConflictReport]:
        """注册新特征 Schema；若生效窗与现役版本重叠则标记冲突或拒绝激活。"""
        if spec.effective_to is not None and spec.effective_to <= spec.effective_from:
            raise ValueError("effective_to must be strictly greater than effective_from")

        existing = self.list_schemas(spec.namespace)
        report = detect_window_conflicts(spec, existing)
        final_status = spec.status
        conflict_reason = ""
        if report.has_conflict and spec.status == "ACTIVE":
            if not mark_conflict_on_overlap:
                raise SchemaWindowConflictError(report)
            final_status = "CONFLICT_OVERLAP"
            conflict_reason = report.message

        digest = compute_schema_digest(spec)
        now = time.time()
        with self.store.transaction() as conn:
            existing_row = conn.execute(
                "SELECT id FROM schema_versions WHERE namespace = ? AND version = ?",
                (spec.namespace, spec.version),
            ).fetchone()
            if existing_row is not None:
                raise ValueError(f"Schema {spec.namespace}:{spec.version} already exists; use update_schema_with_lock")
            conn.execute(
                """
                INSERT INTO schema_versions (
                    namespace, version, effective_from, effective_to, status,
                    required_fields_json, optional_fields_json, defaults_json,
                    field_mappings_json, schema_digest, lock_version, conflict_reason, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
                """,
                (
                    spec.namespace,
                    spec.version,
                    int(spec.effective_from),
                    int(spec.effective_to) if spec.effective_to is not None else None,
                    final_status,
                    json.dumps(spec.required_fields, ensure_ascii=False),
                    json.dumps(spec.optional_fields, ensure_ascii=False),
                    json.dumps(spec.defaults, ensure_ascii=False),
                    json.dumps({k: v.to_dict() for k, v in spec.field_mappings.items()}, ensure_ascii=False),
                    digest,
                    conflict_reason,
                    now,
                ),
            )
        saved = self.get_schema(spec.namespace, spec.version)
        assert saved is not None
        return saved, report

    def update_schema_with_lock(
        self,
        namespace: str,
        version: str,
        expected_lock_version: int,
        defaults_patch: dict[str, float] | None = None,
        field_mappings_patch: dict[str, FieldTransformRule] | None = None,
        effective_to: int | None = None,
        update_effective_to: bool = False,
        status: str | None = None,
    ) -> FeatureSchemaSpec:
        """基于乐观锁原子更新 Schema 契约，拒绝陈旧 lock_version 覆盖。"""
        current = self.get_schema(namespace, version)
        if current is None:
            raise KeyError(f"Schema {namespace}:{version} not found")

        merged_defaults = dict(current.defaults)
        if defaults_patch:
            merged_defaults.update({k: float(v) for k, v in defaults_patch.items()})

        merged_mappings = dict(current.field_mappings)
        if field_mappings_patch:
            merged_mappings.update(field_mappings_patch)

        new_effective_to = effective_to if update_effective_to else current.effective_to
        if new_effective_to is not None and new_effective_to <= current.effective_from:
            raise ValueError("Updated effective_to must be greater than effective_from")

        new_status = status if status is not None else current.status
        candidate = FeatureSchemaSpec(
            namespace=current.namespace,
            version=current.version,
            effective_from=current.effective_from,
            effective_to=new_effective_to,
            status=new_status,
            required_fields=list(current.required_fields),
            optional_fields=list(current.optional_fields),
            defaults=merged_defaults,
            field_mappings=merged_mappings,
            lock_version=current.lock_version,
        )
        if new_status == "ACTIVE":
            conflict_report = detect_window_conflicts(candidate, self.list_schemas(namespace))
            if conflict_report.has_conflict:
                raise SchemaWindowConflictError(conflict_report)

        new_digest = compute_schema_digest(candidate)
        now = time.time()
        with self.store.transaction() as conn:
            cursor = conn.execute(
                """
                UPDATE schema_versions
                SET effective_to = ?,
                    status = ?,
                    defaults_json = ?,
                    field_mappings_json = ?,
                    schema_digest = ?,
                    conflict_reason = '',
                    lock_version = lock_version + 1,
                    updated_at = ?
                WHERE namespace = ? AND version = ? AND lock_version = ?
                """,
                (
                    new_effective_to,
                    new_status,
                    json.dumps(merged_defaults, ensure_ascii=False),
                    json.dumps({k: v.to_dict() for k, v in merged_mappings.items()}, ensure_ascii=False),
                    new_digest,
                    now,
                    namespace,
                    version,
                    int(expected_lock_version),
                ),
            )
            if cursor.rowcount == 0:
                latest = conn.execute(
                    "SELECT lock_version FROM schema_versions WHERE namespace = ? AND version = ?",
                    (namespace, version),
                ).fetchone()
                actual = int(latest["lock_version"]) if latest is not None else None
                raise OptimisticLockConflict(
                    entity=f"schema:{namespace}:{version}",
                    expected_version=expected_lock_version,
                    actual_version=actual,
                )

        if new_digest != current.schema_digest:
            self.store.invalidate_transform_cache(namespace, keep_schema_digest=new_digest)
        updated = self.get_schema(namespace, version)
        assert updated is not None
        return updated

    def promote_schema_version(
        self,
        namespace: str,
        target_version: str,
        expected_lock_version: int,
        cutoff_ts: int | None = None,
    ) -> SchemaPromotionResult:
        """平滑切换现役特征版本：收口旧版开放窗、激活目标版本并作废陈旧缓存。"""
        target = self.get_schema(namespace, target_version)
        if target is None:
            raise KeyError(f"Target schema {namespace}:{target_version} not found")
        if target.lock_version != expected_lock_version:
            raise OptimisticLockConflict(
                entity=f"schema:{namespace}:{target_version}",
                expected_version=expected_lock_version,
                actual_version=target.lock_version,
            )

        effective_cutoff = int(cutoff_ts if cutoff_ts is not None else target.effective_from)
        existing = self.list_schemas(namespace)
        previous_version: str | None = None
        now = time.time()

        with self.store.transaction() as conn:
            for item in existing:
                if item.version == target_version or item.status != "ACTIVE":
                    continue
                overlaps, _, _ = half_open_overlap(
                    effective_cutoff,
                    target.effective_to,
                    item.effective_from,
                    item.effective_to,
                )
                if overlaps:
                    if effective_cutoff <= item.effective_from:
                        conn.execute(
                            """
                            UPDATE schema_versions
                            SET status = 'SUPERSEDED', lock_version = lock_version + 1, updated_at = ?
                            WHERE namespace = ? AND version = ?
                            """,
                            (now, namespace, item.version),
                        )
                    else:
                        conn.execute(
                            """
                            UPDATE schema_versions
                            SET effective_to = ?, lock_version = lock_version + 1, updated_at = ?
                            WHERE namespace = ? AND version = ?
                            """,
                            (effective_cutoff, now, namespace, item.version),
                        )
                    previous_version = item.version

            cursor = conn.execute(
                """
                UPDATE schema_versions
                SET effective_from = ?,
                    status = 'ACTIVE',
                    conflict_reason = '',
                    lock_version = lock_version + 1,
                    updated_at = ?
                WHERE namespace = ? AND version = ? AND lock_version = ?
                """,
                (effective_cutoff, now, namespace, target_version, int(expected_lock_version)),
            )
            if cursor.rowcount == 0:
                latest = conn.execute(
                    "SELECT lock_version FROM schema_versions WHERE namespace = ? AND version = ?",
                    (namespace, target_version),
                ).fetchone()
                actual = int(latest["lock_version"]) if latest is not None else None
                raise OptimisticLockConflict(
                    entity=f"schema:{namespace}:{target_version}",
                    expected_version=expected_lock_version,
                    actual_version=actual,
                )

        promoted = self.get_schema(namespace, target_version)
        assert promoted is not None
        invalidated = self.store.invalidate_transform_cache(namespace, keep_schema_digest=promoted.schema_digest)
        return SchemaPromotionResult(
            namespace=namespace,
            promoted_version=promoted.version,
            previous_version=previous_version,
            schema_digest=promoted.schema_digest,
            lock_version=promoted.lock_version,
            invalidated_cache_rows=invalidated,
        )

    def resolve_active_schema(self, namespace: str, at_ts: int | None = None) -> FeatureSchemaSpec | None:
        """按请求时间戳解析命中的 ACTIVE Schema；未传时间戳时返回最新 ACTIVE 版本。"""
        active = [item for item in self.list_schemas(namespace) if item.status == "ACTIVE"]
        if not active:
            return None
        if at_ts is None:
            return active[-1]
        for item in reversed(active):
            upper = math.inf if item.effective_to is None else item.effective_to
            if item.effective_from <= at_ts < upper:
                return item
        return active[-1]
