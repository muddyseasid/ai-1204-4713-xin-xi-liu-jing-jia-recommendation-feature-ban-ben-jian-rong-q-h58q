"""跨特征版本字段映射、单位变换、缺失回填与摘要绑定缓存引擎。"""

from __future__ import annotations

import json
import math
import time
from typing import Any

from ad_feature_bridge.compat_adapter.contracts import (
    AdaptedFeatureVector,
    CacheAuditRecord,
    RawBidFeatureRequest,
)
from ad_feature_bridge.core.feature_store import FeatureStore, compute_canonical_digest
from ad_feature_bridge.pit_assembler.contracts import PitFeatureBundle
from ad_feature_bridge.schema_registry.contracts import FeatureSchemaSpec

CANONICAL_CORE_FIELDS = (
    "bid_floor_yuan",
    "user_dwell_sec",
    "ad_quality_score",
    "creative_ctr_prior",
    "slot_position_decay",
)


def _try_parse_finite_float(value: Any) -> float | None:
    """严格解析有限浮点数；None/bool/非数字/NaN/Inf 均返回 None。"""
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(parsed):
        return None
    return parsed


def _extract_hist_tags(raw_features: dict[str, Any]) -> list[str]:
    raw_tags = raw_features.get("hist_tags")
    if isinstance(raw_tags, list):
        return [str(tag).strip().lower() for tag in raw_tags if str(tag).strip()]
    if isinstance(raw_tags, str) and raw_tags.strip():
        return [part.strip().lower() for part in raw_tags.split(",") if part.strip()]
    return []


def compute_transform_config_digest(policy: dict[str, Any]) -> str:
    """提取与特征变换直接相关的策略配置生成摘要，配置变动时自动驱动缓存失效。"""
    subset = {
        "policy_version": policy.get("policy_version", "1.0"),
        "compat_units": policy.get("compat_units", {}),
        "category_priors": policy.get("category_priors", {}),
    }
    return compute_canonical_digest(subset)


def build_cache_entity_key(request: RawBidFeatureRequest) -> str:
    """对同一实体的原始输入特征包生成确定性实体键。"""
    raw_sig = compute_canonical_digest(
        {
            "ad_id": request.ad_id,
            "user_id": request.user_id,
            "category": request.category,
            "source_version": request.source_version,
            "raw_features": request.raw_features,
        }
    )
    return f"{request.namespace}:{request.ad_id}:{request.user_id}:{raw_sig}"


class CompatAdapterEngine:
    """将不同版本原始特征映射到现役标准特征空间，并按版本+配置摘要管理缓存。"""

    def __init__(self, store: FeatureStore, policy: dict[str, Any]) -> None:
        self.store = store
        self.policy = policy

    def _compute_canonical_features(
        self,
        request: RawBidFeatureRequest,
        source_schema: FeatureSchemaSpec,
        target_schema: FeatureSchemaSpec,
    ) -> tuple[dict[str, float], list[str], list[str], dict[str, float], float]:
        missing_fields: list[str] = []
        invalid_fields: list[str] = []
        imputed_fields: dict[str, float] = {}
        canonical: dict[str, float] = {}

        # 若兼容策略中调整了单位比例，对 v1 经典单位字段自动生效以支持配置漂移重算
        unit_cfg = self.policy.get("compat_units", {})
        unit_overrides = {
            "bid_floor_fen": float(unit_cfg.get("bid_floor_fen_to_yuan", 0.01)),
            "dwell_ms": float(unit_cfg.get("dwell_ms_to_sec", 0.001)),
            "budget_fen": float(unit_cfg.get("budget_fen_to_yuan", 0.01)),
        }

        required_set = list(source_schema.required_fields)
        for src_field in required_set:
            rule = source_schema.field_mappings.get(src_field)
            target_name = rule.target if rule is not None else src_field
            scale = unit_overrides.get(src_field, rule.scale if rule is not None else 1.0)
            offset = rule.offset if rule is not None else 0.0

            if src_field not in request.raw_features or request.raw_features.get(src_field) is None:
                missing_fields.append(src_field)
                default_raw = source_schema.defaults.get(
                    src_field,
                    target_schema.defaults.get(target_name, 0.0),
                )
                transformed = round(float(default_raw) * scale + offset, 8)
                canonical[target_name] = transformed
                imputed_fields[target_name] = transformed
                continue

            parsed = _try_parse_finite_float(request.raw_features.get(src_field))
            if parsed is None:
                invalid_fields.append(src_field)
                default_raw = source_schema.defaults.get(
                    src_field,
                    target_schema.defaults.get(target_name, 0.0),
                )
                transformed = round(float(default_raw) * scale + offset, 8)
                canonical[target_name] = transformed
                imputed_fields[target_name] = transformed
                continue

            canonical[target_name] = round(parsed * scale + offset, 8)

        # 确保目标 Schema 要求的核心标准字段全部补齐
        for core_field in CANONICAL_CORE_FIELDS:
            if core_field not in canonical:
                fallback_val = float(target_schema.defaults.get(core_field, 0.0))
                canonical[core_field] = round(fallback_val, 8)
                imputed_fields[core_field] = round(fallback_val, 8)

        total_required = max(1, len(required_set))
        missing_ratio = round((len(missing_fields) + len(invalid_fields)) / total_required, 6)
        return canonical, missing_fields, invalid_fields, imputed_fields, missing_ratio

    def adapt(
        self,
        request: RawBidFeatureRequest,
        source_schema: FeatureSchemaSpec,
        target_schema: FeatureSchemaSpec,
        pit_bundle: PitFeatureBundle | None = None,
        policy_override: dict[str, Any] | None = None,
    ) -> AdaptedFeatureVector:
        """执行跨版本特征适配，并在 Schema 或配置摘要变更时自动作废陈旧缓存重算。"""
        active_policy = policy_override if policy_override is not None else self.policy
        orig_policy = self.policy
        self.policy = active_policy
        try:
            combined_schema_digest = compute_canonical_digest(
                {
                    "source_version": source_schema.version,
                    "source_digest": source_schema.schema_digest,
                    "target_version": target_schema.version,
                    "target_digest": target_schema.schema_digest,
                }
            )
            config_digest = compute_transform_config_digest(active_policy)
            entity_key = build_cache_entity_key(request)
            cache_key = compute_canonical_digest(
                {
                    "entity_key": entity_key,
                    "target_version": target_schema.version,
                    "schema_digest": combined_schema_digest,
                    "config_digest": config_digest,
                }
            )

            hist_tags = _extract_hist_tags(request.raw_features)

            # 1) 精确命中：仅当 cache_key、schema_digest、config_digest 全部一致且状态 VALID 才复用
            hit = self.store.query_one(
                """
                SELECT * FROM feature_transform_cache
                WHERE cache_key = ?
                  AND schema_digest = ?
                  AND config_digest = ?
                  AND status = 'VALID'
                """,
                (cache_key, combined_schema_digest, config_digest),
            )
            if hit is not None:
                cached_payload = json.loads(hit["vector_json"])
                canonical = dict(cached_payload["canonical_features"])
                if pit_bundle is not None:
                    canonical.update(pit_bundle.to_feature_map())
                return AdaptedFeatureVector(
                    request_id=request.request_id,
                    ad_id=request.ad_id,
                    user_id=request.user_id,
                    category=request.category,
                    namespace=request.namespace,
                    source_version=source_schema.version,
                    target_version=target_schema.version,
                    schema_digest=combined_schema_digest,
                    config_digest=config_digest,
                    canonical_features=canonical,
                    hist_tags=hist_tags,
                    missing_fields=list(json.loads(hit["missing_fields_json"])),
                    invalid_fields=list(cached_payload.get("invalid_fields", [])),
                    imputed_fields=dict(cached_payload.get("imputed_fields", {})),
                    missing_ratio=float(hit["missing_ratio"]),
                    cache_key=cache_key,
                    cache_status="CACHE_HIT",
                    invalidated_stale_entries=0,
                )

            # 2) 检查是否存在该实体的旧摘要/已失效缓存：若有则全部显式标 INVALIDATED 并重算
            now = time.time()
            with self.store.transaction() as conn:
                stale_rows = conn.execute(
                    """
                    SELECT cache_key, status FROM feature_transform_cache
                    WHERE entity_key = ? AND namespace = ? AND cache_key != ?
                    """,
                    (entity_key, request.namespace, cache_key),
                ).fetchall()
                stale_invalidated = 0
                if stale_rows:
                    cursor = conn.execute(
                        """
                        UPDATE feature_transform_cache
                        SET status = 'INVALIDATED', invalidated_at = ?
                        WHERE entity_key = ? AND namespace = ? AND cache_key != ? AND status = 'VALID'
                        """,
                        (now, entity_key, request.namespace, cache_key),
                    )
                    stale_invalidated = max(cursor.rowcount, len(stale_rows))

            canonical, missing_fields, invalid_fields, imputed_fields, missing_ratio = (
                self._compute_canonical_features(request, source_schema, target_schema)
            )
            cache_payload = {
                "canonical_features": canonical,
                "invalid_fields": invalid_fields,
                "imputed_fields": imputed_fields,
            }
            with self.store.transaction() as conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO feature_transform_cache (
                        cache_key, entity_key, namespace, source_version, target_version,
                        schema_digest, config_digest, vector_json, missing_fields_json,
                        missing_ratio, status, created_at, invalidated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'VALID', ?, NULL)
                    """,
                    (
                        cache_key,
                        entity_key,
                        request.namespace,
                        source_schema.version,
                        target_schema.version,
                        combined_schema_digest,
                        config_digest,
                        json.dumps(cache_payload, ensure_ascii=False),
                        json.dumps(missing_fields, ensure_ascii=False),
                        missing_ratio,
                        now,
                    ),
                )

            merged = dict(canonical)
            if pit_bundle is not None:
                merged.update(pit_bundle.to_feature_map())

            cache_status = (
                "STALE_INVALIDATED_RECOMPUTED" if stale_invalidated > 0 else "CACHE_MISS_COMPUTED"
            )
            return AdaptedFeatureVector(
                request_id=request.request_id,
                ad_id=request.ad_id,
                user_id=request.user_id,
                category=request.category,
                namespace=request.namespace,
                source_version=source_schema.version,
                target_version=target_schema.version,
                schema_digest=combined_schema_digest,
                config_digest=config_digest,
                canonical_features=merged,
                hist_tags=hist_tags,
                missing_fields=missing_fields,
                invalid_fields=invalid_fields,
                imputed_fields=imputed_fields,
                missing_ratio=missing_ratio,
                cache_key=cache_key,
                cache_status=cache_status,
                invalidated_stale_entries=stale_invalidated,
            )
        finally:
            self.policy = orig_policy

    def list_cache_entries(self, namespace: str) -> list[CacheAuditRecord]:
        rows = self.store.query_all(
            """
            SELECT cache_key, entity_key, source_version, target_version,
                   schema_digest, config_digest, status
            FROM feature_transform_cache
            WHERE namespace = ?
            ORDER BY created_at DESC
            """,
            (namespace,),
        )
        return [
            CacheAuditRecord(
                cache_key=str(r["cache_key"]),
                entity_key=str(r["entity_key"]),
                source_version=str(r["source_version"]),
                target_version=str(r["target_version"]),
                schema_digest=str(r["schema_digest"]),
                config_digest=str(r["config_digest"]),
                status=str(r["status"]),
            )
            for r in rows
        ]
