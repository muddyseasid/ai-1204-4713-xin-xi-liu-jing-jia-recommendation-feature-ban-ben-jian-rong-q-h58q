"""跨特征版本兼容适配对外服务门面。"""

from __future__ import annotations

from typing import Any

from ad_feature_bridge.compat_adapter.adapter_engine import (
    CompatAdapterEngine,
    compute_transform_config_digest,
)
from ad_feature_bridge.compat_adapter.contracts import (
    AdaptedFeatureVector,
    CacheAuditRecord,
    RawBidFeatureRequest,
)
from ad_feature_bridge.core.feature_store import FeatureStore
from ad_feature_bridge.pit_assembler.contracts import PitFeatureBundle
from ad_feature_bridge.schema_registry.service import SchemaRegistryService


class CompatAdapterService:
    """衔接 Schema 注册表与特征变换缓存，对外提供跨版本特征适配服务。"""

    def __init__(
        self,
        store: FeatureStore,
        policy: dict[str, Any],
        registry_service: SchemaRegistryService,
    ) -> None:
        self._store = store
        self._policy = policy
        self._registry = registry_service
        self._engine = CompatAdapterEngine(store, policy)

    def adapt_request(
        self,
        request: RawBidFeatureRequest | dict[str, Any],
        pit_bundle: PitFeatureBundle | None = None,
        target_version: str | None = None,
        policy_override: dict[str, Any] | None = None,
    ) -> AdaptedFeatureVector:
        req = (
            request
            if isinstance(request, RawBidFeatureRequest)
            else RawBidFeatureRequest.from_dict(
                request,
                default_namespace=str(self._policy.get("schema_namespace", "feed_rtb_core")),
            )
        )
        source_schema = self._registry.get_schema(req.namespace, req.source_version)
        if source_schema is None:
            raise KeyError(f"Source schema {req.namespace}:{req.source_version} not registered")

        if target_version is not None:
            target_schema = self._registry.get_schema(req.namespace, target_version)
        else:
            target_schema = self._registry.resolve_active_schema(req.namespace, at_ts=req.request_ts)
        if target_schema is None:
            target_schema = source_schema

        return self._engine.adapt(
            request=req,
            source_schema=source_schema,
            target_schema=target_schema,
            pit_bundle=pit_bundle,
            policy_override=policy_override,
        )

    def current_config_digest(self, policy_override: dict[str, Any] | None = None) -> str:
        return compute_transform_config_digest(policy_override or self._policy)

    def list_cache_entries(self, namespace: str | None = None) -> list[CacheAuditRecord]:
        ns = namespace or str(self._policy.get("schema_namespace", "feed_rtb_core"))
        return self._engine.list_cache_entries(ns)


__all__ = ["CompatAdapterService"]
