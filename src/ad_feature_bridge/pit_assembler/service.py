"""Point-in-Time 统计特征拼装对外服务门面。"""

from __future__ import annotations

from typing import Any

from ad_feature_bridge.core.feature_store import FeatureStore
from ad_feature_bridge.pit_assembler.contracts import (
    AdEventRecord,
    PitFeatureBundle,
    PitQueryRequest,
)
from ad_feature_bridge.pit_assembler.pit_engine import PitAssemblerEngine


class PitAssemblerService:
    """对外提供历史广告事件入库与严格曝光时刻 PIT 统计特征拼装服务。"""

    def __init__(self, store: FeatureStore, policy: dict[str, Any]) -> None:
        self._store = store
        self._policy = policy
        self._engine = PitAssemblerEngine(store, policy)

    def ingest_events(self, raw_events: list[AdEventRecord | dict[str, Any]]) -> int:
        records = [
            ev if isinstance(ev, AdEventRecord) else AdEventRecord.from_dict(ev)
            for ev in raw_events
        ]
        return self._engine.ingest_events(records)

    def assemble_for_request(
        self,
        request_id: str,
        ad_id: str,
        user_id: str,
        category: str,
        request_ts: int,
        short_window_sec: int | None = None,
        long_window_sec: int | None = None,
    ) -> PitFeatureBundle:
        pit_cfg = self._policy.get("pit_windows", {})
        query = PitQueryRequest(
            request_id=request_id,
            ad_id=ad_id,
            user_id=user_id,
            category=category,
            request_ts=int(request_ts),
            short_window_sec=int(short_window_sec or pit_cfg.get("short_sec", 3600)),
            long_window_sec=int(long_window_sec or pit_cfg.get("long_sec", 86400)),
        )
        return self._engine.assemble(query)

    def assemble_batch(self, queries: list[PitQueryRequest]) -> list[PitFeatureBundle]:
        return [self._engine.assemble(query) for query in queries]

    def count_events(self, ad_id: str | None = None) -> int:
        return self._engine.count_events(ad_id=ad_id)


__all__ = ["PitAssemblerService"]
