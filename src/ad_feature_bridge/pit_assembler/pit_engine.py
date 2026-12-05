"""竞价请求曝光时刻严格 Point-in-Time CTR/CVR 统计特征拼装引擎。"""

from __future__ import annotations

import time
from typing import Any

from ad_feature_bridge.core.feature_store import FeatureStore, compute_canonical_digest
from ad_feature_bridge.pit_assembler.contracts import (
    AdEventRecord,
    PitFeatureBundle,
    PitQueryRequest,
    PitWindowStats,
)

VALID_EVENT_TYPES = {"impression", "click", "conversion"}


def compute_bayesian_rate(successes: int, trials: int, alpha: float, beta: float) -> float:
    """Beta 先验平滑率值，避免冷启动 0/0 或小样本极端波动。"""
    denom = float(trials) + alpha + beta
    if denom <= 0.0:
        return 0.0
    rate = (float(successes) + alpha) / denom
    return max(0.0, min(1.0, rate))


def aggregate_window_events(
    events: list[dict[str, Any]],
    window_start_ts: int,
    request_ts: int,
    alpha_ctr: float,
    beta_ctr: float,
    alpha_cvr: float,
    beta_cvr: float,
    fallback_bid: float,
) -> tuple[PitWindowStats, int | None]:
    """严格筛选 [window_start_ts, request_ts) 内历史事件并聚合统计指标。"""
    impressions = 0
    clicks = 0
    conversions = 0
    bid_sum = 0.0
    bid_count = 0
    latest_ts: int | None = None

    for ev in events:
        ev_ts = int(ev["event_ts"])
        # 严格小于 request_ts：阻断同秒及未来事件穿越
        if ev_ts < window_start_ts or ev_ts >= request_ts:
            continue
        ev_type = str(ev["event_type"]).lower()
        if ev_type == "impression":
            impressions += 1
            bid_sum += float(ev["bid_yuan"])
            bid_count += 1
        elif ev_type == "click":
            clicks += 1
        elif ev_type == "conversion":
            conversions += 1
        if latest_ts is None or ev_ts > latest_ts:
            latest_ts = ev_ts

    # 若日志中存在点击但缺少前置曝光记录，保底让分母不小于点击数
    effective_imps = max(impressions, clicks)
    effective_clicks = max(clicks, conversions)
    ctr = compute_bayesian_rate(clicks, effective_imps, alpha_ctr, beta_ctr)
    cvr = compute_bayesian_rate(conversions, effective_clicks, alpha_cvr, beta_cvr)
    avg_bid = (bid_sum / bid_count) if bid_count > 0 else fallback_bid

    stats = PitWindowStats(
        window_sec=request_ts - window_start_ts,
        impressions=impressions,
        clicks=clicks,
        conversions=conversions,
        ctr=round(ctr, 8),
        cvr=round(cvr, 8),
        avg_bid_yuan=round(avg_bid, 6),
    )
    return stats, latest_ts


class PitAssemblerEngine:
    """持久化历史广告事件并按请求时刻严格 Point-in-Time 拼装统计特征。"""

    def __init__(self, store: FeatureStore, policy: dict[str, Any]) -> None:
        self.store = store
        self.policy = policy

    def ingest_events(self, events: list[AdEventRecord]) -> int:
        """幂等写入历史广告事件日志。"""
        now = time.time()
        rows: list[tuple[Any, ...]] = []
        for ev in events:
            if ev.event_type not in VALID_EVENT_TYPES:
                raise ValueError(f"Unsupported event_type: {ev.event_type}")
            rows.append(
                (
                    ev.event_id,
                    ev.ad_id,
                    ev.user_id,
                    ev.category,
                    ev.event_type,
                    int(ev.event_ts),
                    float(ev.bid_yuan),
                    now,
                )
            )
        if not rows:
            return 0
        return self.store.executemany_write(
            """
            INSERT OR REPLACE INTO ad_events (
                event_id, ad_id, user_id, category, event_type, event_ts, bid_yuan, ingest_ts
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )

    def _category_priors(self, category: str) -> tuple[float, float, float]:
        priors_cfg = self.policy.get("category_priors", {})
        cat_entry = priors_cfg.get(category) or priors_cfg.get("default") or {}
        ctr_prior = float(cat_entry.get("ctr", 0.025))
        cvr_prior = float(cat_entry.get("cvr", 0.030))
        ecpm_prior = float(cat_entry.get("ecpm", 24.0))
        return ctr_prior, cvr_prior, ecpm_prior

    def assemble(self, query: PitQueryRequest) -> PitFeatureBundle:
        """按严格 event_ts < query.request_ts 边界拼装双窗口 PIT 统计特征。"""
        pit_cfg = self.policy.get("pit_windows", {})
        short_sec = int(query.short_window_sec or pit_cfg.get("short_sec", 3600))
        long_sec = int(query.long_window_sec or pit_cfg.get("long_sec", 86400))
        if short_sec <= 0 or long_sec < short_sec:
            raise ValueError(f"Invalid PIT windows: short={short_sec}, long={long_sec}")

        cat_ctr, cat_cvr, _ = self._category_priors(query.category)
        alpha_ctr = float(pit_cfg.get("smoothing_alpha_ctr", 2.0))
        beta_ctr = float(pit_cfg.get("smoothing_beta_ctr", max(1.0, alpha_ctr * (1.0 / max(cat_ctr, 1e-4) - 1.0))))
        alpha_cvr = float(pit_cfg.get("smoothing_alpha_cvr", 1.0))
        beta_cvr = float(pit_cfg.get("smoothing_beta_cvr", max(1.0, alpha_cvr * (1.0 / max(cat_cvr, 1e-4) - 1.0))))

        long_start = int(query.request_ts) - long_sec
        short_start = int(query.request_ts) - short_sec

        # SQL 层直接施加 event_ts < query.request_ts 物理边界，防止未来日志进入内存聚合
        historical_rows = self.store.query_all(
            """
            SELECT event_id, ad_id, user_id, category, event_type, event_ts, bid_yuan
            FROM ad_events
            WHERE ad_id = ? AND event_ts >= ? AND event_ts < ?
            ORDER BY event_ts ASC, event_id ASC
            """,
            (query.ad_id, long_start, int(query.request_ts)),
        )

        # 独立统计被阻断的未来事件数，用于审计可观测性，绝不参与任何特征值计算
        future_row = self.store.query_one(
            """
            SELECT COUNT(1) AS cnt
            FROM ad_events
            WHERE ad_id = ? AND event_ts >= ?
            """,
            (query.ad_id, int(query.request_ts)),
        )
        blocked_future = int(future_row["cnt"]) if future_row is not None else 0

        short_stats, _ = aggregate_window_events(
            events=historical_rows,
            window_start_ts=short_start,
            request_ts=int(query.request_ts),
            alpha_ctr=alpha_ctr,
            beta_ctr=beta_ctr,
            alpha_cvr=alpha_cvr,
            beta_cvr=beta_cvr,
            fallback_bid=1.20,
        )
        long_stats, latest_used = aggregate_window_events(
            events=historical_rows,
            window_start_ts=long_start,
            request_ts=int(query.request_ts),
            alpha_ctr=alpha_ctr,
            beta_ctr=beta_ctr,
            alpha_cvr=alpha_cvr,
            beta_cvr=beta_cvr,
            fallback_bid=1.20,
        )

        # 签名只依赖真正参与计算的过去事件集合，不包含 blocked_future_count
        used_ids = [str(row["event_id"]) for row in historical_rows]
        lineage_sig = compute_canonical_digest(
            {
                "ad_id": query.ad_id,
                "request_ts": int(query.request_ts),
                "short_sec": short_sec,
                "long_sec": long_sec,
                "used_event_ids": used_ids,
            }
        )

        return PitFeatureBundle(
            request_id=query.request_id,
            ad_id=query.ad_id,
            category=query.category,
            request_ts=int(query.request_ts),
            pit_ctr_1h=short_stats.ctr,
            pit_ctr_24h=long_stats.ctr,
            pit_cvr_24h=long_stats.cvr,
            ad_imp_1h=short_stats.impressions,
            ad_imp_24h=long_stats.impressions,
            avg_bid_24h=long_stats.avg_bid_yuan,
            blocked_future_count=blocked_future,
            latest_used_event_ts=latest_used,
            lineage_signature=lineage_sig,
        )

    def count_events(self, ad_id: str | None = None) -> int:
        if ad_id is None:
            row = self.store.query_one("SELECT COUNT(1) AS cnt FROM ad_events")
        else:
            row = self.store.query_one("SELECT COUNT(1) AS cnt FROM ad_events WHERE ad_id = ?", (ad_id,))
        return int(row["cnt"]) if row is not None else 0
