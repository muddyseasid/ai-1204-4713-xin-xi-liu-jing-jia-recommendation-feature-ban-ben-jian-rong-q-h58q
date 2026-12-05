"""严格时间点（Point-in-Time）CTR/CVR 统计特征拼装契约定义。"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class AdEventRecord:
    """带严格事件发生时间戳的历史广告曝光/点击/转化事件。"""

    event_id: str
    ad_id: str
    user_id: str
    category: str
    event_type: str
    event_ts: int
    bid_yuan: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "AdEventRecord":
        return cls(
            event_id=str(raw["event_id"]),
            ad_id=str(raw["ad_id"]),
            user_id=str(raw["user_id"]),
            category=str(raw.get("category", "default")),
            event_type=str(raw["event_type"]).lower(),
            event_ts=int(raw["event_ts"]),
            bid_yuan=float(raw.get("bid_yuan", 0.0)),
        )


@dataclass(frozen=True)
class PitQueryRequest:
    """实时竞价请求对应的 Point-in-Time 统计特征查询。"""

    request_id: str
    ad_id: str
    user_id: str
    category: str
    request_ts: int
    short_window_sec: int = 3600
    long_window_sec: int = 86400

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PitWindowStats:
    """单个时间窗内的曝光、点击、转化与贝叶斯平滑率值。"""

    window_sec: int
    impressions: int
    clicks: int
    conversions: int
    ctr: float
    cvr: float
    avg_bid_yuan: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PitFeatureBundle:
    """拼装完成且无未来穿越的 Point-in-Time 统计特征包。"""

    request_id: str
    ad_id: str
    category: str
    request_ts: int
    pit_ctr_1h: float
    pit_ctr_24h: float
    pit_cvr_24h: float
    ad_imp_1h: int
    ad_imp_24h: int
    avg_bid_24h: float
    blocked_future_count: int
    latest_used_event_ts: int | None
    lineage_signature: str

    def to_feature_map(self) -> dict[str, float]:
        return {
            "pit_ctr_1h": self.pit_ctr_1h,
            "pit_ctr_24h": self.pit_ctr_24h,
            "pit_cvr_24h": self.pit_cvr_24h,
            "ad_imp_1h": float(self.ad_imp_1h),
            "ad_imp_24h": float(self.ad_imp_24h),
            "avg_bid_24h": self.avg_bid_24h,
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
