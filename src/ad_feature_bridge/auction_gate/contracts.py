"""同请求同位置联合过底价、降级公平裁决与幂等清出回执契约定义。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

# 候选在清出流程中的状态机取值
STATUS_WINNER = "WINNER"
STATUS_ALTERNATE = "ALTERNATE"
STATUS_BACKLOG = "BACKLOG"
STATUS_REJECTED = "REJECTED"

# 结构化挡下原因码（写进清出回执，回执消费方可按码聚合）
REASON_BELOW_FLOOR = "BELOW_FLOOR"
REASON_NON_FINITE_BID = "NON_FINITE_BID"
REASON_NON_FINITE_FLOOR = "NON_FINITE_FLOOR"
REASON_NEGATIVE_FLOOR = "NEGATIVE_FLOOR"
REASON_DUPLICATE_AD = "DUPLICATE_AD_IN_SLOT"
REASON_OOD_REJECTED = "OOD_REJECTED_FALLBACK"

# 裁决标记
RANK_TAG_FULL = "FULL_FEATURE_RANK"
RANK_TAG_COLD_START_BOOST = "COLD_START_PROTECTION_APPLIED"

VALID_TIERS = ("FULL_FEATURES", "LIGHT_FEATURES", "STATIC_CATEGORY_PRIOR")


@dataclass(frozen=True)
class AuctionCandidate:
    """同一曝光请求下参与某广告位竞价的单条候选（逐条出价结果 + 业务裁决信号）。"""

    request_id: str
    ad_id: str
    slot_id: str
    bid_ecpm: float
    floor_ecpm: float
    selected_tier: str = "FULL_FEATURES"
    degraded: bool = False
    ood_rejected: bool = False
    ood_reasons: list[str] = field(default_factory=list)
    quality_score: float = 0.0
    effective_prob: float = 0.0
    # 冷启动保护由业务策略显式授权；未授权时降级候选不获得任何排序加成
    cold_start_eligible: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "AuctionCandidate":
        tier = str(raw.get("selected_tier", "FULL_FEATURES"))
        if tier not in VALID_TIERS:
            raise ValueError(f"invalid selected_tier: {tier}")
        return cls(
            request_id=str(raw["request_id"]),
            ad_id=str(raw["ad_id"]),
            slot_id=str(raw["slot_id"]),
            bid_ecpm=float(raw["bid_ecpm"]),
            floor_ecpm=float(raw["floor_ecpm"]),
            selected_tier=tier,
            degraded=bool(raw.get("degraded", tier != "FULL_FEATURES")),
            ood_rejected=bool(raw.get("ood_rejected", False)),
            ood_reasons=list(raw.get("ood_reasons") or []),
            quality_score=float(raw.get("quality_score", 0.0)),
            effective_prob=float(raw.get("effective_prob", 0.0)),
            cold_start_eligible=bool(raw.get("cold_start_eligible", False)),
        )


@dataclass(frozen=True)
class CandidateClearance:
    """单条候选的清出裁决明细：实际出价永不被均值补贴，排序分单独记录。"""

    request_id: str
    slot_id: str
    ad_id: str
    selected_tier: str
    degraded: bool
    bid_ecpm: float
    floor_ecpm: float
    ranking_score: float
    rank_index: int
    status: str
    reject_reasons: list[str] = field(default_factory=list)
    rank_tags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SlotClearance:
    """单个广告位的整组联合裁决：同位置候选共同过底价、共同排序。"""

    slot_id: str
    candidate_count: int
    eligible_count: int
    rejected_count: int
    winner_ad_id: str | None
    winner_bid_ecpm: float | None
    alternate_ad_ids: list[str] = field(default_factory=list)
    clearances: list[CandidateClearance] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["clearances"] = [item.to_dict() for item in self.clearances]
        return payload


@dataclass(frozen=True)
class AuctionReceipt:
    """同一请求号全量候选的唯一清出回执（重试只返回同一张，名单与出价不可改写）。"""

    receipt_id: str
    request_id: str
    namespace: str
    slot_ids: list[str]
    total_candidates: int
    total_eligible: int
    total_rejected: int
    winners: list[CandidateClearance] = field(default_factory=list)
    alternates: list[CandidateClearance] = field(default_factory=list)
    rejected: list[CandidateClearance] = field(default_factory=list)
    slot_clearances: list[SlotClearance] = field(default_factory=list)
    digest_hash: str = ""
    created_at: float = 0.0
    replay: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "receipt_id": self.receipt_id,
            "request_id": self.request_id,
            "namespace": self.namespace,
            "slot_ids": list(self.slot_ids),
            "total_candidates": self.total_candidates,
            "total_eligible": self.total_eligible,
            "total_rejected": self.total_rejected,
            "winners": [item.to_dict() for item in self.winners],
            "alternates": [item.to_dict() for item in self.alternates],
            "rejected": [item.to_dict() for item in self.rejected],
            "slot_clearances": [slot.to_dict() for slot in self.slot_clearances],
            "digest_hash": self.digest_hash,
            "created_at": self.created_at,
            "replay": self.replay,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any], replay: bool = False) -> "AuctionReceipt":
        """从持久化 JSON 完整重建嵌套清出名单，供重试原样回放。"""
        return cls(
            receipt_id=str(raw["receipt_id"]),
            request_id=str(raw["request_id"]),
            namespace=str(raw["namespace"]),
            slot_ids=list(raw.get("slot_ids") or []),
            total_candidates=int(raw["total_candidates"]),
            total_eligible=int(raw["total_eligible"]),
            total_rejected=int(raw["total_rejected"]),
            winners=[CandidateClearance(**item) for item in raw.get("winners", [])],
            alternates=[CandidateClearance(**item) for item in raw.get("alternates", [])],
            rejected=[CandidateClearance(**item) for item in raw.get("rejected", [])],
            slot_clearances=[
                SlotClearance(
                    slot_id=str(slot["slot_id"]),
                    candidate_count=int(slot["candidate_count"]),
                    eligible_count=int(slot["eligible_count"]),
                    rejected_count=int(slot["rejected_count"]),
                    winner_ad_id=slot.get("winner_ad_id"),
                    winner_bid_ecpm=slot.get("winner_bid_ecpm"),
                    alternate_ad_ids=list(slot.get("alternate_ad_ids") or []),
                    clearances=[CandidateClearance(**item) for item in slot.get("clearances", [])],
                )
                for slot in raw.get("slot_clearances", [])
            ],
            digest_hash=str(raw["digest_hash"]),
            created_at=float(raw["created_at"]),
            replay=replay,
        )


__all__ = [
    "STATUS_WINNER",
    "STATUS_ALTERNATE",
    "STATUS_BACKLOG",
    "STATUS_REJECTED",
    "REASON_BELOW_FLOOR",
    "REASON_NON_FINITE_BID",
    "REASON_NON_FINITE_FLOOR",
    "REASON_NEGATIVE_FLOOR",
    "REASON_DUPLICATE_AD",
    "REASON_OOD_REJECTED",
    "RANK_TAG_FULL",
    "RANK_TAG_COLD_START_BOOST",
    "VALID_TIERS",
    "AuctionCandidate",
    "CandidateClearance",
    "SlotClearance",
    "AuctionReceipt",
]
