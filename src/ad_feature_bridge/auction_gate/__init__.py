"""同请求同位置联合过底价、降级公平裁决与幂等清出回执子包。"""

from ad_feature_bridge.auction_gate.contracts import (
    REASON_BELOW_FLOOR,
    REASON_DUPLICATE_AD,
    REASON_NEGATIVE_FLOOR,
    REASON_NON_FINITE_BID,
    REASON_NON_FINITE_FLOOR,
    REASON_OOD_REJECTED,
    STATUS_ALTERNATE,
    STATUS_BACKLOG,
    STATUS_REJECTED,
    STATUS_WINNER,
    AuctionCandidate,
    AuctionReceipt,
    CandidateClearance,
    SlotClearance,
)
from ad_feature_bridge.auction_gate.service import AuctionGateService

__all__ = [
    "AuctionGateService",
    "AuctionCandidate",
    "AuctionReceipt",
    "CandidateClearance",
    "SlotClearance",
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
]
