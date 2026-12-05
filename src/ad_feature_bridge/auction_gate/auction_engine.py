"""同请求同位置联合过底价、降级公平裁决与幂等清出回执引擎。"""

from __future__ import annotations

import json
import math
import sqlite3
import time
from typing import Any

from ad_feature_bridge.auction_gate.contracts import (
    RANK_TAG_COLD_START_BOOST,
    RANK_TAG_FULL,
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
from ad_feature_bridge.core.feature_store import FeatureStore, compute_canonical_digest

_DEFAULT_AUCTION_POLICY: dict[str, Any] = {
    # 冷启动保护仅对显式授权（cold_start_eligible=True）的降级候选生效，
    # 只调整排序分，绝不抬升实际出价，也不允许把候选补到组内均值虚赢。
    "cold_start_rank_boost": 0.12,
    "static_prior_rank_discount": 0.05,
    "alternate_limit_per_slot": 2,
}


def _is_valid_floor(floor_ecpm: float) -> bool:
    return math.isfinite(floor_ecpm) and floor_ecpm >= 0.0


class AuctionGateEngine:
    """对同一曝光请求的全部候选按广告位分组执行联合底价清出与公平排序裁决。"""

    def __init__(self, store: FeatureStore, policy: dict[str, Any]) -> None:
        self.store = store
        merged = dict(_DEFAULT_AUCTION_POLICY)
        merged.update(dict(policy.get("auction_gate", {}) or {}))
        self.auction_policy = merged

    # ------------------------------------------------------------------ #
    # 幂等回执：同一 request_id 只允许一张清出回执
    # ------------------------------------------------------------------ #
    def load_replay_receipt(self, request_id: str) -> dict[str, Any] | None:
        row = self.store.query_one(
            "SELECT payload_json FROM auction_receipts WHERE request_id = ?",
            (request_id,),
        )
        if row is None:
            return None
        payload = json.loads(row["payload_json"])
        payload["replay"] = True
        return payload

    def _persist_receipt(self, receipt: AuctionReceipt) -> AuctionReceipt:
        now = time.time()
        payload = receipt.to_dict()
        try:
            self.store.execute_write(
                """
                INSERT INTO auction_receipts (
                    receipt_id, request_id, namespace, digest_hash,
                    total_candidates, total_eligible, total_rejected,
                    payload_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    receipt.receipt_id,
                    receipt.request_id,
                    receipt.namespace,
                    receipt.digest_hash,
                    receipt.total_candidates,
                    receipt.total_eligible,
                    receipt.total_rejected,
                    json.dumps(payload, ensure_ascii=False),
                    now,
                ),
            )
            return receipt
        except sqlite3.IntegrityError:
            # 并发重复提交撞 UNIQUE(request_id)：放弃本次写入，回放既有唯一回执
            existing = self.load_replay_receipt(receipt.request_id)
            if existing is None:
                raise
            return AuctionReceipt.from_dict(existing, replay=True)

    # ------------------------------------------------------------------ #
    # 单条候选的底价/合法性清出判定（同位置候选使用完全相同的规则）
    # ------------------------------------------------------------------ #
    def _screen_candidate(
        self,
        candidate: AuctionCandidate,
        duplicate: bool,
    ) -> list[str]:
        reasons: list[str] = []
        if not math.isfinite(candidate.bid_ecpm):
            reasons.append(REASON_NON_FINITE_BID)
        if not math.isfinite(candidate.floor_ecpm):
            reasons.append(REASON_NON_FINITE_FLOOR)
        elif candidate.floor_ecpm < 0.0:
            reasons.append(REASON_NEGATIVE_FLOOR)
        if candidate.ood_rejected:
            reasons.append(
                REASON_OOD_REJECTED
                + (":" + "|".join(candidate.ood_reasons) if candidate.ood_reasons else "")
            )
        # 底价护栏同时防住非法底价：只有出价与底价均合法时才允许参与过底价比较
        if (
            math.isfinite(candidate.bid_ecpm)
            and _is_valid_floor(candidate.floor_ecpm)
            and not candidate.ood_rejected
        ):
            if candidate.bid_ecpm < candidate.floor_ecpm:
                reasons.append(
                    f"{REASON_BELOW_FLOOR}:bid={candidate.bid_ecpm:.4f}<floor={candidate.floor_ecpm:.4f}"
                )
        if duplicate:
            reasons.append(REASON_DUPLICATE_AD)
        return reasons

    def _ranking_score(self, candidate: AuctionCandidate) -> tuple[float, list[str]]:
        """业务条件裁决排序分：实际出价是底座，冷启动保护只在授权时调整排序分。"""
        score = float(candidate.bid_ecpm)
        tags = [RANK_TAG_FULL]
        boost = float(self.auction_policy["cold_start_rank_boost"])
        static_discount = float(self.auction_policy["static_prior_rank_discount"])

        if candidate.selected_tier == "STATIC_CATEGORY_PRIOR":
            # 静态先验候选不天然输拍，但业务上施加显式、可配置的排序折扣
            score *= max(0.0, 1.0 - static_discount)
        if candidate.degraded and candidate.cold_start_eligible:
            # 冷启动保护：仅在业务显式授权时对排序分加成；
            # 不修改 bid_ecpm，也不参考组内任何均值，杜绝补均值虚赢
            score *= 1.0 + boost
            tags.append(RANK_TAG_COLD_START_BOOST)
        if not math.isfinite(score):
            score = 0.0
        return round(score, 8), tags

    def _clear_slot(
        self,
        slot_id: str,
        candidates: list[AuctionCandidate],
    ) -> SlotClearance:
        seen_ad_ids: set[str] = set()
        eligible: list[tuple[AuctionCandidate, float, list[str]]] = []
        rejected: list[CandidateClearance] = []

        for candidate in candidates:
            duplicate = candidate.ad_id in seen_ad_ids
            seen_ad_ids.add(candidate.ad_id)
            reasons = self._screen_candidate(candidate, duplicate=duplicate)
            if reasons:
                rejected.append(
                    CandidateClearance(
                        request_id=candidate.request_id,
                        slot_id=slot_id,
                        ad_id=candidate.ad_id,
                        selected_tier=candidate.selected_tier,
                        degraded=candidate.degraded,
                        bid_ecpm=round(candidate.bid_ecpm, 4)
                        if math.isfinite(candidate.bid_ecpm)
                        else candidate.bid_ecpm,
                        floor_ecpm=round(candidate.floor_ecpm, 4)
                        if math.isfinite(candidate.floor_ecpm)
                        else candidate.floor_ecpm,
                        ranking_score=0.0,
                        rank_index=-1,
                        status=STATUS_REJECTED,
                        reject_reasons=reasons,
                    )
                )
                continue
            score, tags = self._ranking_score(candidate)
            eligible.append((candidate, score, tags))

        # 联合排序：排序分降序，实际出价与质量分做确定性平手裁决，最后 ad_id 兜底保证可复现
        eligible.sort(
            key=lambda triple: (
                -triple[1],
                -triple[0].bid_ecpm,
                -triple[0].quality_score,
                triple[0].ad_id,
            )
        )

        alternate_limit = int(self.auction_policy["alternate_limit_per_slot"])
        clearances: list[CandidateClearance] = []
        alternate_ad_ids: list[str] = []
        winner_ad_id: str | None = None
        winner_bid: float | None = None

        for rank_index, (candidate, score, tags) in enumerate(eligible):
            if rank_index == 0:
                status = STATUS_WINNER
                winner_ad_id = candidate.ad_id
                winner_bid = round(candidate.bid_ecpm, 4)
            elif rank_index <= alternate_limit:
                status = STATUS_ALTERNATE
                alternate_ad_ids.append(candidate.ad_id)
            else:
                status = STATUS_BACKLOG
            clearances.append(
                CandidateClearance(
                    request_id=candidate.request_id,
                    slot_id=slot_id,
                    ad_id=candidate.ad_id,
                    selected_tier=candidate.selected_tier,
                    degraded=candidate.degraded,
                    bid_ecpm=round(candidate.bid_ecpm, 4),
                    floor_ecpm=round(candidate.floor_ecpm, 4),
                    ranking_score=score,
                    rank_index=rank_index,
                    status=status,
                    reject_reasons=[],
                    rank_tags=tags,
                )
            )

        # 被清出候选按原始提交顺序排在裁决名单尾部，挡下原因完整保留
        clearances.extend(rejected)
        return SlotClearance(
            slot_id=slot_id,
            candidate_count=len(candidates),
            eligible_count=len(eligible),
            rejected_count=len(rejected),
            winner_ad_id=winner_ad_id,
            winner_bid_ecpm=winner_bid,
            alternate_ad_ids=alternate_ad_ids,
            clearances=clearances,
        )

    # ------------------------------------------------------------------ #
    # 请求级清出主流程
    # ------------------------------------------------------------------ #
    def clear_request(
        self,
        candidates: list[AuctionCandidate],
        namespace: str,
    ) -> AuctionReceipt:
        if not candidates:
            raise ValueError("candidates must be non-empty")
        request_ids = {candidate.request_id for candidate in candidates}
        if len(request_ids) != 1:
            raise ValueError(f"all candidates must share one request_id, got {sorted(request_ids)}")
        request_id = next(iter(request_ids))

        replay = self.load_replay_receipt(request_id)
        if replay is not None:
            # 重试只回放同一张回执：重复提交不改写清出名单和出价
            return AuctionReceipt.from_dict(replay, replay=True)

        # 按 slot_id 稳定分组：同位置候选一起过底价、一起排序，绝不逐条各自裁决
        grouped: dict[str, list[AuctionCandidate]] = {}
        slot_order: list[str] = []
        for candidate in candidates:
            if candidate.slot_id not in grouped:
                grouped[candidate.slot_id] = []
                slot_order.append(candidate.slot_id)
            grouped[candidate.slot_id].append(candidate)

        slot_clearances = [
            self._clear_slot(slot_id, grouped[slot_id]) for slot_id in slot_order
        ]

        winners: list[CandidateClearance] = []
        alternates: list[CandidateClearance] = []
        rejected_items: list[CandidateClearance] = []
        total_candidates = 0
        total_eligible = 0
        total_rejected = 0
        for slot in slot_clearances:
            total_candidates += slot.candidate_count
            total_eligible += slot.eligible_count
            total_rejected += slot.rejected_count
            for item in slot.clearances:
                if item.status == STATUS_WINNER:
                    winners.append(item)
                elif item.status in (STATUS_ALTERNATE, STATUS_BACKLOG):
                    alternates.append(item)
                else:
                    rejected_items.append(item)

        digest_body = {
            "request_id": request_id,
            "namespace": namespace,
            "slots": [
                [
                    {
                        "ad_id": item.ad_id,
                        "tier": item.selected_tier,
                        "bid_ecpm": item.bid_ecpm,
                        "floor_ecpm": item.floor_ecpm,
                        "ranking_score": item.ranking_score,
                        "status": item.status,
                        "reject_reasons": item.reject_reasons,
                    }
                    for item in slot.clearances
                ]
                for slot in slot_clearances
            ],
        }
        digest_hash = compute_canonical_digest(digest_body)
        receipt = AuctionReceipt(
            receipt_id=f"auct_{request_id}",
            request_id=request_id,
            namespace=namespace,
            slot_ids=slot_order,
            total_candidates=total_candidates,
            total_eligible=total_eligible,
            total_rejected=total_rejected,
            winners=winners,
            alternates=alternates,
            rejected=rejected_items,
            slot_clearances=slot_clearances,
            digest_hash=digest_hash,
            created_at=time.time(),
            replay=False,
        )
        return self._persist_receipt(receipt)

    def get_receipt(self, request_id: str) -> dict[str, Any] | None:
        return self.load_replay_receipt(request_id)
