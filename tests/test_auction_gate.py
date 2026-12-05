"""M8 auction_gate 单元测试：同位置联合过底价（TRAP-61）、降级公平裁决（TRAP-62）与幂等清出回执（TRAP-63）。"""

from __future__ import annotations

import json
import math
import tempfile
import threading
import unittest
from pathlib import Path

from ad_feature_bridge.auction_gate.contracts import (
    RANK_TAG_COLD_START_BOOST,
    REASON_BELOW_FLOOR,
    REASON_DUPLICATE_AD,
    REASON_NON_FINITE_BID,
    REASON_OOD_REJECTED,
    STATUS_ALTERNATE,
    STATUS_BACKLOG,
    STATUS_REJECTED,
    STATUS_WINNER,
    AuctionCandidate,
)
from ad_feature_bridge.auction_gate.service import AuctionGateService
from ad_feature_bridge.core.feature_store import FeatureStore, load_policy


def _candidate(
    ad_id: str,
    *,
    request_id: str = "req_auction_1",
    slot_id: str = "slot_feed_1",
    bid_ecpm: float = 30.0,
    floor_ecpm: float = 20.0,
    selected_tier: str = "FULL_FEATURES",
    degraded: bool | None = None,
    ood_rejected: bool = False,
    quality_score: float = 0.5,
    cold_start_eligible: bool = False,
) -> AuctionCandidate:
    return AuctionCandidate(
        request_id=request_id,
        ad_id=ad_id,
        slot_id=slot_id,
        bid_ecpm=bid_ecpm,
        floor_ecpm=floor_ecpm,
        selected_tier=selected_tier,
        degraded=degraded if degraded is not None else selected_tier != "FULL_FEATURES",
        ood_rejected=ood_rejected,
        ood_reasons=["l2_z_norm=9.10>=8.00"] if ood_rejected else [],
        quality_score=quality_score,
        effective_prob=0.03,
        cold_start_eligible=cold_start_eligible,
    )


class TestAuctionGate(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.store = FeatureStore(Path(self.tmpdir.name) / "auction_gate.sqlite3")
        self.policy = load_policy()
        self.service = AuctionGateService(self.store, self.policy)

    def tearDown(self) -> None:
        self.store.close()
        self.tmpdir.cleanup()

    def test_trap61_same_slot_candidates_cleared_together_below_floor_rejected_with_reason(self) -> None:
        """TRAP-61: 同请求同位置候选共同过底价，低于底价者清出且挡下原因写入回执，不进入可投放结果。"""
        candidates = [
            _candidate("ad_full_a", bid_ecpm=32.0, floor_ecpm=25.0),
            _candidate("ad_full_b", bid_ecpm=24.5, floor_ecpm=25.0),  # 低于同位置底价
            _candidate("ad_full_c", bid_ecpm=40.0, floor_ecpm=25.0),
        ]
        receipt = self.service.clear_request(candidates, namespace="feed_rtb_core")

        self.assertEqual(receipt.total_candidates, 3)
        self.assertEqual(receipt.total_eligible, 2)
        self.assertEqual(receipt.total_rejected, 1)

        rejected = {item.ad_id: item for item in receipt.rejected}
        self.assertIn("ad_full_b", rejected)
        self.assertEqual(rejected["ad_full_b"].status, STATUS_REJECTED)
        self.assertTrue(
            any(reason.startswith(REASON_BELOW_FLOOR) for reason in rejected["ad_full_b"].reject_reasons)
        )
        # 低于底价的广告绝不能出现在胜选/候补名单
        winner_ids = {item.ad_id for item in receipt.winners}
        alternate_ids = {item.ad_id for item in receipt.alternates}
        self.assertNotIn("ad_full_b", winner_ids | alternate_ids)
        # 胜选者必须是同场竞价中出价最高者
        self.assertEqual(receipt.slot_clearances[0].winner_ad_id, "ad_full_c")
        self.assertEqual(receipt.slot_clearances[0].winner_bid_ecpm, 40.0)

    def test_trap61_non_finite_bid_and_ood_are_screened_with_explicit_reasons(self) -> None:
        """TRAP-61: 非有限出价与 OOD 拒识候选同样在联合清出阶段被挡下并留下结构化原因码。"""
        candidates = [
            _candidate("ad_ok", bid_ecpm=30.0),
            _candidate("ad_nan", bid_ecpm=math.nan),
            _candidate("ad_ood", bid_ecpm=88.0, ood_rejected=True),
        ]
        receipt = self.service.clear_request(candidates)
        reasons_by_ad = {item.ad_id: item.reject_reasons for item in receipt.rejected}

        self.assertTrue(any(REASON_NON_FINITE_BID in r for r in reasons_by_ad["ad_nan"]))
        self.assertTrue(any(r.startswith(REASON_OOD_REJECTED) for r in reasons_by_ad["ad_ood"]))
        self.assertEqual(receipt.total_eligible, 1)
        self.assertEqual(receipt.winners[0].ad_id, "ad_ok")

    def test_trap61_duplicate_ad_in_same_slot_is_rejected(self) -> None:
        """TRAP-61: 同一广告位重复提交的同一广告只保留首张，重复条目标记清出。"""
        candidates = [
            _candidate("ad_dup", bid_ecpm=30.0),
            _candidate("ad_dup", bid_ecpm=31.0),
            _candidate("ad_other", bid_ecpm=28.0),
        ]
        receipt = self.service.clear_request(candidates)
        duplicate_rows = [
            item
            for item in receipt.rejected
            if any(r == REASON_DUPLICATE_AD for r in item.reject_reasons)
        ]
        self.assertEqual(len(duplicate_rows), 1)
        self.assertEqual(receipt.total_eligible, 2)

    def test_trap62_degraded_candidate_is_not_auto_loser_without_business_authorization(self) -> None:
        """TRAP-62: 降级候选与全量候选同场，未授权冷启动保护时不天然输拍，凭真实出价裁决。"""
        candidates = [
            _candidate("ad_full", bid_ecpm=28.0, selected_tier="FULL_FEATURES", degraded=False),
            _candidate(
                "ad_light",
                bid_ecpm=35.0,
                selected_tier="LIGHT_FEATURES",
                degraded=True,
                cold_start_eligible=False,
            ),
        ]
        receipt = self.service.clear_request(candidates)
        self.assertEqual(receipt.winners[0].ad_id, "ad_light")
        winner = receipt.winners[0]
        # 排序分等于真实出价：没有任何均值补贴或人为折扣
        self.assertEqual(winner.ranking_score, 35.0)
        self.assertEqual(winner.bid_ecpm, 35.0)
        self.assertNotIn(RANK_TAG_COLD_START_BOOST, winner.rank_tags)

    def test_trap62_cold_start_boost_changes_rank_only_never_bid_or_mean_fill(self) -> None:
        """TRAP-62: 冷启动保护仅在业务授权时调整排序分，实际出价不变，且不参考组内均值。"""
        candidates = [
            _candidate("ad_full", bid_ecpm=33.0, degraded=False),
            _candidate(
                "ad_cold",
                bid_ecpm=30.0,
                selected_tier="LIGHT_FEATURES",
                degraded=True,
                cold_start_eligible=True,
            ),
        ]
        receipt = self.service.clear_request(candidates)
        by_ad = {item.ad_id: item for item in receipt.slot_clearances[0].clearances if item.status != STATUS_REJECTED}

        # 30 * 1.12 = 33.6 > 33，冷启动候选凭授权保护赢得同场
        self.assertEqual(by_ad["ad_cold"].ranking_score, round(30.0 * 1.12, 8))
        self.assertIn(RANK_TAG_COLD_START_BOOST, by_ad["ad_cold"].rank_tags)
        self.assertEqual(by_ad["ad_cold"].bid_ecpm, 30.0)  # 实际出价绝不被抬升
        self.assertEqual(receipt.slot_clearances[0].winner_ad_id, "ad_cold")
        # 加入一个组内均值显著变化的新成员，冷启动排序分保持不变（不依赖组内均值）
        candidates2 = [
            _candidate("ad_full", bid_ecpm=33.0, request_id="req_auction_2"),
            _candidate(
                "ad_cold",
                bid_ecpm=30.0,
                selected_tier="LIGHT_FEATURES",
                degraded=True,
                cold_start_eligible=True,
                request_id="req_auction_2",
            ),
            _candidate("ad_outlier", bid_ecpm=300.0, request_id="req_auction_2"),
        ]
        receipt2 = self.service.clear_request(candidates2)
        by_ad2 = {item.ad_id: item for item in receipt2.slot_clearances[0].clearances if item.status != STATUS_REJECTED}
        self.assertEqual(by_ad2["ad_cold"].ranking_score, round(30.0 * 1.12, 8))

    def test_trap62_static_prior_tier_uses_explicit_discount_not_blind_loss(self) -> None:
        """TRAP-62: 静态先验候选不天然输拍，仅承受业务显式可配置排序折扣，出价仍可取胜。"""
        # 折扣 5%：26 * 0.95 = 24.7 > 24，静态先验候选仍凭出价获胜
        candidates = [
            _candidate("ad_full", bid_ecpm=24.0, degraded=False),
            _candidate("ad_static", bid_ecpm=26.0, selected_tier="STATIC_CATEGORY_PRIOR"),
        ]
        receipt = self.service.clear_request(candidates)
        self.assertEqual(receipt.winners[0].ad_id, "ad_static")
        self.assertEqual(receipt.winners[0].ranking_score, round(26.0 * 0.95, 8))

    def test_trap62_alternate_and_backlog_buckets_follow_business_ranking(self) -> None:
        """TRAP-62: 清出后按联合排序分裁决胜选/候补/后备，名单完整且状态互斥。"""
        candidates = [
            _candidate(f"ad_{idx}", bid_ecpm=10.0 + idx, floor_ecpm=5.0)
            for idx in range(6)
        ]
        receipt = self.service.clear_request(candidates)
        slot = receipt.slot_clearances[0]
        statuses = [item.status for item in slot.clearances]
        self.assertEqual(statuses.count(STATUS_WINNER), 1)
        self.assertEqual(statuses.count(STATUS_ALTERNATE), 2)
        self.assertEqual(statuses.count(STATUS_BACKLOG), 3)
        # 名次与出价单调一致
        ranked = [item for item in slot.clearances if item.status != STATUS_REJECTED]
        self.assertEqual([item.ad_id for item in ranked][0], "ad_5")

    def test_trap63_retry_returns_single_receipt_and_never_rewrites_clearance(self) -> None:
        """TRAP-63: 同一请求号重试只留一张清出回执，重复提交不改写清出名单和出价。"""
        first = self.service.clear_request(
            [
                _candidate("ad_a", bid_ecpm=30.0, floor_ecpm=20.0),
                _candidate("ad_b", bid_ecpm=15.0, floor_ecpm=20.0),
            ]
        )
        self.assertFalse(first.replay)
        first_winner = first.winners[0].ad_id
        first_digest = first.digest_hash
        first_receipt_id = first.receipt_id

        # 重试时调换出价、抬高底价并新增候选：全部应被忽略，回放首张回执
        retry = self.service.clear_request(
            [
                _candidate("ad_a", bid_ecpm=8.0, floor_ecpm=50.0),
                _candidate("ad_b", bid_ecpm=99.0, floor_ecpm=50.0),
                _candidate("ad_c", bid_ecpm=120.0, floor_ecpm=1.0),
            ]
        )
        self.assertTrue(retry.replay)
        self.assertEqual(retry.receipt_id, first_receipt_id)
        self.assertEqual(retry.digest_hash, first_digest)
        self.assertEqual(retry.total_candidates, 2)
        self.assertEqual(retry.winners[0].ad_id, first_winner)
        self.assertEqual(retry.rejected[0].bid_ecpm, 15.0)

        # 持久层物理上也只保留一张回执
        rows = self.store.query_all(
            "SELECT COUNT(*) AS cnt FROM auction_receipts WHERE request_id = ?",
            ("req_auction_1",),
        )
        self.assertEqual(rows[0]["cnt"], 1)

        fetched = self.service.get_receipt("req_auction_1")
        self.assertIsNotNone(fetched)
        self.assertTrue(fetched["replay"])
        self.assertEqual(fetched["digest_hash"], first_digest)

    def test_trap63_multiple_slots_share_one_request_receipt(self) -> None:
        """TRAP-63: 一个请求号下多个广告位独立联合清出，但只签发一张请求级回执。"""
        candidates = [
            _candidate("ad_s1_a", slot_id="slot_1", bid_ecpm=30.0, floor_ecpm=20.0),
            _candidate("ad_s1_b", slot_id="slot_1", bid_ecpm=18.0, floor_ecpm=20.0),
            _candidate("ad_s2_a", slot_id="slot_2", bid_ecpm=40.0, floor_ecpm=25.0),
            _candidate("ad_s2_b", slot_id="slot_2", bid_ecpm=26.0, floor_ecpm=25.0),
        ]
        receipt = self.service.clear_request(candidates)
        self.assertEqual(receipt.slot_ids, ["slot_1", "slot_2"])
        self.assertEqual(len(receipt.slot_clearances), 2)
        self.assertEqual(receipt.total_rejected, 1)
        self.assertEqual({w.ad_id for w in receipt.winners}, {"ad_s1_a", "ad_s2_a"})

        replay = self.service.clear_request(candidates)
        self.assertTrue(replay.replay)
        self.assertEqual(replay.receipt_id, receipt.receipt_id)

    def test_trap63_concurrent_duplicate_submissions_keep_single_receipt(self) -> None:
        """TRAP-63: 并发重复提交同一请求号时，UNIQUE 约束兜底，最终只落一张回执且无异常抛出。"""
        barrier = threading.Barrier(4)
        results: list = []
        errors: list[Exception] = []

        def worker() -> None:
            try:
                barrier.wait()
                receipt = self.service.clear_request(
                    [
                        _candidate("ad_a", bid_ecpm=30.0, floor_ecpm=20.0, request_id="req_concurrent_1"),
                        _candidate("ad_b", bid_ecpm=22.0, floor_ecpm=20.0, request_id="req_concurrent_1"),
                    ]
                )
                results.append(receipt)
            except Exception as exc:  # pragma: no cover - 失败路径
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        self.assertEqual(errors, [])
        self.assertEqual(len(results), 4)
        receipt_ids = {r.receipt_id for r in results}
        self.assertEqual(len(receipt_ids), 1)
        rows = self.store.query_all(
            "SELECT COUNT(*) AS cnt FROM auction_receipts WHERE request_id = ?",
            ("req_concurrent_1",),
        )
        self.assertEqual(rows[0]["cnt"], 1)

    def test_mixed_request_ids_are_rejected(self) -> None:
        """防护：清出引擎拒绝把不同请求号的候选混入同一张回执。"""
        with self.assertRaises(ValueError):
            self.service.clear_request(
                [
                    _candidate("ad_a", request_id="req_x"),
                    _candidate("ad_b", request_id="req_y"),
                ]
            )

    def test_receipt_payload_round_trips_through_json(self) -> None:
        """回执完整 JSON 可序列化且挡下原因、名次、出价全部可回放。"""
        receipt = self.service.clear_request(
            [
                _candidate("ad_a", bid_ecpm=30.0, floor_ecpm=20.0),
                _candidate("ad_b", bid_ecpm=19.9, floor_ecpm=20.0),
            ]
        )
        encoded = json.loads(json.dumps(receipt.to_dict(), ensure_ascii=False))
        self.assertEqual(encoded["rejected"][0]["reject_reasons"][0].startswith(REASON_BELOW_FLOOR), True)
        self.assertEqual(encoded["winners"][0]["bid_ecpm"], 30.0)
        self.assertEqual(encoded["digest_hash"], receipt.digest_hash)


if __name__ == "__main__":
    unittest.main()
