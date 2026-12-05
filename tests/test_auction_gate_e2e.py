"""M8 auction_gate 端到端集成测试：七阶段评估接入、HTTP 分发与同请求号幂等回放。"""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

from ad_feature_bridge.cli import BridgeRuntime
from ad_feature_bridge.server import dispatch_request


def _raw_request(request_id: str, ad_id: str, *, bid_floor_fen: int = 135) -> dict:
    return {
        "request_id": request_id,
        "ad_id": ad_id,
        "user_id": "u_auction_e2e",
        "category": "ecommerce",
        "source_version": "v1",
        "request_ts": 1760003600,
        "raw_features": {
            "bid_floor_fen": bid_floor_fen,
            "dwell_ms": 4600,
            "ad_quality": 0.68,
            "creative_ctr_prior": 0.033,
            "slot_pos": 2,
            "hist_tags": ["running", "shoes"],
        },
    }


class TestAuctionGateEndToEnd(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "auction_e2e.sqlite3"
        self.runtime = BridgeRuntime(db_path=self.db_path)
        self.runtime.bootstrap_baseline()

    def tearDown(self) -> None:
        self.runtime.close()
        self.tmpdir.cleanup()

    def test_full_pipeline_same_slot_joint_floor_clearance(self) -> None:
        """七阶段逐条出价后，同位置候选联合过底价，低出价者带原因清出。"""
        auction_request = {
            "request_id": "req_e2e_auction_1",
            "candidates": [
                {
                    "ad_id": "ad_101",
                    "slot_id": "slot_feed_top",
                    "floor_ecpm": 12.0,
                    "raw_request": _raw_request("req_e2e_auction_1", "ad_101"),
                },
                {
                    "ad_id": "ad_102",
                    "slot_id": "slot_feed_top",
                    "floor_ecpm": 999.0,  # 故意高底价，该候选必然被清出
                    "raw_request": _raw_request("req_e2e_auction_1", "ad_102"),
                },
            ],
        }
        out = self.runtime.clear_auction(auction_request)
        receipt = out["auction_receipt"]
        self.assertFalse(receipt["replay"])
        self.assertEqual(receipt["total_candidates"], 2)
        self.assertEqual(receipt["total_rejected"], 1)
        rejected = receipt["rejected"][0]
        self.assertEqual(rejected["ad_id"], "ad_102")
        self.assertTrue(any(r.startswith("BELOW_FLOOR") for r in rejected["reject_reasons"]))
        self.assertEqual(receipt["winners"][0]["ad_id"], "ad_101")
        # 逐条评估决策单仍然各自落库（特征台账不丢）
        self.assertEqual(len(out["evaluated_candidates"]), 2)

    def test_http_auction_clear_is_idempotent_and_receipt_queryable(self) -> None:
        """HTTP 清出接口首次签发、重试回放同一张回执，查询接口返回同一 digest。"""
        auction_request = {
            "request_id": "req_http_auction_1",
            "candidates": [
                {
                    "ad_id": "ad_101",
                    "slot_id": "slot_feed_top",
                    "floor_ecpm": 10.0,
                    "raw_request": _raw_request("req_http_auction_1", "ad_101"),
                },
                {
                    "ad_id": "ad_102",
                    "slot_id": "slot_feed_top",
                    "floor_ecpm": 10.0,
                    "raw_request": _raw_request("req_http_auction_1", "ad_102"),
                },
            ],
        }
        code, first = dispatch_request(
            self.runtime, "POST", "/api/auction/clear", {"auction": auction_request}
        )
        self.assertEqual(code, 200)
        first_receipt = first["auction_receipt"]
        self.assertFalse(first_receipt["replay"])
        first_digest = first_receipt["digest_hash"]
        first_winner = first_receipt["winners"][0]["ad_id"]

        # 重试：抬高底价并改变出价，名单与出价必须保持首版
        retry_request = copy.deepcopy(auction_request)
        for cand in retry_request["candidates"]:
            cand["floor_ecpm"] = 5000.0
        code2, second = dispatch_request(
            self.runtime, "POST", "/api/auction/clear", {"auction": retry_request}
        )
        self.assertEqual(code2, 200)
        second_receipt = second["auction_receipt"]
        self.assertTrue(second_receipt["replay"])
        self.assertEqual(second_receipt["digest_hash"], first_digest)
        self.assertEqual(second_receipt["receipt_id"], first_receipt["receipt_id"])
        self.assertEqual(second_receipt["winners"][0]["ad_id"], first_winner)
        self.assertEqual(second_receipt["total_candidates"], 2)

        code3, fetched = dispatch_request(
            self.runtime, "GET", "/api/auction/receipt?request_id=req_http_auction_1", None
        )
        self.assertEqual(code3, 200)
        self.assertEqual(fetched["auction_receipt"]["digest_hash"], first_digest)

        code4, missing = dispatch_request(
            self.runtime, "GET", "/api/auction/receipt?request_id=req_unknown", None
        )
        self.assertEqual(code4, 404)
        self.assertEqual(missing["error"], "not_found")

    def test_degraded_cold_start_candidate_competes_on_same_floor(self) -> None:
        """降级（冷启动）候选与全量候选同一底价同场：未授权不加分，授权只改排序分不改出价。"""
        base = {
            "request_id": "req_cold_start_1",
            "candidates": [
                {
                    "ad_id": "ad_full",
                    "slot_id": "slot_cold",
                    "floor_ecpm": 5.0,
                    "bid_ecpm": 28.0,
                    "selected_tier": "FULL_FEATURES",
                    "degraded": False,
                },
                {
                    "ad_id": "ad_cold",
                    "slot_id": "slot_cold",
                    "floor_ecpm": 5.0,
                    "bid_ecpm": 26.0,
                    "selected_tier": "LIGHT_FEATURES",
                    "degraded": True,
                    "cold_start_eligible": True,
                },
            ],
        }
        out = self.runtime.clear_auction(copy.deepcopy(base))
        receipt = out["auction_receipt"]
        # 26 * 1.12 = 29.12 > 28，授权冷启动保护后胜选，但实际出价仍为 26.0
        winner = receipt["winners"][0]
        self.assertEqual(winner["ad_id"], "ad_cold")
        self.assertEqual(winner["bid_ecpm"], 26.0)
        self.assertGreater(winner["ranking_score"], 28.0)
        self.assertIn("COLD_START_PROTECTION_APPLIED", winner["rank_tags"])
        # 两条候选都过了同一道底价，无人被清出
        self.assertEqual(receipt["total_rejected"], 0)

        # 未授权版本：同出价结构下全量候选胜选，降级候选不天然输拍也不被补贴
        plain = copy.deepcopy(base)
        plain["request_id"] = "req_cold_start_2"
        plain["candidates"][1]["cold_start_eligible"] = False
        out2 = self.runtime.clear_auction(plain)
        self.assertEqual(out2["auction_receipt"]["winners"][0]["ad_id"], "ad_full")


if __name__ == "__main__":
    unittest.main()
