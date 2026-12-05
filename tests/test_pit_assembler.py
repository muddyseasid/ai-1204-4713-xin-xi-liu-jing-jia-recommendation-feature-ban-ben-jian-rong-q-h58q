"""M2 pit_assembler 单元测试：严格 Point-in-Time 特征拼装防未来穿越（TRAP-42）。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from ad_feature_bridge.core.feature_store import FeatureStore, load_policy
from ad_feature_bridge.pit_assembler.contracts import AdEventRecord, PitQueryRequest
from ad_feature_bridge.pit_assembler.service import PitAssemblerService


class TestPitAssembler(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.store = FeatureStore(Path(self.tmpdir.name) / "pit.sqlite3")
        self.policy = load_policy()
        self.service = PitAssemblerService(self.store, self.policy)
        self.base_ts = 1760003600
        self.service.ingest_events(
            [
                AdEventRecord("e1", "ad_101", "u1", "ecommerce", "impression", self.base_ts - 3000, 1.40),
                AdEventRecord("e2", "ad_101", "u2", "ecommerce", "impression", self.base_ts - 1800, 1.60),
                AdEventRecord("e3", "ad_101", "u2", "ecommerce", "click", self.base_ts - 1750, 1.60),
                AdEventRecord("e4", "ad_101", "u2", "ecommerce", "conversion", self.base_ts - 1200, 1.60),
                AdEventRecord("e5", "ad_101", "u3", "ecommerce", "impression", self.base_ts - 5000, 1.20),
            ]
        )

    def tearDown(self) -> None:
        self.store.close()
        self.tmpdir.cleanup()

    def test_trap42_future_click_and_conversion_never_leak_into_current_features(self) -> None:
        """TRAP-42: 修改或新增未来点击/转化日志绝不改变当前曝光时刻的 PIT 特征值。"""
        before = self.service.assemble_for_request(
            request_id="req_t0",
            ad_id="ad_101",
            user_id="u_live",
            category="ecommerce",
            request_ts=self.base_ts,
        )
        # 注入大量同秒及未来点击/转化日志（模拟离线宽表若未按请求时刻截断导致的穿越）
        future_burst = [
            AdEventRecord(f"fut_c_{i}", "ad_101", f"uf_{i}", "ecommerce", "click", self.base_ts + i, 2.50)
            for i in range(0, 20)
        ] + [
            AdEventRecord(f"fut_v_{i}", "ad_101", f"uf_{i}", "ecommerce", "conversion", self.base_ts + i + 10, 2.50)
            for i in range(0, 20)
        ]
        self.service.ingest_events(future_burst)

        after = self.service.assemble_for_request(
            request_id="req_t0",
            ad_id="ad_101",
            user_id="u_live",
            category="ecommerce",
            request_ts=self.base_ts,
        )
        self.assertEqual(before.pit_ctr_1h, after.pit_ctr_1h)
        self.assertEqual(before.pit_ctr_24h, after.pit_ctr_24h)
        self.assertEqual(before.pit_cvr_24h, after.pit_cvr_24h)
        self.assertEqual(before.ad_imp_1h, after.ad_imp_1h)
        self.assertEqual(before.ad_imp_24h, after.ad_imp_24h)
        self.assertEqual(before.lineage_signature, after.lineage_signature)
        self.assertEqual(after.blocked_future_count, 40)
        self.assertLess(after.latest_used_event_ts, self.base_ts)

    def test_short_vs_long_window_separation(self) -> None:
        bundle = self.service.assemble_for_request(
            request_id="req_win",
            ad_id="ad_101",
            user_id="u_win",
            category="ecommerce",
            request_ts=self.base_ts,
            short_window_sec=3600,
            long_window_sec=86400,
        )
        # e5 在 5000 秒前，只应计入 24h 窗口，不计入 1h 窗口
        self.assertEqual(bundle.ad_imp_1h, 2)
        self.assertEqual(bundle.ad_imp_24h, 3)
        self.assertGreater(bundle.pit_ctr_1h, bundle.pit_ctr_24h)

    def test_cold_start_ad_uses_bayesian_smoothing(self) -> None:
        bundle = self.service.assemble_for_request(
            request_id="req_cold",
            ad_id="ad_brand_new",
            user_id="u_cold",
            category="gaming",
            request_ts=self.base_ts,
        )
        self.assertEqual(bundle.ad_imp_1h, 0)
        self.assertEqual(bundle.ad_imp_24h, 0)
        self.assertIsNone(bundle.latest_used_event_ts)
        self.assertGreater(bundle.pit_ctr_1h, 0.0)
        self.assertLess(bundle.pit_ctr_1h, 1.0)

    def test_same_timestamp_boundary_excluded(self) -> None:
        """严格半开 [t-w, t)：与 request_ts 完全同秒的事件不计入过去窗口。"""
        before = self.service.assemble_for_request("r1", "ad_101", "u1", "ecommerce", self.base_ts)
        self.service.ingest_events(
            [AdEventRecord("exact_same_ts", "ad_101", "u_eq", "ecommerce", "click", self.base_ts, 3.0)]
        )
        after = self.service.assemble_for_request("r1", "ad_101", "u1", "ecommerce", self.base_ts)
        self.assertEqual(before.pit_ctr_1h, after.pit_ctr_1h)
        self.assertEqual(after.blocked_future_count, 1)

    def test_batch_assembly_and_invalid_event_type_rejected(self) -> None:
        queries = [
            PitQueryRequest("q1", "ad_101", "u1", "ecommerce", self.base_ts),
            PitQueryRequest("q2", "ad_missing", "u2", "finance", self.base_ts),
        ]
        results = self.service.assemble_batch(queries)
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0].request_id, "q1")
        with self.assertRaises(ValueError):
            self.service.ingest_events([AdEventRecord("bad", "ad_1", "u1", "ecommerce", "refund", self.base_ts, 1.0)])


if __name__ == "__main__":
    unittest.main()
