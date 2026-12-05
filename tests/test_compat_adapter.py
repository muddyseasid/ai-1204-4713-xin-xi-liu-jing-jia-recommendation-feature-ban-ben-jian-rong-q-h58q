"""M3 compat_adapter 单元测试：跨版本映射变换与摘要失效缓存重算（TRAP-54）。"""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

from ad_feature_bridge.compat_adapter.contracts import RawBidFeatureRequest
from ad_feature_bridge.compat_adapter.service import CompatAdapterService
from ad_feature_bridge.core.feature_store import FeatureStore, load_policy
from ad_feature_bridge.schema_registry.service import SchemaRegistryService

SAMPLE_BASELINE = Path(__file__).resolve().parents[1] / "sample_data" / "baseline_schemas_and_events.json"


class TestCompatAdapter(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.store = FeatureStore(Path(self.tmpdir.name) / "compat.sqlite3")
        self.policy = load_policy()
        self.registry = SchemaRegistryService(self.store)
        with SAMPLE_BASELINE.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        self.registry.ensure_schemas(data["schemas"])
        self.adapter = CompatAdapterService(self.store, self.policy, self.registry)

    def tearDown(self) -> None:
        self.store.close()
        self.tmpdir.cleanup()

    def test_v1_to_v2_unit_conversion_and_field_mapping(self) -> None:
        req = RawBidFeatureRequest(
            request_id="req_v1",
            ad_id="ad_101",
            user_id="u_1",
            category="ecommerce",
            source_version="v1",
            request_ts=1760003600,
            raw_features={
                "bid_floor_fen": 250,
                "dwell_ms": 5400,
                "ad_quality": 0.77,
                "creative_ctr_prior": 0.036,
                "slot_pos": 2,
                "hist_tags": ["Shoes", "Running"],
            },
        )
        adapted = self.adapter.adapt_request(req)
        self.assertAlmostEqual(adapted.canonical_features["bid_floor_yuan"], 2.50)
        self.assertAlmostEqual(adapted.canonical_features["user_dwell_sec"], 5.40)
        self.assertAlmostEqual(adapted.canonical_features["ad_quality_score"], 0.77)
        self.assertAlmostEqual(adapted.canonical_features["slot_position_decay"], 0.30)
        self.assertEqual(adapted.hist_tags, ["shoes", "running"])
        self.assertEqual(adapted.missing_ratio, 0.0)

    def test_missing_and_invalid_fields_backfilled_with_ratio(self) -> None:
        req = RawBidFeatureRequest(
            request_id="req_dirty",
            ad_id="ad_102",
            user_id="u_2",
            category="gaming",
            source_version="v1",
            request_ts=1760003600,
            raw_features={
                "bid_floor_fen": None,
                "dwell_ms": "not_a_float",
                "ad_quality": float("nan"),
                "creative_ctr_prior": 0.04,
            },
        )
        adapted = self.adapter.adapt_request(req)
        self.assertIn("bid_floor_fen", adapted.missing_fields)
        self.assertIn("slot_pos", adapted.missing_fields)
        self.assertIn("dwell_ms", adapted.invalid_fields)
        self.assertIn("ad_quality", adapted.invalid_fields)
        self.assertAlmostEqual(adapted.missing_ratio, 0.8)
        self.assertAlmostEqual(adapted.canonical_features["bid_floor_yuan"], 1.20)

    def test_cache_hit_when_schema_and_config_unchanged(self) -> None:
        req = RawBidFeatureRequest(
            request_id="req_c1",
            ad_id="ad_101",
            user_id="u_cache",
            category="ecommerce",
            source_version="v1",
            request_ts=1760003600,
            raw_features={
                "bid_floor_fen": 150,
                "dwell_ms": 3000,
                "ad_quality": 0.65,
                "creative_ctr_prior": 0.03,
                "slot_pos": 2,
            },
        )
        first = self.adapter.adapt_request(req)
        second = self.adapter.adapt_request(req)
        self.assertEqual(first.cache_status, "CACHE_MISS_COMPUTED")
        self.assertEqual(second.cache_status, "CACHE_HIT")
        self.assertEqual(first.cache_key, second.cache_key)
        self.assertEqual(first.canonical_features, second.canonical_features)

    def test_trap54_schema_digest_change_invalidates_stale_cache_and_recomputes(self) -> None:
        """TRAP-54: 特征 Schema 变更后自动作废陈旧特征缓存并按新契约重算。"""
        req = RawBidFeatureRequest(
            request_id="req_schema_change",
            ad_id="ad_101",
            user_id="u_t54",
            category="ecommerce",
            source_version="v1",
            request_ts=1760003600,
            raw_features={
                "ad_quality": 0.70,
                "creative_ctr_prior": 0.032,
                "slot_pos": 2,
            },
        )
        first = self.adapter.adapt_request(req)
        self.assertAlmostEqual(first.canonical_features["bid_floor_yuan"], 1.20)

        # 更新 v1 缺失默认值（模拟线上 Schema 契约变更）
        v1 = self.registry.get_schema("feed_rtb_core", "v1")
        self.registry.update_schema(
            namespace="feed_rtb_core",
            version="v1",
            expected_lock_version=v1.lock_version,
            defaults_patch={"bid_floor_fen": 260.0},
        )

        recomputed = self.adapter.adapt_request(req)
        self.assertEqual(recomputed.cache_status, "STALE_INVALIDATED_RECOMPUTED")
        self.assertGreaterEqual(recomputed.invalidated_stale_entries, 1)
        self.assertNotEqual(first.schema_digest, recomputed.schema_digest)
        self.assertAlmostEqual(recomputed.canonical_features["bid_floor_yuan"], 2.60)

    def test_trap54_config_digest_change_invalidates_stale_cache_and_recomputes(self) -> None:
        """TRAP-54: 转换配置哈希变更后拒绝复用陈旧缓存并强制重算。"""
        req = RawBidFeatureRequest(
            request_id="req_cfg_change",
            ad_id="ad_201",
            user_id="u_cfg",
            category="ecommerce",
            source_version="v1",
            request_ts=1760003600,
            raw_features={
                "bid_floor_fen": 100,
                "dwell_ms": 2000,
                "ad_quality": 0.68,
                "creative_ctr_prior": 0.031,
                "slot_pos": 1,
            },
        )
        first = self.adapter.adapt_request(req)
        self.assertAlmostEqual(first.canonical_features["bid_floor_yuan"], 1.00)

        updated_policy = copy.deepcopy(self.policy)
        updated_policy["policy_version"] = "2026.12.02-recalibrated"
        updated_policy["compat_units"]["bid_floor_fen_to_yuan"] = 0.02

        second = self.adapter.adapt_request(req, policy_override=updated_policy)
        self.assertEqual(second.cache_status, "STALE_INVALIDATED_RECOMPUTED")
        self.assertNotEqual(first.config_digest, second.config_digest)
        self.assertAlmostEqual(second.canonical_features["bid_floor_yuan"], 2.00)

        entries = self.adapter.list_cache_entries("feed_rtb_core")
        statuses = {e.cache_key: e.status for e in entries}
        self.assertEqual(statuses[first.cache_key], "INVALIDATED")
        self.assertEqual(statuses[second.cache_key], "VALID")


if __name__ == "__main__":
    unittest.main()
