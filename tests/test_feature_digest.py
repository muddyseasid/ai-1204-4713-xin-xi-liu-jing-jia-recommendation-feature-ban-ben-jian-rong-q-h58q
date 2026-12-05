"""M7 feature_digest 单元测试：版本血缘摘要、决策单台账与训练-在线一致性核验。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from ad_feature_bridge.bid_evaluator.contracts import BidEvaluationResult
from ad_feature_bridge.compat_adapter.contracts import AdaptedFeatureVector
from ad_feature_bridge.core.feature_store import FeatureStore
from ad_feature_bridge.fallback_blender.contracts import BlendedFeaturePlan
from ad_feature_bridge.feature_digest.service import FeatureDigestService
from ad_feature_bridge.pit_assembler.contracts import PitFeatureBundle


def _sample_artifacts(
    request_id: str = "req_d1",
    tier: str = "FULL_FEATURES",
    ood: bool = False,
    schema_digest: str = "sd_v2_abc",
) -> tuple[AdaptedFeatureVector, PitFeatureBundle, BlendedFeaturePlan, BidEvaluationResult]:
    adapted = AdaptedFeatureVector(
        request_id=request_id,
        ad_id="ad_101",
        user_id="u_1",
        category="ecommerce",
        namespace="feed_rtb_core",
        source_version="v1",
        target_version="v2",
        schema_digest=schema_digest,
        config_digest="cfg_01",
        canonical_features={"bid_floor_yuan": 1.35, "user_dwell_sec": 4.8},
        hist_tags=["shoes"],
        missing_fields=[],
        invalid_fields=[],
        imputed_fields={},
        missing_ratio=0.0,
        cache_key="ck_01",
        cache_status="CACHE_MISS_COMPUTED",
        invalidated_stale_entries=0,
    )
    pit = PitFeatureBundle(
        request_id=request_id,
        ad_id="ad_101",
        category="ecommerce",
        request_ts=1760003600,
        pit_ctr_1h=0.042,
        pit_ctr_24h=0.035,
        pit_cvr_24h=0.048,
        ad_imp_1h=10,
        ad_imp_24h=50,
        avg_bid_24h=1.40,
        blocked_future_count=3,
        latest_used_event_ts=1760003100,
        lineage_signature="pit_sig_01",
    )
    plan = BlendedFeaturePlan(
        request_id=request_id,
        namespace="feed_rtb_core",
        category="ecommerce",
        selected_tier=tier,
        switch_tier=tier,
        request_tier=tier,
        fallback_lock_version=2,
        degraded=tier != "FULL_FEATURES",
        trigger_reasons=["missing_ratio=0.40"] if tier != "FULL_FEATURES" else [],
        active_features={"bid_floor_yuan": 1.35},
        dropped_features=[],
    )
    evaluation = BidEvaluationResult(
        request_id=request_id,
        ad_id="ad_101",
        category="ecommerce",
        selected_tier=tier,
        raw_logit=-1.4,
        uncalibrated_prob=0.1978,
        temperature=1.6,
        calibrated_prob=0.2942,
        effective_prob=0.032 if ood else 0.2942,
        bid_ecpm=22.5 if ood else 397.17,
        hist_tag_affinity=0.21,
        ood_rejected=ood,
        ood_reasons=["l2_z_norm=12.0>=8.0"] if ood else [],
        decision_action="REJECT_OOD_FALLBACK" if ood else "SERVE_CALIBRATED",
        slot_softmax_weights=[0.5, 0.3, 0.2],
    )
    return adapted, pit, plan, evaluation


class TestFeatureDigest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.store = FeatureStore(Path(self.tmpdir.name) / "digest.sqlite3")
        self.service = FeatureDigestService(self.store)

    def tearDown(self) -> None:
        self.store.close()
        self.tmpdir.cleanup()

    def test_record_and_fetch_decision_receipt(self) -> None:
        adapted, pit, plan, evaluation = _sample_artifacts()
        receipt = self.service.record_decision(adapted, pit, plan, evaluation)
        fetched = self.service.get_receipt(receipt.receipt_id)
        self.assertIsNotNone(fetched)
        self.assertEqual(fetched["request_id"], "req_d1")
        self.assertEqual(fetched["digest_hash"], receipt.digest_hash)
        self.assertEqual(fetched["lineage"]["blocked_future_events"], 3)
        self.assertEqual(fetched["lineage"]["fallback_lock_version"], 2)

    def test_receipt_digest_changes_when_schema_or_tier_changes(self) -> None:
        r1 = self.service.record_decision(*_sample_artifacts("req_a", "FULL_FEATURES", False, "sd_v2"))
        r2 = self.service.record_decision(*_sample_artifacts("req_a", "FULL_FEATURES", False, "sd_v3"))
        r3 = self.service.record_decision(*_sample_artifacts("req_a", "LIGHT_FEATURES", False, "sd_v2"))
        self.assertNotEqual(r1.digest_hash, r2.digest_hash)
        self.assertNotEqual(r1.digest_hash, r3.digest_hash)

    def test_ledger_summary_aggregates_tiers_and_ood_counts(self) -> None:
        self.service.record_decision(*_sample_artifacts("r1", "FULL_FEATURES", False))
        self.service.record_decision(*_sample_artifacts("r2", "LIGHT_FEATURES", False))
        self.service.record_decision(*_sample_artifacts("r3", "STATIC_CATEGORY_PRIOR", True))
        summary = self.service.summarize_ledger("feed_rtb_core")
        self.assertEqual(summary["total_receipts"], 3)
        self.assertEqual(summary["tier_counts"]["FULL_FEATURES"], 1)
        self.assertEqual(summary["tier_counts"]["LIGHT_FEATURES"], 1)
        self.assertEqual(summary["tier_counts"]["STATIC_CATEGORY_PRIOR"], 1)
        self.assertEqual(summary["ood_rejected_count"], 1)

    def test_train_serving_consistency_passes_when_aligned(self) -> None:
        report = self.service.verify_train_serving_consistency(
            request_id="req_align",
            namespace="feed_rtb_core",
            training_features={"bid_floor_yuan": 1.35, "pit_ctr_24h": 0.035},
            online_features={"bid_floor_yuan": 1.35001, "pit_ctr_24h": 0.035},
            training_schema_digest="sd_same",
            online_schema_digest="sd_same",
            abs_tolerance=1e-4,
        )
        self.assertTrue(report.passed)
        self.assertTrue(report.schema_digest_matched)
        self.assertEqual(report.mismatched_fields, [])

    def test_train_serving_consistency_flags_skew_and_schema_mismatch(self) -> None:
        report = self.service.verify_train_serving_consistency(
            request_id="req_skew",
            namespace="feed_rtb_core",
            training_features={"bid_floor_yuan": 1.35, "pit_ctr_24h": 0.035},
            online_features={"bid_floor_yuan": 135.0, "pit_ctr_24h": 0.035},
            training_schema_digest="sd_v1",
            online_schema_digest="sd_v2",
            abs_tolerance=1e-4,
        )
        self.assertFalse(report.passed)
        self.assertFalse(report.schema_digest_matched)
        self.assertIn("bid_floor_yuan", report.mismatched_fields)
        self.assertGreater(report.max_abs_diff, 100.0)


if __name__ == "__main__":
    unittest.main()
