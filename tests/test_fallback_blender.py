"""M5 fallback_blender 单元测试：三级降级混合策略与熔断开关乐观锁（TRAP-26）。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from ad_feature_bridge.compat_adapter.contracts import AdaptedFeatureVector
from ad_feature_bridge.core.feature_store import FeatureStore, OptimisticLockConflict, load_policy
from ad_feature_bridge.drift_sentinel.contracts import DriftReport, StandardizedFeatureResult
from ad_feature_bridge.fallback_blender.service import FallbackBlenderService


def _make_adapted(missing_ratio: float, category: str = "ecommerce") -> AdaptedFeatureVector:
    return AdaptedFeatureVector(
        request_id="req_fb_1",
        ad_id="ad_101",
        user_id="u_fb",
        category=category,
        namespace="feed_rtb_core",
        source_version="v2",
        target_version="v2",
        schema_digest="sd_1",
        config_digest="cd_1",
        canonical_features={
            "pit_ctr_1h": 0.045,
            "pit_ctr_24h": 0.036,
            "pit_cvr_24h": 0.050,
            "bid_floor_yuan": 1.35,
            "user_dwell_sec": 4.4,
            "ad_quality_score": 0.72,
            "creative_ctr_prior": 0.034,
            "slot_position_decay": 0.30,
        },
        hist_tags=["shoes", "running"],
        missing_fields=[],
        invalid_fields=[],
        imputed_fields={},
        missing_ratio=missing_ratio,
        cache_key="ck_1",
        cache_status="CACHE_MISS_COMPUTED",
        invalidated_stale_entries=0,
    )


class TestFallbackBlender(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.store = FeatureStore(Path(self.tmpdir.name) / "fallback.sqlite3")
        self.policy = load_policy()
        self.service = FallbackBlenderService(self.store, self.policy)

    def tearDown(self) -> None:
        self.store.close()
        self.tmpdir.cleanup()

    def test_healthy_request_uses_full_features(self) -> None:
        plan = self.service.blend_request(_make_adapted(missing_ratio=0.0))
        self.assertEqual(plan.selected_tier, "FULL_FEATURES")
        self.assertFalse(plan.degraded)
        self.assertEqual(plan.dropped_features, [])
        self.assertIn("pit_ctr_1h", plan.active_features)

    def test_moderate_missing_ratio_degrades_to_light_features(self) -> None:
        plan = self.service.blend_request(_make_adapted(missing_ratio=0.40))
        self.assertEqual(plan.selected_tier, "LIGHT_FEATURES")
        self.assertTrue(plan.degraded)
        self.assertIn("bid_floor_yuan", plan.active_features)
        self.assertNotIn("user_dwell_sec", plan.active_features)
        self.assertIn("user_dwell_sec", plan.dropped_features)

    def test_high_missing_ratio_degrades_to_static_category_prior(self) -> None:
        plan = self.service.blend_request(_make_adapted(missing_ratio=0.80, category="gaming"))
        self.assertEqual(plan.selected_tier, "STATIC_CATEGORY_PRIOR")
        self.assertTrue(plan.degraded)
        self.assertIn("category_prior_ctr", plan.active_features)
        self.assertAlmostEqual(plan.static_prior_ctr, 0.041)

    def test_trap26_fallback_switch_optimistic_lock_rejects_stale_toggle(self) -> None:
        """TRAP-26: 降级熔断开关更新采用乐观锁，拒绝基于陈旧 lock_version 的并发覆盖。"""
        initial = self.service.get_switch_state("feed_rtb_core")
        stale_ver = initial.lock_version

        updated = self.service.toggle_switch(
            target_tier="LIGHT_FEATURES",
            expected_lock_version=stale_ver,
            tripped_by="ops_a",
            reason="latency_spike",
        )
        self.assertEqual(updated.active_tier, "LIGHT_FEATURES")
        self.assertEqual(updated.lock_version, stale_ver + 1)

        with self.assertRaises(OptimisticLockConflict):
            self.service.toggle_switch(
                target_tier="FULL_FEATURES",
                expected_lock_version=stale_ver,
                tripped_by="ops_b_stale",
                reason="stale_recovery_attempt",
            )

        current = self.service.get_switch_state("feed_rtb_core")
        self.assertEqual(current.active_tier, "LIGHT_FEATURES")
        self.assertEqual(current.lock_version, stale_ver + 1)

    def test_drift_report_trips_persistent_switch_and_affects_subsequent_requests(self) -> None:
        drift = DriftReport(
            namespace="feed_rtb_core",
            schema_version="v2",
            max_psi=0.42,
            max_csi=0.51,
            overall_severity="CRITICAL",
            should_trip_fallback=True,
            feature_metrics=[],
            alert_ids=["a1"],
        )
        tripped = self.service.apply_drift_report(drift)
        self.assertEqual(tripped.active_tier, "LIGHT_FEATURES")

        # 即使是 0 缺失的健康请求，也会遵循持久化熔断开关自动降级为轻特征
        plan = self.service.blend_request(_make_adapted(missing_ratio=0.0))
        self.assertEqual(plan.selected_tier, "LIGHT_FEATURES")
        self.assertTrue(plan.degraded)
        self.assertEqual(plan.fallback_lock_version, tripped.lock_version)

    def test_ood_z_norm_forces_static_prior_fallback(self) -> None:
        ood_std = StandardizedFeatureResult(
            namespace="feed_rtb_core",
            z_scores={"bid_floor_yuan": 14.5},
            zero_variance_guarded=[],
            l2_z_norm=14.5,
            max_abs_z=14.5,
        )
        plan = self.service.blend_request(_make_adapted(missing_ratio=0.0), standardized=ood_std)
        self.assertEqual(plan.selected_tier, "STATIC_CATEGORY_PRIOR")
        self.assertTrue(any("ood_z_spike" in reason for reason in plan.trigger_reasons))


if __name__ == "__main__":
    unittest.main()
