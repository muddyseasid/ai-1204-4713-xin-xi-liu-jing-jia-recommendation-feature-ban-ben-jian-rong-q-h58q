"""M4 drift_sentinel 单元测试：Welford 大偏移与零方差保护（TRAP-32）及 PSI/CSI 漂移。"""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

from ad_feature_bridge.core.feature_store import FeatureStore, load_policy
from ad_feature_bridge.drift_sentinel.service import (
    DriftSentinelService,
    WelfordAccumulator,
    compute_psi_and_csi,
)


class TestDriftSentinel(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.store = FeatureStore(Path(self.tmpdir.name) / "drift.sqlite3")
        self.policy = load_policy()
        self.service = DriftSentinelService(self.store, self.policy)

    def tearDown(self) -> None:
        self.store.close()
        self.tmpdir.cleanup()

    def test_trap32_welford_large_offset_avoids_catastrophic_cancellation(self) -> None:
        """TRAP-32: 大偏移量 1e9 + {1, 2, 3} 下 Welford 保持方差精确，对比朴素 E[X^2]-E[X]^2 抵消失真。"""
        offset = 1e9
        values = [offset + 1.0, offset + 2.0, offset + 3.0, offset + 4.0, offset + 5.0]

        acc = WelfordAccumulator()
        acc.update_many(values)
        # 精确样本方差为 2.5，总体方差为 2.0
        self.assertAlmostEqual(acc.variance(ddof=1), 2.5, places=6)
        self.assertAlmostEqual(acc.variance(ddof=0), 2.0, places=6)
        self.assertAlmostEqual(acc.mean, offset + 3.0, places=6)

        # 反例核验：朴素 E[X^2] - E[X]^2 在 1e9 偏移量下精度崩塌（浮点抵消误差极大）
        naive_mean = sum(values) / len(values)
        naive_var = sum(v * v for v in values) / len(values) - naive_mean * naive_mean
        self.assertGreater(abs(naive_var - 2.0), 1.0)

    def test_trap32_constant_feature_zero_variance_guard(self) -> None:
        """TRAP-32: 常数特征零方差时标准化返回 0.0 并记录零方差护栏，绝不抛出除零或 NaN/Inf。"""
        constant_samples = [{"const_slot_flag": 42.0, "bid_floor_yuan": 1.0 + 0.1 * i} for i in range(6)]
        stats = self.service.fit_baseline(constant_samples)
        self.assertTrue(stats["const_slot_flag"].is_constant)
        self.assertEqual(stats["const_slot_flag"].std, 0.0)

        standardized = self.service.standardize_features(
            {"const_slot_flag": 999.0, "bid_floor_yuan": 1.25}
        )
        self.assertEqual(standardized.z_scores["const_slot_flag"], 0.0)
        self.assertIn("const_slot_flag", standardized.zero_variance_guarded)
        self.assertTrue(math.isfinite(standardized.l2_z_norm))
        self.assertTrue(math.isfinite(standardized.max_abs_z))

    def test_chan_parallel_merge_matches_single_pass_welford(self) -> None:
        chunk_a = [1e8 + 1.0, 1e8 + 2.5, 1e8 + 3.0, 1e8 + 4.5]
        chunk_b = [1e8 + 5.0, 1e8 + 6.5, 1e8 + 8.0]
        full = WelfordAccumulator()
        full.update_many(chunk_a + chunk_b)

        acc_a = WelfordAccumulator()
        acc_a.update_many(chunk_a)
        acc_b = WelfordAccumulator()
        acc_b.update_many(chunk_b)
        merged = acc_a.merge(acc_b)

        self.assertEqual(merged.count, full.count)
        self.assertAlmostEqual(merged.mean, full.mean, places=6)
        self.assertAlmostEqual(merged.variance(ddof=1), full.variance(ddof=1), places=6)

    def test_psi_csi_detects_severe_drift_and_persists_alerts(self) -> None:
        baseline = [{"bid_floor_yuan": 1.0 + 0.08 * i, "user_dwell_sec": 4.0 + 0.2 * i} for i in range(10)]
        drifted = [{"bid_floor_yuan": 5.5 + 0.1 * i, "user_dwell_sec": 0.4 + 0.05 * i} for i in range(10)]

        report = self.service.evaluate_drift(baseline, drifted, schema_version="v2")
        self.assertEqual(report.overall_severity, "CRITICAL")
        self.assertTrue(report.should_trip_fallback)
        self.assertGreater(report.max_psi, 0.25)
        self.assertGreaterEqual(len(report.alert_ids), 2)
        persisted = self.service.list_alerts()
        self.assertGreaterEqual(len(persisted), 2)

    def test_identical_distribution_has_zero_psi_and_normal_severity(self) -> None:
        samples = [{"bid_floor_yuan": 1.1 + 0.1 * i, "ad_quality_score": 0.55 + 0.02 * i} for i in range(10)]
        report = self.service.evaluate_drift(samples, samples, schema_version="v2")
        self.assertEqual(report.overall_severity, "NORMAL")
        self.assertFalse(report.should_trip_fallback)
        self.assertAlmostEqual(report.max_psi, 0.0, places=5)

    def test_constant_baseline_psi_guard_handles_flat_and_shifted(self) -> None:
        psi_same, csi_same, guarded = compute_psi_and_csi([5.0] * 8, [5.0] * 8)
        self.assertTrue(guarded)
        self.assertEqual(psi_same, 0.0)
        self.assertEqual(csi_same, 0.0)

        psi_shift, csi_shift, guarded2 = compute_psi_and_csi([5.0] * 8, [12.0] * 8)
        self.assertTrue(guarded2)
        self.assertGreater(psi_shift, 0.5)
        self.assertGreater(csi_shift, 0.5)


if __name__ == "__main__":
    unittest.main()
