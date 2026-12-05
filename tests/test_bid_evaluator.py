"""M6 bid_evaluator 单元测试：数值稳定（TRAP-31）、校准与 OOD 拒识（TRAP-44）及批不变性（TRAP-53）。"""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

from ad_feature_bridge.bid_evaluator.contracts import BidEvaluationInput
from ad_feature_bridge.bid_evaluator.service import (
    BidEvaluatorService,
    compute_ece,
    stable_logsumexp,
    stable_sigmoid,
    stable_softmax,
)
from ad_feature_bridge.core.feature_store import FeatureStore, load_policy

SAMPLE_CAL = Path(__file__).resolve().parents[1] / "sample_data" / "calibration_benchmark_batch.json"


class TestBidEvaluator(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.store = FeatureStore(Path(self.tmpdir.name) / "bid_eval.sqlite3")
        self.policy = load_policy()
        self.service = BidEvaluatorService(self.store, self.policy)

    def tearDown(self) -> None:
        self.store.close()
        self.tmpdir.cleanup()

    def test_trap31_extreme_logits_numerical_stability(self) -> None:
        """TRAP-31: 极端 Logits ±300 与 ±900 下 LogSumExp/Softmax/Logistic 无溢出、无 NaN/Inf。"""
        # 反例校验：直接 math.exp(800) 会触发 OverflowError，而稳定实现不会
        with self.assertRaises(OverflowError):
            _ = math.exp(800.0)

        for z in (-900.0, -300.0, -50.0, 0.0, 50.0, 300.0, 900.0):
            prob = stable_sigmoid(z)
            self.assertTrue(math.isfinite(prob))
            self.assertGreaterEqual(prob, 0.0)
            self.assertLessEqual(prob, 1.0)
        self.assertEqual(stable_sigmoid(900.0), 1.0)
        self.assertEqual(stable_sigmoid(-900.0), 0.0)

        pos_logits = [300.0, 301.0, 299.0]
        neg_logits = [-300.0, -301.0, -305.0]
        for vec in (pos_logits, neg_logits, [850.0, 849.0, 848.0]):
            lse = stable_logsumexp(vec)
            probs = stable_softmax(vec)
            self.assertTrue(math.isfinite(lse))
            self.assertTrue(all(math.isfinite(p) and p >= 0.0 for p in probs))
            self.assertAlmostEqual(sum(probs), 1.0, places=9)

    def test_trap44_temperature_scaling_reduces_ece_on_overconfident_logits(self) -> None:
        """TRAP-44: 温度缩放校准在过自信竞价 Logits 上显著降低 ECE 与 NLL。"""
        with SAMPLE_CAL.open("r", encoding="utf-8") as handle:
            pairs = json.load(handle)["calibration_pairs"]
        logits = [float(p["raw_logit"]) for p in pairs]
        labels = [int(p["label"]) for p in pairs]

        fit = self.service.fit_calibration(logits, labels, namespace="feed_rtb_core")
        self.assertGreater(fit.temperature, 1.0)
        self.assertLess(fit.post_ece, fit.pre_ece)
        self.assertLess(fit.post_nll, fit.pre_nll)
        self.assertAlmostEqual(self.service.get_temperature("feed_rtb_core"), fit.temperature, places=6)

        # 确认独立调用 compute_ece 与拟合结果一致
        post_probs = [stable_sigmoid(z / fit.temperature) for z in logits]
        self.assertAlmostEqual(compute_ece(post_probs, labels, num_bins=10), fit.post_ece, places=6)

    def test_trap44_ood_request_triggers_explicit_rejection_fallback(self) -> None:
        """TRAP-44: 分布外 OOD 异常请求触发显式拒识并回退类目先验，而非盲信过自信高分。"""
        ood_item = BidEvaluationInput(
            request_id="req_ood_extreme",
            ad_id="ad_999",
            category="finance",
            namespace="feed_rtb_core",
            selected_tier="FULL_FEATURES",
            active_features={
                "pit_ctr_1h": 0.99,
                "bid_floor_yuan": 120.0,
                "ad_quality_score": 35.0,
            },
            hist_tags=["anomaly_burst"],
            static_prior_ctr=0.018,
            static_prior_cvr=0.060,
            static_prior_ecpm=44.0,
            l2_z_norm=22.4,
            max_abs_z=19.8,
            raw_logit_override=300.0,
        )
        result = self.service.evaluate_single(ood_item, temperature_override=1.8)
        self.assertTrue(result.ood_rejected)
        self.assertEqual(result.decision_action, "REJECT_OOD_FALLBACK")
        self.assertAlmostEqual(result.effective_prob, 0.018)
        self.assertAlmostEqual(result.bid_ecpm, 44.0 * 0.85, places=4)
        self.assertTrue(all(math.isfinite(w) for w in result.slot_softmax_weights))

    def test_trap53_batch_invariance_mixed_tag_lengths(self) -> None:
        """TRAP-53: 单条竞价推理与批量混长短行为序列推理输出评分逐项一致（Batch Invariance）。"""
        short_item = BidEvaluationInput(
            request_id="req_short",
            ad_id="ad_1",
            category="ecommerce",
            namespace="feed_rtb_core",
            selected_tier="FULL_FEATURES",
            active_features={
                "pit_ctr_1h": 0.042,
                "pit_ctr_24h": 0.036,
                "pit_cvr_24h": 0.048,
                "bid_floor_yuan": 1.40,
                "user_dwell_sec": 4.5,
                "ad_quality_score": 0.71,
                "creative_ctr_prior": 0.035,
                "slot_position_decay": 0.30,
            },
            hist_tags=["shoes"],
            static_prior_ctr=0.032,
            static_prior_cvr=0.045,
            static_prior_ecpm=26.5,
        )
        empty_tag_item = BidEvaluationInput(
            request_id="req_empty",
            ad_id="ad_2",
            category="local_life",
            namespace="feed_rtb_core",
            selected_tier="FULL_FEATURES",
            active_features={
                "pit_ctr_1h": 0.025,
                "pit_ctr_24h": 0.029,
                "pit_cvr_24h": 0.050,
                "bid_floor_yuan": 1.05,
                "user_dwell_sec": 3.2,
                "ad_quality_score": 0.62,
                "creative_ctr_prior": 0.029,
                "slot_position_decay": 0.45,
            },
            hist_tags=[],
            static_prior_ctr=0.029,
            static_prior_cvr=0.052,
            static_prior_ecpm=22.8,
        )
        long_item = BidEvaluationInput(
            request_id="req_long",
            ad_id="ad_3",
            category="gaming",
            namespace="feed_rtb_core",
            selected_tier="FULL_FEATURES",
            active_features={
                "pit_ctr_1h": 0.055,
                "pit_ctr_24h": 0.048,
                "pit_cvr_24h": 0.031,
                "bid_floor_yuan": 2.10,
                "user_dwell_sec": 6.1,
                "ad_quality_score": 0.80,
                "creative_ctr_prior": 0.046,
                "slot_position_decay": 0.15,
            },
            hist_tags=[f"game_tag_{i}" for i in range(25)],
            static_prior_ctr=0.041,
            static_prior_cvr=0.028,
            static_prior_ecpm=31.2,
        )

        batch = [short_item, empty_tag_item, long_item]
        solo_results = [self.service.evaluate_single(item, temperature_override=1.7) for item in batch]
        batch_results = self.service.evaluate_batch(batch, temperature_override=1.7)
        reversed_batch = list(reversed(self.service.evaluate_batch(list(reversed(batch)), temperature_override=1.7)))

        for solo, batched, rev_batched in zip(solo_results, batch_results, reversed_batch):
            self.assertEqual(solo.raw_logit, batched.raw_logit)
            self.assertEqual(solo.calibrated_prob, batched.calibrated_prob)
            self.assertEqual(solo.effective_prob, batched.effective_prob)
            self.assertEqual(solo.bid_ecpm, batched.bid_ecpm)
            self.assertEqual(solo.hist_tag_affinity, batched.hist_tag_affinity)
            self.assertEqual(solo.slot_softmax_weights, batched.slot_softmax_weights)
            self.assertEqual(solo.calibrated_prob, rev_batched.calibrated_prob)

    def test_static_tier_serves_category_prior_directly(self) -> None:
        item = BidEvaluationInput(
            request_id="req_static",
            ad_id="ad_s",
            category="education",
            namespace="feed_rtb_core",
            selected_tier="STATIC_CATEGORY_PRIOR",
            active_features={"category_prior_ctr": 0.021},
            hist_tags=[],
            static_prior_ctr=0.021,
            static_prior_cvr=0.035,
            static_prior_ecpm=38.4,
        )
        res = self.service.evaluate_single(item)
        self.assertEqual(res.decision_action, "SERVE_STATIC_PRIOR")
        self.assertAlmostEqual(res.effective_prob, 0.021)
        self.assertAlmostEqual(res.bid_ecpm, 38.4)


if __name__ == "__main__":
    unittest.main()
