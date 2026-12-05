"""M1 schema_registry 单元测试：生效窗重叠检测（TRAP-25）与乐观锁推进（TRAP-26）。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from ad_feature_bridge.core.feature_store import FeatureStore, OptimisticLockConflict
from ad_feature_bridge.schema_registry.contracts import FeatureSchemaSpec, FieldTransformRule
from ad_feature_bridge.schema_registry.service import (
    SchemaRegistryService,
    SchemaWindowConflictError,
)


def _make_spec(
    version: str,
    start: int,
    end: int | None,
    status: str = "ACTIVE",
    default_floor: float = 1.25,
) -> FeatureSchemaSpec:
    return FeatureSchemaSpec(
        namespace="feed_rtb_core",
        version=version,
        effective_from=start,
        effective_to=end,
        status=status,
        required_fields=["bid_floor_yuan", "user_dwell_sec", "ad_quality_score"],
        optional_fields=["hist_tags"],
        defaults={
            "bid_floor_yuan": default_floor,
            "user_dwell_sec": 4.2,
            "ad_quality_score": 0.65,
        },
        field_mappings={
            "bid_floor_yuan": FieldTransformRule(target="bid_floor_yuan", scale=1.0),
            "user_dwell_sec": FieldTransformRule(target="user_dwell_sec", scale=1.0),
            "ad_quality_score": FieldTransformRule(target="ad_quality_score", scale=1.0),
        },
    )


class TestSchemaRegistry(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.store = FeatureStore(Path(self.tmpdir.name) / "registry.sqlite3")
        self.service = SchemaRegistryService(self.store)

    def tearDown(self) -> None:
        self.store.close()
        self.tmpdir.cleanup()

    def test_register_non_overlapping_half_open_windows(self) -> None:
        v1, r1 = self.service.register_schema(_make_spec("v1", 1000, 2000))
        v2, r2 = self.service.register_schema(_make_spec("v2", 2000, None))
        self.assertFalse(r1.has_conflict)
        self.assertFalse(r2.has_conflict)
        self.assertEqual(v1.status, "ACTIVE")
        self.assertEqual(v2.status, "ACTIVE")
        self.assertEqual(self.service.resolve_active_schema("feed_rtb_core", at_ts=1500).version, "v1")
        self.assertEqual(self.service.resolve_active_schema("feed_rtb_core", at_ts=2000).version, "v2")

    def test_trap25_window_overlap_marks_conflict_and_blocks_strict_activation(self) -> None:
        """TRAP-25: 生效时间窗重叠检测与冲突标记，严格模式下拒绝激活。"""
        self.service.register_schema(_make_spec("v1", 1000, 3000))
        overlapping = _make_spec("v2_overlap", 2500, 4000, status="ACTIVE")
        saved, report = self.service.register_schema(overlapping, mark_conflict_on_overlap=True)
        self.assertTrue(report.has_conflict)
        self.assertIn("v1", report.conflicting_versions)
        self.assertEqual(saved.status, "CONFLICT_OVERLAP")
        self.assertIn("v1", saved.conflict_reason)

        strict_candidate = _make_spec("v2_strict", 2800, 3500, status="ACTIVE")
        with self.assertRaises(SchemaWindowConflictError):
            self.service.register_schema(strict_candidate, mark_conflict_on_overlap=False)

    def test_trap25_open_ended_window_overlap_detected(self) -> None:
        """TRAP-25: 开放式生效窗 [start, +inf) 与新版本发生重叠时准确检出。"""
        self.service.register_schema(_make_spec("v1", 1000, None))
        report = self.service.check_overlap(_make_spec("v2", 5000, 6000))
        self.assertTrue(report.has_conflict)
        self.assertEqual(report.conflicting_versions, ["v1"])

    def test_trap26_optimistic_lock_rejects_stale_schema_update(self) -> None:
        """TRAP-26: 特征契约更新采用乐观锁，拒绝陈旧 lock_version 提交覆盖最新状态。"""
        spec, _ = self.service.register_schema(_make_spec("v1", 1000, 5000, default_floor=1.20))
        stale_lock = spec.lock_version

        updated = self.service.update_schema(
            namespace="feed_rtb_core",
            version="v1",
            expected_lock_version=stale_lock,
            defaults_patch={"bid_floor_yuan": 1.85},
        )
        self.assertEqual(updated.lock_version, stale_lock + 1)
        self.assertAlmostEqual(updated.defaults["bid_floor_yuan"], 1.85)
        self.assertNotEqual(updated.schema_digest, spec.schema_digest)

        with self.assertRaises(OptimisticLockConflict):
            self.service.update_schema(
                namespace="feed_rtb_core",
                version="v1",
                expected_lock_version=stale_lock,
                defaults_patch={"bid_floor_yuan": 0.50},
            )

        reloaded = self.service.get_schema("feed_rtb_core", "v1")
        self.assertIsNotNone(reloaded)
        self.assertAlmostEqual(reloaded.defaults["bid_floor_yuan"], 1.85)

    def test_promote_schema_closes_previous_window_and_invalidates_cache(self) -> None:
        self.service.register_schema(_make_spec("v2", 1000, None))
        draft_v3, _ = self.service.register_schema(_make_spec("v3", 5000, None, status="DRAFT"))

        # 写入一条旧缓存，验证版本推进联动失效
        self.store.execute_write(
            """
            INSERT INTO feature_transform_cache (
                cache_key, entity_key, namespace, source_version, target_version,
                schema_digest, config_digest, vector_json, missing_fields_json,
                missing_ratio, status, created_at
            ) VALUES ('ck_old', 'ent_1', 'feed_rtb_core', 'v1', 'v2', 'old_digest', 'cfg_1', '{}', '[]', 0.0, 'VALID', 1.0)
            """
        )

        result = self.service.promote_version(
            namespace="feed_rtb_core",
            target_version="v3",
            expected_lock_version=draft_v3.lock_version,
            cutoff_ts=5000,
        )
        self.assertEqual(result.promoted_version, "v3")
        self.assertEqual(result.previous_version, "v2")
        self.assertEqual(result.invalidated_cache_rows, 1)

        v2_after = self.service.get_schema("feed_rtb_core", "v2")
        v3_after = self.service.get_schema("feed_rtb_core", "v3")
        self.assertEqual(v2_after.effective_to, 5000)
        self.assertEqual(v3_after.status, "ACTIVE")
        self.assertEqual(self.service.resolve_active_schema("feed_rtb_core", at_ts=4999).version, "v2")
        self.assertEqual(self.service.resolve_active_schema("feed_rtb_core", at_ts=5000).version, "v3")

    def test_invalid_window_bounds_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            self.service.register_schema(_make_spec("v_bad", 3000, 3000))
        with self.assertRaises(ValueError):
            self.service.register_schema(_make_spec("v_bad2", 3000, 2000))


if __name__ == "__main__":
    unittest.main()
