"""端到端集成测试：CLI、HTTP 分发、SQLite WAL 跨模块状态传播与脏数据降级链路。"""

from __future__ import annotations

import io
import json
import tempfile
import threading
import unittest
import urllib.request
from contextlib import redirect_stdout
from pathlib import Path

from ad_feature_bridge.cli import BridgeRuntime, main as cli_main
from ad_feature_bridge.server import create_server, dispatch_request


class TestEndToEndPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "e2e_bridge.sqlite3"

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_cli_demo_and_degraded_subcommands_succeed(self) -> None:
        demo_buf = io.StringIO()
        with redirect_stdout(demo_buf):
            code = cli_main(["--db-path", str(self.db_path), "demo"])
        self.assertEqual(code, 0)
        demo_out = json.loads(demo_buf.getvalue())
        self.assertEqual(demo_out["scenario"], "demo")
        self.assertEqual(demo_out["schema_promotion"]["promoted_version"], "v3")
        self.assertEqual(demo_out["post_promotion_cache_status"], "STALE_INVALIDATED_RECOMPUTED")

        degraded_db = Path(self.tmpdir.name) / "e2e_degraded.sqlite3"
        deg_buf = io.StringIO()
        with redirect_stdout(deg_buf):
            code2 = cli_main(["--db-path", str(degraded_db), "degraded"])
        self.assertEqual(code2, 0)
        deg_out = json.loads(deg_buf.getvalue())
        self.assertTrue(deg_out["pit_future_leak_blocked"]["ctr_1h_identical"])
        self.assertGreater(deg_out["pit_future_leak_blocked"]["blocked_future_count"], 0)
        self.assertEqual(deg_out["drift_report"]["overall_severity"], "CRITICAL")
        self.assertNotEqual(deg_out["tripped_switch"]["active_tier"], "FULL_FEATURES")
        self.assertTrue(deg_out["post_trip_receipt"]["degraded"])

    def test_cross_module_sqlite_wal_version_and_fallback_propagation(self) -> None:
        """验证 Schema 推进与降级熔断开关经 SQLite WAL 持久化并跨进程/跨实例传播。"""
        rt1 = BridgeRuntime(db_path=self.db_path)
        try:
            rt1.bootstrap_baseline()
            self.assertEqual(rt1.store.get_journal_mode(), "wal")

            req = {
                "request_id": "req_prop_1",
                "ad_id": "ad_101",
                "user_id": "u_prop",
                "category": "ecommerce",
                "source_version": "v1",
                "request_ts": 1760003600,
                "raw_features": {
                    "bid_floor_fen": 135,
                    "dwell_ms": 4200,
                    "ad_quality": 0.70,
                    "creative_ctr_prior": 0.032,
                    "slot_pos": 2,
                    "hist_tags": ["running", "shoes"],
                },
            }
            out_before = rt1.evaluate_request(req)
            self.assertEqual(out_before["decision_receipt"]["selected_tier"], "FULL_FEATURES")

            # 在实例 1 推进降级开关到 LIGHT_FEATURES
            sw = rt1.fallback.get_switch_state()
            rt1.fallback.toggle_switch(
                target_tier="LIGHT_FEATURES",
                expected_lock_version=sw.lock_version,
                tripped_by="e2e_test",
                reason="simulated_drift_spike",
            )
        finally:
            rt1.close()

        # 重新打开同一 SQLite WAL 库，验证状态完全持久化并传播至后续评估与台账
        rt2 = BridgeRuntime(db_path=self.db_path)
        try:
            req2 = {
                "request_id": "req_prop_2",
                "ad_id": "ad_101",
                "user_id": "u_prop",
                "category": "ecommerce",
                "source_version": "v1",
                "request_ts": 1760003600,
                "raw_features": {
                    "bid_floor_fen": 135,
                    "dwell_ms": 4200,
                    "ad_quality": 0.70,
                    "creative_ctr_prior": 0.032,
                    "slot_pos": 2,
                    "hist_tags": ["running", "shoes"],
                },
            }
            out_after = rt2.evaluate_request(req2)
            self.assertEqual(out_after["decision_receipt"]["selected_tier"], "LIGHT_FEATURES")
            self.assertEqual(out_after["decision_receipt"]["lineage"]["fallback_lock_version"], 2)
            summary = rt2.digest.summarize_ledger()
            self.assertEqual(summary["total_receipts"], 2)
        finally:
            rt2.close()

    def test_http_dispatch_and_live_server_endpoints(self) -> None:
        rt = BridgeRuntime(db_path=self.db_path)
        rt.bootstrap_baseline()
        try:
            code, health = dispatch_request(rt, "GET", "/healthz")
            self.assertEqual(code, 200)
            self.assertEqual(health["status"], "ok")

            code, routes = dispatch_request(rt, "GET", "/routes")
            self.assertEqual(code, 200)
            self.assertGreaterEqual(len(routes["routes"]), 10)

            code, ev_resp = dispatch_request(
                rt,
                "POST",
                "/api/evaluate",
                {
                    "request_id": "req_http_1",
                    "ad_id": "ad_202",
                    "user_id": "u_http",
                    "category": "gaming",
                    "source_version": "v2",
                    "request_ts": 1760003600,
                    "raw_features": {
                        "bid_floor_yuan": 2.0,
                        "user_dwell_sec": 5.1,
                        "ad_quality_score": 0.74,
                        "creative_ctr_prior": 0.041,
                        "slot_position_decay": 0.30,
                        "hist_tags": ["rpg", "esports"],
                    },
                },
            )
            self.assertEqual(code, 200)
            self.assertEqual(ev_resp["decision_receipt"]["request_id"], "req_http_1")

            # 测试乐观锁冲突返回 HTTP 409
            code_ok, toggle_resp = dispatch_request(
                rt,
                "POST",
                "/api/fallback/toggle",
                {"target_tier": "LIGHT_FEATURES", "expected_lock_version": 1, "reason": "api_test"},
            )
            self.assertEqual(code_ok, 200)
            self.assertEqual(toggle_resp["fallback_switch"]["lock_version"], 2)

            code_stale, err_resp = dispatch_request(
                rt,
                "POST",
                "/api/fallback/toggle",
                {"target_tier": "FULL_FEATURES", "expected_lock_version": 1, "reason": "stale"},
            )
            self.assertEqual(code_stale, 409)
            self.assertEqual(err_resp["error"], "optimistic_lock_conflict")

            # 启动真实本地监听端口 0 核验 HTTP 套接字响应
            httpd = create_server("127.0.0.1", 0, rt)
            port = httpd.server_address[1]
            thread = threading.Thread(target=httpd.serve_forever, daemon=True)
            thread.start()
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=3) as resp:
                    self.assertEqual(resp.status, 200)
                    body = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(body["status"], "ok")
            finally:
                httpd.shutdown()
                httpd.server_close()
                thread.join(timeout=2)
        finally:
            rt.close()

    def test_cli_toggle_fallback_stale_lock_returns_nonzero(self) -> None:
        buf_ok = io.StringIO()
        with redirect_stdout(buf_ok):
            rc1 = cli_main(
                [
                    "--db-path",
                    str(self.db_path),
                    "toggle-fallback",
                    "--tier",
                    "LIGHT_FEATURES",
                    "--expected-lock",
                    "1",
                ]
            )
        self.assertEqual(rc1, 0)

        buf_err = io.StringIO()
        with redirect_stdout(buf_err):
            rc2 = cli_main(
                [
                    "--db-path",
                    str(self.db_path),
                    "toggle-fallback",
                    "--tier",
                    "FULL_FEATURES",
                    "--expected-lock",
                    "1",
                ]
            )
        self.assertEqual(rc2, 2)
        self.assertEqual(json.loads(buf_err.getvalue())["error"], "optimistic_lock_conflict")


if __name__ == "__main__":
    unittest.main()
