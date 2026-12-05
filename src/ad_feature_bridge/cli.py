"""信息流竞价推荐特征版本兼容与缺失降级兜底引擎命令行入口与运行时编排。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from ad_feature_bridge.auction_gate.service import AuctionGateService
from ad_feature_bridge.bid_evaluator.service import BidEvaluatorService
from ad_feature_bridge.compat_adapter.service import CompatAdapterService
from ad_feature_bridge.core.feature_store import (
    DEFAULT_POLICY_PATH,
    FeatureStore,
    OptimisticLockConflict,
    load_policy,
)
from ad_feature_bridge.drift_sentinel.service import DriftSentinelService
from ad_feature_bridge.fallback_blender.service import FallbackBlenderService
from ad_feature_bridge.feature_digest.service import FeatureDigestService
from ad_feature_bridge.pit_assembler.service import PitAssemblerService
from ad_feature_bridge.schema_registry.service import SchemaRegistryService

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_DATA_DIR = PROJECT_ROOT / "sample_data"


class BridgeRuntime:
    """串联七个独立业务模块的端到端编排器，共享同一 SQLite WAL 状态库。"""

    def __init__(
        self,
        db_path: str | Path | None = None,
        policy_path: str | Path | None = None,
    ) -> None:
        self.policy = load_policy(policy_path or DEFAULT_POLICY_PATH)
        self.namespace = str(self.policy.get("schema_namespace", "feed_rtb_core"))
        self.store = FeatureStore(db_path=db_path)
        self.registry = SchemaRegistryService(self.store)
        self.pit = PitAssemblerService(self.store, self.policy)
        self.compat = CompatAdapterService(self.store, self.policy, self.registry)
        self.drift = DriftSentinelService(self.store, self.policy)
        self.fallback = FallbackBlenderService(self.store, self.policy)
        self.evaluator = BidEvaluatorService(self.store, self.policy)
        self.digest = FeatureDigestService(self.store)
        self.auction = AuctionGateService(self.store, self.policy)

    def close(self) -> None:
        self.store.close()

    def bootstrap_baseline(self, sample_dir: Path | None = None) -> dict[str, Any]:
        """加载基础 v1/v2 Schema、历史曝光点击事件、Welford 基线统计与校准参数。"""
        base_dir = sample_dir or SAMPLE_DATA_DIR
        baseline_file = base_dir / "baseline_schemas_and_events.json"
        cal_file = base_dir / "calibration_benchmark_batch.json"

        with baseline_file.open("r", encoding="utf-8") as handle:
            baseline_data = json.load(handle)
        with cal_file.open("r", encoding="utf-8") as handle:
            cal_data = json.load(handle)

        schemas = self.registry.ensure_schemas(baseline_data["schemas"])
        ingested = self.pit.ingest_events(baseline_data["historical_events"])
        stats = self.drift.fit_baseline(baseline_data["baseline_feature_samples"], namespace=self.namespace)
        pairs = cal_data["calibration_pairs"]
        cal_fit = self.evaluator.fit_calibration(
            raw_logits=[float(p["raw_logit"]) for p in pairs],
            labels=[int(p["label"]) for p in pairs],
            namespace=self.namespace,
        )
        switch_state = self.fallback.get_switch_state(self.namespace)
        return {
            "schemas_loaded": [s.version for s in schemas],
            "events_ingested": ingested,
            "welford_features": sorted(stats.keys()),
            "calibration": cal_fit.to_dict(),
            "fallback_switch": switch_state.to_dict(),
        }

    def evaluate_request(
        self,
        raw_request: dict[str, Any],
        target_version: str | None = None,
        policy_override: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """执行完整七阶段实时竞价请求评估，输出跨版本特征与降级决策单。"""
        ns = str(raw_request.get("namespace", self.namespace))
        pit_bundle = self.pit.assemble_for_request(
            request_id=str(raw_request["request_id"]),
            ad_id=str(raw_request["ad_id"]),
            user_id=str(raw_request["user_id"]),
            category=str(raw_request.get("category", "default")),
            request_ts=int(raw_request["request_ts"]),
        )
        adapted = self.compat.adapt_request(
            request=raw_request,
            pit_bundle=pit_bundle,
            target_version=target_version,
            policy_override=policy_override,
        )
        standardized = self.drift.standardize_adapted(adapted)
        plan = self.fallback.blend_request(adapted, standardized=standardized)
        eval_input = self.evaluator.build_input(
            adapted=adapted,
            plan=plan,
            l2_z_norm=standardized.l2_z_norm,
            max_abs_z=standardized.max_abs_z,
        )
        eval_result = self.evaluator.evaluate_single(eval_input)
        receipt = self.digest.record_decision(
            adapted=adapted,
            pit_bundle=pit_bundle,
            plan=plan,
            evaluation=eval_result,
        )
        return {
            "namespace": ns,
            "pit_bundle": pit_bundle.to_dict(),
            "adapted_vector": adapted.to_dict(),
            "standardized": standardized.to_dict(),
            "fallback_plan": plan.to_dict(),
            "bid_evaluation": eval_result.to_dict(),
            "decision_receipt": receipt.to_dict(),
        }

    def clear_auction(self, auction_request: dict[str, Any]) -> dict[str, Any]:
        """对同一曝光请求、同一广告位的多条候选执行联合过底价清出与幂等回执签发。

        入参契约::

            {
              "request_id": "req_x",
              "namespace": "feed_rtb_core",          # 可选
              "candidates": [
                {
                  "ad_id": "ad_1", "slot_id": "slot_feed_1",
                  "floor_ecpm": 20.0,                 # 广告位统一底价（元/千次）
                  "cold_start_eligible": true,        # 业务显式授权冷启动保护
                  "raw_request": { ...七阶段评估原始特征包... }   # 二选一
                  # 或直接给 bid_ecpm / selected_tier / degraded / ood_rejected 等
                }
              ]
            }
        """
        request_id = str(auction_request["request_id"])
        ns = str(auction_request.get("namespace", self.namespace))

        # 幂等优先：同一请求号重试直接回放唯一清出回执，绝不重算/改写
        replay = self.auction.get_receipt(request_id)
        if replay is not None:
            return {"namespace": ns, "request_id": request_id, "auction_receipt": replay}

        raw_candidates = auction_request.get("candidates") or []
        if not raw_candidates:
            raise ValueError("auction candidates must be non-empty")

        candidates = []
        per_candidate_eval: list[dict[str, Any]] = []
        for item in raw_candidates:
            slot_id = str(item["slot_id"])
            if "raw_request" in item and item["raw_request"]:
                raw_request = dict(item["raw_request"])
                raw_request.setdefault("request_id", request_id)
                raw_request.setdefault("ad_id", str(item["ad_id"]))
                evaluated = self.evaluate_request(raw_request)
                plan_dict = evaluated["fallback_plan"]
                candidate = self.auction.build_candidate(
                    adapted=self._rebuild_adapted(evaluated),
                    plan=self._rebuild_plan(plan_dict),
                    evaluation=self._rebuild_evaluation(evaluated["bid_evaluation"]),
                    slot_id=slot_id,
                    floor_ecpm=float(item["floor_ecpm"]),
                    cold_start_eligible=bool(item.get("cold_start_eligible", False)),
                )
                per_candidate_eval.append(
                    {
                        "ad_id": candidate.ad_id,
                        "slot_id": slot_id,
                        "decision_receipt_id": evaluated["decision_receipt"]["receipt_id"],
                    }
                )
            else:
                payload = dict(item)
                payload.setdefault("request_id", request_id)
                candidate = self.auction.build_candidate_from_dict(payload)
            candidates.append(candidate)

        receipt = self.auction.clear_request(candidates, namespace=ns)
        return {
            "namespace": ns,
            "request_id": request_id,
            "evaluated_candidates": per_candidate_eval,
            "auction_receipt": receipt.to_dict(),
        }

    @staticmethod
    def _rebuild_adapted(evaluated: dict[str, Any]) -> Any:
        from ad_feature_bridge.compat_adapter.contracts import AdaptedFeatureVector

        return AdaptedFeatureVector(**evaluated["adapted_vector"])

    @staticmethod
    def _rebuild_plan(plan_dict: dict[str, Any]) -> Any:
        from ad_feature_bridge.fallback_blender.contracts import BlendedFeaturePlan

        return BlendedFeaturePlan(**plan_dict)

    @staticmethod
    def _rebuild_evaluation(eval_dict: dict[str, Any]) -> Any:
        from ad_feature_bridge.bid_evaluator.contracts import BidEvaluationResult

        return BidEvaluationResult(**eval_dict)

    def run_demo_scenario(self) -> dict[str, Any]:
        """执行标准演示场景：多版本适配、校准评分与 Schema v3 推进作废陈旧缓存。"""
        boot = self.bootstrap_baseline()
        baseline_file = SAMPLE_DATA_DIR / "baseline_schemas_and_events.json"
        upgrade_file = SAMPLE_DATA_DIR / "schema_upgrade_v3_and_drift.json"
        with baseline_file.open("r", encoding="utf-8") as handle:
            baseline_data = json.load(handle)
        with upgrade_file.open("r", encoding="utf-8") as handle:
            upgrade_data = json.load(handle)

        receipts: list[dict[str, Any]] = []
        for req in baseline_data["live_bid_requests"]:
            out = self.evaluate_request(req)
            receipts.append(out["decision_receipt"])

        # 演示 Schema v3 注册与平滑推进（收口 v2 开放窗并作废陈旧特征缓存）
        v3_raw = dict(upgrade_data["schema_v3"])
        existing_v3 = self.registry.get_schema(self.namespace, "v3")
        if existing_v3 is None:
            v3_raw["status"] = "DRAFT"
            existing_v3, _ = self.registry.register_schema(v3_raw, mark_conflict_on_overlap=True)
        promotion = self.registry.promote_version(
            namespace=self.namespace,
            target_version="v3",
            expected_lock_version=existing_v3.lock_version,
            cutoff_ts=int(v3_raw["effective_from"]),
        )
        post_upgrade_req = dict(baseline_data["live_bid_requests"][0])
        post_upgrade_req["request_id"] = "req_demo_after_v3_promotion"
        post_upgrade_req["request_ts"] = int(v3_raw["effective_from"]) + 120
        post_out = self.evaluate_request(post_upgrade_req)

        ledger = self.digest.summarize_ledger(self.namespace)
        return {
            "scenario": "demo",
            "bootstrap": boot,
            "initial_receipts": receipts,
            "schema_promotion": promotion.to_dict(),
            "post_promotion_cache_status": post_out["adapted_vector"]["cache_status"],
            "post_promotion_receipt": post_out["decision_receipt"],
            "ledger_summary": ledger,
        }

    def run_degraded_scenario(self) -> dict[str, Any]:
        """执行脏数据与漂移降级场景：阻断未来穿越、触发缺失/OOD降级及 PSI 熔断。"""
        boot = self.bootstrap_baseline()
        baseline_file = SAMPLE_DATA_DIR / "baseline_schemas_and_events.json"
        upgrade_file = SAMPLE_DATA_DIR / "schema_upgrade_v3_and_drift.json"
        dirty_file = SAMPLE_DATA_DIR / "degraded_dirty_bid_requests.json"

        with baseline_file.open("r", encoding="utf-8") as handle:
            baseline_data = json.load(handle)
        with upgrade_file.open("r", encoding="utf-8") as handle:
            upgrade_data = json.load(handle)
        with dirty_file.open("r", encoding="utf-8") as handle:
            dirty_data = json.load(handle)

        # 注入未来点击/转化事件以验证严格 Point-in-Time 阻断穿越
        before_pit = self.pit.assemble_for_request(
            request_id="pit_probe_before",
            ad_id="ad_101",
            user_id="u_probe",
            category="ecommerce",
            request_ts=1760003600,
        )
        self.pit.ingest_events(dirty_data["future_leak_events"])
        after_pit = self.pit.assemble_for_request(
            request_id="pit_probe_after",
            ad_id="ad_101",
            user_id="u_probe",
            category="ecommerce",
            request_ts=1760003600,
        )

        # 在未触发全局熔断前评估各条脏请求（覆盖轻特征降级、静态先验兜底与 OOD 拒识）
        dirty_results: list[dict[str, Any]] = []
        for req in dirty_data["dirty_requests"]:
            out = self.evaluate_request(req)
            dirty_results.append(out["decision_receipt"])

        # 注入线上分布漂移样本触发 PSI/CSI 告警并联动熔断开关
        drift_report = self.drift.evaluate_drift(
            baseline_samples=baseline_data["baseline_feature_samples"],
            current_samples=upgrade_data["drifted_feature_samples"],
            schema_version="v2",
            namespace=self.namespace,
        )
        tripped_switch = self.fallback.apply_drift_report(drift_report, actor="degraded_cli")

        # 验证全局熔断状态传播到后续正常请求
        post_trip_req = dict(baseline_data["live_bid_requests"][0])
        post_trip_req["request_id"] = "req_after_drift_trip"
        post_trip_out = self.evaluate_request(post_trip_req)

        return {
            "scenario": "degraded",
            "bootstrap": boot,
            "pit_future_leak_blocked": {
                "ctr_1h_identical": before_pit.pit_ctr_1h == after_pit.pit_ctr_1h,
                "cvr_24h_identical": before_pit.pit_cvr_24h == after_pit.pit_cvr_24h,
                "blocked_future_count": after_pit.blocked_future_count,
            },
            "dirty_receipts": dirty_results,
            "drift_report": drift_report.to_dict(),
            "tripped_switch": tripped_switch.to_dict(),
            "post_trip_receipt": post_trip_out["decision_receipt"],
            "ledger_summary": self.digest.summarize_ledger(self.namespace),
        }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ad-feature-bridge",
        description="信息流竞价推荐特征版本兼容与缺失降级兜底引擎 CLI",
    )
    parser.add_argument("--db-path", default=":memory:", help="SQLite WAL 状态库路径（默认内存库）")
    parser.add_argument("--policy-path", default=str(DEFAULT_POLICY_PATH), help="策略配置 JSON 路径")

    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("demo", help="运行正常跨版本适配、校准与 Schema 升级演示")
    sub.add_parser("degraded", help="运行脏数据、未来穿越拦截与漂移降级熔断演示")

    reg = sub.add_parser("register-schema", help="注册新的特征 Schema JSON 文件")
    reg.add_argument("--schema-file", required=True, help="Schema JSON 文件路径")
    reg.add_argument("--strict-overlap", action="store_true", help="生效窗重叠时直接抛错而非标记冲突")

    ev = sub.add_parser("evaluate", help="评估单条竞价请求 JSON")
    ev.add_argument("--request-json", required=True, help="竞价请求 JSON 字符串或文件路径")
    ev.add_argument("--bootstrap", action="store_true", help="先加载样例基础 Schema 与事件")

    ac = sub.add_parser("auction-clear", help="同请求同位置候选联合过底价清出并签发幂等回执")
    ac.add_argument("--auction-json", required=True, help="清出请求 JSON 字符串或文件路径")
    ac.add_argument("--bootstrap", action="store_true", help="先加载样例基础 Schema 与事件")

    dc = sub.add_parser("drift-check", help="对比基线与当前特征样本计算 PSI/CSI 漂移")
    dc.add_argument("--baseline-file", required=True, help="基线样本 JSON 路径")
    dc.add_argument("--current-file", required=True, help="当前观测样本 JSON 路径")
    dc.add_argument("--apply-fallback", action="store_true", help="超阈时自动推进熔断开关")

    tg = sub.add_parser("toggle-fallback", help="基于乐观锁手动切换命名空间降级档位")
    tg.add_argument("--tier", required=True, choices=["FULL_FEATURES", "LIGHT_FEATURES", "STATIC_CATEGORY_PRIOR"])
    tg.add_argument("--expected-lock", required=True, type=int, help="当前已知 lock_version")
    tg.add_argument("--reason", default="cli_manual_toggle", help="切换原因")
    return parser


def _load_json_arg(raw: str) -> Any:
    candidate = Path(raw)
    if candidate.is_file():
        with candidate.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    return json.loads(raw)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    runtime = BridgeRuntime(db_path=args.db_path, policy_path=args.policy_path)
    try:
        if args.command == "demo":
            result = runtime.run_demo_scenario()
        elif args.command == "degraded":
            result = runtime.run_degraded_scenario()
        elif args.command == "register-schema":
            payload = _load_json_arg(args.schema_file)
            spec, report = runtime.registry.register_schema(
                payload,
                mark_conflict_on_overlap=not args.strict_overlap,
            )
            result = {"schema": spec.to_dict(), "conflict_report": report.to_dict()}
        elif args.command == "evaluate":
            if args.bootstrap:
                runtime.bootstrap_baseline()
            req_payload = _load_json_arg(args.request_json)
            result = runtime.evaluate_request(req_payload)
        elif args.command == "auction-clear":
            if args.bootstrap:
                runtime.bootstrap_baseline()
            auction_payload = _load_json_arg(args.auction_json)
            result = runtime.clear_auction(auction_payload)
        elif args.command == "drift-check":
            base_data = _load_json_arg(args.baseline_file)
            curr_data = _load_json_arg(args.current_file)
            base_samples = base_data["baseline_feature_samples"] if isinstance(base_data, dict) else base_data
            curr_samples = curr_data["drifted_feature_samples"] if isinstance(curr_data, dict) else curr_data
            report = runtime.drift.evaluate_drift(base_samples, curr_samples, namespace=runtime.namespace)
            result = {"drift_report": report.to_dict()}
            if args.apply_fallback:
                switch = runtime.fallback.apply_drift_report(report, actor="cli_drift_check")
                result["fallback_switch"] = switch.to_dict()
        elif args.command == "toggle-fallback":
            try:
                switch = runtime.fallback.toggle_switch(
                    target_tier=args.tier,
                    expected_lock_version=args.expected_lock,
                    tripped_by="cli_operator",
                    reason=args.reason,
                    namespace=runtime.namespace,
                )
                result = {"fallback_switch": switch.to_dict()}
            except OptimisticLockConflict as exc:
                print(json.dumps({"error": "optimistic_lock_conflict", "detail": str(exc)}, ensure_ascii=False))
                return 2
        else:
            parser.error(f"Unknown command: {args.command}")
            return 2

        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    finally:
        runtime.close()


if __name__ == "__main__":
    sys.exit(main())
