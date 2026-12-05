"""纯标准库 ThreadingHTTPServer 诊断与竞价特征治理 API 服务。"""

from __future__ import annotations

import argparse
import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from ad_feature_bridge.cli import BridgeRuntime
from ad_feature_bridge.core.feature_store import (
    DEFAULT_POLICY_PATH,
    OptimisticLockConflict,
)
from ad_feature_bridge.schema_registry.service import SchemaWindowConflictError

ROUTE_CATALOG: list[dict[str, str]] = [
    {"method": "GET", "path": "/healthz", "summary": "服务与 SQLite WAL 状态探活"},
    {"method": "GET", "path": "/routes", "summary": "列出全部可用 HTTP API 路由"},
    {"method": "GET", "path": "/api/schemas", "summary": "查询命名空间下的特征 Schema 版本清单"},
    {"method": "POST", "path": "/api/schemas", "summary": "注册新特征 Schema 并检测生效窗重叠"},
    {"method": "POST", "path": "/api/schemas/promote", "summary": "基于乐观锁推进现役 Schema 版本并作废旧缓存"},
    {"method": "POST", "path": "/api/events", "summary": "写入历史广告曝光/点击/转化事件"},
    {"method": "POST", "path": "/api/evaluate", "summary": "实时竞价请求跨版本适配、降级与校准评分"},
    {"method": "POST", "path": "/api/auction/clear", "summary": "同请求同位置候选联合过底价清出并签发幂等回执"},
    {"method": "GET", "path": "/api/auction/receipt", "summary": "按请求号查询唯一清出回执（重试回放同一回执）"},
    {"method": "POST", "path": "/api/drift/check", "summary": "计算 PSI/CSI 分布漂移并可选联动熔断开关"},
    {"method": "GET", "path": "/api/fallback/switch", "summary": "读取当前命名空间持久化降级熔断开关"},
    {"method": "POST", "path": "/api/fallback/toggle", "summary": "基于乐观锁切换全局降级档位"},
    {"method": "GET", "path": "/api/receipts", "summary": "查询持久化降级兜底决策单列表"},
    {"method": "GET", "path": "/api/ledger/summary", "summary": "汇总决策单降级分布与最新血缘摘要"},
]


def dispatch_request(
    runtime: BridgeRuntime,
    method: str,
    raw_path: str,
    body: dict[str, Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    """无网络依赖的请求分发器，供 HTTP Handler 与单元测试复用。"""
    parsed = urlparse(raw_path)
    path = parsed.path.rstrip("/") or "/"
    query = parse_qs(parsed.query)
    verb = method.upper()
    payload = body or {}

    try:
        if verb == "GET" and path == "/healthz":
            return HTTPStatus.OK, {
                "status": "ok",
                "namespace": runtime.namespace,
                "journal_mode": runtime.store.get_journal_mode(),
                "fallback_switch": runtime.fallback.get_switch_state(runtime.namespace).to_dict(),
            }

        if verb == "GET" and path == "/routes":
            return HTTPStatus.OK, {"routes": ROUTE_CATALOG}

        if verb == "GET" and path == "/api/schemas":
            ns = query.get("namespace", [runtime.namespace])[0]
            specs = [s.to_dict() for s in runtime.registry.list_schemas(ns)]
            return HTTPStatus.OK, {"namespace": ns, "schemas": specs}

        if verb == "POST" and path == "/api/schemas":
            mark_conflict = bool(payload.get("mark_conflict_on_overlap", True))
            schema_body = payload.get("schema", payload)
            spec, report = runtime.registry.register_schema(
                schema_body,
                mark_conflict_on_overlap=mark_conflict,
            )
            status = HTTPStatus.CONFLICT if report.has_conflict and spec.status == "CONFLICT_OVERLAP" else HTTPStatus.CREATED
            return int(status), {"schema": spec.to_dict(), "conflict_report": report.to_dict()}

        if verb == "POST" and path == "/api/schemas/promote":
            ns = str(payload.get("namespace", runtime.namespace))
            result = runtime.registry.promote_version(
                namespace=ns,
                target_version=str(payload["target_version"]),
                expected_lock_version=int(payload["expected_lock_version"]),
                cutoff_ts=int(payload["cutoff_ts"]) if payload.get("cutoff_ts") is not None else None,
            )
            return HTTPStatus.OK, {"promotion": result.to_dict()}

        if verb == "POST" and path == "/api/events":
            events = payload.get("events", [])
            ingested = runtime.pit.ingest_events(events)
            return HTTPStatus.OK, {"ingested": ingested}

        if verb == "POST" and path == "/api/evaluate":
            target_version = payload.get("target_version")
            req_body = payload.get("request", payload)
            result = runtime.evaluate_request(req_body, target_version=target_version)
            return HTTPStatus.OK, result

        if verb == "POST" and path == "/api/auction/clear":
            auction_body = payload.get("auction", payload)
            result = runtime.clear_auction(auction_body)
            # 重试回放同样返回 200，由回执内 replay=true 区分首签与回放
            return HTTPStatus.OK, result

        if verb == "GET" and path == "/api/auction/receipt":
            request_id = query.get("request_id", [None])[0]
            if not request_id:
                return HTTPStatus.BAD_REQUEST, {"error": "invalid_request", "detail": "request_id is required"}
            receipt = runtime.auction.get_receipt(request_id)
            if receipt is None:
                return HTTPStatus.NOT_FOUND, {"error": "not_found", "request_id": request_id}
            return HTTPStatus.OK, {"request_id": request_id, "auction_receipt": receipt}

        if verb == "POST" and path == "/api/drift/check":
            ns = str(payload.get("namespace", runtime.namespace))
            schema_ver = str(payload.get("schema_version", "v2"))
            report = runtime.drift.evaluate_drift(
                baseline_samples=payload["baseline_samples"],
                current_samples=payload["current_samples"],
                schema_version=schema_ver,
                namespace=ns,
            )
            resp: dict[str, Any] = {"drift_report": report.to_dict()}
            if payload.get("apply_fallback", False):
                switch = runtime.fallback.apply_drift_report(report, actor="api_drift_check")
                resp["fallback_switch"] = switch.to_dict()
            return HTTPStatus.OK, resp

        if verb == "GET" and path == "/api/fallback/switch":
            ns = query.get("namespace", [runtime.namespace])[0]
            switch = runtime.fallback.get_switch_state(ns)
            return HTTPStatus.OK, {"fallback_switch": switch.to_dict()}

        if verb == "POST" and path == "/api/fallback/toggle":
            ns = str(payload.get("namespace", runtime.namespace))
            switch = runtime.fallback.toggle_switch(
                target_tier=str(payload["target_tier"]),
                expected_lock_version=int(payload["expected_lock_version"]),
                tripped_by=str(payload.get("tripped_by", "api_operator")),
                reason=str(payload.get("reason", "api_toggle")),
                namespace=ns,
            )
            return HTTPStatus.OK, {"fallback_switch": switch.to_dict()}

        if verb == "GET" and path == "/api/receipts":
            ns = query.get("namespace", [runtime.namespace])[0]
            limit = int(query.get("limit", ["50"])[0])
            receipts = runtime.digest.list_receipts(namespace=ns, limit=limit)
            return HTTPStatus.OK, {"namespace": ns, "receipts": receipts}

        if verb == "GET" and path == "/api/ledger/summary":
            ns = query.get("namespace", [runtime.namespace])[0]
            return HTTPStatus.OK, {"summary": runtime.digest.summarize_ledger(ns)}

        return HTTPStatus.NOT_FOUND, {"error": "not_found", "path": path, "method": verb}

    except OptimisticLockConflict as exc:
        return HTTPStatus.CONFLICT, {"error": "optimistic_lock_conflict", "detail": str(exc)}
    except SchemaWindowConflictError as exc:
        return HTTPStatus.CONFLICT, {
            "error": "schema_window_conflict",
            "detail": str(exc),
            "conflict_report": exc.report.to_dict(),
        }
    except (KeyError, ValueError, TypeError) as exc:
        return HTTPStatus.BAD_REQUEST, {"error": "invalid_request", "detail": str(exc)}


def create_server(
    host: str,
    port: int,
    runtime: BridgeRuntime,
) -> ThreadingHTTPServer:
    """构建绑定指定 BridgeRuntime 的多线程标准库 HTTP 服务实例。"""

    class BridgeHTTPRequestHandler(BaseHTTPRequestHandler):
        def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            status_code, data = dispatch_request(runtime, "GET", self.path, None)
            self._send_json(status_code, data)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                parsed_body = json.loads(raw_body.decode("utf-8")) if raw_body.strip() else {}
            except json.JSONDecodeError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_json", "detail": str(exc)})
                return
            status_code, data = dispatch_request(runtime, "POST", self.path, parsed_body)
            self._send_json(status_code, data)

        def log_message(self, fmt: str, *args: Any) -> None:
            return

    return ThreadingHTTPServer((host, port), BridgeHTTPRequestHandler)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="信息流竞价特征兼容与降级兜底 HTTP 服务")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--db-path", default=None)
    parser.add_argument("--policy-path", default=str(DEFAULT_POLICY_PATH))
    parser.add_argument("--no-bootstrap", action="store_true")
    args = parser.parse_args(argv)

    runtime = BridgeRuntime(db_path=args.db_path, policy_path=args.policy_path)
    if not args.no_bootstrap:
        runtime.bootstrap_baseline()
    httpd = create_server(args.host, args.port, runtime)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        runtime.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
