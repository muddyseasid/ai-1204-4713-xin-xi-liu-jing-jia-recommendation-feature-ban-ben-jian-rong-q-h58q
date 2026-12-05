"""SQLite WAL 持久化状态库，支撑跨模块特征版本与降级开关传播。"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_POLICY_PATH = PROJECT_ROOT / "configs" / "feature_policy.json"
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "ad_feature_bridge.sqlite3"


class OptimisticLockConflict(RuntimeError):
    """乐观锁版本冲突异常，用于拒绝陈旧提交覆盖最新状态。"""

    def __init__(self, entity: str, expected_version: int, actual_version: int | None) -> None:
        self.entity = entity
        self.expected_version = expected_version
        self.actual_version = actual_version
        super().__init__(
            f"Optimistic lock conflict on {entity}: expected lock_version={expected_version}, "
            f"actual={actual_version}"
        )


def compute_canonical_digest(payload: Any) -> str:
    """对任意可 JSON 序列化对象生成稳定 SHA-256 摘要（前 16 位十六进制）。"""
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def load_policy(policy_path: str | Path | None = None) -> dict[str, Any]:
    """加载特征策略与阈值配置 JSON。"""
    resolved = Path(policy_path or os.environ.get("AFB_POLICY_PATH") or DEFAULT_POLICY_PATH)
    with resolved.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    data["_config_digest"] = compute_canonical_digest(data)
    return data


SCHEMA_DDL = """
CREATE TABLE IF NOT EXISTS schema_versions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    namespace TEXT NOT NULL,
    version TEXT NOT NULL,
    effective_from INTEGER NOT NULL,
    effective_to INTEGER,
    status TEXT NOT NULL,
    required_fields_json TEXT NOT NULL,
    optional_fields_json TEXT NOT NULL,
    defaults_json TEXT NOT NULL,
    field_mappings_json TEXT NOT NULL,
    schema_digest TEXT NOT NULL,
    lock_version INTEGER NOT NULL DEFAULT 1,
    conflict_reason TEXT DEFAULT '',
    updated_at REAL NOT NULL,
    UNIQUE(namespace, version)
);

CREATE TABLE IF NOT EXISTS ad_events (
    event_id TEXT PRIMARY KEY,
    ad_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    category TEXT NOT NULL,
    event_type TEXT NOT NULL,
    event_ts INTEGER NOT NULL,
    bid_yuan REAL NOT NULL,
    ingest_ts REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_ad_events_ad_ts ON ad_events(ad_id, event_ts);
CREATE INDEX IF NOT EXISTS idx_ad_events_cat_ts ON ad_events(category, event_ts);

CREATE TABLE IF NOT EXISTS feature_transform_cache (
    cache_key TEXT PRIMARY KEY,
    entity_key TEXT NOT NULL,
    namespace TEXT NOT NULL,
    source_version TEXT NOT NULL,
    target_version TEXT NOT NULL,
    schema_digest TEXT NOT NULL,
    config_digest TEXT NOT NULL,
    vector_json TEXT NOT NULL,
    missing_fields_json TEXT NOT NULL,
    missing_ratio REAL NOT NULL,
    status TEXT NOT NULL DEFAULT 'VALID',
    created_at REAL NOT NULL,
    invalidated_at REAL
);

CREATE INDEX IF NOT EXISTS idx_cache_entity ON feature_transform_cache(entity_key, namespace);

CREATE TABLE IF NOT EXISTS welford_stats (
    namespace TEXT NOT NULL,
    feature_name TEXT NOT NULL,
    sample_count INTEGER NOT NULL,
    mean_val REAL NOT NULL,
    m2_val REAL NOT NULL,
    min_val REAL NOT NULL,
    max_val REAL NOT NULL,
    updated_at REAL NOT NULL,
    PRIMARY KEY (namespace, feature_name)
);

CREATE TABLE IF NOT EXISTS drift_alerts (
    alert_id TEXT PRIMARY KEY,
    namespace TEXT NOT NULL,
    feature_name TEXT NOT NULL,
    psi_val REAL NOT NULL,
    csi_val REAL NOT NULL,
    severity TEXT NOT NULL,
    schema_version TEXT NOT NULL,
    detail_json TEXT NOT NULL,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS fallback_switches (
    namespace TEXT PRIMARY KEY,
    active_tier TEXT NOT NULL,
    tripped_by TEXT NOT NULL,
    reason TEXT NOT NULL,
    psi_snapshot REAL NOT NULL DEFAULT 0.0,
    missing_ratio_snapshot REAL NOT NULL DEFAULT 0.0,
    lock_version INTEGER NOT NULL DEFAULT 1,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS calibration_state (
    namespace TEXT PRIMARY KEY,
    temperature REAL NOT NULL,
    pre_ece REAL NOT NULL,
    post_ece REAL NOT NULL,
    sample_count INTEGER NOT NULL,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS decision_receipts (
    receipt_id TEXT PRIMARY KEY,
    request_id TEXT NOT NULL,
    namespace TEXT NOT NULL,
    source_version TEXT NOT NULL,
    target_version TEXT NOT NULL,
    schema_digest TEXT NOT NULL,
    config_digest TEXT NOT NULL,
    active_tier TEXT NOT NULL,
    fallback_lock_version INTEGER NOT NULL,
    ood_rejected INTEGER NOT NULL,
    raw_logit REAL NOT NULL,
    calibrated_prob REAL NOT NULL,
    bid_ecpm REAL NOT NULL,
    digest_hash TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS auction_receipts (
    receipt_id TEXT PRIMARY KEY,
    request_id TEXT NOT NULL UNIQUE,
    namespace TEXT NOT NULL,
    digest_hash TEXT NOT NULL,
    total_candidates INTEGER NOT NULL,
    total_eligible INTEGER NOT NULL,
    total_rejected INTEGER NOT NULL,
    payload_json TEXT NOT NULL,
    created_at REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_auction_receipts_ns ON auction_receipts(namespace, created_at);
"""


class FeatureStore:
    """基于 SQLite WAL 的线程安全特征治理状态存储。"""

    def __init__(self, db_path: str | Path | None = None) -> None:
        raw_path = db_path or os.environ.get("AFB_DB_PATH") or DEFAULT_DB_PATH
        self.db_path = Path(raw_path)
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._conn.executescript(SCHEMA_DDL)
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            try:
                yield self._conn
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

    def query_all(self, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
            return [dict(row) for row in rows]

    def query_one(self, sql: str, params: tuple[Any, ...] = ()) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(sql, params).fetchone()
            return dict(row) if row is not None else None

    def execute_write(self, sql: str, params: tuple[Any, ...] = ()) -> int:
        with self.transaction() as conn:
            cursor = conn.execute(sql, params)
            return cursor.rowcount

    def executemany_write(self, sql: str, rows: list[tuple[Any, ...]]) -> int:
        with self.transaction() as conn:
            cursor = conn.executemany(sql, rows)
            return cursor.rowcount

    def ensure_fallback_switch(self, namespace: str) -> dict[str, Any]:
        """确保指定命名空间存在初始降级开关记录。"""
        now = time.time()
        with self.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM fallback_switches WHERE namespace = ?",
                (namespace,),
            ).fetchone()
            if row is None:
                conn.execute(
                    """
                    INSERT INTO fallback_switches (
                        namespace, active_tier, tripped_by, reason,
                        psi_snapshot, missing_ratio_snapshot, lock_version, updated_at
                    ) VALUES (?, 'FULL_FEATURES', 'system_init', 'initial_healthy', 0.0, 0.0, 1, ?)
                    """,
                    (namespace, now),
                )
                row = conn.execute(
                    "SELECT * FROM fallback_switches WHERE namespace = ?",
                    (namespace,),
                ).fetchone()
            return dict(row)

    def compare_and_swap_fallback(
        self,
        namespace: str,
        expected_lock_version: int,
        active_tier: str,
        tripped_by: str,
        reason: str,
        psi_snapshot: float = 0.0,
        missing_ratio_snapshot: float = 0.0,
    ) -> dict[str, Any]:
        """使用乐观锁原子推进降级熔断开关状态，拒绝陈旧版本覆盖。"""
        now = time.time()
        with self.transaction() as conn:
            cursor = conn.execute(
                """
                UPDATE fallback_switches
                SET active_tier = ?,
                    tripped_by = ?,
                    reason = ?,
                    psi_snapshot = ?,
                    missing_ratio_snapshot = ?,
                    lock_version = lock_version + 1,
                    updated_at = ?
                WHERE namespace = ? AND lock_version = ?
                """,
                (
                    active_tier,
                    tripped_by,
                    reason,
                    float(psi_snapshot),
                    float(missing_ratio_snapshot),
                    now,
                    namespace,
                    int(expected_lock_version),
                ),
            )
            if cursor.rowcount == 0:
                current = conn.execute(
                    "SELECT lock_version FROM fallback_switches WHERE namespace = ?",
                    (namespace,),
                ).fetchone()
                actual = int(current["lock_version"]) if current is not None else None
                raise OptimisticLockConflict(
                    entity=f"fallback_switch:{namespace}",
                    expected_version=expected_lock_version,
                    actual_version=actual,
                )
            updated = conn.execute(
                "SELECT * FROM fallback_switches WHERE namespace = ?",
                (namespace,),
            ).fetchone()
            return dict(updated)

    def invalidate_transform_cache(self, namespace: str, keep_schema_digest: str | None = None) -> int:
        """作废陈旧特征转换缓存，确保 Schema 推进后下游强制重算。"""
        now = time.time()
        with self.transaction() as conn:
            if keep_schema_digest is None:
                cursor = conn.execute(
                    """
                    UPDATE feature_transform_cache
                    SET status = 'INVALIDATED', invalidated_at = ?
                    WHERE namespace = ? AND status = 'VALID'
                    """,
                    (now, namespace),
                )
            else:
                cursor = conn.execute(
                    """
                    UPDATE feature_transform_cache
                    SET status = 'INVALIDATED', invalidated_at = ?
                    WHERE namespace = ? AND status = 'VALID' AND schema_digest != ?
                    """,
                    (now, namespace, keep_schema_digest),
                )
            return cursor.rowcount

    def get_journal_mode(self) -> str:
        with self._lock:
            row = self._conn.execute("PRAGMA journal_mode;").fetchone()
            return str(row[0]).lower() if row else "unknown"
