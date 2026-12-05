"""Welford 在线均值方差标准化（防大偏移抵消与零方差除零）及 PSI/CSI 漂移检测引擎。"""

from __future__ import annotations

import json
import math
import time
import uuid
from typing import Any

from ad_feature_bridge.core.feature_store import FeatureStore
from ad_feature_bridge.drift_sentinel.contracts import (
    DriftReport,
    FeatureDriftMetric,
    StandardizedFeatureResult,
    WelfordFeatureStats,
)


class WelfordAccumulator:
    """单遍数值稳定 Welford 累加器，支持大偏移输入与 Chan 并行归并。"""

    def __init__(
        self,
        count: int = 0,
        mean: float = 0.0,
        m2: float = 0.0,
        min_val: float = math.inf,
        max_val: float = -math.inf,
    ) -> None:
        self.count = int(count)
        self.mean = float(mean)
        self.m2 = float(m2)
        self.min_val = float(min_val)
        self.max_val = float(max_val)

    def update(self, value: float) -> None:
        if not math.isfinite(value):
            return
        self.count += 1
        delta = value - self.mean
        self.mean += delta / self.count
        delta2 = value - self.mean
        self.m2 += delta * delta2
        if value < self.min_val:
            self.min_val = value
        if value > self.max_val:
            self.max_val = value

    def update_many(self, values: list[float]) -> None:
        for val in values:
            self.update(float(val))

    def merge(self, other: "WelfordAccumulator") -> "WelfordAccumulator":
        """Chan 数值稳定并行归并，合并两个分片的统计量。"""
        if other.count == 0:
            return WelfordAccumulator(self.count, self.mean, self.m2, self.min_val, self.max_val)
        if self.count == 0:
            return WelfordAccumulator(other.count, other.mean, other.m2, other.min_val, other.max_val)
        total = self.count + other.count
        delta = other.mean - self.mean
        combined_mean = self.mean + delta * (other.count / total)
        combined_m2 = self.m2 + other.m2 + (delta * delta) * (self.count * other.count / total)
        return WelfordAccumulator(
            count=total,
            mean=combined_mean,
            m2=combined_m2,
            min_val=min(self.min_val, other.min_val),
            max_val=max(self.max_val, other.max_val),
        )

    def variance(self, ddof: int = 1) -> float:
        if self.count <= ddof:
            return 0.0
        return max(0.0, self.m2 / (self.count - ddof))

    def std(self, ddof: int = 1) -> float:
        return math.sqrt(self.variance(ddof=ddof))

    def standardize(self, value: float, eps: float = 1e-12) -> tuple[float, bool]:
        """标准化单个特征值；若方差近似为零则返回 0.0 并标记零方差护栏。"""
        if not math.isfinite(value) or self.count == 0:
            return 0.0, True
        sd = self.std(ddof=1) if self.count > 1 else 0.0
        if sd <= eps:
            return 0.0, True
        return (value - self.mean) / sd, False


def _build_quantile_edges(baseline: list[float], num_bins: int = 5) -> list[float]:
    ordered = sorted(v for v in baseline if math.isfinite(v))
    if not ordered:
        return []
    if ordered[0] == ordered[-1]:
        return [ordered[0]]
    edges: list[float] = []
    for idx in range(1, num_bins):
        pos = idx * (len(ordered) - 1) / num_bins
        lo = int(math.floor(pos))
        hi = int(math.ceil(pos))
        frac = pos - lo
        val = ordered[lo] * (1.0 - frac) + ordered[hi] * frac
        if not edges or val > edges[-1]:
            edges.append(val)
    return edges


def _bucket_proportions(values: list[float], edges: list[float]) -> list[float]:
    num_buckets = len(edges) + 1
    counts = [0] * num_buckets
    valid_total = 0
    for val in values:
        if not math.isfinite(val):
            continue
        valid_total += 1
        placed = False
        for idx, edge in enumerate(edges):
            if val <= edge:
                counts[idx] += 1
                placed = True
                break
        if not placed:
            counts[-1] += 1
    if valid_total == 0:
        return [1.0 / num_buckets] * num_buckets
    return [c / valid_total for c in counts]


def compute_psi_and_csi(
    baseline: list[float],
    current: list[float],
    num_bins: int = 5,
    eps: float = 1e-6,
) -> tuple[float, float, bool]:
    """计算单特征 PSI 与 CSI（兼容常数特征与极端偏移）。"""
    clean_base = [float(v) for v in baseline if math.isfinite(v)]
    clean_curr = [float(v) for v in current if math.isfinite(v)]
    if not clean_base or not clean_curr:
        return 0.0, 0.0, True

    base_acc = WelfordAccumulator()
    base_acc.update_many(clean_base)
    curr_acc = WelfordAccumulator()
    curr_acc.update_many(clean_curr)

    base_sd = base_acc.std(ddof=1)
    curr_sd = curr_acc.std(ddof=1)
    # 常数基线特判：避免分箱退化引发除零，同时检测是否偏离原常量
    if base_sd <= 1e-12:
        max_dev = max(abs(v - base_acc.mean) for v in clean_curr)
        if max_dev <= 1e-12:
            return 0.0, 0.0, True
        shift_score = min(2.0, math.log1p(max_dev))
        return round(shift_score, 6), round(shift_score, 6), True

    edges = _build_quantile_edges(clean_base, num_bins=num_bins)
    base_props = _bucket_proportions(clean_base, edges)
    curr_props = _bucket_proportions(clean_curr, edges)

    psi = 0.0
    csi = 0.0
    for idx, (bp, cp) in enumerate(zip(base_props, curr_props)):
        p_b = max(bp, eps)
        p_c = max(cp, eps)
        term = (p_c - p_b) * math.log(p_c / p_b)
        psi += term
        # CSI 对尾部高分箱施加更高权重以凸显头部竞价漂移
        tail_weight = 1.0 + 0.15 * idx
        csi += abs(term) * tail_weight

    # 结合 Welford 均值偏移量避免所有样本落在单边极端箱时低估漂移
    z_shift = abs(curr_acc.mean - base_acc.mean) / max(base_sd, 1e-12)
    if curr_sd <= 1e-12 and z_shift > 3.0:
        csi = max(csi, min(2.5, 0.12 * z_shift))

    return round(max(0.0, psi), 6), round(max(0.0, csi), 6), False


class DriftSentinelEngine:
    """持久化 Welford 在线统计、执行零方差保护标准化并触发 PSI/CSI 漂移告警。"""

    def __init__(self, store: FeatureStore, policy: dict[str, Any]) -> None:
        self.store = store
        self.policy = policy

    def _load_accumulator(self, namespace: str, feature_name: str) -> WelfordAccumulator:
        row = self.store.query_one(
            "SELECT * FROM welford_stats WHERE namespace = ? AND feature_name = ?",
            (namespace, feature_name),
        )
        if row is None:
            return WelfordAccumulator()
        return WelfordAccumulator(
            count=int(row["sample_count"]),
            mean=float(row["mean_val"]),
            m2=float(row["m2_val"]),
            min_val=float(row["min_val"]),
            max_val=float(row["max_val"]),
        )

    def _save_accumulator(self, namespace: str, feature_name: str, acc: WelfordAccumulator) -> None:
        now = time.time()
        min_val = acc.min_val if math.isfinite(acc.min_val) else 0.0
        max_val = acc.max_val if math.isfinite(acc.max_val) else 0.0
        self.store.execute_write(
            """
            INSERT OR REPLACE INTO welford_stats (
                namespace, feature_name, sample_count, mean_val, m2_val, min_val, max_val, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (namespace, feature_name, acc.count, acc.mean, acc.m2, min_val, max_val, now),
        )

    def update_feature_stats(
        self,
        namespace: str,
        samples: list[dict[str, float]],
    ) -> dict[str, WelfordFeatureStats]:
        """用新一批观测样本在线更新 Welford 统计并持久化到 SQLite。"""
        by_feature: dict[str, list[float]] = {}
        for sample in samples:
            for key, raw_val in sample.items():
                try:
                    val = float(raw_val)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(val):
                    by_feature.setdefault(key, []).append(val)

        eps = float(self.policy.get("drift_thresholds", {}).get("zero_var_eps", 1e-12))
        output: dict[str, WelfordFeatureStats] = {}
        for feat_name, values in sorted(by_feature.items()):
            existing = self._load_accumulator(namespace, feat_name)
            chunk = WelfordAccumulator()
            chunk.update_many(values)
            merged = existing.merge(chunk)
            self._save_accumulator(namespace, feat_name, merged)
            var = merged.variance(ddof=1)
            sd = merged.std(ddof=1)
            output[feat_name] = WelfordFeatureStats(
                namespace=namespace,
                feature_name=feat_name,
                count=merged.count,
                mean=merged.mean,
                m2=merged.m2,
                variance=var,
                std=sd,
                min_val=merged.min_val if math.isfinite(merged.min_val) else 0.0,
                max_val=merged.max_val if math.isfinite(merged.max_val) else 0.0,
                is_constant=sd <= eps,
            )
        return output

    def get_feature_stats(self, namespace: str) -> dict[str, WelfordFeatureStats]:
        eps = float(self.policy.get("drift_thresholds", {}).get("zero_var_eps", 1e-12))
        rows = self.store.query_all(
            "SELECT * FROM welford_stats WHERE namespace = ? ORDER BY feature_name ASC",
            (namespace,),
        )
        stats: dict[str, WelfordFeatureStats] = {}
        for row in rows:
            acc = WelfordAccumulator(
                count=int(row["sample_count"]),
                mean=float(row["mean_val"]),
                m2=float(row["m2_val"]),
                min_val=float(row["min_val"]),
                max_val=float(row["max_val"]),
            )
            sd = acc.std(ddof=1)
            stats[str(row["feature_name"])] = WelfordFeatureStats(
                namespace=namespace,
                feature_name=str(row["feature_name"]),
                count=acc.count,
                mean=acc.mean,
                m2=acc.m2,
                variance=acc.variance(ddof=1),
                std=sd,
                min_val=acc.min_val,
                max_val=acc.max_val,
                is_constant=sd <= eps,
            )
        return stats

    def standardize_vector(
        self,
        namespace: str,
        features: dict[str, float],
    ) -> StandardizedFeatureResult:
        """基于持久化 Welford 统计执行零方差安全标准化，并计算 OOD 诊断所需 Z 范数。"""
        eps = float(self.policy.get("drift_thresholds", {}).get("zero_var_eps", 1e-12))
        z_scores: dict[str, float] = {}
        guarded: list[str] = []
        sq_sum = 0.0
        max_abs = 0.0

        for key, raw_val in sorted(features.items()):
            acc = self._load_accumulator(namespace, key)
            if acc.count == 0:
                continue
            z_val, was_guarded = acc.standardize(float(raw_val), eps=eps)
            z_scores[key] = round(z_val, 6)
            if was_guarded:
                guarded.append(key)
            sq_sum += z_val * z_val
            if abs(z_val) > max_abs:
                max_abs = abs(z_val)

        return StandardizedFeatureResult(
            namespace=namespace,
            z_scores=z_scores,
            zero_variance_guarded=guarded,
            l2_z_norm=round(math.sqrt(sq_sum), 6),
            max_abs_z=round(max_abs, 6),
        )

    def evaluate_drift(
        self,
        namespace: str,
        schema_version: str,
        baseline_samples: list[dict[str, float]],
        current_samples: list[dict[str, float]],
    ) -> DriftReport:
        """批量计算各特征 PSI/CSI，写入漂移告警表并判断是否触发降级熔断。"""
        thresholds = self.policy.get("drift_thresholds", {})
        psi_warn = float(thresholds.get("psi_warn", 0.12))
        psi_crit = float(thresholds.get("psi_critical", 0.25))
        csi_warn = float(thresholds.get("csi_warn", 0.15))
        csi_crit = float(thresholds.get("csi_critical", 0.30))

        feature_names = sorted({k for row in baseline_samples for k in row} & {k for row in current_samples for k in row})
        metrics: list[FeatureDriftMetric] = []
        alert_ids: list[str] = []
        max_psi = 0.0
        max_csi = 0.0
        now = time.time()

        for fname in feature_names:
            base_vals = [float(r[fname]) for r in baseline_samples if fname in r and r[fname] is not None]
            curr_vals = [float(r[fname]) for r in current_samples if fname in r and r[fname] is not None]
            psi, csi, const_guarded = compute_psi_and_csi(base_vals, curr_vals)

            base_acc = WelfordAccumulator()
            base_acc.update_many(base_vals)
            curr_acc = WelfordAccumulator()
            curr_acc.update_many(curr_vals)

            if psi >= psi_crit or csi >= csi_crit:
                severity = "CRITICAL"
            elif psi >= psi_warn or csi >= csi_warn:
                severity = "WARN"
            else:
                severity = "NORMAL"

            max_psi = max(max_psi, psi)
            max_csi = max(max_csi, csi)
            metric = FeatureDriftMetric(
                feature_name=fname,
                psi=psi,
                csi=csi,
                severity=severity,
                baseline_mean=round(base_acc.mean, 6),
                current_mean=round(curr_acc.mean, 6),
                baseline_std=round(base_acc.std(ddof=1), 6),
                current_std=round(curr_acc.std(ddof=1), 6),
                constant_guarded=const_guarded,
            )
            metrics.append(metric)

            if severity in {"WARN", "CRITICAL"}:
                alert_id = f"drift_{uuid.uuid4().hex[:12]}"
                alert_ids.append(alert_id)
                self.store.execute_write(
                    """
                    INSERT INTO drift_alerts (
                        alert_id, namespace, feature_name, psi_val, csi_val,
                        severity, schema_version, detail_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        alert_id,
                        namespace,
                        fname,
                        psi,
                        csi,
                        severity,
                        schema_version,
                        json.dumps(metric.to_dict(), ensure_ascii=False),
                        now,
                    ),
                )

        if any(m.severity == "CRITICAL" for m in metrics):
            overall = "CRITICAL"
        elif any(m.severity == "WARN" for m in metrics):
            overall = "WARN"
        else:
            overall = "NORMAL"

        trip_thresh = float(self.policy.get("fallback_thresholds", {}).get("psi_trip_threshold", psi_crit))
        should_trip = max_psi >= trip_thresh or overall == "CRITICAL"

        return DriftReport(
            namespace=namespace,
            schema_version=schema_version,
            max_psi=round(max_psi, 6),
            max_csi=round(max_csi, 6),
            overall_severity=overall,
            should_trip_fallback=should_trip,
            feature_metrics=metrics,
            alert_ids=alert_ids,
        )
