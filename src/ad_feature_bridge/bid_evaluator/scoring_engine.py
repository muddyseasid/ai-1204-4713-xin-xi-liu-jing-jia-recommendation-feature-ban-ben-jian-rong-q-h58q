"""极端 Logits 稳定预估、温度缩放概率校准、OOD 拒识与批推理不变性引擎。"""

from __future__ import annotations

import hashlib
import math
import time
from typing import Any

from ad_feature_bridge.bid_evaluator.contracts import (
    BidEvaluationInput,
    BidEvaluationResult,
    CalibrationFitResult,
)
from ad_feature_bridge.core.feature_store import FeatureStore


def stable_sigmoid(logit: float) -> float:
    """分段数值稳定 Logistic 函数，极端 Logits ±300..±1000 绝不溢出或产生 NaN/Inf。"""
    if not math.isfinite(logit):
        return 1.0 if logit > 0 else 0.0
    if logit >= 0.0:
        z = math.exp(-logit) if logit < 700.0 else 0.0
        return 1.0 / (1.0 + z)
    z = math.exp(logit) if logit > -700.0 else 0.0
    return z / (1.0 + z)


def stable_logsumexp(logits: list[float]) -> float:
    """最大值平移 LogSumExp，避免大数值指数溢出或全负大数值下溢成 -inf。"""
    if not logits:
        raise ValueError("logits must be non-empty")
    max_val = max(logits)
    if not math.isfinite(max_val):
        return max_val
    acc = 0.0
    for x in logits:
        diff = x - max_val
        acc += math.exp(diff) if diff > -745.0 else 0.0
    return max_val + math.log(max(acc, 1e-300))


def stable_softmax(logits: list[float]) -> list[float]:
    """基于最大值平移的稳定 Softmax，保证输出有限、非负且和为 1。"""
    if not logits:
        return []
    lse = stable_logsumexp(logits)
    probs = [math.exp(x - lse) if (x - lse) > -745.0 else 0.0 for x in logits]
    total = sum(probs)
    if total <= 0.0 or not math.isfinite(total):
        uniform = 1.0 / len(logits)
        return [uniform] * len(logits)
    return [p / total for p in probs]


def stable_binary_nll(logits: list[float], labels: list[int], temperature: float) -> float:
    """数值稳定的二分类负对数似然（使用 softplus: max(z, 0) + log1p(exp(-|z|))）。"""
    if not logits or len(logits) != len(labels):
        raise ValueError("logits and labels must have equal non-empty lengths")
    inv_t = 1.0 / max(temperature, 1e-6)
    total = 0.0
    for logit, label in zip(logits, labels):
        z = logit * inv_t
        abs_z = abs(z)
        softplus = (z if z > 0.0 else 0.0) + (math.log1p(math.exp(-abs_z)) if abs_z < 700.0 else 0.0)
        total += softplus - float(label) * z
    return total / len(logits)


def compute_ece(probs: list[float], labels: list[int], num_bins: int = 10) -> float:
    """计算预期校准误差 Expected Calibration Error (ECE)。"""
    if not probs or len(probs) != len(labels):
        raise ValueError("probs and labels must have equal non-empty lengths")
    n = len(probs)
    bin_sums_p = [0.0] * num_bins
    bin_sums_y = [0.0] * num_bins
    bin_counts = [0] * num_bins

    for p, y in zip(probs, labels):
        clipped = max(0.0, min(1.0, float(p)))
        idx = min(num_bins - 1, int(clipped * num_bins))
        bin_sums_p[idx] += clipped
        bin_sums_y[idx] += float(y)
        bin_counts[idx] += 1

    ece = 0.0
    for idx in range(num_bins):
        cnt = bin_counts[idx]
        if cnt == 0:
            continue
        avg_conf = bin_sums_p[idx] / cnt
        avg_acc = bin_sums_y[idx] / cnt
        ece += (cnt / n) * abs(avg_conf - avg_acc)
    return round(ece, 8)


def fit_temperature_scalar(
    logits: list[float],
    labels: list[int],
    min_temp: float = 0.25,
    max_temp: float = 8.0,
    num_bins: int = 10,
) -> tuple[float, float, float, float, float]:
    """两阶段（粗网格 + 黄金分割）优化温度标量 T 以最小化 NLL 并降低 ECE。"""
    pre_probs = [stable_sigmoid(z) for z in logits]
    pre_ece = compute_ece(pre_probs, labels, num_bins=num_bins)
    pre_nll = stable_binary_nll(logits, labels, temperature=1.0)

    # 粗粒度对数空间扫描定位最优区间，避免陷入局部平台
    grid_steps = 40
    log_lo = math.log(min_temp)
    log_hi = math.log(max_temp)
    candidates = [
        math.exp(log_lo + (log_hi - log_lo) * i / grid_steps)
        for i in range(grid_steps + 1)
    ]
    best_idx = min(range(len(candidates)), key=lambda i: stable_binary_nll(logits, labels, candidates[i]))
    left = candidates[max(0, best_idx - 1)]
    right = candidates[min(len(candidates) - 1, best_idx + 1)]

    # 黄金分割精修
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    c = right - phi * (right - left)
    d = left + phi * (right - left)
    fc = stable_binary_nll(logits, labels, c)
    fd = stable_binary_nll(logits, labels, d)
    for _ in range(32):
        if fc < fd:
            right = d
            d = c
            fd = fc
            c = right - phi * (right - left)
            fc = stable_binary_nll(logits, labels, c)
        else:
            left = c
            c = d
            fc = fd
            d = left + phi * (right - left)
            fd = stable_binary_nll(logits, labels, d)

    best_t = round((left + right) / 2.0, 6)
    post_probs = [stable_sigmoid(z / best_t) for z in logits]
    post_ece = compute_ece(post_probs, labels, num_bins=num_bins)
    post_nll = stable_binary_nll(logits, labels, temperature=best_t)
    return best_t, pre_ece, post_ece, round(pre_nll, 8), round(post_nll, 8)


def compute_hist_tag_affinity(hist_tags: list[str], category: str) -> float:
    """对可变长行为标签序列执行严格按自身有效长度归一化的亲和度归约（保证批推理不变性）。"""
    valid_tags = [tag.strip().lower() for tag in hist_tags if tag and tag.strip()]
    if not valid_tags:
        return 0.0
    scores: list[float] = []
    logits: list[float] = []
    cat_key = category.strip().lower()
    for tag in valid_tags:
        digest = hashlib.sha256(f"{cat_key}:{tag}".encode("utf-8")).digest()
        val = int.from_bytes(digest[:4], "big") / 0xFFFFFFFF
        # 映射到 [-0.5, 1.0] 亲和分并计算独立注意力权重
        affinity = val * 1.5 - 0.5
        scores.append(affinity)
        logits.append(affinity * 2.0)
    weights = stable_softmax(logits)
    weighted = sum(w * s for w, s in zip(weights, scores))
    return round(weighted, 8)


class BidEvaluatorEngine:
    """执行数值稳定竞价评分、温度缩放校准、OOD 显式拒识与批不变性推理。"""

    def __init__(self, store: FeatureStore, policy: dict[str, Any]) -> None:
        self.store = store
        self.policy = policy

    def get_temperature(self, namespace: str) -> float:
        row = self.store.query_one(
            "SELECT temperature FROM calibration_state WHERE namespace = ?",
            (namespace,),
        )
        if row is not None:
            return float(row["temperature"])
        return float(self.policy.get("calibration", {}).get("default_temperature", 1.65))

    def fit_and_save_calibration(
        self,
        namespace: str,
        raw_logits: list[float],
        labels: list[int],
    ) -> CalibrationFitResult:
        cal_cfg = self.policy.get("calibration", {})
        min_t = float(cal_cfg.get("min_temperature", 0.25))
        max_t = float(cal_cfg.get("max_temperature", 8.0))
        bins = int(cal_cfg.get("ece_bins", 10))
        best_t, pre_ece, post_ece, pre_nll, post_nll = fit_temperature_scalar(
            logits=raw_logits,
            labels=labels,
            min_temp=min_t,
            max_temp=max_t,
            num_bins=bins,
        )
        now = time.time()
        self.store.execute_write(
            """
            INSERT OR REPLACE INTO calibration_state (
                namespace, temperature, pre_ece, post_ece, sample_count, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (namespace, best_t, pre_ece, post_ece, len(raw_logits), now),
        )
        return CalibrationFitResult(
            namespace=namespace,
            temperature=best_t,
            pre_ece=pre_ece,
            post_ece=post_ece,
            pre_nll=pre_nll,
            post_nll=post_nll,
            sample_count=len(raw_logits),
        )

    def _compute_raw_logit(self, item: BidEvaluationInput, tag_affinity: float) -> float:
        if item.raw_logit_override is not None:
            return float(item.raw_logit_override)
        weights = self.policy.get("model_weights", {})
        if item.selected_tier == "STATIC_CATEGORY_PRIOR":
            p = max(1e-6, min(1.0 - 1e-6, item.static_prior_ctr))
            return math.log(p / (1.0 - p))
        logit = float(weights.get("bias", -2.45))
        for feat_key, weight in sorted(weights.items()):
            if feat_key in {"bias", "hist_tag_affinity"}:
                continue
            if feat_key in item.active_features:
                logit += float(weight) * float(item.active_features[feat_key])
        if item.selected_tier == "FULL_FEATURES":
            logit += float(weights.get("hist_tag_affinity", 0.95)) * tag_affinity
        return logit

    def evaluate_single(
        self,
        item: BidEvaluationInput,
        temperature_override: float | None = None,
    ) -> BidEvaluationResult:
        """独立评估单条竞价请求（严格不依赖批内其他样本，保证批推理不变性）。"""
        tag_affinity = compute_hist_tag_affinity(item.hist_tags, item.category)
        raw_logit = self._compute_raw_logit(item, tag_affinity)
        temperature = (
            float(temperature_override)
            if temperature_override is not None
            else self.get_temperature(item.namespace)
        )
        uncalibrated = stable_sigmoid(raw_logit)
        calibrated = stable_sigmoid(raw_logit / max(temperature, 1e-6))

        fb_cfg = self.policy.get("fallback_thresholds", {})
        z_norm_thresh = float(fb_cfg.get("ood_z_norm_threshold", 8.0))
        max_abs_z_thresh = float(fb_cfg.get("ood_max_abs_z_threshold", 6.0))
        max_logit_thresh = float(fb_cfg.get("ood_max_logit_threshold", 18.0))

        ood_reasons: list[str] = []
        if item.l2_z_norm >= z_norm_thresh:
            ood_reasons.append(f"l2_z_norm={item.l2_z_norm:.2f}>={z_norm_thresh:.2f}")
        if item.max_abs_z >= max_abs_z_thresh:
            ood_reasons.append(f"max_abs_z={item.max_abs_z:.2f}>={max_abs_z_thresh:.2f}")
        if abs(raw_logit) >= max_logit_thresh:
            ood_reasons.append(f"abs_raw_logit={abs(raw_logit):.2f}>={max_logit_thresh:.2f}")

        ood_rejected = len(ood_reasons) > 0
        if ood_rejected:
            effective_prob = max(0.0, min(1.0, item.static_prior_ctr))
            decision_action = "REJECT_OOD_FALLBACK"
            bid_ecpm = round(item.static_prior_ecpm * 0.85, 4)
        elif item.selected_tier == "STATIC_CATEGORY_PRIOR":
            effective_prob = max(0.0, min(1.0, item.static_prior_ctr))
            decision_action = "SERVE_STATIC_PRIOR"
            bid_ecpm = round(item.static_prior_ecpm, 4)
        else:
            effective_prob = calibrated
            decision_action = (
                "SERVE_LIGHT_CALIBRATED"
                if item.selected_tier == "LIGHT_FEATURES"
                else "SERVE_CALIBRATED"
            )
            bid_floor = float(item.active_features.get("bid_floor_yuan", 1.25))
            bid_ecpm = round(effective_prob * max(bid_floor, 0.2) * 1000.0, 4)

        # 计算三个典型广告位档位的数值稳定 Softmax 分配权重
        slot_logits = [raw_logit / max(temperature, 1e-6), raw_logit * 0.5 - 0.8, -1.2]
        slot_weights = [round(w, 8) for w in stable_softmax(slot_logits)]

        return BidEvaluationResult(
            request_id=item.request_id,
            ad_id=item.ad_id,
            category=item.category,
            selected_tier=item.selected_tier,
            raw_logit=round(raw_logit, 8),
            uncalibrated_prob=round(uncalibrated, 8),
            temperature=round(temperature, 6),
            calibrated_prob=round(calibrated, 8),
            effective_prob=round(effective_prob, 8),
            bid_ecpm=bid_ecpm,
            hist_tag_affinity=tag_affinity,
            ood_rejected=ood_rejected,
            ood_reasons=ood_reasons,
            decision_action=decision_action,
            slot_softmax_weights=slot_weights,
        )

    def evaluate_batch(
        self,
        items: list[BidEvaluationInput],
        temperature_override: float | None = None,
    ) -> list[BidEvaluationResult]:
        """批量混长短特征推理：对每条样本严格独立归约，输出与逐条推理逐项一致。"""
        # 预先读取一次温度确保整批共享同一只读标量，但样本间零跨行统计耦合
        resolved_temp = (
            float(temperature_override)
            if temperature_override is not None
            else (self.get_temperature(items[0].namespace) if items else 1.65)
        )
        return [self.evaluate_single(item, temperature_override=resolved_temp) for item in items]
