"""特征版本血缘摘要、降级决策单签发与训练-在线一致性核验台账引擎。"""

from __future__ import annotations

import json
import math
import time
import uuid
from typing import Any

from ad_feature_bridge.bid_evaluator.contracts import BidEvaluationResult
from ad_feature_bridge.compat_adapter.contracts import AdaptedFeatureVector
from ad_feature_bridge.core.feature_store import FeatureStore, compute_canonical_digest
from ad_feature_bridge.fallback_blender.contracts import BlendedFeaturePlan
from ad_feature_bridge.feature_digest.contracts import (
    ConsistencyAuditReport,
    FallbackDecisionReceipt,
    FeatureDiffItem,
    FeatureLineageSummary,
)
from ad_feature_bridge.pit_assembler.contracts import PitFeatureBundle


def compute_receipt_digest(
    request_id: str,
    lineage: FeatureLineageSummary,
    plan: BlendedFeaturePlan,
    evaluation: BidEvaluationResult,
) -> str:
    """为单条降级兜底决策单生成防篡改规范摘要。"""
    body = {
        "request_id": request_id,
        "namespace": lineage.namespace,
        "source_version": lineage.source_version,
        "target_version": lineage.target_version,
        "schema_digest": lineage.schema_digest,
        "config_digest": lineage.config_digest,
        "pit_lineage_signature": lineage.pit_lineage_signature,
        "fallback_lock_version": lineage.fallback_lock_version,
        "selected_tier": plan.selected_tier,
        "ood_rejected": evaluation.ood_rejected,
        "decision_action": evaluation.decision_action,
        "calibrated_prob": round(evaluation.calibrated_prob, 8),
        "effective_prob": round(evaluation.effective_prob, 8),
        "bid_ecpm": round(evaluation.bid_ecpm, 4),
    }
    return compute_canonical_digest(body)


class FeatureDigestEngine:
    """签发持久化决策单、汇总降级台账并核验训练-在线特征一致性。"""

    def __init__(self, store: FeatureStore) -> None:
        self.store = store

    def issue_receipt(
        self,
        adapted: AdaptedFeatureVector,
        pit_bundle: PitFeatureBundle,
        plan: BlendedFeaturePlan,
        evaluation: BidEvaluationResult,
    ) -> FallbackDecisionReceipt:
        """生成并落库单次竞价请求的降级兜底决策单。"""
        lineage = FeatureLineageSummary(
            namespace=adapted.namespace,
            source_version=adapted.source_version,
            target_version=adapted.target_version,
            schema_digest=adapted.schema_digest,
            config_digest=adapted.config_digest,
            pit_lineage_signature=pit_bundle.lineage_signature,
            blocked_future_events=pit_bundle.blocked_future_count,
            cache_status=adapted.cache_status,
            invalidated_stale_entries=adapted.invalidated_stale_entries,
            fallback_lock_version=plan.fallback_lock_version,
        )
        digest_hash = compute_receipt_digest(adapted.request_id, lineage, plan, evaluation)
        receipt_id = f"rcpt_{uuid.uuid4().hex[:12]}"
        now = time.time()

        receipt = FallbackDecisionReceipt(
            receipt_id=receipt_id,
            request_id=adapted.request_id,
            ad_id=adapted.ad_id,
            category=adapted.category,
            lineage=lineage,
            selected_tier=plan.selected_tier,
            degraded=plan.degraded or evaluation.ood_rejected,
            trigger_reasons=list(plan.trigger_reasons),
            missing_fields=list(adapted.missing_fields),
            missing_ratio=adapted.missing_ratio,
            ood_rejected=evaluation.ood_rejected,
            ood_reasons=list(evaluation.ood_reasons),
            decision_action=evaluation.decision_action,
            raw_logit=evaluation.raw_logit,
            calibrated_prob=evaluation.calibrated_prob,
            effective_prob=evaluation.effective_prob,
            bid_ecpm=evaluation.bid_ecpm,
            digest_hash=digest_hash,
            created_at=now,
        )

        self.store.execute_write(
            """
            INSERT INTO decision_receipts (
                receipt_id, request_id, namespace, source_version, target_version,
                schema_digest, config_digest, active_tier, fallback_lock_version,
                ood_rejected, raw_logit, calibrated_prob, bid_ecpm, digest_hash,
                payload_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                receipt.receipt_id,
                receipt.request_id,
                lineage.namespace,
                lineage.source_version,
                lineage.target_version,
                lineage.schema_digest,
                lineage.config_digest,
                receipt.selected_tier,
                lineage.fallback_lock_version,
                1 if receipt.ood_rejected else 0,
                receipt.raw_logit,
                receipt.calibrated_prob,
                receipt.bid_ecpm,
                receipt.digest_hash,
                json.dumps(receipt.to_dict(), ensure_ascii=False),
                now,
            ),
        )
        return receipt

    def get_receipt(self, receipt_id: str) -> dict[str, Any] | None:
        row = self.store.query_one(
            "SELECT payload_json FROM decision_receipts WHERE receipt_id = ?",
            (receipt_id,),
        )
        if row is None:
            return None
        return json.loads(row["payload_json"])

    def list_receipts(self, namespace: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        if namespace is None:
            rows = self.store.query_all(
                "SELECT payload_json FROM decision_receipts ORDER BY created_at DESC LIMIT ?",
                (int(limit),),
            )
        else:
            rows = self.store.query_all(
                """
                SELECT payload_json FROM decision_receipts
                WHERE namespace = ?
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (namespace, int(limit)),
            )
        return [json.loads(r["payload_json"]) for r in rows]

    def summarize_ledger(self, namespace: str) -> dict[str, Any]:
        """按命名空间统计决策单分布：总条数、各降级梯队占比、OOD 拒识数与最新 Schema 摘要。"""
        rows = self.store.query_all(
            """
            SELECT active_tier, ood_rejected, target_version, schema_digest,
                   fallback_lock_version, bid_ecpm
            FROM decision_receipts
            WHERE namespace = ?
            ORDER BY created_at DESC
            """,
            (namespace,),
        )
        tier_counts: dict[str, int] = {
            "FULL_FEATURES": 0,
            "LIGHT_FEATURES": 0,
            "STATIC_CATEGORY_PRIOR": 0,
        }
        ood_count = 0
        ecpm_sum = 0.0
        for row in rows:
            tier = str(row["active_tier"])
            tier_counts[tier] = tier_counts.get(tier, 0) + 1
            ood_count += int(row["ood_rejected"])
            ecpm_sum += float(row["bid_ecpm"])

        total = len(rows)
        latest = rows[0] if rows else None
        return {
            "namespace": namespace,
            "total_receipts": total,
            "tier_counts": tier_counts,
            "ood_rejected_count": ood_count,
            "avg_bid_ecpm": round(ecpm_sum / total, 4) if total > 0 else 0.0,
            "latest_target_version": str(latest["target_version"]) if latest else None,
            "latest_schema_digest": str(latest["schema_digest"]) if latest else None,
            "latest_fallback_lock_version": int(latest["fallback_lock_version"]) if latest else None,
        }

    def audit_train_serving_consistency(
        self,
        request_id: str,
        namespace: str,
        training_features: dict[str, float],
        online_features: dict[str, float],
        training_schema_digest: str,
        online_schema_digest: str,
        abs_tolerance: float = 1e-4,
    ) -> ConsistencyAuditReport:
        """核验离线训练快照与线上特征向量的字段值与 Schema 摘要一致性。"""
        keys = sorted(set(training_features) | set(online_features))
        diff_items: list[FeatureDiffItem] = []
        mismatched: list[str] = []
        max_diff = 0.0

        for key in keys:
            t_val = training_features.get(key)
            o_val = online_features.get(key)
            if t_val is None or o_val is None:
                diff = math.inf
                within = False
                mismatched.append(key)
            else:
                diff = abs(float(t_val) - float(o_val))
                within = math.isfinite(diff) and diff <= abs_tolerance
                if not within:
                    mismatched.append(key)
                if math.isfinite(diff) and diff > max_diff:
                    max_diff = diff
            diff_items.append(
                FeatureDiffItem(
                    feature_name=key,
                    training_value=float(t_val) if t_val is not None else None,
                    online_value=float(o_val) if o_val is not None else None,
                    abs_diff=round(diff, 8) if math.isfinite(diff) else -1.0,
                    within_tolerance=within,
                )
            )

        digest_matched = training_schema_digest == online_schema_digest
        passed = digest_matched and len(mismatched) == 0
        return ConsistencyAuditReport(
            request_id=request_id,
            namespace=namespace,
            schema_digest_matched=digest_matched,
            training_schema_digest=training_schema_digest,
            online_schema_digest=online_schema_digest,
            passed=passed,
            max_abs_diff=round(max_diff, 8),
            mismatched_fields=mismatched,
            diff_items=diff_items,
        )
