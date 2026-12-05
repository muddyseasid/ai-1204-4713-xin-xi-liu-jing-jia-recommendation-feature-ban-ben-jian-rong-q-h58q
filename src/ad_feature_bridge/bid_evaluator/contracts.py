"""竞价预估数值稳定、温度缩放校准与 OOD 拒识契约定义。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class CalibrationFitResult:
    """温度缩放概率校准拟合结果与校准前后 ECE 对比。"""

    namespace: str
    temperature: float
    pre_ece: float
    post_ece: float
    pre_nll: float
    post_nll: float
    sample_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BidEvaluationInput:
    """单条竞价预估输入契约（含可变长度行为标签序列与 OOD 诊断指标）。"""

    request_id: str
    ad_id: str
    category: str
    namespace: str
    selected_tier: str
    active_features: dict[str, float]
    hist_tags: list[str]
    static_prior_ctr: float
    static_prior_cvr: float
    static_prior_ecpm: float
    l2_z_norm: float = 0.0
    max_abs_z: float = 0.0
    raw_logit_override: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BidEvaluationResult:
    """竞价预估输出：原始 Logit、校准概率、多候选 Softmax 份额与 OOD 拒识结果。"""

    request_id: str
    ad_id: str
    category: str
    selected_tier: str
    raw_logit: float
    uncalibrated_prob: float
    temperature: float
    calibrated_prob: float
    effective_prob: float
    bid_ecpm: float
    hist_tag_affinity: float
    ood_rejected: bool
    ood_reasons: list[str] = field(default_factory=list)
    decision_action: str = "SERVE_CALIBRATED"
    slot_softmax_weights: list[float] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
