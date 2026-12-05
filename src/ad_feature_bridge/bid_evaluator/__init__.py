"""竞价预估数值稳定、温度缩放校准、OOD 拒识与批不变性推理模块。"""

from ad_feature_bridge.bid_evaluator.contracts import (
    BidEvaluationInput,
    BidEvaluationResult,
    CalibrationFitResult,
)
from ad_feature_bridge.bid_evaluator.service import (
    BidEvaluatorService,
    compute_ece,
    stable_logsumexp,
    stable_sigmoid,
    stable_softmax,
)

__all__ = [
    "BidEvaluationInput",
    "BidEvaluationResult",
    "BidEvaluatorService",
    "CalibrationFitResult",
    "compute_ece",
    "stable_logsumexp",
    "stable_sigmoid",
    "stable_softmax",
]
