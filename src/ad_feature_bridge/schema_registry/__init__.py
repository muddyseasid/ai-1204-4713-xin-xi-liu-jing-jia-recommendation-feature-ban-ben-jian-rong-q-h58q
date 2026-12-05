"""特征 Schema 注册、生效窗冲突检测与版本推进模块。"""

from ad_feature_bridge.schema_registry.contracts import (
    FeatureSchemaSpec,
    FieldTransformRule,
    SchemaPromotionResult,
    WindowConflictReport,
)
from ad_feature_bridge.schema_registry.service import (
    SchemaRegistryService,
    SchemaWindowConflictError,
)

__all__ = [
    "FeatureSchemaSpec",
    "FieldTransformRule",
    "SchemaPromotionResult",
    "SchemaRegistryService",
    "SchemaWindowConflictError",
    "WindowConflictReport",
]
