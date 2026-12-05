# 工程深度与陷阱登记

- 项目：信息流竞价推荐特征版本兼容与缺失降级兜底引擎（`ad_feature_bridge`）
- 领域：AI/ML - 搜索与推荐
- 规模：精简
- 运行形态：纯 Python 3.11 标准库（CLI + HTTP API，零第三方依赖，SQLite WAL 持久化）
- 主业务流：实时竞价请求特征包 → 跨版本兼容特征向量与降级兜底决策单

## 功能模块

| 编号 | 模块 | 职责 | 核心文件 | 测试 |
| --- | --- | --- | --- | --- |
| M1 | `schema_registry` | 线上特征 Schema 版本注册、半开生效窗重叠检测与乐观锁版本推进 | `src/ad_feature_bridge/schema_registry/contracts.py`, `src/ad_feature_bridge/schema_registry/registry_engine.py`, `src/ad_feature_bridge/schema_registry/service.py` | `tests/test_schema_registry.py` |
| M2 | `pit_assembler` | 竞价请求曝光时刻严格 Point-in-Time CTR/CVR 统计特征拼装与未来穿越阻断 | `src/ad_feature_bridge/pit_assembler/contracts.py`, `src/ad_feature_bridge/pit_assembler/pit_engine.py`, `src/ad_feature_bridge/pit_assembler/service.py` | `tests/test_pit_assembler.py` |
| M3 | `compat_adapter` | 跨特征版本（v1/v2/v3）字段映射、单位变换、缺失回填及摘要绑定缓存失效重算 | `src/ad_feature_bridge/compat_adapter/contracts.py`, `src/ad_feature_bridge/compat_adapter/adapter_engine.py`, `src/ad_feature_bridge/compat_adapter/service.py` | `tests/test_compat_adapter.py` |
| M4 | `drift_sentinel` | Welford 在线均值方差标准化（大偏移防抵消与零方差保护）及 PSI/CSI 漂移告警 | `src/ad_feature_bridge/drift_sentinel/contracts.py`, `src/ad_feature_bridge/drift_sentinel/welford_drift.py`, `src/ad_feature_bridge/drift_sentinel/service.py` | `tests/test_drift_sentinel.py` |
| M5 | `fallback_blender` | 缺失超阈与漂移超限三级降级切换（全特征→轻特征→类目先验）及熔断开关乐观锁持久化 | `src/ad_feature_bridge/fallback_blender/contracts.py`, `src/ad_feature_bridge/fallback_blender/blender_engine.py`, `src/ad_feature_bridge/fallback_blender/service.py` | `tests/test_fallback_blender.py` |
| M6 | `bid_evaluator` | 极端 Logits 稳定预估、温度缩放概率校准降低 ECE、OOD 显式拒识与批推理不变性 | `src/ad_feature_bridge/bid_evaluator/contracts.py`, `src/ad_feature_bridge/bid_evaluator/scoring_engine.py`, `src/ad_feature_bridge/bid_evaluator/service.py` | `tests/test_bid_evaluator.py` |
| M7 | `feature_digest` | 特征版本血缘摘要、降级兜底决策单签发落库与训练-在线一致性核验台账 | `src/ad_feature_bridge/feature_digest/contracts.py`, `src/ad_feature_bridge/feature_digest/ledger_engine.py`, `src/ad_feature_bridge/feature_digest/service.py` | `tests/test_feature_digest.py` |
| M8 | `auction_gate` | 同请求同位置候选联合过底价清出、降级/冷启动公平排序裁决与请求级幂等清出回执 | `src/ad_feature_bridge/auction_gate/contracts.py`, `src/ad_feature_bridge/auction_gate/auction_engine.py`, `src/ad_feature_bridge/auction_gate/service.py` | `tests/test_auction_gate.py`, `tests/test_auction_gate_e2e.py` |

## 陷阱登记

| 编号 | 风险场景 | 工程处理方案 | 处理位置 | 测试 |
| --- | --- | --- | --- | --- |
| TRAP-25 | 特征 Schema 版本生效时间窗重叠导致同一时刻多套契约歧义 | 使用半开区间 `[effective_from, effective_to)`（支持 `None` 开放尾窗）检出与现役版本重叠，标记 `CONFLICT_OVERLAP` 或在严格模式拒绝激活 | `src/ad_feature_bridge/schema_registry/registry_engine.py` | `tests/test_schema_registry.py::TestSchemaRegistry::test_trap25_window_overlap_marks_conflict_and_blocks_strict_activation` |
| TRAP-26 | 并发修改特征契约或降级熔断开关时陈旧提交覆盖最新状态 | 在 SQLite `schema_versions` 与 `fallback_switches` 采用 `WHERE lock_version = ?` 原子 CAS 更新，版本不匹配即抛出 `OptimisticLockConflict`（HTTP 409） | `src/ad_feature_bridge/schema_registry/registry_engine.py`, `src/ad_feature_bridge/fallback_blender/blender_engine.py`, `src/ad_feature_bridge/core/feature_store.py` | `tests/test_schema_registry.py::TestSchemaRegistry::test_trap26_optimistic_lock_rejects_stale_schema_update`, `tests/test_fallback_blender.py::TestFallbackBlender::test_trap26_fallback_switch_optimistic_lock_rejects_stale_toggle` |
| TRAP-31 | 竞价预估在极端 Logits（±300 至 ±900）下直接 `exp` 触发上溢或 NaN/Inf | 实现最大值平移 `stable_logsumexp`、`stable_softmax` 与分段 `stable_sigmoid`，全范围输出有限概率且和严格为 1 | `src/ad_feature_bridge/bid_evaluator/scoring_engine.py` | `tests/test_bid_evaluator.py::TestBidEvaluator::test_trap31_extreme_logits_numerical_stability` |
| TRAP-32 | 在线均值方差计算在大偏移特征上灾难性抵消，常数特征零方差触发除零 | 采用单遍 Welford 与 Chan 并行归并计算一二阶矩；当 `std <= eps` 时标准化安全返回 `0.0` 并标记 `zero_variance_guarded` | `src/ad_feature_bridge/drift_sentinel/welford_drift.py` | `tests/test_drift_sentinel.py::TestDriftSentinel::test_trap32_welford_large_offset_avoids_catastrophic_cancellation`, `tests/test_drift_sentinel.py::TestDriftSentinel::test_trap32_constant_feature_zero_variance_guard` |
| TRAP-42 | 离线回溯或实时统计特征拼装误混入曝光时刻之后的点击/转化造成未来穿越 | SQL 查询与内存聚合双层强制 `event_ts < request_ts` 严格上界，并单独统计被阻断未来事件数而不参与任何特征值计算 | `src/ad_feature_bridge/pit_assembler/pit_engine.py` | `tests/test_pit_assembler.py::TestPitAssembler::test_trap42_future_click_and_conversion_never_leak_into_current_features` |
| TRAP-44 | 过自信竞价概率未校准导致 ECE 偏高，以及 OOD 异常特征请求被盲目高估出价 | 两阶段（网格+黄金分割）拟合温度标量 `T` 最小化稳定 NLL 降低 ECE；超 Z 范数或超 Logit 阈值触发 `REJECT_OOD_FALLBACK` 回退类目先验 | `src/ad_feature_bridge/bid_evaluator/scoring_engine.py` | `tests/test_bid_evaluator.py::TestBidEvaluator::test_trap44_temperature_scaling_reduces_ece_on_overconfident_logits`, `tests/test_bid_evaluator.py::TestBidEvaluator::test_trap44_ood_request_triggers_explicit_rejection_fallback` |
| TRAP-53 | 批量混合长短用户行为标签推理时出现填充污染或批内统计耦合导致与单条评分不一致 | `compute_hist_tag_affinity` 与 `evaluate_batch` 按每条请求自身有效长度独立归约、零跨行共享状态，单条与混批（含逆序）评分逐项一致 | `src/ad_feature_bridge/bid_evaluator/scoring_engine.py` | `tests/test_bid_evaluator.py::TestBidEvaluator::test_trap53_batch_invariance_mixed_tag_lengths` |
| TRAP-54 | Schema 版本推进或单位转换配置变更后仍命中旧版特征转换缓存返回陈旧向量 | 缓存键绑定 `(entity_key, target_version, schema_digest, config_digest)`；摘要变更时显式作废旧缓存行并返回 `STALE_INVALIDATED_RECOMPUTED` | `src/ad_feature_bridge/compat_adapter/adapter_engine.py` | `tests/test_compat_adapter.py::TestCompatAdapter::test_trap54_schema_digest_change_invalidates_stale_cache_and_recomputes`, `tests/test_compat_adapter.py::TestCompatAdapter::test_trap54_config_digest_change_invalidates_stale_cache_and_recomputes` |
| TRAP-61 | 同曝光请求候选逐条出价、同位置不共同排序，低于底价的广告仍进入可投放结果 | `auction_gate` 按 `(request_id, slot_id)` 分组，同位置候选使用完全相同规则一起过底价；非有限出价、非法/负底价、OOD 与 `bid < floor` 一律清出，挡下原因码（`BELOW_FLOOR`/`NON_FINITE_BID`/`OOD_REJECTED_FALLBACK` 等）写入回执，胜选/候补名单不含任何被清出候选 | `src/ad_feature_bridge/auction_gate/auction_engine.py` | `tests/test_auction_gate.py::TestAuctionGate::test_trap61_same_slot_candidates_cleared_together_below_floor_rejected_with_reason`, `tests/test_auction_gate_e2e.py::TestAuctionGateEndToEnd::test_full_pipeline_same_slot_joint_floor_clearance` |
| TRAP-62 | 降级/冷启动候选与全量候选不同场：或天然输拍退化，或被组内均值补贴虚赢 | 各梯队候选同一底价、同一排序函数同场裁决，未授权时排序分等于真实出价不天然输拍；冷启动保护须业务显式 `cold_start_eligible` 授权，仅对排序分乘可配置系数、绝不修改 `bid_ecpm` 且不参考组内均值；静态先验仅承受显式可配置排序折扣 | `src/ad_feature_bridge/auction_gate/auction_engine.py` | `tests/test_auction_gate.py::TestAuctionGate::test_trap62_degraded_candidate_is_not_auto_loser_without_business_authorization`, `tests/test_auction_gate.py::TestAuctionGate::test_trap62_cold_start_boost_changes_rank_only_never_bid_or_mean_fill` |
| TRAP-63 | 同一请求号重试重复清出、改写既有清出名单与出价 | `auction_receipts.request_id` 建 UNIQUE 约束，清出前先查回执；重试直接 `from_dict` 完整回放首张回执并标记 `replay=true`，新提交的出价/底价/候选全部忽略，物理库内每请求只保留一张回执 | `src/ad_feature_bridge/auction_gate/auction_engine.py`, `src/ad_feature_bridge/core/feature_store.py` | `tests/test_auction_gate.py::TestAuctionGate::test_trap63_retry_returns_single_receipt_and_never_rewrites_clearance`, `tests/test_auction_gate_e2e.py::TestAuctionGateEndToEnd::test_http_auction_clear_is_idempotent_and_receipt_queryable` |
