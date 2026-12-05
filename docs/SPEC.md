# 架构与接口契约规范（SPEC）

## 1. 模块依赖拓扑（DAG）

项目划分为 8 个物理隔离的业务子包与 1 个只负责持久化/配置加载的 `core` 基础层，跨模块仅允许导入目标模块的 `contracts.py`、`service.py` 或 `__init__.py` 公开门面，严禁穿透内部引擎文件或形成环依赖：

```text
core/feature_store.py (SQLite WAL + 乐观锁 CAS + 规范 SHA-256 摘要)
  ├── M1 schema_registry   (Schema 版本注册 / 生效窗冲突检测 / 乐观锁推进)
  ├── M2 pit_assembler     (严格 event_ts < request_ts 的 PIT 统计特征拼装)
  ├── M3 compat_adapter    ──▶ M1, M2 (跨版本映射 / 单位变换 / 摘要缓存失效)
  ├── M4 drift_sentinel    ──▶ M3     (Welford 标准化 / 零方差保护 / PSI+CSI)
  ├── M5 fallback_blender  ──▶ M1, M3, M4 (三级降级梯队 / 持久化熔断开关)
  ├── M6 bid_evaluator     ──▶ M3, M5 (极端 Logits 稳定 / 校准 / OOD / 批不变)
  ├── M7 feature_digest    ──▶ M1..M6 (版本血缘摘要 / 决策单落库 / 一致性核验)
  └── M8 auction_gate      ──▶ M3, M5, M6 (同位置联合过底价 / 降级公平裁决 / 幂等清出回执)
```

## 2. 持久化状态表（SQLite WAL）

所有跨模块状态均持久化于 `src/ad_feature_bridge/core/feature_store.py` 管理的 SQLite WAL 数据库：

| 表名 | 核心主键与锁字段 | 职责 |
| --- | --- | --- |
| `schema_versions` | `(namespace, version)` + `lock_version` | 保存 v1/v2/v3 特征 Schema、半开生效窗、字段映射、`schema_digest` 与冲突原因 |
| `ad_events` | `event_id` + `(ad_id, event_ts)` 索引 | 存储带事件发生时间戳的曝光、点击、转化日志，供 PIT 严格时间窗回溯 |
| `feature_transform_cache` | `cache_key` + `schema_digest` + `config_digest` | 摘要绑定的跨版本特征转换缓存，版本或配置变动后标记 `INVALIDATED` |
| `welford_stats` | `(namespace, feature_name)` | 持久化在线样本数、均值、二阶中心矩 `m2` 及极值，支持 Chan 归并 |
| `drift_alerts` | `alert_id` | 持久化特征级 PSI/CSI 漂移告警记录及严重等级 |
| `fallback_switches` | `namespace` + `lock_version` | 持久化当前降级熔断档位（`FULL_FEATURES` / `LIGHT_FEATURES` / `STATIC_CATEGORY_PRIOR`） |
| `calibration_state` | `namespace` | 持久化拟合后的温度标量 `temperature` 及校准前后 ECE |
| `decision_receipts` | `receipt_id` + `digest_hash` | 持久化单次竞价降级兜底决策单与版本血缘台账 |
| `auction_receipts` | `request_id` UNIQUE + `receipt_id` | 持久化请求级唯一清出回执（同位置联合过底价名单、挡下原因码与胜选/候补出价），`request_id` 唯一约束保证重试只留一张且不可改写 |

## 3. 降级状态机与跨模块传播

1. **Schema 推进传播**：调用 `SchemaRegistryService.promote_version()` 后，自动收口前任现役版本开放窗、提升目标版本 `lock_version` 并批量作废 `feature_transform_cache` 中旧摘要缓存行；下游 `compat_adapter` 检测到摘要变更后执行重算并写入新 `schema_digest`，最终反映在 `feature_digest` 决策单血缘字段中。
2. **漂移熔断传播**：`drift_sentinel` 检测到 `max_psi >= psi_trip_threshold` 或 `CRITICAL` 漂移后，调用 `FallbackBlenderService.apply_drift_report()` 通过乐观锁更新 `fallback_switches`；后续实时请求进入 `fallback_blender` 与 `bid_evaluator` 时自动按不低于全局熔断档位的策略执行裁剪或类目先验兜底。

## 4. 命令行与 HTTP API 契约

### CLI 子命令（`python3 -m ad_feature_bridge.cli`）
- `demo`：引导基础 v1/v2 Schema 与历史日志，执行正常竞价评分、Schema v3 推进及旧缓存作废重算。
- `degraded`：注入未来穿越日志、高缺失请求、OOD 极端请求与分布漂移样本，验证全链路降级兜底。
- `register-schema --schema-file <path> [--strict-overlap]`：注册 Schema 并检测生效窗重叠。
- `evaluate --request-json <json-or-file> [--bootstrap]`：单条竞价请求七阶段完整评估。
- `auction-clear --auction-json <json-or-file> [--bootstrap]`：同请求同位置候选联合过底价清出，重试同一 `request_id` 只回放首张清出回执。
- `drift-check --baseline-file <path> --current-file <path> [--apply-fallback]`：PSI/CSI 漂移核验与可选自动熔断。
- `toggle-fallback --tier <tier> --expected-lock <int>`：基于乐观锁手动切换降级档位。

### HTTP API（`python3 -m ad_feature_bridge.server`）
- `GET /healthz`：探活及 SQLite WAL / 当前降级开关状态。
- `GET /routes`：返回全部注册路由清单。
- `GET /api/schemas`、`POST /api/schemas`、`POST /api/schemas/promote`：Schema 查询、注册与版本推进。
- `POST /api/events`：写入历史广告事件日志。
- `POST /api/evaluate`：执行实时竞价特征适配、降级与校准评估并落库决策单。
- `POST /api/auction/clear`：同一请求号下按广告位分组联合过底价、公平排序并签发幂等清出回执（重试返回 `replay=true` 的同一张回执）。
- `GET /api/auction/receipt?request_id=<id>`：按请求号查询唯一清出回执，不存在返回 404。
- `POST /api/drift/check`：批次分布漂移评估并可选联动全局熔断。
- `GET /api/fallback/switch`、`POST /api/fallback/toggle`：读取与乐观锁切换降级开关（陈旧锁返回 HTTP 409）。
- `GET /api/receipts`、`GET /api/ledger/summary`：查询持久化决策单与汇总台账。
