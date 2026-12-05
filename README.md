> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 信息流竞价推荐特征版本兼容与缺失降级兜底引擎（`ad_feature_bridge`）

面向信息流实时竞价（RTB）推荐链路的纯 Python 3.11 标准库特征治理与预估兜底引擎，将来自不同客户端/上游版本的实时竞价请求特征包（v1/v2/v3）转换为跨版本兼容的标准特征向量，结合严格时间点统计特征、在线分布漂移监测与三级熔断策略，输出数值稳定且经过概率校准的竞价决策单。

## 核心能力与模块划分

项目由 8 个物理隔离的业务子包与 1 个 SQLite WAL 状态存储层构成（零第三方依赖，兼容 Apple Silicon arm64 与 x86_64）：

1. **`schema_registry`**：特征 Schema 版本注册、半开生效时间窗重叠检测与冲突标记、基于乐观锁的契约更新与平滑版本推进。
2. **`pit_assembler`**：按请求曝光时刻严格 `event_ts < request_ts` 边界拼装 1h/24h 贝叶斯平滑 CTR/CVR，阻断未来点击/转化穿越。
3. **`compat_adapter`**：v1/v2/v3 跨版本字段映射、单位归一化（分→元、毫秒→秒）、缺失/非法值默认回填，以及绑定 Schema 与配置摘要的缓存自动作废重算。
4. **`drift_sentinel`**：单遍 Welford 与 Chan 归并实现在线均值方差标准化（大偏移防抵消、零方差除零护栏）及特征级 PSI/CSI 漂移告警。
5. **`fallback_blender`**：依据缺失率、OOD Z 范数与持久化熔断开关自动切换 `FULL_FEATURES` → `LIGHT_FEATURES` → `STATIC_CATEGORY_PRIOR` 三级策略。
6. **`bid_evaluator`**：极端 Logits（±300..±900）稳定 LogSumExp/Softmax/Logistic 评分、温度缩放降低 ECE、OOD 显式拒识与混长短序列批推理不变性。
7. **`feature_digest`**：版本与配置摘要血缘追踪、防篡改降级兜底决策单持久化落库与训练-在线一致性核验台账。
8. **`auction_gate`**：同一曝光请求、同一广告位候选联合过底价清出（低于底价/非有限出价/OOD 带原因码挡下）、降级与冷启动候选同场公平裁决（排序分保护不抬升真实出价、不补均值），以及请求号唯一约束下的幂等清出回执（重试只回放、不改写名单与出价）。

详细契约与深度陷阱设计见 [docs/SPEC.md](docs/SPEC.md) 与 [docs/DEPTH.md](docs/DEPTH.md)。

## 快速验证

### 1. 运行全套单元测试

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

### 2. 运行 CLI 演示与降级兜底场景

```bash
# 正常多版本适配、概率校准与 Schema v3 推进作废陈旧缓存
PYTHONPATH=src python3 -m ad_feature_bridge.cli demo

# 脏数据缺失降级、未来穿越阻断、OOD 拒识与 PSI 漂移触发全局熔断
PYTHONPATH=src python3 -m ad_feature_bridge.cli degraded
```

### 3. 启动标准库 HTTP 诊断服务

```bash
PYTHONPATH=src python3 -m ad_feature_bridge.server --host 0.0.0.0 --port 8000
```

### 4. 容器运行（Docker Compose 映射宿主机端口 `18213`）

```bash
docker compose up --build
curl http://127.0.0.1:18213/healthz
curl http://127.0.0.1:18213/routes
```
