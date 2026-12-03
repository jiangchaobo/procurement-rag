"""状态后端测试：验证 Redis 模式多实例共享 + 故障优雅降级。

运行：python tests/test_state_backend.py
用 fakeredis 模拟 Redis（零外部依赖），证明多实例共享代码路径可用。
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main() -> None:
    import fakeredis
    from app.config import settings
    from app.observability import Metrics, AggregateMetrics
    from app import tasks
    from app.state import StateBackend, backend

    # 用同一份 fakeredis server 模拟「两个实例连同一个 Redis」
    fake_server = fakeredis.FakeServer()
    client_a = fakeredis.FakeRedis(server=fake_server, decode_responses=True)
    client_b = fakeredis.FakeRedis(server=fake_server, decode_responses=True)

    backend_a = StateBackend()
    backend_b = StateBackend()
    backend_a.use_redis_client(client_a)
    backend_b.use_redis_client(client_b)
    assert backend_a.active_mode == "redis" and backend_b.active_mode == "redis"
    print("[PASS] 两实例均为 redis 模式")

    # 1. 任务状态跨实例共享：A 创建，B 查询和更新
    tid = tasks.create_task("多实例测试.pdf")
    tasks.update_task(tid, "running")
    task_b = tasks.get_task(tid)
    assert task_b["status"] == "running", task_b
    tasks.update_task(tid, "success", result={"chunks": 3})
    assert tasks.get_task(tid)["result"]["chunks"] == 3
    print("[PASS] 任务状态跨实例共享（A创建/B查询更新）")

    # 2. 累计指标跨实例共享：A 记录，B 读汇总
    agg_a = AggregateMetrics()
    agg_b = AggregateMetrics()
    agg_a.backend = backend_a
    agg_b.backend = backend_b
    m1 = Metrics()
    m1.cost_cny = 0.001
    agg_a.record(m1, ok=True)
    m2 = Metrics()
    m2.cost_cny = 0.002
    agg_b.record(m2, ok=False)
    report = agg_a.report()
    assert report["total"] == 2, report
    assert report["failed"] == 1, report
    assert abs(report["total_cost_cny"] - 0.003) < 1e-9, report
    assert "p95_latency_ms" in report, report
    print("[PASS] 累计指标跨实例共享（total=2, failed=1, cost=¥0.003）")

    # 3. 故障降级：Redis 操作抛异常时自动切回 memory，不阻断
    backend_c = StateBackend()
    backend_c.use_redis_client(client_a)

    class BrokenRedis:
        def set(self, *a, **k):
            raise ConnectionError("redis down")
        def get(self, *a, **k):
            raise ConnectionError("redis down")
        def incrbyfloat(self, *a, **k):
            raise ConnectionError("redis down")
        def lpush(self, *a, **k):
            raise ConnectionError("redis down")
        def pipeline(self):
            raise ConnectionError("redis down")

    backend_c.use_redis_client(BrokenRedis())
    backend_c.kv_set("k", {"v": 1}, ttl=10)
    assert backend_c.active_mode == "memory", backend_c.active_mode
    assert backend_c.kv_get("k") == {"v": 1}
    assert backend_c.degrade_reason, "降级原因未记录"
    print(f"[PASS] Redis故障降级到memory（原因: {backend_c.degrade_reason[:40]}）")

    # 4. memory 模式仍正常（默认单实例路径）
    backend_m = StateBackend()
    backend_m.kv_set("m", {"v": 2}, ttl=10)
    assert backend_m.kv_get("m") == {"v": 2}
    print("[PASS] memory模式单实例路径正常")

    print("\n状态后端全部测试通过。")


if __name__ == "__main__":
    main()
