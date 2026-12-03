"""状态后端：memory（单实例）/ redis（多实例共享），连接失败优雅降级。

解决的问题：tasks（入库任务状态）和 aggregate（累计指标）原为进程内存，
多实例部署时各实例状态隔离——用户上传在实例A，查询打到实例B就查不到。
切换到 Redis 后多实例共享；Redis 连不上时自动降级回 memory 并告警，不阻断服务。

切换方式（.env）：
  STATE_BACKEND=memory   # 默认，单实例
  STATE_BACKEND=redis    # 多实例，需 REDIS_URL
  REDIS_URL=redis://localhost:6379/0
"""
from __future__ import annotations

import json
import os
import threading
import time
from typing import Any


class StateBackend:
    """对上层提供 KV + 计数器 + 列表三个原语，屏蔽 memory/redis 差异。"""

    def __init__(self) -> None:
        self.requested_mode = os.getenv("STATE_BACKEND", "memory").strip().lower()
        self.active_mode = "memory"
        self.degrade_reason: str | None = None
        self._redis: Any = None
        self._local: dict[str, tuple[Any, float | None]] = {}
        self._lock = threading.Lock()
        if self.requested_mode == "redis":
            self._try_connect()

    def _try_connect(self) -> None:
        try:
            import redis  # 延迟导入：memory 模式不依赖 redis 包
            url = os.getenv("REDIS_URL", "redis://localhost:6379/0")
            client = redis.Redis.from_url(
                url, socket_connect_timeout=2, socket_timeout=2, decode_responses=True,
            )
            client.ping()
            self._redis = client
            self.active_mode = "redis"
        except Exception as exc:
            self.active_mode = "memory"
            self.degrade_reason = f"{type(exc).__name__}: {str(exc)[:100]}"

    def use_redis_client(self, client: Any) -> None:
        """注入 Redis 客户端（测试用 fakeredis，或生产自定义连接）。"""
        self._redis = client
        self.active_mode = "redis"
        self.degrade_reason = None

    def _fallback(self) -> None:
        """运行时 Redis 故障：切回内存并记原因，避免请求失败。"""
        self.active_mode = "memory"
        if not self.degrade_reason:
            self.degrade_reason = "运行时 Redis 不可用，已降级到 memory"

    def status(self) -> dict[str, Any]:
        return {
            "requested": self.requested_mode,
            "active": self.active_mode,
            "degrade_reason": self.degrade_reason,
        }

    # ---- KV ----
    def kv_set(self, key: str, value: dict, ttl: int | None = None) -> None:
        if self.active_mode == "redis":
            try:
                self._redis.set(key, json.dumps(value, ensure_ascii=False), ex=ttl)
                return
            except Exception:
                self._fallback()
        with self._lock:
            expire_at = time.time() + ttl if ttl else None
            self._local[key] = (value, expire_at)

    def kv_get(self, key: str) -> dict | None:
        if self.active_mode == "redis":
            try:
                raw = self._redis.get(key)
                return json.loads(raw) if raw else None
            except Exception:
                self._fallback()
        with self._lock:
            item = self._local.get(key)
            if not item:
                return None
            value, expire_at = item
            if expire_at and time.time() > expire_at:
                self._local.pop(key, None)
                return None
            return value

    # ---- 计数器 ----
    def counter_incr(self, key: str, amount: float = 1.0) -> float:
        if self.active_mode == "redis":
            try:
                return float(self._redis.incrbyfloat(key, amount))
            except Exception:
                self._fallback()
        with self._lock:
            cur = float(self._local.get(key, (0.0, None))[0]) + amount
            self._local[key] = (cur, None)
            return cur

    def counter_get(self, key: str) -> float:
        if self.active_mode == "redis":
            try:
                raw = self._redis.get(key)
                return float(raw) if raw else 0.0
            except Exception:
                self._fallback()
        with self._lock:
            return float(self._local.get(key, (0.0, None))[0])

    # ---- 列表（有界，用于延迟采样）----
    def list_push(self, key: str, value: float, maxlen: int = 1000) -> None:
        if self.active_mode == "redis":
            try:
                pipe = self._redis.pipeline()
                pipe.lpush(key, value)
                pipe.ltrim(key, 0, maxlen - 1)
                pipe.execute()
                return
            except Exception:
                self._fallback()
        with self._lock:
            lst = self._local.get(key, ([], None))[0]
            lst.insert(0, value)
            self._local[key] = (lst[:maxlen], None)

    def list_range(self, key: str) -> list[float]:
        if self.active_mode == "redis":
            try:
                raw = self._redis.lrange(key, 0, -1)
                return [float(x) for x in raw]
            except Exception:
                self._fallback()
        with self._lock:
            return list(self._local.get(key, ([], None))[0])


backend = StateBackend()
