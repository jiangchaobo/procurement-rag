"""可观测：trace_id 贯穿、结构化日志、PII 脱敏、指标采集。

生产化要点：
- 每次请求生成 trace_id，日志与返回体都带上，便于串联排查；
- 日志落盘前脱敏（手机号/身份证/邮箱），避免 PII 进日志；
- 指标在内存累计（生产应接 Prometheus + 持久化日志）。
"""
from __future__ import annotations

import json
import logging
import re
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

_PHONE_RE = re.compile(r"(?<!\d)(1[3-9]\d)\d{4}(\d{4})(?!\d)")
_ID_RE = re.compile(r"(?<!\d)(\d{6})\d{8}(\d{3}[\dXx])(?!\d)")
_EMAIL_RE = re.compile(r"([\w.+-]+)@([\w.-]+\.\w+)")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("procurement-rag")


def new_trace_id() -> str:
    return uuid.uuid4().hex[:16]


def redact(text: str) -> str:
    """PII 脱敏：手机号、身份证号、邮箱。日志与返回体都走这里。"""
    text = _PHONE_RE.sub(r"\1****\2", text)
    text = _ID_RE.sub(r"\1********\2", text)
    text = _EMAIL_RE.sub(r"***@\2", text)
    return text


@dataclass
class Metrics:
    """单次请求的指标。"""
    trace_id: str = field(default_factory=new_trace_id)
    started_at: float = field(default_factory=time.perf_counter)
    llm_calls: int = 0
    embed_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cache_hit_tokens: int = 0
    cost_cny: float = 0.0
    retried: int = 0
    degradations: list[str] = field(default_factory=list)

    def add_llm_usage(self, prompt: int, completion: int, cache_hit: int = 0,
                      cost: float = 0.0) -> None:
        self.llm_calls += 1
        self.prompt_tokens += prompt
        self.completion_tokens += completion
        self.cache_hit_tokens += cache_hit
        self.cost_cny += cost

    def degrade(self, reason: str) -> None:
        self.degradations.append(reason)

    def snapshot(self) -> dict[str, Any]:
        latency_ms = round((time.perf_counter() - self.started_at) * 1000, 2)
        return {
            "trace_id": self.trace_id,
            "latency_ms": latency_ms,
            "llm_calls": self.llm_calls,
            "embed_calls": self.embed_calls,
            "tokens": {
                "prompt": self.prompt_tokens,
                "completion": self.completion_tokens,
                "cache_hit": self.cache_hit_tokens,
            },
            "cost_cny": round(self.cost_cny, 6),
            "retried": self.retried,
            "degradations": self.degradations,
        }


class AggregateMetrics:
    """累计指标：经 StateBackend 存储，单实例 memory / 多实例 Redis 共享。

    计数器（total/failed/cost）用 Redis INCRBYFLOAT，延迟用有界列表采样。
    多实例部署切换 STATE_BACKEND=redis 即可共享累计视图。
    """
    _K_TOTAL = "metrics:total"
    _K_FAILED = "metrics:failed"
    _K_COST = "metrics:cost_cny"
    _K_LAT = "metrics:latencies"

    def __init__(self) -> None:
        from app.state import backend  # 延迟导入避免循环依赖
        self.backend = backend

    def record(self, m: Metrics, ok: bool) -> None:
        self.backend.counter_incr(self._K_TOTAL, 1)
        if not ok:
            self.backend.counter_incr(self._K_FAILED, 1)
        self.backend.counter_incr(self._K_COST, m.cost_cny)
        self.backend.list_push(self._K_LAT, m.snapshot()["latency_ms"], maxlen=1000)

    def report(self) -> dict[str, Any]:
        total = int(self.backend.counter_get(self._K_TOTAL))
        if total == 0:
            return {"total": 0}
        failed = int(self.backend.counter_get(self._K_FAILED))
        s = sorted(self.backend.list_range(self._K_LAT))
        p95 = s[min(len(s) - 1, int(len(s) * 0.95))] if s else 0
        return {
            "total": total,
            "failed": failed,
            "success_rate": round(1 - failed / total, 4),
            "p95_latency_ms": p95,
            "total_cost_cny": round(self.backend.counter_get(self._K_COST), 6),
        }


aggregate = AggregateMetrics()


def log_event(trace_id: str, event: str, **fields: Any) -> None:
    """结构化事件日志：字段先脱敏再落盘。"""
    safe = {k: redact(str(v)) if isinstance(v, str) else v for k, v in fields.items()}
    payload = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "trace_id": trace_id,
        "event": event,
        **safe,
    }
    logger.info(json.dumps(payload, ensure_ascii=False))
