"""韧性：超时、重试（次数 + 指数退避 + 抖动）、异常分类、降级。

异常分三类，决定后续动作（对应生产事故的三种处置）：
- RetryableError：网络抖动/5xx/限流 → 指数退避重试；
- FatalError：认证失败/参数错误 → 不重试，直接降级；
- TerminalError：预算耗尽/输入非法 → 终止本轮。
"""
from __future__ import annotations

import random
import time
from typing import Callable, TypeVar

T = TypeVar("T")


class RetryableError(Exception):
    """可重试：网络超时、5xx、429 限流。"""


class FatalError(Exception):
    """不可重试：401/403 认证失败、400 参数错误。"""


class TerminalError(Exception):
    """终止：预算耗尽、输入超过上限。"""


def retry_with_backoff(
    fn: Callable[[], T],
    max_retries: int,
    base_delay: float = 0.5,
    max_delay: float = 8.0,
    on_retry: Callable[[int, Exception], None] | None = None,
) -> T:
    """指数退避 + 完全抖动重试。仅捕获 RetryableError，其余立即上抛。"""
    last: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except RetryableError as exc:
            last = exc
            if attempt >= max_retries:
                break
            delay = min(max_delay, base_delay * (2 ** attempt))
            delay = random.uniform(0, delay)  # 完全抖动，避免惊群
            if on_retry:
                on_retry(attempt + 1, exc)
            time.sleep(delay)
        except (FatalError, TerminalError):
            raise
    assert last is not None
    raise last


def classify_http_error(status: int, message: str) -> Exception:
    """把 HTTP 状态码映射为异常类别。"""
    if status in (401, 403):
        return FatalError(f"认证失败({status}): {message}")
    if status == 400 or status == 422:
        return FatalError(f"请求参数错误({status}): {message}")
    if status == 429:
        return RetryableError(f"限流({status}): {message}")
    if 500 <= status < 600:
        return RetryableError(f"服务端错误({status}): {message}")
    return FatalError(f"HTTP {status}: {message}")
