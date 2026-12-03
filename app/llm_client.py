"""LLM 调用封装：超时 + 重试 + 降级 + 精确计费 + 关闭思考模式。

所有 LLM 调用都走这里，不散落在业务代码里。职责：
1. 构造请求（温度、超时、关思考）；
2. 重试（RetryableError 才重试，指数退避 + 抖动）；
3. 降级链：真实失败 → Mock 基于检索块拼答案；
4. 精确计费：用 API 返回的 usage 分缓存命中/未命中外加输出计费；
5. 预算检查：单次成本超过 MAX_COST_CNY_PER_QUERY 则终止。
"""
from __future__ import annotations

from openai import OpenAI

from app import mock
from app.config import settings
from app.observability import Metrics, log_event
from app.resilience import (
    TerminalError,
    classify_http_error,
    retry_with_backoff,
    RetryableError,
)

_client: OpenAI | None = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(
            api_key=settings.llm_api_key,
            base_url=settings.llm_base_url,
            timeout=settings.llm_timeout,
            max_retries=0,
        )
    return _client


def answer(question: str, context: str, system_prompt: str,
           hits: list[dict], metrics: Metrics) -> str:
    """生成答案。Mock 模式或真实调用失败都降级到 Mock。"""
    if settings.mock_mode:
        return mock.mock_answer(question, hits)

    def do_call() -> tuple[str, dict]:
        extra: dict = {}
        if settings.llm_thinking_disabled:
            # 官方 thinking 参数通过 extra_body 传给 DeepSeek
            extra["thinking"] = {"type": "disabled"}
        try:
            resp = _get_client().chat.completions.create(
                model=settings.llm_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"【参考资料】\n{context}\n\n【问题】{question}"},
                ],
                temperature=settings.llm_temperature,
                extra_body=extra or None,
            )
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            if status is not None:
                raise classify_http_error(status, str(exc)) from exc
            if "timeout" in str(exc).lower() or "connect" in str(exc).lower():
                raise RetryableError(str(exc)) from exc
            raise

        content = resp.choices[0].message.content or ""
        usage = {
            "prompt": getattr(resp.usage, "prompt_tokens", 0) if resp.usage else 0,
            "completion": getattr(resp.usage, "completion_tokens", 0) if resp.usage else 0,
            "cache_hit": self_cache_hit(resp),
        }
        return content, usage

    def self_cache_hit(resp: object) -> int:
        """从 usage 详情读缓存命中 token（兼容不同 SDK 字段）。"""
        details = getattr(resp.usage, "prompt_tokens_details", None)
        if details is None:
            return 0
        return int(getattr(details, "cached_tokens", 0) or 0)

    def on_retry(n: int, e: Exception) -> None:
        metrics.retried += 1
        log_event(metrics.trace_id, "llm_retry", attempt=n, err=str(e)[:80])

    try:
        content, usage = retry_with_backoff(
            do_call,
            max_retries=settings.llm_max_retries,
            on_retry=on_retry,
        )
        cost = settings.cost_cny(
            usage["prompt"], usage["completion"], usage["cache_hit"], peak=True,
        )
        if metrics.cost_cny + cost > settings.max_cost_cny_per_query:
            raise TerminalError(
                f"单次成本将超过上限 ¥{settings.max_cost_cny_per_query}"
            )
        metrics.add_llm_usage(
            usage["prompt"], usage["completion"], usage["cache_hit"], cost,
        )
        log_event(metrics.trace_id, "llm_bill", cost_cny=round(cost, 6),
                  tokens=usage["prompt"] + usage["completion"])
        return content
    except TerminalError:
        raise  # 预算耗尽是终止条件，不降级（降级也不该无限花钱）
    except Exception as exc:
        metrics.degrade(f"llm_failed: {type(exc).__name__}")
        log_event(metrics.trace_id, "llm_degraded", err=str(exc)[:80])
        # 降级：基于检索块拼答案，保证有可核对的出处
        return mock.mock_answer(question, hits)
