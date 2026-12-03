"""Embedding 封装：文本转向量，支持真实 API 与 Mock 双模式。

- 真实模式：调百炼 text-embedding-v3，带超时 + 指数退避重试 + 失败降级 Mock；
- Mock 模式：本地 bigram 哈希向量，零网络依赖。

分批原因：百炼 v3 单批上限 10 条。降级时记录到 metrics，不静默失败。
"""
from __future__ import annotations

from openai import OpenAI

from app import mock
from app.config import settings
from app.observability import Metrics, log_event
from app.resilience import RetryableError, classify_http_error, retry_with_backoff

_client: OpenAI | None = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(
            api_key=settings.embed_api_key,
            base_url=settings.embed_base_url,
            timeout=settings.embed_timeout,
            max_retries=0,  # 重试由 retry_with_backoff 统一控制
        )
    return _client


def embed_texts(texts: list[str], metrics: Metrics | None = None) -> list[list[float]]:
    """批量向量化。真实调用失败时降级 Mock，并在 metrics 标注。"""
    metrics = metrics or Metrics()
    if settings.mock_mode:
        return [mock.mock_embed(t) for t in texts]

    vectors: list[list[float]] = []

    def do_batch(batch: list[str]) -> list[list[float]]:
        try:
            resp = _get_client().embeddings.create(
                model=settings.embed_model, input=batch,
            )
            ordered = sorted(resp.data, key=lambda d: d.index)
            metrics.embed_calls += 1
            return [d.embedding for d in ordered]
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            if status is not None:
                raise classify_http_error(status, str(exc)) from exc
            if "timeout" in str(exc).lower() or "connect" in str(exc).lower():
                raise RetryableError(str(exc)) from exc
            raise

    for i in range(0, len(texts), settings.embed_batch_size):
        batch = texts[i:i + settings.embed_batch_size]

        def on_retry(n: int, e: Exception) -> None:
            metrics.retried += 1
            log_event(metrics.trace_id, "embed_retry", attempt=n, err=str(e)[:80])

        try:
            vectors.extend(retry_with_backoff(
                lambda b=batch: do_batch(b),
                max_retries=settings.embed_max_retries,
                on_retry=on_retry,
            ))
        except Exception as exc:
            metrics.degrade(f"embed_failed: {type(exc).__name__}")
            log_event(metrics.trace_id, "embed_degraded", err=str(exc)[:80])
            vectors.extend(mock.mock_embed(t) for t in batch)
    return vectors


def embed_query(text: str, metrics: Metrics | None = None) -> list[float]:
    return embed_texts([text], metrics)[0]
