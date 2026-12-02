"""Embedding 封装：把文本转成向量（语义坐标）。

说明：LLM 和 Embedding 是两个不同的 API——
- LLM（DeepSeek）：生成答案，输入输出都是文本
- Embedding（百炼 text-embedding-v3）：把文本变成 1024 维浮点数组，用于相似度计算
"""
from openai import OpenAI

from app.config import settings

_client = OpenAI(
    api_key=settings.embed_api_key,
    base_url=settings.embed_base_url,
)


def embed_texts(texts: list[str]) -> list[list[float]]:
    """批量向量化。

    分批调用的原因：Embedding API 单次请求有条数上限（百炼 v3 为 10 条），
    与限流思路一致——和采购系统里调 1688 接口分页批量拉取是一个道理。
    """
    vectors: list[list[float]] = []
    for i in range(0, len(texts), settings.embed_batch_size):
        batch = texts[i : i + settings.embed_batch_size]
        resp = _client.embeddings.create(model=settings.embed_model, input=batch)
        # resp.data 的顺序与输入顺序一致，按 index 排序兜底
        ordered = sorted(resp.data, key=lambda d: d.index)
        vectors.extend(d.embedding for d in ordered)
    return vectors


def embed_query(text: str) -> list[float]:
    """单条查询向量化。"""
    return embed_texts([text])[0]
