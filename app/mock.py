"""Mock 引擎：零 API Key 时替代真实 LLM/Embedding，保证代码可验证。

设计原则（避免「Mock 是空转」的常见坑）：
- Embedding：字符 bigram 哈希到固定维度 + L2 归一化，
  相似文本向量接近，检索链路真实有效（不是随机向量）；
- 回答：真正从检索到的块里抽取与问题关键词相关的句子拼装，
  能证明「检索→生成」链路通，并在末尾标注 [Mock] 与来源；
- 医疗/采购安全：资料没命中就说「资料中未提及」，不编造。

用途：本地验证、CI 评测、离线演示。生产必须切真实模型（配 .env 的 key）。
"""
from __future__ import annotations

import hashlib
import math
import re
from typing import Iterable

from app.config import settings

_STOP = set("的了是在和与及对为把从到中")


def _bigrams(text: str) -> list[str]:
    """中文字符 bigram + 英文单词，作为哈希特征。"""
    cleaned = re.sub(r"\s+", "", text.lower())
    features: list[str] = []
    for i in range(len(cleaned) - 1):
        gram = cleaned[i:i + 2]
        if gram[0] not in _STOP and gram[1] not in _STOP:
            features.append(gram)
    if not features and cleaned:
        features = [cleaned]
    return features


def mock_embed(text: str, dim: int | None = None) -> list[float]:
    """字符 bigram 哈希向量，L2 归一化，与维度无关可任意切换。"""
    dim = dim or settings.embed_dim
    vec = [0.0] * dim
    for gram in _bigrams(text):
        h = int.from_bytes(hashlib.md5(gram.encode("utf-8")).digest()[:4], "big")
        vec[h % dim] += 1.0
        # 双哈希减少碰撞
        h2 = int.from_bytes(hashlib.sha256(gram.encode("utf-8")).digest()[:4], "big")
        vec[h2 % dim] += 0.5
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def _keywords(text: str) -> list[str]:
    """抽取 bigram 作为关键词——与 embed 的 bigram 口径一致，保证中英文切法可对齐。

    用 bigram 而非「2-4 字整块」：问题「退货金额超过多少」与文档
    「退货金额超过 2 万元」虽分词不同，但 bigram 高度重叠，句子打分才准。
    """
    return _bigrams(text)


def _split_sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"[。；\n]", text) if s.strip()]


def mock_answer(question: str, hits: list[dict]) -> str:
    """基于检索块拼装答案：按关键词命中数给句子打分，取 top 句。

    这证明 RAG 链路真实工作——答案来自检索到的资料，而非凭空生成。
    """
    if not hits:
        return "资料中未提及。"

    qkw = set(_keywords(question))
    scored: list[tuple[int, str, dict]] = []
    for hit in hits:
        for sentence in _split_sentences(hit["text"]):
            skw = set(_keywords(sentence))
            score = len(qkw & skw)
            if score > 0:
                scored.append((score, sentence, hit))

    # 拒答：关键词几乎无交集，说明是距离阈值放宽松后的弱相关误召回
    # （如问「年会」召回到「供应商评级」）。真实 LLM 靠语义判断也会拒答，
    # Mock 用 bigram 命中数近似这个判断——命中太少就当资料里没有。
    if not scored:
        return "资料中未提及。"

    scored.sort(key=lambda x: -x[0])
    chosen = scored[:5]

    lines = ["[Mock 回答] 依据检索到的资料："]
    for _, sentence, _hit in chosen:
        lines.append(f"- {sentence}")
    lines.append("以上为资料原文摘录，实际业务请以正式制度为准。")
    return "\n".join(lines)
