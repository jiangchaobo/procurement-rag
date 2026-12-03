"""RAG 问答链：检索 → 阈值过滤 → 组装 Prompt → LLM 生成（带来源引用）。

面试讲解要点：
- 检索在前、生成在后：模型只基于检索到的资料回答，大幅降低幻觉；
- 距离阈值：过滤低相关块，从源头抑制「资料没提及却硬答」；
- temperature 0.1 + 关思考：问答场景要确定性、低延迟；
- 强制「资料里没有就说没有」：采购规则答错会误导业务；
- 返回 sources + trace_id：用户能核对出处，出问题能定位。
"""
from __future__ import annotations

from pathlib import Path

from app import llm_client, store
from app.config import settings
from app.embeddings import embed_query
from app.observability import Metrics, aggregate, log_event
from app.resilience import TerminalError

_PROMPT_FILE = Path(__file__).resolve().parent.parent / "prompts" / "rag" / "current.md"


def load_system_prompt() -> str:
    """从版本化 prompt 文件加载，支持 rollback.sh 回滚；文件缺失用内置兜底。"""
    try:
        return _PROMPT_FILE.read_text(encoding="utf-8").strip()
    except OSError:
        return (
            "你是采购业务助手。只根据参考资料回答，资料没有就说「资料中未提及」，"
            "严禁编造，末尾列出来源。"
        )


SYSTEM_PROMPT = load_system_prompt()


def _build_context(hits: list[dict]) -> str:
    """把检索结果拼装成带编号、带出处的参考资料文本。"""
    blocks = []
    for i, hit in enumerate(hits, 1):
        meta = hit["metadata"]
        blocks.append(
            f"[{i}] 来源：{meta.get('source', '未知')}｜{meta.get('section', '')}\n{hit['text']}"
        )
    return "\n\n".join(blocks)


def retrieve(question: str, top_k: int | None = None,
             metrics: Metrics | None = None) -> list[dict]:
    """只检索不生成——调试检索质量用。带距离阈值过滤。"""
    metrics = metrics or Metrics()
    vec = embed_query(question, metrics)
    hits = store.query(vec, top_k=top_k or settings.top_k)
    # 阈值过滤：余弦距离 > max_distance 的块视为不相关
    return [h for h in hits if h["distance"] <= settings.max_distance]


def ask(question: str, top_k: int | None = None,
        metrics: Metrics | None = None) -> dict:
    """完整 RAG 问答。返回 answer / sources / meta(trace+指标)。"""
    metrics = metrics or Metrics()
    ok = False
    try:
        if not question or not question.strip():
            raise TerminalError("问题不能为空")
        if len(question) > settings.max_question_chars:
            raise TerminalError(f"问题超过 {settings.max_question_chars} 字上限")

        hits = retrieve(question, top_k, metrics)
        log_event(metrics.trace_id, "retrieve", hits=len(hits),
                  distances=[round(h["distance"], 3) for h in hits])

        if not hits:
            answer = "资料中未提及，建议咨询采购部门或补充相关知识库文档。"
            sources: list[dict] = []
        else:
            context = _build_context(hits)
            answer = llm_client.answer(question, context, SYSTEM_PROMPT, hits, metrics)
            sources = [
                {
                    "source": h["metadata"].get("source"),
                    "section": h["metadata"].get("section"),
                    "distance": round(h["distance"], 4),
                }
                for h in hits
            ]
        ok = True
        return {"answer": answer, "sources": sources, "meta": metrics.snapshot()}
    finally:
        aggregate.record(metrics, ok)
