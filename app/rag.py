"""RAG 问答链：检索 → 组装 Prompt → LLM 生成（带来源引用）。

要点：
- 检索在前、生成在后：模型只基于检索到的资料回答，大幅降低幻觉；
- temperature 调低到 0.1：问答场景要确定性，不要发挥；
- 强制「资料里没有就说没有」：宁可说不知道，不可编造——
  采购规则答错会误导业务操作；
- 返回 sources：让用户能核对出处，这是企业级 RAG 的基本要求。
"""
from openai import OpenAI

from app import store
from app.config import settings
from app.embeddings import embed_query

_llm = OpenAI(api_key=settings.llm_api_key, base_url=settings.llm_base_url)

SYSTEM_PROMPT = """你是跨境电商 ERP 的采购业务助手，负责回答采购流程、审批规则、供应商协议等问题。

回答规则（必须遵守）：
1. 只根据【参考资料】回答问题，参考资料里没有的信息，直接回答"资料中未提及"，严禁编造。
2. 回答末尾用「来源：」列出引用的资料出处（文件名和章节）。
3. 流程类、规则类问题按步骤分点回答，条理清晰。
4. 涉及金额、时限、审批层级等关键数字时，必须与参考资料原文一致。"""


def _build_context(hits: list[dict]) -> str:
    """把检索结果拼装成带编号、带出处的参考资料文本。"""
    blocks = []
    for i, hit in enumerate(hits, 1):
        meta = hit["metadata"]
        blocks.append(
            f"[{i}] 来源：{meta.get('source', '未知')}｜{meta.get('section', '')}\n{hit['text']}"
        )
    return "\n\n".join(blocks)


def retrieve(question: str, top_k: int | None = None) -> list[dict]:
    """只检索不生成——调试检索质量用（先保证检得准，再谈答得好）。"""
    return store.query(embed_query(question), top_k=top_k or settings.top_k)


def ask(question: str, top_k: int | None = None) -> dict:
    """完整 RAG 问答。"""
    hits = retrieve(question, top_k)
    if not hits:
        return {"answer": "知识库为空，请先上传采购文档（POST /ingest）。", "sources": []}

    context = _build_context(hits)
    response = _llm.chat.completions.create(
        model=settings.llm_model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"【参考资料】\n{context}\n\n【问题】{question}"},
        ],
        temperature=0.1,
    )
    answer = response.choices[0].message.content

    sources = [
        {
            "source": h["metadata"].get("source"),
            "section": h["metadata"].get("section"),
            "distance": round(h["distance"], 4),  # 越小越相关，可用来做阈值过滤
        }
        for h in hits
    ]
    return {"answer": answer, "sources": sources}
