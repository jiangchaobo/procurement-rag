"""文档切分：RAG 效果的第一决定因素，比换模型重要得多。

切分策略（面试高频考点）：
1. Markdown 文档优先按标题层级切——采购 SOP 的天然边界就是章节
   （如「采购流程 > 退货退款」），切出来的块语义完整；
2. 每个章节若超过 chunk_size，再按段落/句子边界滑窗切分，带 overlap，
   防止"审批需要哪些节点"这种跨段问题被切断；
3. 每个 chunk 的 metadata 记录章节路径，回答时可引用出处。
"""
import re

from app.config import settings

_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+)$", re.MULTILINE)


def split_markdown_by_heading(text: str) -> list[dict]:
    """按 Markdown 标题切分，返回 [{text, section}]。

    section 是章节路径，例如：「采购流程 > 退货退款 > 审批规则」。
    """
    sections: list[dict] = []
    heading_path: list[tuple[int, str]] = []  # [(层级, 标题)] 维护章节栈
    buffer: list[str] = []

    def flush() -> None:
        content = "\n".join(buffer).strip()
        if content:
            section = " > ".join(title for _, title in heading_path) or "正文"
            sections.append({"text": content, "section": section})

    for line in text.splitlines():
        match = _HEADING_RE.match(line)
        if match:
            flush()
            buffer = []
            level = len(match.group(1))
            # 弹出层级 >= 当前的标题（进入子章节）
            while heading_path and heading_path[-1][0] >= level:
                heading_path.pop()
            heading_path.append((level, match.group(2).strip()))
            buffer.append(line)  # 标题行保留在正文里，模型能看到上下文
        else:
            buffer.append(line)

    flush()
    return sections


def split_long_text(text: str, size: int | None = None, overlap: int | None = None) -> list[str]:
    """超长文本兜底切分：优先按段落边界断开，段落超长再硬切（带重叠）。"""
    size = size or settings.chunk_size
    overlap = overlap or settings.chunk_overlap

    if len(text) <= size:
        return [text.strip()] if text.strip() else []

    # 先按空行（段落）拆
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]

    chunks: list[str] = []
    current = ""
    for para in paragraphs:
        # 单段超长：直接按长度滑窗硬切
        if len(para) > size:
            if current:
                chunks.append(current.strip())
                current = ""
            step = size - overlap
            for i in range(0, len(para), step):
                piece = para[i : i + size].strip()
                if piece:
                    chunks.append(piece)
            continue

        # 累计段落，满了就出一个块
        if len(current) + len(para) + 1 > size:
            chunks.append(current.strip())
            # 保留尾部 overlap，衔接上下文
            current = current[-overlap:] + "\n" + para if overlap else para
        else:
            current = f"{current}\n{para}" if current else para

    if current.strip():
        chunks.append(current.strip())
    return chunks


def split_document(text: str) -> list[dict]:
    """统一入口：markdown 按标题切，纯文本按段落兜底切。"""
    if _HEADING_RE.search(text):
        sections = split_markdown_by_heading(text)
    else:
        sections = [{"text": text, "section": "正文"}]

    # 章节内部再做长度兜底切分，metadata 沿用章节路径
    chunks: list[dict] = []
    for sec in sections:
        for piece in split_long_text(sec["text"]):
            chunks.append({"text": piece, "section": sec["section"]})
    return chunks
