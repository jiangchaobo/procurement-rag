"""文档解析：txt / markdown / pdf / docx 统一转纯文本。

采购 SOP 这类文档通常来自 Word/PDF，这里做成统一入口，
后续新增格式（如 Excel 采购价格表）只需在这里加一个分支。
"""
from pathlib import Path


def load_file(path: str) -> str:
    """按扩展名解析文件，返回纯文本。"""
    suffix = Path(path).suffix.lower()

    if suffix in (".txt", ".md", ".markdown"):
        return Path(path).read_text(encoding="utf-8")

    if suffix == ".pdf":
        from pypdf import PdfReader  # 延迟导入：只用到 pdf 时才加载

        reader = PdfReader(path)
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages)

    if suffix == ".docx":
        from docx import Document

        doc = Document(path)
        # 只取段落文本；有表格的 docx 可再遍历 doc.tables（按需扩展）
        return "\n".join(p.text for p in doc.paragraphs if p.text.strip())

    raise ValueError(f"不支持的文件类型: {suffix}（支持 txt/md/pdf/docx）")
