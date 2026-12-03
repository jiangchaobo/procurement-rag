"""知识库数据校验：替换成真实文档后先跑这个，确认能被正确解析和切分。

只做本地校验（解析+切分），不调 LLM/Embedding，零 key 可跑。
检查项：文件存在/格式支持/非空/可解析/切分有效/章节结构/块大小分布。

运行：
  python validate_data.py                    # 校验默认 docs/ 目录
  python validate_data.py /path/to/docs      # 校验指定目录或单个文件
退出码：0=全部通过；1=有阻断问题。
"""
from __future__ import annotations

import sys
from pathlib import Path

from app import chunking, loaders

SUPPORTED = (".txt", ".md", ".markdown", ".pdf", ".docx")


def validate_file(path: Path) -> tuple[bool, dict]:
    info: dict = {"file": path.name, "issues": []}
    try:
        text = loaders.load_file(str(path))
    except Exception as exc:
        return False, {**info, "issues": [f"解析失败: {type(exc).__name__}: {str(exc)[:80]}"]}

    if not text.strip():
        return False, {**info, "issues": ["文档为空"]}

    pieces = chunking.split_document(text)
    info["chars"] = len(text)
    info["chunks"] = len(pieces)
    info["sections"] = len({p["section"] for p in pieces})
    sizes = [len(p["text"]) for p in pieces]
    info["size_min"] = min(sizes) if sizes else 0
    info["size_max"] = max(sizes) if sizes else 0

    if not pieces:
        info["issues"].append("切分后无有效内容")
    if info["sections"] <= 1 and len(text) > 500:
        info["issues"].append("长文档无章节标题结构，检索引用出处效果差（建议加 Markdown 标题）")
    if sizes and max(sizes) > 3000:
        info["issues"].append(f"存在超长块({max(sizes)}字符)，建议调小 CHUNK_SIZE")
    return len(info["issues"]) == 0, info


def main() -> int:
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("docs")
    if not target.exists():
        print(f"[错误] 路径不存在: {target}")
        return 1

    files = ([target] if target.is_file() else [
        p for p in target.rglob("*") if p.suffix.lower() in SUPPORTED
    ])
    if not files:
        print(f"[错误] {target} 下没有可校验文档（支持 {SUPPORTED}）")
        return 1

    print(f"校验目标: {target}  文档数: {len(files)}\n")
    all_ok = True
    total_chunks = 0
    for path in sorted(files):
        ok, info = validate_file(path)
        all_ok &= ok
        total_chunks += info.get("chunks", 0)
        flag = "PASS" if ok else "WARN"
        print(f"[{flag}] {info['file']}: {info.get('chars', 0)}字符 / "
              f"{info.get('chunks', 0)}块 / {info.get('sections', 0)}章节")
        for issue in info["issues"]:
            print(f"       ⚠ {issue}")

    print(f"\n合计 {total_chunks} 个知识块入库。")
    if all_ok:
        print("[PASS] 数据校验通过，可运行 python -m scripts.ingest_docs 入库。")
        return 0
    print("[WARN] 存在告警项，请按提示调整文档后重新校验。")
    return 1


if __name__ == "__main__":
    sys.exit(main())
