"""批量入库脚本：把 docs/ 目录下的文档全部导入知识库。

用法：python -m scripts.ingest_docs [目录]  （默认 ./docs）
"""
import sys
from pathlib import Path

# 允许直接运行：把项目根目录加进 sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import ingest  # noqa: E402

def main() -> None:
    target_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("./docs")
    files = [
        p for p in target_dir.rglob("*")
        if p.suffix.lower() in (".txt", ".md", ".markdown", ".pdf", ".docx")
    ]
    if not files:
        print(f"[跳过] {target_dir} 下没有可入库的文档")
        return

    print(f"共 {len(files)} 份文档待入库")
    for path in files:
        result = ingest.ingest_file(str(path))
        print(f"[完成] {result['source']}: 切分 {result['chunks']} 块 {result.get('note', '')}")
    print("全部入库完成。运行服务后 POST /ask 即可提问。")


if __name__ == "__main__":
    main()
