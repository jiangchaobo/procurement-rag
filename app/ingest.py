"""入库流水线：解析 → 切分 → 向量化 → 入库。

生产化提示：当前同步执行。如果文档多、解析慢（PDF 抽取耗时），
应把这一步丢进消息队列异步消费——你熟 RabbitMQ，
FastAPI 里先用 BackgroundTasks 过渡（见 main.py），架构演进时替换成 MQ 即可。
"""
import uuid
from pathlib import Path

from app import chunking, loaders, store
from app.config import settings
from app.embeddings import embed_texts


def ingest_file(path: str) -> dict:
    """把一份文档完整入库，返回统计信息。"""
    source = Path(path).name
    text = loaders.load_file(path)

    if not text.strip():
        return {"source": source, "chunks": 0, "note": "文档为空，跳过"}

    # 幂等：同源文档先删旧数据再入库，避免重复推送造成检索冗余
    store.delete_by_source(source)

    pieces = chunking.split_document(text)
    if not pieces:
        return {"source": source, "chunks": 0, "note": "切分后无有效内容"}

    chunks = [
        {
            "id": uuid.uuid4().hex,
            "text": piece["text"],
            "metadata": {
                "source": source,
                "section": piece["section"],
                "chunk_size": settings.chunk_size,
            },
        }
        for piece in pieces
    ]

    vectors = embed_texts([c["text"] for c in chunks])
    store.add_chunks(chunks, vectors)
    return {"source": source, "chunks": len(chunks)}
