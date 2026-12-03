"""向量库封装：Chroma 的增删查。

为什么封装一层而不是直接在业务代码里调 chromadb：
1. 换向量库（如生产换 pgvector/Milvus）只改这个文件；
2. 接口语义按业务命名（add_chunks/query），可读性好。

修复点：空库时 query 直接返回 []，不再用 count() or 1 查 1 条产生脏数据。
"""
import chromadb
from chromadb.config import Settings as ChromaSettings

from app.config import settings

# 关闭匿名遥测：避免离线环境 posthog 报错噪音，也避免数据外发
_client = (
    chromadb.EphemeralClient(
        settings=ChromaSettings(anonymized_telemetry=False),
    )
    if settings.chroma_in_memory
    else chromadb.PersistentClient(
        path=settings.chroma_dir,
        settings=ChromaSettings(anonymized_telemetry=False),
    )
)
_collection = _client.get_or_create_collection(
    name=settings.collection_name,
    metadata={"hnsw:space": "cosine"},  # 余弦相似度，中文语义检索常用
)


def add_chunks(chunks: list[dict], vectors: list[list[float]]) -> None:
    """批量写入向量块。chunks 元素: {id, text, metadata:{source, section}}。"""
    if not chunks:
        return
    _collection.add(
        ids=[c["id"] for c in chunks],
        documents=[c["text"] for c in chunks],
        metadatas=[c["metadata"] for c in chunks],
        embeddings=vectors,
    )


def query(vector: list[float], top_k: int = 5) -> list[dict]:
    """按向量检索最相似的 top_k 块，返回 [{text, metadata, distance}]。

    distance 是余弦距离：越小越相似。空库返回 []。
    """
    total = _collection.count()
    if total == 0:
        return []  # 修复：空库不再查 1 条
    result = _collection.query(
        query_embeddings=[vector],
        n_results=min(top_k, total),
        include=["documents", "metadatas", "distances"],
    )
    hits: list[dict] = []
    docs = result.get("documents", [[]])[0]
    metas = result.get("metadatas", [[]])[0]
    dists = result.get("distances", [[]])[0]
    for text, meta, dist in zip(docs, metas, dists):
        hits.append({"text": text, "metadata": meta, "distance": float(dist)})
    return hits


def delete_by_source(source: str) -> None:
    """按来源文件删除所有块——同源文档重新入库前调用，保证幂等。"""
    _collection.delete(where={"source": source})


def count() -> int:
    """当前库内块总数。"""
    return _collection.count()
