"""入库流水线：解析 → 切分 → 向量化 → 入库。

带 task_id 失败反馈：异常上抛给调用方（main.py 的后台任务包装器）写入任务状态，
用户可从 /tasks/{task_id} 看到失败原因，不再「提交后石沉大海」。
"""
from __future__ import annotations

import uuid
from pathlib import Path

from app import chunking, loaders, store, tasks
from app.config import settings
from app.embeddings import embed_texts
from app.observability import Metrics, log_event


def ingest_file(path: str, task_id: str | None = None,
                source_name: str | None = None) -> dict:
    """把一份文档完整入库，返回统计信息。失败时异常上抛。"""
    if task_id:
        tasks.update_task(task_id, "running")
    metrics = Metrics()
    source = source_name or Path(path).name

    try:
        text = loaders.load_file(path)
        if len(text) > settings.max_input_chars:
            raise ValueError(
                f"文档超过 {settings.max_input_chars} 字符上限，请拆分后上传"
            )
        if not text.strip():
            result = {"source": source, "chunks": 0, "note": "文档为空，跳过"}
            if task_id:
                tasks.update_task(task_id, "success", result=result)
            return result

        # 幂等：同源文档先删旧数据再入库
        store.delete_by_source(source)

        pieces = chunking.split_document(text)
        if not pieces:
            result = {"source": source, "chunks": 0, "note": "切分后无有效内容"}
            if task_id:
                tasks.update_task(task_id, "success", result=result)
            return result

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
        vectors = embed_texts([c["text"] for c in chunks], metrics)
        store.add_chunks(chunks, vectors)

        result = {"source": source, "chunks": len(chunks),
                  "degradations": metrics.degradations}
        log_event(metrics.trace_id, "ingest_done", source=source, chunks=len(chunks))
        if task_id:
            tasks.update_task(task_id, "success", result=result)
        return result
    except Exception as exc:
        if task_id:
            tasks.update_task(task_id, "failed", error=str(exc)[:300])
        raise


def run_background(path: str, task_id: str, source_name: str) -> None:
    """后台任务包装器：吞掉异常但写入任务状态（线程里异常不能抛给 HTTP 层）。"""
    try:
        ingest_file(path, task_id, source_name)
    except Exception:
        pass  # 错误已写入 tasks，见 ingest_file 的 except
    finally:
        # 清理临时文件
        try:
            Path(path).unlink(missing_ok=True)
        except OSError:
            pass
