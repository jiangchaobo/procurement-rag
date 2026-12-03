"""FastAPI 服务入口。

接口清单：
- GET  /health          健康检查 + 知识库统计 + 累计指标
- POST /ingest          上传文档（后台异步，返回 task_id）
- GET  /tasks/{id}      查询入库任务状态/结果/失败原因
- POST /ask             RAG 问答
- POST /search          只检索不生成（调试检索质量）
- GET  /metrics         累计运行指标（成功率/P95/成本）

启动：uvicorn app.main:app --reload --port 8000
"""
from __future__ import annotations

import re
import tempfile
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app import ingest, rag, store, tasks
from app.config import settings
from app.observability import aggregate
from app.state import backend

app = FastAPI(title="采购知识库 RAG 服务", version="1.1.0")

_MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 单文件 20MB 上限
_SAFE_NAME_RE = re.compile(r"[^\w\u4e00-\u9fa5.-]")


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, description="用户问题")
    top_k: int | None = Field(None, ge=1, le=20, description="检索条数，默认取配置")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "chunks_in_kb": store.count(),
        "mode": "mock" if settings.mock_mode else "real",
        "model": settings.llm_model,
        "state_backend": backend.active_mode,
    }


@app.get("/state")
def state_status():
    """查看状态后端模式与降级原因（运维排查多实例共享问题用）。"""
    return backend.status()


def _safe_filename(name: str) -> str:
    """只保留安全字符，防路径遍历（../ 和 ..\\）——修复原 f'/tmp/{filename}' 漏洞。

    同时处理 POSIX 与 Windows 两种分隔符：先取 basename，再过滤危险字符。
    """
    basename = name.replace("\\", "/").split("/")[-1]  # 兼容反斜杠
    cleaned = _SAFE_NAME_RE.sub("_", basename).lstrip(".")
    return cleaned[:120] or "upload.bin"


@app.post("/ingest")
async def ingest_doc(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
):
    """上传文档（txt/md/pdf/docx），后台异步切分+向量化，返回 task_id 供轮询。"""
    filename = _safe_filename(file.filename or "")
    if not filename.lower().endswith((".txt", ".md", ".markdown", ".pdf", ".docx")):
        raise HTTPException(400, "仅支持 txt/md/pdf/docx")

    content = await file.read(_MAX_UPLOAD_BYTES + 1)
    if len(content) > _MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"文件超过 {_MAX_UPLOAD_BYTES // 1024 // 1024}MB 上限")

    # 随机临时文件名 + 安全目录，彻底隔离用户输入与落盘路径
    with tempfile.NamedTemporaryFile(
        prefix="ingest_", suffix=Path(filename).suffix, delete=False
    ) as tmp:
        tmp.write(content)
        tmp_path = tmp.name

    task_id = tasks.create_task(filename)
    background_tasks.add_task(ingest.run_background, tmp_path, task_id, filename)
    return {"status": "入库任务已提交", "file": filename, "task_id": task_id,
            "query_url": f"/tasks/{task_id}"}


@app.get("/tasks/{task_id}")
def get_task(task_id: str):
    task = tasks.get_task(task_id)
    if not task:
        raise HTTPException(404, "任务不存在或已过期")
    return task


@app.post("/ask")
def ask(body: AskRequest):
    """RAG 问答：检索知识库 → LLM 基于资料生成答案。"""
    if len(body.question) > settings.max_question_chars:
        raise HTTPException(400, f"问题超过 {settings.max_question_chars} 字上限")
    try:
        return rag.ask(body.question, body.top_k)
    except Exception as exc:  # 统一兜底，避免堆栈泄露给前端
        raise HTTPException(500, f"问答失败: {type(exc).__name__}") from exc


@app.post("/search")
def search(body: AskRequest):
    """只检索不生成——调检索质量时看召回情况。"""
    hits = rag.retrieve(body.question, body.top_k)
    return {
        "hits": [
            {
                "text": h["text"],
                "source": h["metadata"].get("source"),
                "section": h["metadata"].get("section"),
                "distance": round(h["distance"], 4),
            }
            for h in hits
        ]
    }


@app.get("/metrics")
def metrics():
    return aggregate.report()
