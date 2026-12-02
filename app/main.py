"""FastAPI 服务入口。

接口清单：
- GET  /health   健康检查 + 知识库统计
- POST /ingest   上传文档入库（BackgroundTasks 异步处理）
- POST /ask      RAG 问答
- POST /search   只检索不生成（调试检索质量）

启动：uvicorn app.main:app --reload --port 8000
"""
from fastapi import BackgroundTasks, FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app import ingest, rag, store

app = FastAPI(title="采购知识库 RAG 服务", version="1.0.0")


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, description="用户问题")
    top_k: int | None = Field(None, ge=1, le=20, description="检索条数，默认取配置")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "chunks_in_kb": store.count(),
    }


@app.post("/ingest")
async def ingest_doc(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
):
    """上传文档（txt/md/pdf/docx），后台异步完成切分和向量化。

    异步的原因：PDF 解析 + 向量化是 IO/CPU 密集操作，同步会拖慢接口。
    规模大了以后，把 ingest_file 换成 RabbitMQ 消费者即可，接口不用动。
    """
    suffix = (file.filename or "").lower()
    if not suffix.endswith((".txt", ".md", ".markdown", ".pdf", ".docx")):
        raise HTTPException(400, "仅支持 txt/md/pdf/docx")

    # 落盘到临时目录（生产环境用对象存储，这里从简）
    tmp_path = f"/tmp/{file.filename}"
    content = await file.read()
    with open(tmp_path, "wb") as f:
        f.write(content)

    background_tasks.add_task(ingest.ingest_file, tmp_path)
    return {"status": "入库任务已提交", "file": file.filename}


@app.post("/ask", response_model=None)
def ask(body: AskRequest):
    """RAG 问答：检索知识库 → LLM 基于资料生成答案。"""
    try:
        return rag.ask(body.question, body.top_k)
    except Exception as exc:  # 统一兜底，避免堆栈泄露给前端
        raise HTTPException(500, f"问答失败: {exc}") from exc


@app.post("/search")
def search(body: AskRequest):
    """只检索不生成——调检索质量（切分/参数）时用它看召回情况。"""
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
