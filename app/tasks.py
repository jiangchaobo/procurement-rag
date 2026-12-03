"""入库任务状态注册表：修复 BackgroundTasks 无失败反馈的问题。

每个上传返回 task_id，前端可轮询 GET /tasks/{task_id} 看进度和结果。
状态存 StateBackend：单实例用 memory，多实例切 Redis 共享（见 app/state.py）。
"""
from __future__ import annotations

import time
import uuid
from typing import Any

from app.config import settings
from app.state import backend

_PREFIX = "task:"


def create_task(filename: str) -> str:
    """创建任务，返回 task_id。"""
    task_id = uuid.uuid4().hex
    backend.kv_set(
        _PREFIX + task_id,
        {
            "task_id": task_id,
            "file": filename,
            "status": "pending",  # pending / running / success / failed
            "created_at": time.time(),
            "result": None,
            "error": None,
        },
        ttl=settings.task_ttl_seconds,
    )
    return task_id


def update_task(task_id: str, status: str, *, result: Any = None,
                error: str | None = None) -> None:
    key = _PREFIX + task_id
    task = backend.kv_get(key)
    if task is None:
        return
    task["status"] = status
    if result is not None:
        task["result"] = result
    if error is not None:
        task["error"] = error
    backend.kv_set(key, task, ttl=settings.task_ttl_seconds)


def get_task(task_id: str) -> dict[str, Any] | None:
    return backend.kv_get(_PREFIX + task_id)
