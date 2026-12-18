"""内存中的索引任务状态管理（单进程 uvicorn 场景，重启后任务状态丢失）。"""

import logging
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable

logger = logging.getLogger("ragify.api.index_jobs")

_MAX_JOBS = 100


@dataclass
class IndexJob:
    id: str
    tenant_id: str
    kb_id: str
    status: str = "running"  # running | succeeded | failed
    summary: dict[str, Any] | None = None
    error: str | None = None
    created_at: str = ""
    finished_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.id,
            "tenant_id": self.tenant_id,
            "kb_id": self.kb_id,
            "status": self.status,
            "summary": self.summary,
            "error": self.error,
            "created_at": self.created_at,
            "finished_at": self.finished_at,
        }


_jobs: dict[str, IndexJob] = {}
_active_jobs: dict[tuple[str, str], str] = {}
_latest_jobs: dict[tuple[str, str], str] = {}
_lock = threading.Lock()


def _prune_locked() -> None:
    if len(_jobs) <= _MAX_JOBS:
        return
    for job_id in sorted(_jobs, key=lambda jid: _jobs[jid].created_at):
        if len(_jobs) <= _MAX_JOBS:
            break
        job = _jobs[job_id]
        if job.status == "running":
            continue
        del _jobs[job_id]
        for key, latest_id in list(_latest_jobs.items()):
            if latest_id == job_id:
                del _latest_jobs[key]


def get_latest_job(tenant_id: str, kb_id: str) -> IndexJob | None:
    with _lock:
        job_id = _latest_jobs.get((tenant_id, kb_id))
        return _jobs.get(job_id) if job_id else None


def get_job(job_id: str, tenant_id: str, kb_id: str) -> IndexJob | None:
    with _lock:
        job = _jobs.get(job_id)
        if job is None or job.tenant_id != tenant_id or job.kb_id != kb_id:
            return None
        return job


def start_index_job(
    tenant_id: str, kb_id: str, runner: Callable[[], dict[str, Any] | None]
) -> IndexJob | None:
    """启动后台索引任务；同一个知识库已有任务在跑时返回 None。"""
    key = (tenant_id, kb_id)
    with _lock:
        if key in _active_jobs:
            return None
        job = IndexJob(
            id=uuid.uuid4().hex[:12],
            tenant_id=tenant_id,
            kb_id=kb_id,
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        _jobs[job.id] = job
        _active_jobs[key] = job.id
        _latest_jobs[key] = job.id
        _prune_locked()

    def _run() -> None:
        try:
            result = runner() or {}
            status, summary, error = "succeeded", result.get("indexing_summary", {}), None
        except Exception as e:
            logger.exception("索引任务 %s 失败", job.id)
            status, summary, error = "failed", None, str(e)
        with _lock:
            job.status = status
            job.summary = summary
            job.error = error
            job.finished_at = datetime.now(timezone.utc).isoformat()
            _active_jobs.pop(key, None)

    threading.Thread(target=_run, daemon=True, name=f"index-{job.id}").start()
    return job
