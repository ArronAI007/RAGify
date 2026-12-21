import logging
import os

from fastapi import APIRouter, Depends, HTTPException

from ragify.api.dependencies import (
    PROJECT_ROOT,
    get_kb_lock,
    get_kb_manager,
    kb_write_lock,
    resolve_kb_id,
    resolve_kb_path,
    require_membership,
    require_role,
)
from ragify.api.index_jobs import get_job, get_latest_job, start_index_job
from ragify.api.schemas import ClearIndexRequest, DeleteDocRequest, IndexRequest, UpdateChunkRequest
from ragify.core.managers.kb_manager import KBManager
from ragify.core.managers.tenant_manager import Membership
from ragify.core.vectorstore.vectorstores import get_vectorstore_manager
from ragify.config import get_config
from ragify.pipelines import IndexingPipeline

router = APIRouter()
logger = logging.getLogger("ragify.api.routers.documents")

_DATASET_ROLES = ("OWNER", "ADMIN", "EDITOR", "DATASET_OPERATOR")


def _raise_500(message: str, exc: Exception):
    logger.exception(message)
    raise HTTPException(status_code=500, detail=str(exc)) from exc


def _kb_data_dir(kb_id: str) -> str:
    return os.path.join(PROJECT_ROOT, "data", kb_id)


def _validate_within(base_dir: str, path: str) -> None:
    """限制索引/删除的路径必须落在知识库自己的数据目录内。"""
    base_real = os.path.realpath(base_dir)
    path_real = os.path.realpath(path)
    if path_real != base_real and not path_real.startswith(base_real + os.sep):
        raise ValueError(f"路径不在知识库数据目录内: {path}")


@router.post("/api/tenants/{tenant_id}/index", status_code=202)
def index_documents(
    tenant_id: str,
    body: IndexRequest,
    membership: Membership = Depends(require_role(*_DATASET_ROLES)),
    manager: KBManager = Depends(get_kb_manager),
) -> dict:
    try:
        kb_id = resolve_kb_id(manager, body.kb_id, tenant_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    kb_data_dir = _kb_data_dir(kb_id)
    payload: dict = {}
    try:
        if body.directory_path:
            _validate_within(kb_data_dir, body.directory_path)
            payload["directory_path"] = body.directory_path
        elif body.file_paths:
            for path in body.file_paths:
                _validate_within(kb_data_dir, path)
            payload["file_paths"] = body.file_paths
        elif body.kb_id and os.path.isdir(kb_data_dir):
            payload["directory_path"] = kb_data_dir
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    try:
        persist_directory = resolve_kb_path(manager, kb_id, tenant_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    payload["persist_directory"] = persist_directory

    if body.clear_vectorstore is not None:
        payload["clear_vectorstore"] = body.clear_vectorstore
    elif payload.get("directory_path"):
        payload["clear_vectorstore"] = True

    def _run() -> dict:
        pipeline = IndexingPipeline()
        with get_kb_lock(kb_id):
            return pipeline.run(payload)

    job = start_index_job(tenant_id, kb_id, _run)
    if job is None:
        raise HTTPException(status_code=409, detail="该知识库正在索引中，请稍后再试")
    return job.to_dict()


@router.get("/api/tenants/{tenant_id}/index/status")
def index_status(
    tenant_id: str,
    kb_id: str | None = None,
    job_id: str | None = None,
    membership: Membership = Depends(require_membership),
    manager: KBManager = Depends(get_kb_manager),
) -> dict:
    try:
        kb_id = resolve_kb_id(manager, kb_id, tenant_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    job = get_job(job_id, tenant_id, kb_id) if job_id else get_latest_job(tenant_id, kb_id)
    if job is None:
        return {"status": "idle"}
    return job.to_dict()


@router.delete("/api/tenants/{tenant_id}/index")
def clear_index(
    tenant_id: str,
    body: ClearIndexRequest,
    membership: Membership = Depends(require_role(*_DATASET_ROLES)),
    manager: KBManager = Depends(get_kb_manager),
) -> dict:
    try:
        kb_id = resolve_kb_id(manager, body.kb_id, tenant_id)
        persist_directory = resolve_kb_path(manager, kb_id, tenant_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    vm = get_vectorstore_manager(persist_directory)

    try:
        with kb_write_lock(kb_id):
            vm.clear()
    except HTTPException:
        raise
    except Exception as e:
        _raise_500("清空向量库失败", e)
    return {"success": True}


@router.get("/api/tenants/{tenant_id}/stats")
def get_stats(
    tenant_id: str,
    kb_id: str | None = None,
    membership: Membership = Depends(require_membership),
    manager: KBManager = Depends(get_kb_manager),
) -> dict:
    try:
        persist_directory = resolve_kb_path(manager, kb_id, tenant_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    cfg = get_config()
    vm = get_vectorstore_manager(persist_directory)
    store_type = cfg.get("vectorstore.type", "unknown")
    collection_name = cfg.get("vectorstore.collection_name", "")

    try:
        doc_count = vm.get_document_count()
    except Exception as e:
        _raise_500("获取向量库统计失败", e)
    return {
        "store_type": store_type,
        "collection_name": collection_name,
        "doc_count": doc_count,
    }


@router.get("/api/tenants/{tenant_id}/documents")
def list_documents(
    tenant_id: str,
    kb_id: str | None = None,
    membership: Membership = Depends(require_membership),
    manager: KBManager = Depends(get_kb_manager),
) -> dict:
    try:
        persist_directory = resolve_kb_path(manager, kb_id, tenant_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    vm = get_vectorstore_manager(persist_directory)

    try:
        sources = vm.get_sources()
    except Exception as e:
        _raise_500("读取文档列表失败", e)
    return {"documents": sources, "total": len(sources)}


@router.delete("/api/tenants/{tenant_id}/documents")
def delete_document(
    tenant_id: str,
    body: DeleteDocRequest,
    membership: Membership = Depends(require_role(*_DATASET_ROLES)),
    manager: KBManager = Depends(get_kb_manager),
) -> dict:
    source = body.source.strip()
    if not source:
        raise HTTPException(status_code=400, detail="缺少 source 参数")

    try:
        persist_directory = resolve_kb_path(manager, body.kb_id, tenant_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    vm = get_vectorstore_manager(persist_directory)

    deleted = False
    kb_data_dir = _kb_data_dir(body.kb_id)
    candidates = [source, os.path.join(kb_data_dir, os.path.basename(source))]
    try:
        with kb_write_lock(body.kb_id):
            for candidate in candidates:
                try:
                    _validate_within(kb_data_dir, candidate)
                except ValueError:
                    continue
                if os.path.isfile(candidate):
                    os.remove(candidate)
                    deleted = True

            removed = vm.delete_by_source(source)
    except HTTPException:
        raise
    except Exception as e:
        _raise_500("删除文档失败", e)
    return {"success": True, "deleted": deleted, "chunks_removed": removed}


@router.get("/api/tenants/{tenant_id}/chunks")
def list_chunks(
    tenant_id: str,
    source: str,
    kb_id: str | None = None,
    membership: Membership = Depends(require_membership),
    manager: KBManager = Depends(get_kb_manager),
) -> dict:
    if not source.strip():
        raise HTTPException(status_code=400, detail="缺少 source 参数")

    try:
        persist_directory = resolve_kb_path(manager, kb_id, tenant_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    vm = get_vectorstore_manager(persist_directory)

    try:
        chunks = vm.get_chunks_by_source(source)
    except Exception as e:
        _raise_500("读取文档分块失败", e)
    return {"chunks": chunks, "total": len(chunks)}


@router.put("/api/tenants/{tenant_id}/chunks")
def update_chunk(
    tenant_id: str,
    body: UpdateChunkRequest,
    membership: Membership = Depends(require_role(*_DATASET_ROLES)),
    manager: KBManager = Depends(get_kb_manager),
) -> dict:
    if not body.chunk_id:
        raise HTTPException(status_code=400, detail="缺少 chunk_id 参数")

    try:
        kb_id = resolve_kb_id(manager, body.kb_id, tenant_id)
        persist_directory = resolve_kb_path(manager, kb_id, tenant_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    vm = get_vectorstore_manager(persist_directory)

    try:
        with kb_write_lock(kb_id):
            ok = vm.update_chunk_content(body.chunk_id, body.content)
    except HTTPException:
        raise
    except Exception as e:
        _raise_500("更新分块失败", e)
    return {"success": ok}
