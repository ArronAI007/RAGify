import logging
import os

from fastapi import APIRouter, Depends, HTTPException

from ragify.api.dependencies import get_kb_manager, resolve_kb_id, resolve_kb_path, require_membership
from ragify.api.schemas import AgenticQueryRequest, QueryRequest
from ragify.agents.agentic import AgenticRAG
from ragify.core.exceptions import InsufficientKnowledgeError
from ragify.core.managers.kb_manager import KBManager
from ragify.core.managers.tenant_manager import Membership
from ragify.pipelines import QueryPipeline

router = APIRouter()
logger = logging.getLogger("ragify.api.routers.query")


@router.post("/api/tenants/{tenant_id}/query")
def query(
    tenant_id: str,
    body: QueryRequest,
    membership: Membership = Depends(require_membership),
    manager: KBManager = Depends(get_kb_manager),
) -> dict:
    try:
        kb_id = resolve_kb_id(manager, body.kb_id, tenant_id)
        persist_directory = resolve_kb_path(manager, kb_id, tenant_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    kb = manager.get(kb_id, tenant_id)
    kb_name = kb.name if kb else ""
    pipeline = QueryPipeline()

    try:
        result = pipeline.run({
            "query": body.query,
            "k": body.k,
            "score_threshold": body.score_threshold,
            "persist_directory": persist_directory,
        })
    except InsufficientKnowledgeError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        logger.exception("查询失败")
        raise HTTPException(status_code=500, detail=str(e)) from e

    retrieved = result.get("retrieved_documents", [])
    docs_out = []
    for doc in retrieved:
        source = doc.metadata.get("source", "")
        docs_out.append({
            "page_content": doc.page_content,
            "metadata": {
                "source": source,
                "document": os.path.basename(source) if source else "",
                "kb_id": kb_id,
                "kb_name": kb_name,
                "file_type": doc.metadata.get("file_type", ""),
                "chunk_index": doc.metadata.get("chunk_index"),
                "chunk_total": doc.metadata.get("chunk_total"),
                "retrieval_score": doc.metadata.get("retrieval_score", 0),
            },
        })

    return {
        "response": result.get("response", ""),
        "response_generated": result.get("response_generated", False),
        "retrieved_documents": docs_out,
        "query_summary": result.get("query_summary", {}),
    }


@router.post("/api/tenants/{tenant_id}/query/agentic")
def agentic_query(
    tenant_id: str,
    body: AgenticQueryRequest,
    membership: Membership = Depends(require_membership),
    manager: KBManager = Depends(get_kb_manager),
) -> dict:
    try:
        kb_id = resolve_kb_id(manager, body.kb_id, tenant_id)
        persist_directory = resolve_kb_path(manager, kb_id, tenant_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    kb = manager.get(kb_id, tenant_id)
    kb_name = kb.name if kb else ""

    agent = AgenticRAG(
        kb_id=kb_id,
        max_iterations=body.max_iterations,
        persist_directory=persist_directory,
    )
    try:
        result = agent.run(body.query, chat_history=body.chat_history)
    except InsufficientKnowledgeError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        logger.exception("Agentic 查询失败")
        raise HTTPException(status_code=500, detail=str(e)) from e

    enriched_sources = []
    for source in result.get("sources", []) or []:
        src = source.get("source", "")
        enriched_sources.append({
            **source,
            "document": source.get("document") or (os.path.basename(src) if src else ""),
            "kb_id": kb_id,
            "kb_name": kb_name,
        })
    result["sources"] = enriched_sources
    return result
