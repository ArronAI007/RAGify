import logging

from fastapi import APIRouter, Depends, HTTPException

from ..dependencies import get_kb_manager, resolve_kb_path, require_membership
from ..schemas import AgenticQueryRequest, QueryRequest
from ...agentic import AgenticRAG
from ...core.exceptions import InsufficientKnowledgeError
from ...core.kb_manager import KBManager
from ...core.tenant_manager import Membership
from ...mcp import QueryPipeline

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
        persist_directory = resolve_kb_path(manager, body.kb_id, tenant_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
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
        docs_out.append({
            "page_content": doc.page_content,
            "metadata": {
                "source": doc.metadata.get("source", ""),
                "file_type": doc.metadata.get("file_type", ""),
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
        persist_directory = resolve_kb_path(manager, body.kb_id, tenant_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    agent = AgenticRAG(
        kb_id=body.kb_id,
        max_iterations=body.max_iterations,
        persist_directory=persist_directory,
    )
    try:
        return agent.run(body.query, chat_history=body.chat_history)
    except InsufficientKnowledgeError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        logger.exception("Agentic 查询失败")
        raise HTTPException(status_code=500, detail=str(e)) from e
