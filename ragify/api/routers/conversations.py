import logging
import os

from fastapi import APIRouter, Depends, HTTPException

from ragify.api.dependencies import get_conversation_manager, get_kb_manager, require_membership
from ragify.api.schemas import CreateConversationRequest, UpdateConversationRequest
from ragify.core.managers.conversation_manager import ConversationManager
from ragify.core.managers.kb_manager import KBManager
from ragify.core.vectorstore.vectorstores import get_vectorstore_manager
from ragify.core.managers.tenant_manager import Membership

logger = logging.getLogger("ragify.api.routers.conversations")

router = APIRouter()

_VALID_MODES = {"standard", "agentic"}


def _validate_kb(manager: KBManager, kb_id: str | None, tenant_id: str) -> None:
    if kb_id and manager.get(kb_id, tenant_id) is None:
        raise HTTPException(status_code=400, detail=f"知识库 '{kb_id}' 不存在")


@router.get("/api/tenants/{tenant_id}/conversations")
def list_conversations(
    tenant_id: str,
    membership: Membership = Depends(require_membership),
    manager: ConversationManager = Depends(get_conversation_manager),
) -> dict:
    return {"conversations": manager.list_conversations(tenant_id, membership.user_id)}


@router.post("/api/tenants/{tenant_id}/conversations", status_code=201)
def create_conversation(
    tenant_id: str,
    body: CreateConversationRequest,
    membership: Membership = Depends(require_membership),
    manager: ConversationManager = Depends(get_conversation_manager),
    kb_manager: KBManager = Depends(get_kb_manager),
) -> dict:
    if body.mode not in _VALID_MODES:
        raise HTTPException(status_code=400, detail=f"无效的问答模式: {body.mode}")
    _validate_kb(kb_manager, body.kb_id, tenant_id)
    return manager.create_conversation(
        tenant_id, membership.user_id, body.kb_id, body.mode, body.title
    )


def _enrich_conversation_sources(
    conversation: dict, tenant_id: str, kb_manager: KBManager
) -> dict:
    """为历史会话中缺少分块内容的引用，按文档路径 + 分块号从向量库反查补齐。"""
    fallback_kb_id = conversation.get("kb_id")
    kb_cache: dict[str, object] = {}

    def _get_kb(kb_id: str | None):
        if not kb_id:
            return None
        if kb_id not in kb_cache:
            kb_cache[kb_id] = kb_manager.get(kb_id, tenant_id)
        return kb_cache[kb_id]

    for message in conversation.get("messages", []) or []:
        if not isinstance(message, dict):
            continue
        for source in message.get("sources", []) or []:
            if not isinstance(source, dict):
                continue
            kb_id = source.get("kb_id") or fallback_kb_id
            kb = _get_kb(kb_id)
            if kb is not None:
                if not source.get("kb_id"):
                    source["kb_id"] = kb_id
                if not source.get("kb_name"):
                    source["kb_name"] = kb.name
            path = source.get("source") or ""
            if path and not source.get("document"):
                source["document"] = os.path.basename(path)
            if (
                not source.get("content")
                and path
                and isinstance(source.get("chunk_index"), int)
                and kb_id
                and kb is not None
            ):
                try:
                    persist_dir = kb_manager.get_persist_dir(tenant_id, kb_id)
                    vm = get_vectorstore_manager(persist_dir)
                    content = vm.get_chunk_content(path, source["chunk_index"])
                    if content:
                        source["content"] = content
                except Exception as e:
                    logger.warning("补齐会话分块内容失败 %s#%s: %s", path, source.get("chunk_index"), e)
    return conversation


@router.get("/api/tenants/{tenant_id}/conversations/{conversation_id}")
def get_conversation(
    tenant_id: str,
    conversation_id: str,
    membership: Membership = Depends(require_membership),
    manager: ConversationManager = Depends(get_conversation_manager),
    kb_manager: KBManager = Depends(get_kb_manager),
) -> dict:
    conversation = manager.get_conversation(conversation_id, tenant_id, membership.user_id)
    if conversation is None:
        raise HTTPException(status_code=404, detail="会话不存在")
    return _enrich_conversation_sources(conversation, tenant_id, kb_manager)


@router.put("/api/tenants/{tenant_id}/conversations/{conversation_id}")
def update_conversation(
    tenant_id: str,
    conversation_id: str,
    body: UpdateConversationRequest,
    membership: Membership = Depends(require_membership),
    manager: ConversationManager = Depends(get_conversation_manager),
    kb_manager: KBManager = Depends(get_kb_manager),
) -> dict:
    if body.mode is not None and body.mode not in _VALID_MODES:
        raise HTTPException(status_code=400, detail=f"无效的问答模式: {body.mode}")
    _validate_kb(kb_manager, body.kb_id, tenant_id)
    for msg in body.messages:
        if not isinstance(msg, dict) or msg.get("role") not in ("user", "assistant"):
            raise HTTPException(status_code=400, detail="消息格式不正确")
    conversation = manager.update_conversation(
        conversation_id,
        tenant_id,
        membership.user_id,
        body.messages,
        kb_id=body.kb_id,
        mode=body.mode,
        title=body.title,
    )
    if conversation is None:
        raise HTTPException(status_code=404, detail="会话不存在")
    return conversation


@router.delete("/api/tenants/{tenant_id}/conversations/{conversation_id}")
def delete_conversation(
    tenant_id: str,
    conversation_id: str,
    membership: Membership = Depends(require_membership),
    manager: ConversationManager = Depends(get_conversation_manager),
) -> dict:
    ok = manager.delete_conversation(conversation_id, tenant_id, membership.user_id)
    if not ok:
        raise HTTPException(status_code=404, detail="会话不存在")
    return {"success": True}
