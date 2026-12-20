import logging

from fastapi import APIRouter, Depends, HTTPException

from ..dependencies import get_conversation_manager, get_kb_manager, require_membership
from ..schemas import CreateConversationRequest, UpdateConversationRequest
from ...core.conversation_manager import ConversationManager
from ...core.kb_manager import KBManager
from ...core.tenant_manager import Membership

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


@router.get("/api/tenants/{tenant_id}/conversations/{conversation_id}")
def get_conversation(
    tenant_id: str,
    conversation_id: str,
    membership: Membership = Depends(require_membership),
    manager: ConversationManager = Depends(get_conversation_manager),
) -> dict:
    conversation = manager.get_conversation(conversation_id, tenant_id, membership.user_id)
    if conversation is None:
        raise HTTPException(status_code=404, detail="会话不存在")
    return conversation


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
