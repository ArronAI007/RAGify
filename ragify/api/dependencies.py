"""FastAPI 依赖注入 + 并发安全辅助函数。

知识库路径不再写进全局配置：resolve_kb_path 只返回 persist_directory，
由调用方显式传给 VectorStoreManager / pipeline，避免并发请求互相覆盖。
写操作（索引、清空、删除/更新 chunk 等）用 get_kb_lock(kb_id) 做同知识库
内的串行保护，不再阻塞其他知识库和其他租户。
"""

import os
import threading
from contextlib import contextmanager
from pathlib import Path

import jwt
from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from ragify.core.managers.conversation_manager import ConversationManager
from ragify.core.managers.invitation_manager import InvitationManager
from ragify.core.managers.kb_manager import KBManager
from ragify.core.security.security import decode_access_token
from ragify.core.managers.tenant_manager import Membership, TenantManager
from ragify.core.managers.user_manager import User, UserManager

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

_kb_locks: dict[str, threading.RLock] = {}
_kb_locks_guard = threading.Lock()


def get_kb_lock(kb_id: str) -> threading.RLock:
    with _kb_locks_guard:
        lock = _kb_locks.get(kb_id)
        if lock is None:
            lock = threading.RLock()
            _kb_locks[kb_id] = lock
        return lock


@contextmanager
def kb_write_lock(kb_id: str):
    """写操作拿不到锁时直接 409，避免在长索引任务期间阻塞请求线程。"""
    lock = get_kb_lock(kb_id)
    if not lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="该知识库正在处理其他写操作，请稍后再试")
    try:
        yield
    finally:
        lock.release()


def get_kb_manager() -> KBManager:
    return KBManager()


def resolve_kb_path(manager: KBManager, kb_id: str | None, tenant_id: str) -> str:
    """解析 kb_id 对应的 persist_directory 并返回（不再写全局配置）。

    如果 kb_id 为 None，回退到这个工作区里第一个可用知识库——Phase 4 之后
    "第一个可用知识库"的范围收窄到当前 tenant_id 下面，不再是全局第一个。
    """
    if kb_id:
        kb = manager.get(kb_id, tenant_id)
        if kb is None:
            raise ValueError(f"知识库 '{kb_id}' 不存在")
    else:
        all_kbs = manager.list_all(tenant_id)
        if not all_kbs:
            raise ValueError("没有可用知识库，请先创建知识库")
        kb_id = all_kbs[0].id

    persist_dir = manager.get_persist_dir(tenant_id, kb_id)
    os.makedirs(persist_dir, exist_ok=True)
    return persist_dir


def resolve_kb_id(manager: KBManager, kb_id: str | None, tenant_id: str) -> str:
    if kb_id:
        kb = manager.get(kb_id, tenant_id)
        if kb is None:
            raise ValueError(f"知识库 '{kb_id}' 不存在")
        return kb.id
    all_kbs = manager.list_all(tenant_id)
    if not all_kbs:
        raise ValueError("没有可用知识库，请先创建知识库")
    return all_kbs[0].id


_bearer_scheme = HTTPBearer(auto_error=False)


def get_user_manager() -> UserManager:
    return UserManager()


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
    manager: UserManager = Depends(get_user_manager),
) -> User:
    if credentials is None:
        raise HTTPException(status_code=401, detail="缺少登录凭证")
    try:
        payload = decode_access_token(credentials.credentials)
        user_id = payload["sub"]
    except (jwt.PyJWTError, KeyError):
        raise HTTPException(status_code=401, detail="登录凭证无效或已过期")
    user = manager.get_by_id(user_id)
    if user is None:
        raise HTTPException(status_code=401, detail="用户不存在")
    return user


def get_tenant_manager() -> TenantManager:
    return TenantManager()


def get_invitation_manager() -> InvitationManager:
    return InvitationManager()


def get_conversation_manager() -> ConversationManager:
    return ConversationManager()


def require_membership(
    tenant_id: str,
    current_user: User = Depends(get_current_user),
    manager: TenantManager = Depends(get_tenant_manager),
) -> Membership:
    membership = manager.get_membership(tenant_id, current_user.id)
    if membership is None:
        raise HTTPException(status_code=403, detail="你不是这个工作区的成员")
    return membership


def require_role(*allowed_roles: str):
    def _dependency(membership: Membership = Depends(require_membership)) -> Membership:
        if membership.role not in allowed_roles:
            raise HTTPException(status_code=403, detail="没有权限执行这个操作")
        return membership
    return _dependency
