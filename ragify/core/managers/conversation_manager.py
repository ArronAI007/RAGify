"""智能问答会话记录管理：按租户 + 用户隔离，持久化到 SQLite。"""

import json
import uuid
from datetime import datetime, timezone

from sqlalchemy.orm import Session

from ragify.db.models import ConversationRow
from ragify.db.session import get_session


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _summary(row: ConversationRow) -> dict:
    try:
        messages = json.loads(row.messages_json or "[]")
    except ValueError:
        messages = []
    return {
        "id": row.id,
        "kb_id": row.kb_id,
        "mode": row.mode,
        "title": row.title,
        "created_at": row.created_at,
        "updated_at": row.updated_at,
        "message_count": len(messages) if isinstance(messages, list) else 0,
    }


def _detail(row: ConversationRow) -> dict:
    try:
        messages = json.loads(row.messages_json or "[]")
    except ValueError:
        messages = []
    return {
        **_summary(row),
        "messages": messages if isinstance(messages, list) else [],
    }


class ConversationManager:
    def __init__(self, database_url: str | None = None):
        self.database_url = database_url

    def _session(self) -> Session:
        return get_session(self.database_url)

    def list_conversations(self, tenant_id: str, user_id: str) -> list[dict]:
        with self._session() as session:
            rows = (
                session.query(ConversationRow)
                .filter(
                    ConversationRow.tenant_id == tenant_id,
                    ConversationRow.user_id == user_id,
                )
                .order_by(ConversationRow.updated_at.desc())
                .all()
            )
            return [_summary(row) for row in rows]

    def get_conversation(self, conversation_id: str, tenant_id: str, user_id: str) -> dict | None:
        with self._session() as session:
            row = session.get(ConversationRow, conversation_id)
            if row is None or row.tenant_id != tenant_id or row.user_id != user_id:
                return None
            return _detail(row)

    def create_conversation(
        self,
        tenant_id: str,
        user_id: str,
        kb_id: str | None,
        mode: str = "standard",
        title: str | None = None,
    ) -> dict:
        now = _now()
        with self._session() as session:
            row = ConversationRow(
                id=uuid.uuid4().hex[:12],
                tenant_id=tenant_id,
                user_id=user_id,
                kb_id=kb_id,
                mode=mode,
                title=(title or "").strip() or "新会话",
                messages_json="[]",
                created_at=now,
                updated_at=now,
            )
            session.add(row)
            session.commit()
            return _detail(row)

    def update_conversation(
        self,
        conversation_id: str,
        tenant_id: str,
        user_id: str,
        messages: list[dict],
        kb_id: str | None = None,
        mode: str | None = None,
        title: str | None = None,
    ) -> dict | None:
        with self._session() as session:
            row = session.get(ConversationRow, conversation_id)
            if row is None or row.tenant_id != tenant_id or row.user_id != user_id:
                return None
            row.messages_json = json.dumps(messages, ensure_ascii=False)
            if kb_id is not None:
                row.kb_id = kb_id
            if mode is not None:
                row.mode = mode
            if title is not None and title.strip():
                row.title = title.strip()
            elif row.title == "新会话":
                first_user = next(
                    (
                        str(m.get("content", "")).strip()
                        for m in messages
                        if isinstance(m, dict) and m.get("role") == "user" and str(m.get("content", "")).strip()
                    ),
                    "",
                )
                if first_user:
                    row.title = first_user[:30]
            row.updated_at = _now()
            session.commit()
            return _detail(row)

    def delete_conversation(self, conversation_id: str, tenant_id: str, user_id: str) -> bool:
        with self._session() as session:
            row = session.get(ConversationRow, conversation_id)
            if row is None or row.tenant_id != tenant_id or row.user_id != user_id:
                return False
            session.delete(row)
            session.commit()
            return True
