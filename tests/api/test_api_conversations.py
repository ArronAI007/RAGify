#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""/api/tenants/{tenant_id}/conversations 会话记录接口测试。"""

import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from fastapi.testclient import TestClient

from ragify.api.dependencies import (
    get_conversation_manager,
    get_kb_manager,
    get_tenant_manager,
    get_user_manager,
)
from ragify.api.main import app
from ragify.core.managers.conversation_manager import ConversationManager
from ragify.core.managers.kb_manager import KBManager
from ragify.core.managers.tenant_manager import TenantManager
from ragify.core.managers.user_manager import UserManager
from ragify.db.models import Base, TenantAccountJoinRow
from ragify.db.session import get_engine


class TestConversationRoutes(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp()
        self.db_url = f"sqlite:///{self.tmp_dir}/test.db"
        Base.metadata.create_all(bind=get_engine(self.db_url))
        self.kb_manager = KBManager(
            database_url=self.db_url,
            vectorstore_dir=Path(self.tmp_dir) / "vectorstore",
        )
        self.conv_manager = ConversationManager(database_url=self.db_url)
        self.user_manager = UserManager(database_url=self.db_url)
        self.tenant_manager = TenantManager(database_url=self.db_url)
        app.dependency_overrides[get_kb_manager] = lambda: self.kb_manager
        app.dependency_overrides[get_conversation_manager] = lambda: self.conv_manager
        app.dependency_overrides[get_user_manager] = lambda: self.user_manager
        app.dependency_overrides[get_tenant_manager] = lambda: self.tenant_manager
        self.client = TestClient(app)

        self.owner_token = self._register("owner@example.com", "Owner")
        res = self.client.post(
            "/api/tenants", json={"name": "工作区"}, headers=self._auth(self.owner_token)
        )
        self.tenant_id = res.json()["id"]
        self.kb = self.kb_manager.create("默认知识库", "", self.tenant_id)

    def tearDown(self):
        app.dependency_overrides.clear()
        get_engine.cache_clear()
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def _register(self, email: str, name: str) -> str:
        res = self.client.post("/api/auth/register", json={
            "email": email, "password": "password123", "name": name,
        })
        return res.json()["access_token"]

    def _auth(self, token: str) -> dict:
        return {"Authorization": f"Bearer {token}"}

    def _base(self) -> str:
        return f"/api/tenants/{self.tenant_id}/conversations"

    def _add_member(self, email: str, name: str, role: str) -> str:
        token = self._register(email, name)
        user_id = self.user_manager.get_by_email(email).id
        import uuid
        from datetime import datetime, timezone
        with self.tenant_manager._session() as session:
            session.add(TenantAccountJoinRow(
                id=uuid.uuid4().hex[:12], tenant_id=self.tenant_id, user_id=user_id,
                role=role, created_at=datetime.now(timezone.utc).isoformat(),
            ))
            session.commit()
        return token

    def _create(self, mode: str = "standard", kb_id: str | None = None) -> dict:
        res = self.client.post(
            self._base(),
            json={"kb_id": kb_id or self.kb.id, "mode": mode},
            headers=self._auth(self.owner_token),
        )
        self.assertEqual(res.status_code, 201)
        return res.json()

    def test_create_update_get_delete(self):
        conv = self._create()
        self.assertEqual(conv["title"], "新会话")
        self.assertEqual(conv["messages"], [])

        messages = [
            {"id": "m1", "role": "user", "content": "什么是 RAG？", "timestamp": "2026-12-20T10:00:00Z"},
            {
                "id": "m2",
                "role": "assistant",
                "content": "RAG 是检索增强生成 [来源: a.pdf]",
                "sources": [{"source": "/data/a.pdf", "score": 0.9}],
                "tool_calls": [{"tool": "retrieve_docs", "input": {}, "output": "ok", "iteration": 1}],
                "timestamp": "2026-12-20T10:00:01Z",
            },
        ]
        res = self.client.put(
            f"{self._base()}/{conv['id']}",
            json={"messages": messages, "mode": "agentic"},
            headers=self._auth(self.owner_token),
        )
        self.assertEqual(res.status_code, 200)
        updated = res.json()
        self.assertEqual(updated["title"], "什么是 RAG？")
        self.assertEqual(updated["mode"], "agentic")
        self.assertEqual(updated["message_count"], 2)

        res = self.client.get(
            f"{self._base()}/{conv['id']}", headers=self._auth(self.owner_token)
        )
        self.assertEqual(res.status_code, 200)
        detail = res.json()
        self.assertEqual(len(detail["messages"]), 2)
        self.assertEqual(detail["messages"][0], messages[0])
        assistant_msg = detail["messages"][1]
        self.assertEqual(assistant_msg["content"], messages[1]["content"])
        # 读取时按会话所属知识库补齐引用里的知识库名与文档名
        source = assistant_msg["sources"][0]
        self.assertEqual(source["kb_name"], "默认知识库")
        self.assertEqual(source["document"], "a.pdf")

        res = self.client.delete(
            f"{self._base()}/{conv['id']}", headers=self._auth(self.owner_token)
        )
        self.assertEqual(res.status_code, 200)
        self.assertEqual(
            self.client.get(
                f"{self._base()}/{conv['id']}", headers=self._auth(self.owner_token)
            ).status_code,
            404,
        )

    @patch("ragify.api.routers.conversations.get_vectorstore_manager")
    def test_get_conversation_backfills_chunk_content(self, mock_get_vm):
        mock_vm = MagicMock()
        mock_vm.get_chunk_content.return_value = "这是旧会话引用的分块原文"
        mock_get_vm.return_value = mock_vm
        conv = self._create()
        messages = [
            {"id": "u1", "role": "user", "content": "问题", "timestamp": "2026-12-20T10:00:00Z"},
            {
                "id": "a1",
                "role": "assistant",
                "content": "答案",
                "sources": [{
                    "source": "/data/3adcbcecac01/a.pdf",
                    "chunk_index": 5,
                    "chunk_total": 10,
                    "score": 0.8,
                }],
                "timestamp": "2026-12-20T10:00:01Z",
            },
        ]
        self.client.put(
            f"{self._base()}/{conv['id']}",
            json={"messages": messages},
            headers=self._auth(self.owner_token),
        )
        res = self.client.get(
            f"{self._base()}/{conv['id']}", headers=self._auth(self.owner_token)
        )
        self.assertEqual(res.status_code, 200)
        source = res.json()["messages"][1]["sources"][0]
        self.assertEqual(source["content"], "这是旧会话引用的分块原文")
        self.assertEqual(source["kb_name"], "默认知识库")
        self.assertEqual(source["document"], "a.pdf")
        mock_vm.get_chunk_content.assert_called_once_with("/data/3adcbcecac01/a.pdf", 5)

    def test_list_sorted_by_updated_at_desc(self):
        first = self._create()
        time.sleep(0.01)
        second = self._create()
        res = self.client.get(self._base(), headers=self._auth(self.owner_token))
        ids = [c["id"] for c in res.json()["conversations"]]
        self.assertEqual(ids, [second["id"], first["id"]])

        time.sleep(0.01)
        self.client.put(
            f"{self._base()}/{first['id']}",
            json={"messages": [{"id": "m1", "role": "user", "content": "更新后"}]},
            headers=self._auth(self.owner_token),
        )
        res = self.client.get(self._base(), headers=self._auth(self.owner_token))
        ids = [c["id"] for c in res.json()["conversations"]]
        self.assertEqual(ids, [first["id"], second["id"]])

    def test_conversations_isolated_per_user(self):
        conv = self._create()
        other_token = self._add_member("other@example.com", "Other", "NORMAL")

        res = self.client.get(self._base(), headers=self._auth(other_token))
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["conversations"], [])

        res = self.client.get(
            f"{self._base()}/{conv['id']}", headers=self._auth(other_token)
        )
        self.assertEqual(res.status_code, 404)
        res = self.client.delete(
            f"{self._base()}/{conv['id']}", headers=self._auth(other_token)
        )
        self.assertEqual(res.status_code, 404)

    def test_validation(self):
        res = self.client.post(
            self._base(), json={"kb_id": self.kb.id, "mode": "bad"},
            headers=self._auth(self.owner_token),
        )
        self.assertEqual(res.status_code, 400)

        res = self.client.post(
            self._base(), json={"kb_id": "not-exist", "mode": "standard"},
            headers=self._auth(self.owner_token),
        )
        self.assertEqual(res.status_code, 400)

        conv = self._create()
        res = self.client.put(
            f"{self._base()}/{conv['id']}",
            json={"messages": [{"id": "x", "role": "system", "content": "bad"}]},
            headers=self._auth(self.owner_token),
        )
        self.assertEqual(res.status_code, 400)

    def test_requires_token(self):
        res = self.client.get(self._base())
        self.assertEqual(res.status_code, 401)


if __name__ == "__main__":
    unittest.main()
