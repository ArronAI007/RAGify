#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""/api/tenants/{tenant_id}/settings 系统设置接口测试。"""

import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from fastapi.testclient import TestClient

from ragify.api.dependencies import get_kb_manager, get_tenant_manager, get_user_manager
from ragify.api.main import app
from ragify.config.loader import ConfigLoader
from ragify.core.managers.kb_manager import KBManager
from ragify.core.security.secrets import resolve_api_key
from ragify.core.managers.tenant_manager import TenantManager
from ragify.core.managers.user_manager import UserManager
from ragify.db.models import Base, TenantAccountJoinRow
from ragify.db.session import get_engine

CONFIG_TEMPLATE = """
base:
  project_name: RAGify
llm:
  provider: dashscope
  model_name: deepseek-v3.2
  base_url: https://dashscope.aliyuncs.com/compatible-mode/v1
  temperature: 0.7
  max_tokens: 1024
  api_key_env: DASHSCOPE_API_KEY
embeddings:
  provider: dashscope
  model_name: text-embedding-v4
  base_url: https://dashscope.aliyuncs.com/compatible-mode/v1
  dimensions: 1024
  api_key_env: DASHSCOPE_API_KEY
vectorstore:
  type: faiss
  persist_directory: ./vectorstore
  collection_name: ragify_documents
  embedding_dimensions: 1024
multimodal:
  enabled: true
retrieval:
  k: 3
  score_threshold: 0.7
  chunk_size: 1000
  chunk_overlap: 100
"""


class TestSettingsRoutes(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp()
        self.db_url = f"sqlite:///{self.tmp_dir}/test.db"
        Base.metadata.create_all(bind=get_engine(self.db_url))
        self.kb_manager = KBManager(
            database_url=self.db_url,
            vectorstore_dir=Path(self.tmp_dir) / "vectorstore",
        )
        self.user_manager = UserManager(database_url=self.db_url)
        self.tenant_manager = TenantManager(database_url=self.db_url)
        app.dependency_overrides[get_kb_manager] = lambda: self.kb_manager
        app.dependency_overrides[get_user_manager] = lambda: self.user_manager
        app.dependency_overrides[get_tenant_manager] = lambda: self.tenant_manager
        self.client = TestClient(app)

        self.config_path = Path(self.tmp_dir) / "config.yaml"
        self.config_path.write_text(CONFIG_TEMPLATE, encoding="utf-8")
        self.loader = ConfigLoader(config_path=str(self.config_path))
        self._config_patch = patch("ragify.api.routers.settings.get_config", return_value=self.loader)
        self._config_patch.start()
        self._secret_patch = patch.dict(os.environ, {"RAGIFY_CONFIG_SECRET": "settings-test-secret"})
        self._secret_patch.start()

        self.owner_token = self._register("owner@example.com", "Owner")
        res = self.client.post(
            "/api/tenants", json={"name": "工作区"}, headers=self._auth(self.owner_token)
        )
        self.tenant_id = res.json()["id"]

    def tearDown(self):
        self._secret_patch.stop()
        self._config_patch.stop()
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

    def _p(self) -> str:
        return f"/api/tenants/{self.tenant_id}/settings"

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

    def _payload(self, **overrides):
        payload = {
            "llm": {
                "provider": "openai",
                "model_name": "gpt-4o-mini",
                "base_url": "https://api.openai.com/v1",
                "temperature": 0.5,
                "max_tokens": 2048,
                "api_key": "sk-plaintext-llm-123456",
            },
            "embeddings": {
                "provider": "openai",
                "model_name": "text-embedding-3-small",
                "base_url": "https://api.openai.com/v1",
                "dimensions": 1536,
                "api_key": "sk-plaintext-embed-654321",
            },
            "vectorstore": {
                "type": "faiss",
                "persist_directory": "./vectorstore",
                "collection_name": "ragify_documents",
                "embedding_dimensions": 1536,
            },
            "retrieval": {
                "k": 5,
                "score_threshold": 0.6,
                "chunk_size": 800,
                "chunk_overlap": 80,
            },
            "multimodal": {"enabled": False},
        }
        payload.update(overrides)
        return payload

    def test_get_settings_masks_env_key(self):
        with patch.dict(os.environ, {"DASHSCOPE_API_KEY": "sk-env-secret-123456"}, clear=False):
            res = self.client.get(self._p(), headers=self._auth(self.owner_token))
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertTrue(body["llm"]["api_key_set"])
        self.assertIn("****", body["llm"]["api_key_masked"])
        self.assertNotIn("sk-env-secret-123456", res.text)
        provider_ids = {p["id"] for p in body["providers"]}
        for expected in ("openai", "anthropic", "dashscope", "deepseek", "moonshot", "zhipu", "ollama"):
            self.assertIn(expected, provider_ids)
        deepseek = next(p for p in body["providers"] if p["id"] == "deepseek")
        self.assertIn("deepseek-flash", deepseek["llm_models"])
        self.assertIn("deepseek-v4-pro", deepseek["llm_models"])
        self.assertNotIn("deepseek-chat", deepseek["llm_models"])

    def test_put_settings_encrypts_api_keys_at_rest(self):
        res = self.client.put(
            self._p(), json=self._payload(), headers=self._auth(self.owner_token)
        )
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertEqual(body["llm"]["provider"], "openai")
        self.assertEqual(body["llm"]["model_name"], "gpt-4o-mini")
        self.assertEqual(body["retrieval"]["k"], 5)
        self.assertFalse(body["multimodal"]["enabled"])
        self.assertTrue(body["llm"]["api_key_set"])
        self.assertNotIn("sk-plaintext-llm-123456", res.text)
        self.assertNotIn("sk-plaintext-embed-654321", res.text)

        saved_raw = self.config_path.read_text(encoding="utf-8")
        self.assertNotIn("sk-plaintext-llm-123456", saved_raw)
        self.assertNotIn("sk-plaintext-embed-654321", saved_raw)
        encrypted = self.loader.get("llm.api_key_encrypted")
        self.assertTrue(encrypted.startswith("enc:v1:"))
        self.assertEqual(resolve_api_key(self.loader, "llm"), "sk-plaintext-llm-123456")
        self.assertEqual(resolve_api_key(self.loader, "embeddings"), "sk-plaintext-embed-654321")

    def test_put_changing_provider_without_key_clears_old_key(self):
        self.client.put(self._p(), json=self._payload(), headers=self._auth(self.owner_token))
        payload = self._payload()
        payload["llm"]["provider"] = "deepseek"
        payload["llm"]["model_name"] = "deepseek-flash"
        payload["llm"]["base_url"] = ""
        payload["llm"]["api_key"] = ""
        res = self.client.put(self._p(), json=payload, headers=self._auth(self.owner_token))
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertEqual(body["llm"]["provider"], "deepseek")
        self.assertFalse(body["llm"]["api_key_set"])
        self.assertIsNone(self.loader.get("llm.api_key_encrypted"))

    def test_put_rejects_invalid_provider_and_embedding_provider(self):
        payload = self._payload()
        payload["llm"]["provider"] = "not-exist"
        res = self.client.put(self._p(), json=payload, headers=self._auth(self.owner_token))
        self.assertEqual(res.status_code, 400)

        payload = self._payload()
        payload["embeddings"]["provider"] = "deepseek"
        res = self.client.put(self._p(), json=payload, headers=self._auth(self.owner_token))
        self.assertEqual(res.status_code, 400)
        self.assertIn("嵌入模型供应商", res.json()["detail"])

    def test_normal_member_can_read_but_cannot_update(self):
        normal_token = self._add_member("normal@example.com", "Normal", "NORMAL")
        get_res = self.client.get(self._p(), headers=self._auth(normal_token))
        self.assertEqual(get_res.status_code, 200)
        put_res = self.client.put(
            self._p(), json=self._payload(), headers=self._auth(normal_token)
        )
        self.assertEqual(put_res.status_code, 403)


if __name__ == "__main__":
    unittest.main()
