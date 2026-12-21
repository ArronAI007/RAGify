#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""/api/tenants/{tenant_id}/{index,stats,documents,chunks} 路由测试。"""

import shutil
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from fastapi.testclient import TestClient

from ragify.api.dependencies import get_kb_manager, get_tenant_manager, get_user_manager
from ragify.api.main import app
from ragify.core.managers.kb_manager import KBManager
from ragify.core.managers.tenant_manager import TenantManager
from ragify.core.managers.user_manager import UserManager
from ragify.db.models import Base, TenantAccountJoinRow
from ragify.db.session import get_engine


class TestDocumentsRoutes(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp()
        self.db_url = f"sqlite:///{self.tmp_dir}/test.db"
        Base.metadata.create_all(bind=get_engine(self.db_url))
        self.manager = KBManager(
            database_url=self.db_url,
            vectorstore_dir=Path(self.tmp_dir) / "vectorstore",
        )
        self.user_manager = UserManager(database_url=self.db_url)
        self.tenant_manager = TenantManager(database_url=self.db_url)
        app.dependency_overrides[get_kb_manager] = lambda: self.manager
        app.dependency_overrides[get_user_manager] = lambda: self.user_manager
        app.dependency_overrides[get_tenant_manager] = lambda: self.tenant_manager
        self.client = TestClient(app)

        self.project_root = Path(self.tmp_dir) / "project_root_stub"
        self._project_root_patch = patch(
            "ragify.api.routers.documents.PROJECT_ROOT", str(self.project_root)
        )
        self._project_root_patch.start()

        self.owner_token = self._register("owner@example.com", "Owner")
        tenant_res = self.client.post("/api/tenants", json={"name": "工作区"}, headers=self._auth(self.owner_token))
        self.tenant_id = tenant_res.json()["id"]
        self.kb = self.manager.create("默认知识库", "", self.tenant_id)
        self.kb_data_dir = self.project_root / "data" / self.kb.id
        self.kb_data_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self):
        self._project_root_patch.stop()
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

    def _p(self, path: str) -> str:
        return f"/api/tenants/{self.tenant_id}{path}"

    def _wait_for_index(self, kb_id: str, job_id: str | None = None, timeout: float = 5.0) -> dict:
        params = {"kb_id": kb_id}
        if job_id:
            params["job_id"] = job_id
        deadline = time.time() + timeout
        body: dict = {}
        while time.time() < deadline:
            res = self.client.get(
                self._p("/index/status"), params=params, headers=self._auth(self.owner_token)
            )
            self.assertEqual(res.status_code, 200)
            body = res.json()
            if body.get("status") in ("succeeded", "failed"):
                return body
            time.sleep(0.02)
        self.fail(f"索引任务未在超时内结束: {body}")

    @patch("ragify.api.routers.documents.IndexingPipeline")
    def test_index_with_directory_path(self, mock_pipeline_cls):
        mock_pipeline = MagicMock()
        mock_pipeline.run.return_value = {"indexing_summary": {"total_documents_indexed": 2}}
        mock_pipeline_cls.return_value = mock_pipeline

        dir_path = str(self.kb_data_dir / "docs")
        res = self.client.post(self._p("/index"), json={
            "directory_path": dir_path, "kb_id": self.kb.id,
        }, headers=self._auth(self.owner_token))

        self.assertEqual(res.status_code, 202)
        status_body = self._wait_for_index(self.kb.id, res.json()["job_id"])
        self.assertEqual(status_body["status"], "succeeded")
        self.assertEqual(status_body["summary"]["total_documents_indexed"], 2)
        called_payload = mock_pipeline.run.call_args[0][0]
        self.assertEqual(called_payload["directory_path"], dir_path)
        self.assertTrue(called_payload["clear_vectorstore"])

    @patch("ragify.api.routers.documents.IndexingPipeline")
    def test_index_with_file_paths_does_not_default_clear_vectorstore(self, mock_pipeline_cls):
        mock_pipeline = MagicMock()
        mock_pipeline.run.return_value = {"indexing_summary": {"total_documents_indexed": 1}}
        mock_pipeline_cls.return_value = mock_pipeline

        file_path = str(self.kb_data_dir / "file.txt")
        res = self.client.post(self._p("/index"), json={
            "file_paths": [file_path], "kb_id": self.kb.id,
        }, headers=self._auth(self.owner_token))

        self.assertEqual(res.status_code, 202)
        status_body = self._wait_for_index(self.kb.id, res.json()["job_id"])
        self.assertEqual(status_body["status"], "succeeded")
        called_payload = mock_pipeline.run.call_args[0][0]
        self.assertEqual(called_payload["file_paths"], [file_path])
        self.assertNotIn("clear_vectorstore", called_payload)

    @patch("ragify.api.routers.documents.IndexingPipeline")
    def test_index_failure_recorded_in_status(self, mock_pipeline_cls):
        mock_pipeline = MagicMock()
        mock_pipeline.run.side_effect = RuntimeError("boom")
        mock_pipeline_cls.return_value = mock_pipeline

        res = self.client.post(self._p("/index"), json={
            "file_paths": [str(self.kb_data_dir / "a.txt")], "kb_id": self.kb.id,
        }, headers=self._auth(self.owner_token))

        self.assertEqual(res.status_code, 202)
        status_body = self._wait_for_index(self.kb.id, res.json()["job_id"])
        self.assertEqual(status_body["status"], "failed")
        self.assertIn("boom", status_body["error"])

    @patch("ragify.api.routers.documents.IndexingPipeline")
    def test_concurrent_index_for_same_kb_rejected(self, mock_pipeline_cls):
        started = threading.Event()
        release = threading.Event()

        def slow_run(payload):
            started.set()
            release.wait(5)
            return {"indexing_summary": {"total_documents_indexed": 1}}

        mock_pipeline = MagicMock()
        mock_pipeline.run.side_effect = slow_run
        mock_pipeline_cls.return_value = mock_pipeline
        file_path = str(self.kb_data_dir / "a.txt")

        try:
            first = self.client.post(self._p("/index"), json={
                "file_paths": [file_path], "kb_id": self.kb.id,
            }, headers=self._auth(self.owner_token))
            self.assertEqual(first.status_code, 202)
            self.assertTrue(started.wait(2))

            second = self.client.post(self._p("/index"), json={
                "file_paths": [file_path], "kb_id": self.kb.id,
            }, headers=self._auth(self.owner_token))
            self.assertEqual(second.status_code, 409)
        finally:
            release.set()

        status_body = self._wait_for_index(self.kb.id, first.json()["job_id"])
        self.assertEqual(status_body["status"], "succeeded")

    def test_index_status_idle_when_no_job(self):
        res = self.client.get(
            self._p("/index/status"), params={"kb_id": self.kb.id},
            headers=self._auth(self.owner_token),
        )
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json(), {"status": "idle"})

    def test_index_status_requires_token(self):
        res = self.client.get(self._p("/index/status"), params={"kb_id": self.kb.id})
        self.assertEqual(res.status_code, 401)

    @patch("ragify.api.routers.documents.IndexingPipeline")
    def test_index_rejects_path_outside_kb_data_dir(self, mock_pipeline_cls):
        outside = Path(self.tmp_dir) / "outside.txt"
        outside.write_text("secret")

        dir_res = self.client.post(self._p("/index"), json={
            "directory_path": str(Path(self.tmp_dir)), "kb_id": self.kb.id,
        }, headers=self._auth(self.owner_token))
        self.assertEqual(dir_res.status_code, 400)

        file_res = self.client.post(self._p("/index"), json={
            "file_paths": [str(outside)], "kb_id": self.kb.id,
        }, headers=self._auth(self.owner_token))
        self.assertEqual(file_res.status_code, 400)
        mock_pipeline_cls.assert_not_called()

    @patch("ragify.api.routers.documents.IndexingPipeline")
    def test_index_falls_back_to_kb_data_dir_when_no_path_or_files_given(self, mock_pipeline_cls):
        mock_pipeline = MagicMock()
        mock_pipeline.run.return_value = {"indexing_summary": {"total_documents_indexed": 0}}
        mock_pipeline_cls.return_value = mock_pipeline

        res = self.client.post(
            self._p("/index"), json={"kb_id": self.kb.id}, headers=self._auth(self.owner_token)
        )

        self.assertEqual(res.status_code, 202)
        status_body = self._wait_for_index(self.kb.id, res.json()["job_id"])
        self.assertEqual(status_body["status"], "succeeded")
        called_payload = mock_pipeline.run.call_args[0][0]
        self.assertEqual(called_payload["directory_path"], str(self.kb_data_dir))
        self.assertTrue(called_payload["clear_vectorstore"])

    @patch("ragify.api.routers.documents.get_vectorstore_manager")
    def test_clear_index(self, mock_vsm_cls):
        mock_vsm = MagicMock()
        mock_vsm_cls.return_value = mock_vsm

        res = self.client.request(
            "DELETE", self._p("/index"), json={"kb_id": self.kb.id}, headers=self._auth(self.owner_token)
        )

        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json(), {"success": True})
        mock_vsm.clear.assert_called_once()

    @patch("ragify.api.routers.documents.get_vectorstore_manager")
    def test_get_stats(self, mock_vsm_cls):
        mock_vsm = MagicMock()
        mock_vsm.get_document_count.return_value = 5
        mock_vsm_cls.return_value = mock_vsm

        res = self.client.get(self._p(f"/stats?kb_id={self.kb.id}"), headers=self._auth(self.owner_token))

        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["doc_count"], 5)

    @patch("ragify.api.routers.documents.get_vectorstore_manager")
    def test_list_documents(self, mock_vsm_cls):
        mock_vsm = MagicMock()
        mock_vsm.get_sources.return_value = [{"name": "a.txt", "source": "a.txt"}]
        mock_vsm_cls.return_value = mock_vsm

        res = self.client.get(self._p(f"/documents?kb_id={self.kb.id}"), headers=self._auth(self.owner_token))

        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["total"], 1)

    @patch("ragify.api.routers.documents.get_vectorstore_manager")
    def test_delete_document(self, mock_vsm_cls):
        mock_vsm = MagicMock()
        mock_vsm.delete_by_source.return_value = 3
        mock_vsm_cls.return_value = mock_vsm

        res = self.client.request("DELETE", self._p("/documents"), json={
            "kb_id": self.kb.id, "source": "nonexistent.txt",
        }, headers=self._auth(self.owner_token))

        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertTrue(body["success"])
        self.assertEqual(body["chunks_removed"], 3)

    @patch("ragify.api.routers.documents.get_vectorstore_manager")
    def test_delete_document_does_not_remove_file_outside_kb_dir(self, mock_vsm_cls):
        mock_vsm = MagicMock()
        mock_vsm.delete_by_source.return_value = 1
        mock_vsm_cls.return_value = mock_vsm
        outside = Path(self.tmp_dir) / "outside.txt"
        outside.write_text("secret")

        res = self.client.request("DELETE", self._p("/documents"), json={
            "kb_id": self.kb.id, "source": str(outside),
        }, headers=self._auth(self.owner_token))

        self.assertEqual(res.status_code, 200)
        self.assertFalse(res.json()["deleted"])
        self.assertTrue(outside.exists())

    @patch("ragify.api.routers.documents.get_vectorstore_manager")
    def test_delete_document_removes_file_inside_kb_dir(self, mock_vsm_cls):
        mock_vsm = MagicMock()
        mock_vsm.delete_by_source.return_value = 1
        mock_vsm_cls.return_value = mock_vsm
        inside = self.kb_data_dir / "doc.txt"
        inside.write_text("content")

        res = self.client.request("DELETE", self._p("/documents"), json={
            "kb_id": self.kb.id, "source": str(inside),
        }, headers=self._auth(self.owner_token))

        self.assertEqual(res.status_code, 200)
        self.assertTrue(res.json()["deleted"])
        self.assertFalse(inside.exists())

    @patch("ragify.api.routers.documents.get_vectorstore_manager")
    def test_list_chunks_requires_source(self, mock_vsm_cls):
        res = self.client.get(self._p(f"/chunks?kb_id={self.kb.id}"), headers=self._auth(self.owner_token))
        self.assertEqual(res.status_code, 422)

    @patch("ragify.api.routers.documents.get_vectorstore_manager")
    def test_update_chunk(self, mock_vsm_cls):
        mock_vsm = MagicMock()
        mock_vsm.update_chunk_content.return_value = True
        mock_vsm_cls.return_value = mock_vsm

        res = self.client.put(self._p("/chunks"), json={
            "kb_id": self.kb.id, "chunk_id": "c1", "content": "新内容",
        }, headers=self._auth(self.owner_token))

        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json(), {"success": True})

    def test_get_stats_without_kb_returns_400_when_no_kbs_exist(self):
        self.manager.delete(self.kb.id, self.tenant_id)
        res = self.client.get(self._p("/stats"), headers=self._auth(self.owner_token))
        self.assertEqual(res.status_code, 400)
        self.assertIn("没有可用知识库", res.json()["detail"])

    def test_no_token_rejected(self):
        res = self.client.get(self._p(f"/documents?kb_id={self.kb.id}"))
        self.assertEqual(res.status_code, 401)

    def test_normal_member_can_read_but_cannot_upload_or_delete(self):
        normal_token = self._add_member("normal@example.com", "Normal", "NORMAL")

        read_res = self.client.get(self._p(f"/documents?kb_id={self.kb.id}"), headers=self._auth(normal_token))
        self.assertEqual(read_res.status_code, 200)

        upload_res = self.client.post(
            self._p("/index"), json={"kb_id": self.kb.id, "file_paths": ["/x.txt"]},
            headers=self._auth(normal_token),
        )
        self.assertEqual(upload_res.status_code, 403)

    @patch("ragify.api.routers.documents.IndexingPipeline")
    def test_dataset_operator_can_upload_documents(self, mock_pipeline_cls):
        mock_pipeline = MagicMock()
        mock_pipeline.run.return_value = {"indexing_summary": {"total_documents_indexed": 1}}
        mock_pipeline_cls.return_value = mock_pipeline
        operator_token = self._add_member("operator@example.com", "Operator", "DATASET_OPERATOR")

        res = self.client.post(
            self._p("/index"),
            json={"kb_id": self.kb.id, "file_paths": [str(self.kb_data_dir / "x.txt")]},
            headers=self._auth(operator_token),
        )
        self.assertEqual(res.status_code, 202)
        status_body = self._wait_for_index(self.kb.id, res.json()["job_id"])
        self.assertEqual(status_body["status"], "succeeded")


if __name__ == "__main__":
    unittest.main()
