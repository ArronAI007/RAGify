#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""MinerU HTTP 客户端与 PDF 加载器集成测试。"""

import io
import os
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from ragify.core.documents.mineru_client import MinerUClient, MinerUError


def _build_result_zip(markdown: str, member_name: str = "markdown.md") -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(member_name, markdown)
    return buf.getvalue()


class TestMinerUClient(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.NamedTemporaryFile(suffix=".pdf", delete=False)
        self.tmp.write(b"%PDF-1.4 test content")
        self.tmp.close()
        self.pdf_path = self.tmp.name

    def tearDown(self):
        os.unlink(self.pdf_path)

    def test_parse_pdf_performs_task_upload_poll_and_download(self):
        calls = []
        result_zip = _build_result_zip("# 解析结果\n\n图9 内容")

        def handler(request: httpx.Request) -> httpx.Response:
            calls.append(request)
            if request.method == "POST" and request.url.path == "/v1/tasks":
                return httpx.Response(
                    200,
                    json={
                        "task_id": "task-1",
                        "status": "waiting-file",
                        "files": [
                            {
                                "file_id": "f-1",
                                "file_name": os.path.basename(self.pdf_path),
                                "status": "waiting-file",
                                "upload": {
                                    "url": "http://mineru.local/v1/files/f-1/content",
                                    "headers": {"X-Upload": "yes"},
                                },
                            }
                        ],
                        "output_formats": ["default"],
                    },
                )
            if request.method == "PUT" and request.url.path == "/v1/files/f-1/content":
                self.assertEqual(request.content, b"%PDF-1.4 test content")
                self.assertEqual(request.headers.get("X-Upload"), "yes")
                self.assertEqual(request.headers.get("Authorization"), "Bearer secret")
                return httpx.Response(200, json={"ok": True})
            if request.method == "GET" and request.url.path == "/v1/tasks/task-1":
                return httpx.Response(
                    200,
                    json={
                        "task_id": "task-1",
                        "status": "completed",
                        "files": [
                            {
                                "file_id": "f-1",
                                "file_name": os.path.basename(self.pdf_path),
                                "status": "completed",
                                "result_url": "http://mineru.local/v1/files/f-1/result",
                            }
                        ],
                        "output_formats": ["default"],
                    },
                )
            if request.method == "GET" and request.url.path == "/v1/files/f-1/result":
                return httpx.Response(200, content=result_zip)
            raise AssertionError(f"unexpected request {request.method} {request.url}")

        client = MinerUClient(
            api_url="http://mineru.local",
            api_key="secret",
            poll_interval=0.01,
            timeout=5,
            transport=httpx.MockTransport(handler),
        )
        content = client.parse_pdf(self.pdf_path)

        self.assertEqual(content, "# 解析结果\n\n图9 内容")
        create_req = calls[0]
        body = create_req.read().decode("utf-8")
        self.assertIn('"output_formats"', body)
        self.assertIn('"file_name"', body)
        self.assertEqual(create_req.headers.get("Authorization"), "Bearer secret")

    def test_parse_pdf_raises_on_failed_task(self):
        def handler(request: httpx.Request) -> httpx.Response:
            if request.method == "POST":
                return httpx.Response(
                    200,
                    json={
                        "task_id": "task-2",
                        "status": "waiting-file",
                        "files": [
                            {
                                "file_id": "f-2",
                                "file_name": os.path.basename(self.pdf_path),
                                "status": "waiting-file",
                                "upload": {"url": "http://mineru.local/upload/f-2", "headers": {}},
                            }
                        ],
                        "output_formats": ["default"],
                    },
                )
            if request.method == "PUT":
                return httpx.Response(200, json={"ok": True})
            return httpx.Response(
                200,
                json={
                    "task_id": "task-2",
                    "status": "failed",
                    "error": {"code": "parse_failed", "message": "bad pdf"},
                    "files": [
                        {"file_id": "f-2", "file_name": "x.pdf", "status": "failed"}
                    ],
                    "output_formats": ["default"],
                },
            )

        client = MinerUClient(
            api_url="http://mineru.local",
            poll_interval=0.01,
            timeout=5,
            transport=httpx.MockTransport(handler),
        )
        with self.assertRaises(MinerUError):
            client.parse_pdf(self.pdf_path)

    def test_extract_markdown_falls_back_to_any_md_member(self):
        result_zip = _build_result_zip("回退 markdown", member_name="output/result.md")
        client = MinerUClient(api_url="http://mineru.local", transport=httpx.MockTransport(lambda r: httpx.Response(500)))
        with zipfile.ZipFile(io.BytesIO(result_zip)) as zf:
            content = client._extract_markdown_from_zip(zf)
        self.assertEqual(content, "回退 markdown")

    def test_http_error_raises_mineru_error(self):
        client = MinerUClient(
            api_url="http://mineru.local",
            poll_interval=0.01,
            timeout=5,
            transport=httpx.MockTransport(
                lambda r: httpx.Response(503, json={"error": {"code": "busy", "message": "later"}})
            ),
        )
        with self.assertRaises(MinerUError):
            client.parse_pdf(self.pdf_path)


class TestDocumentLoaderMinerUIntegration(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.NamedTemporaryFile(suffix=".pdf", delete=False)
        self.tmp.write(b"%PDF-1.4 test content")
        self.tmp.close()
        self.pdf_path = self.tmp.name

    def tearDown(self):
        os.unlink(self.pdf_path)

    def _make_config(self, values: dict) -> MagicMock:
        cfg = MagicMock()
        cfg.get.side_effect = lambda key, default=None: values.get(key, default)
        return cfg

    def test_load_pdf_uses_mineru_when_configured(self):
        cfg = self._make_config(
            {
                "multimodal.enabled": True,
                "multimodal.image_processor.enabled": True,
                "pdf.parser": "mineru",
                "pdf.mineru.api_url": "http://mineru.local",
                "pdf.mineru.api_key_env": "MINERU_API_KEY",
                "pdf.mineru.timeout": 30,
            }
        )
        with patch("ragify.core.documents.document_loaders.get_config", return_value=cfg):
            from ragify.core.documents.document_loaders import MultiModalDocumentLoader

            loader = MultiModalDocumentLoader()
            with patch("ragify.core.documents.mineru_client.MinerUClient.parse_pdf", return_value="# MinerU 解析") as mock_parse:
                docs = loader._load_pdf(self.pdf_path)

        mock_parse.assert_called_once_with(self.pdf_path)
        self.assertEqual(len(docs), 1)
        self.assertEqual(docs[0].page_content, "# MinerU 解析")
        self.assertEqual(docs[0].metadata["file_type"], ".pdf")
        self.assertEqual(docs[0].metadata["parser"], "mineru")

    def test_load_pdf_falls_back_to_pdftext_on_mineru_failure(self):
        cfg = self._make_config(
            {
                "multimodal.enabled": True,
                "multimodal.image_processor.enabled": True,
                "pdf.parser": "mineru",
                "pdf.mineru.api_url": "http://mineru.local",
                "pdf.mineru.timeout": 30,
            }
        )
        with patch("ragify.core.documents.document_loaders.get_config", return_value=cfg):
            from ragify.core.documents.document_loaders import MultiModalDocumentLoader

            loader = MultiModalDocumentLoader()
            with patch(
                "ragify.core.documents.mineru_client.MinerUClient.parse_pdf",
                side_effect=MinerUError("boom"),
            ), patch("pdftext.extraction.plain_text_output", return_value="pdftext 文本"):
                docs = loader._load_pdf(self.pdf_path)

        self.assertEqual(docs[0].page_content, "pdftext 文本")
        self.assertEqual(docs[0].metadata["parser"], "pdftext")

    def test_load_pdf_uses_pdftext_when_not_configured(self):
        cfg = self._make_config(
            {
                "multimodal.enabled": True,
                "multimodal.image_processor.enabled": True,
            }
        )
        with patch.dict(os.environ, {"MINERU_API_URL": ""}, clear=False):
            with patch("ragify.core.documents.document_loaders.get_config", return_value=cfg):
                from ragify.core.documents.document_loaders import MultiModalDocumentLoader

                loader = MultiModalDocumentLoader()
                with patch("pdftext.extraction.plain_text_output", return_value="pdftext 默认") as mock_pdftext:
                    docs = loader._load_pdf(self.pdf_path)

        mock_pdftext.assert_called_once()
        self.assertEqual(docs[0].page_content, "pdftext 默认")


if __name__ == "__main__":
    unittest.main()
