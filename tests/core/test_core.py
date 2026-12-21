#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
核心模块测试
验证文档加载、处理、嵌入和向量存储组件。
"""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from langchain_core.documents import Document


class TestDocumentProcessor(unittest.TestCase):
    """测试 DocumentProcessor"""

    @patch("ragify.core.documents.document_processors.get_config")
    def test_clean_text(self, mock_config):
        mock_config.return_value = MagicMock()
        mock_config.return_value.get.side_effect = lambda key, default=None: {
            "retrieval.chunk_size": 100,
            "retrieval.chunk_overlap": 10,
        }.get(key, default)

        from ragify.core.documents.document_processors import DocumentProcessor

        processor = DocumentProcessor()
        text = "Hello    world\n\n\nTest   text"
        cleaned = processor.clean_text(text)
        self.assertNotIn("    ", cleaned)
        self.assertIn("Hello world", cleaned)

    @patch("ragify.core.documents.document_processors.get_config")
    def test_process_document_creates_chunks(self, mock_config):
        mock_config.return_value = MagicMock()
        mock_config.return_value.get.side_effect = lambda key, default=None: {
            "retrieval.chunk_size": 20,
            "retrieval.chunk_overlap": 5,
        }.get(key, default)

        from ragify.core.documents.document_processors import DocumentProcessor

        processor = DocumentProcessor()
        doc = Document(page_content="This is a test document with enough content to be split into multiple chunks.", metadata={"source": "test.txt"})
        chunks = processor.process_document(doc)
        self.assertGreater(len(chunks), 0)
        self.assertIn("chunk_index", chunks[0].metadata)
        self.assertIn("chunk_total", chunks[0].metadata)

    @patch("ragify.core.documents.document_processors.get_config")
    def test_filter_documents(self, mock_config):
        mock_config.return_value = MagicMock()
        mock_config.return_value.get.side_effect = lambda key, default=None: {
            "retrieval.chunk_size": 100,
            "retrieval.chunk_overlap": 10,
        }.get(key, default)

        from ragify.core.documents.document_processors import DocumentProcessor

        processor = DocumentProcessor()
        docs = [
            Document(page_content="Short", metadata={}),
            Document(page_content="This is a longer document that should pass the filter.", metadata={}),
        ]
        filtered = processor.filter_documents(docs, min_length=10)
        self.assertEqual(len(filtered), 1)


class TestMultiModalDocumentProcessor(unittest.TestCase):
    """测试 MultiModalDocumentProcessor"""

    @patch("ragify.core.documents.document_processors.get_config")
    def test_does_not_mutate_original_document(self, mock_config):
        mock_config.return_value = MagicMock()
        mock_config.return_value.get.side_effect = lambda key, default=None: {
            "retrieval.chunk_size": 50,
            "retrieval.chunk_overlap": 5,
            "multimodal.enabled": True,
        }.get(key, default)

        from ragify.core.documents.document_processors import MultiModalDocumentProcessor

        processor = MultiModalDocumentProcessor()
        original_content = "Original image content"
        doc = Document(
            page_content=original_content,
            metadata={"file_type": ".jpg", "ocr_text": "OCR extracted text"},
        )
        original_metadata = doc.metadata.copy()

        result = processor.process_multimodal_document(doc)

        # 验证原始对象未被修改
        self.assertEqual(doc.page_content, original_content)
        self.assertEqual(doc.metadata, original_metadata)
        # 验证结果包含多模态标记
        self.assertTrue(any("is_multimodal" in d.metadata for d in result))

    @patch("ragify.core.documents.document_processors.get_config")
    def test_non_multimodal_fallback(self, mock_config):
        mock_config.return_value = MagicMock()
        mock_config.return_value.get.side_effect = lambda key, default=None: {
            "retrieval.chunk_size": 50,
            "retrieval.chunk_overlap": 5,
            "multimodal.enabled": True,
        }.get(key, default)

        from ragify.core.documents.document_processors import MultiModalDocumentProcessor

        processor = MultiModalDocumentProcessor()
        doc = Document(page_content="Plain text", metadata={"file_type": ".txt"})
        result = processor.process_multimodal_document(doc)
        self.assertGreater(len(result), 0)


class TestEmbeddingGenerator(unittest.TestCase):
    """测试 EmbeddingGenerator"""

    @patch("ragify.core.llm.embeddings.get_config")
    def test_generate_embeddings_filters_empty(self, mock_config):
        mock_config.return_value = MagicMock()
        mock_config.return_value.get.side_effect = lambda key, default=None: {
            "embeddings.provider": "openai",
            "embeddings.model_name": "text-embedding-3-small",
            "embeddings.dimensions": 1536,
        }.get(key, default)

        from ragify.core.llm.embeddings import EmbeddingGenerator

        with patch.object(EmbeddingGenerator, "_initialize_embeddings") as mock_init:
            mock_embed = MagicMock()
            mock_embed.embed_documents.return_value = [[0.1, 0.2, 0.3]]
            mock_init.return_value = mock_embed

            gen = EmbeddingGenerator()
            texts = ["", "hello", "   "]
            result = gen.generate_embeddings(texts)
            # 空文本应被过滤，只有 "hello" 生成嵌入
            self.assertEqual(len(result), 3)
            zero_vec = [0.0] * 1536  # 与配置中的 dimensions 一致
            self.assertEqual(result[0], zero_vec)  # 空文本返回零向量
            self.assertEqual(result[1], [0.1, 0.2, 0.3])
            self.assertEqual(result[2], zero_vec)

    @patch("ragify.core.llm.embeddings.get_config")
    def test_generate_single_embedding_empty(self, mock_config):
        mock_config.return_value = MagicMock()
        mock_config.return_value.get.side_effect = lambda key, default=None: {
            "embeddings.provider": "openai",
            "embeddings.model_name": "text-embedding-3-small",
            "embeddings.dimensions": 1536,
        }.get(key, default)

        from ragify.core.llm.embeddings import EmbeddingGenerator

        with patch.object(EmbeddingGenerator, "_initialize_embeddings") as mock_init:
            mock_init.return_value = MagicMock()
            gen = EmbeddingGenerator()
            result = gen.generate_single_embedding("   ")
            self.assertIsNone(result)

    @patch("ragify.core.llm.embeddings.get_config")
    def test_generate_embeddings_raises_on_api_error(self, mock_config):
        mock_config.return_value = MagicMock()
        mock_config.return_value.get.side_effect = lambda key, default=None: {
            "embeddings.provider": "openai",
            "embeddings.model_name": "text-embedding-3-small",
            "embeddings.dimensions": 1536,
        }.get(key, default)

        from ragify.core.llm.embeddings import EmbeddingGenerator

        with patch.object(EmbeddingGenerator, "_initialize_embeddings") as mock_init:
            mock_embed = MagicMock()
            mock_embed.embed_documents.side_effect = RuntimeError("401 Unauthorized")
            mock_init.return_value = mock_embed

            gen = EmbeddingGenerator()
            with self.assertRaises(RuntimeError) as ctx:
                gen.generate_embeddings(["hello"])
            self.assertIn("API Key", str(ctx.exception))


class TestDocumentLoaderErrorReporting(unittest.TestCase):
    @patch("ragify.core.documents.document_loaders.get_config")
    def test_load_directory_reports_failed_files(self, mock_config):
        cfg = MagicMock()
        cfg.get.side_effect = lambda key, default=None: {
            "multimodal.enabled": True,
            "multimodal.image_processor.enabled": True,
        }.get(key, default)
        mock_config.return_value = cfg
        from ragify.core.documents.document_loaders import MultiModalDocumentLoader

        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "ok.txt"), "w", encoding="utf-8") as f:
                f.write("正常内容" * 20)
            # 损坏的 docx 会让解析抛异常
            with open(os.path.join(tmp, "bad.docx"), "wb") as f:
                f.write(b"not a docx")
            with self.assertRaises(RuntimeError) as ctx:
                MultiModalDocumentLoader().load_directory(tmp)
            self.assertIn("bad.docx", str(ctx.exception))


class TestImageLoaderOcr(unittest.TestCase):
    def _fake_config(self):
        cfg = MagicMock()
        cfg.get.side_effect = lambda key, default=None: {
            "multimodal.enabled": True,
            "multimodal.image_processor.enabled": True,
        }.get(key, default)
        return cfg

    @patch("ragify.core.documents.document_loaders.get_config")
    @patch("ragify.core.documents.document_loaders._ocr_with_vision", return_value="识别出的截图文字")
    def test_load_image_uses_ocr_text(self, _mock_vision, mock_config):
        mock_config.return_value = self._fake_config()
        from ragify.core.documents.document_loaders import MultiModalDocumentLoader
        from PIL import Image

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "shot.png")
            Image.new("RGB", (20, 10), "white").save(path)
            docs = MultiModalDocumentLoader().load_file(path)
        self.assertEqual(len(docs), 1)
        self.assertEqual(docs[0].page_content, "识别出的截图文字")
        self.assertTrue(docs[0].metadata["ocr_used"])
        self.assertEqual(docs[0].metadata["ocr_engine"], "vision")

    @patch("ragify.core.documents.document_loaders.get_config")
    @patch("ragify.core.documents.document_loaders._ocr_with_vision", return_value=None)
    def test_load_image_falls_back_to_metadata(self, _mock_vision, mock_config):
        mock_config.return_value = self._fake_config()
        from ragify.core.documents.document_loaders import MultiModalDocumentLoader
        from PIL import Image

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "shot.png")
            Image.new("RGB", (20, 10), "white").save(path)
            docs = MultiModalDocumentLoader().load_file(path)
        self.assertIn("[Image: shot.png]", docs[0].page_content)
        self.assertFalse(docs[0].metadata["ocr_used"])


class TestPdfLoader(unittest.TestCase):
    """PDF 使用 pdftext（pypdfium2）解析"""

    def _fake_config(self):
        cfg = MagicMock()
        cfg.get.side_effect = lambda key, default=None: {
            "multimodal.enabled": True,
            "multimodal.image_processor.enabled": True,
        }.get(key, default)
        return cfg

    @patch("ragify.core.documents.document_loaders.get_config")
    @patch("pdftext.extraction.plain_text_output", return_value="# 标题\n正文")
    def test_load_pdf_uses_pdftext(self, mock_plain, mock_config):
        mock_config.return_value = self._fake_config()
        from ragify.core.documents.document_loaders import MultiModalDocumentLoader

        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
            path = f.name
        try:
            docs = MultiModalDocumentLoader().load_file(path)
            self.assertEqual(len(docs), 1)
            self.assertIn("正文", docs[0].page_content)
            self.assertEqual(docs[0].metadata["file_type"], ".pdf")
            mock_plain.assert_called_once_with(path, sort=True)
        finally:
            os.unlink(path)

    @patch("ragify.core.documents.document_loaders.get_config")
    @patch("pdftext.extraction.plain_text_output", side_effect=RuntimeError("corrupt pdf"))
    def test_load_pdf_raises_on_parse_error(self, _mock_plain, mock_config):
        mock_config.return_value = self._fake_config()
        from ragify.core.documents.document_loaders import MultiModalDocumentLoader

        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
            path = f.name
        try:
            with self.assertRaises(RuntimeError) as ctx:
                MultiModalDocumentLoader().load_file(path)
            self.assertIn("corrupt pdf", str(ctx.exception))
        finally:
            os.unlink(path)


class TestVectorStoreManager(unittest.TestCase):
    """测试 VectorStoreManager"""

    @patch("ragify.core.vectorstore.vectorstores.get_config")
    @patch("ragify.core.vectorstore.vectorstores.EmbeddingGenerator")
    def test_add_documents_empty_list(self, mock_embed, mock_config):
        mock_config.return_value = MagicMock()
        mock_config.return_value.get.side_effect = lambda key, default=None: {
            "vectorstore.type": "chromadb",
            "vectorstore.persist_directory": "./test_vectorstore",
            "vectorstore.collection_name": "test",
        }.get(key, default)

        from ragify.core.vectorstore.vectorstores import VectorStoreManager

        vsm = VectorStoreManager()
        result = vsm.add_documents([])
        self.assertEqual(result, [])

    @patch("ragify.core.vectorstore.vectorstores.get_config")
    @patch("ragify.core.vectorstore.vectorstores.EmbeddingGenerator")
    def test_similarity_search_no_vectorstore(self, mock_embed, mock_config):
        mock_config.return_value = MagicMock()
        mock_config.return_value.get.side_effect = lambda key, default=None: {
            "vectorstore.type": "faiss",
            "vectorstore.persist_directory": "./test_vectorstore",
            "vectorstore.collection_name": "test",
        }.get(key, default)

        from ragify.core.vectorstore.vectorstores import VectorStoreManager

        vsm = VectorStoreManager()
        vsm.vectorstore = None
        result = vsm.similarity_search("test")
        self.assertEqual(result, [])

    @patch("ragify.core.vectorstore.vectorstores.get_config")
    @patch("ragify.core.vectorstore.vectorstores.EmbeddingGenerator")
    def test_similarity_search_with_score_faiss_filters_by_similarity(self, mock_embed, mock_config):
        mock_config.return_value = MagicMock()
        mock_config.return_value.get.side_effect = lambda key, default=None: {
            "vectorstore.type": "faiss",
            "vectorstore.persist_directory": "./test_vectorstore",
            "vectorstore.collection_name": "test",
        }.get(key, default)

        from ragify.core.vectorstore.vectorstores import VectorStoreManager

        vsm = VectorStoreManager()
        near = Document(page_content="near", metadata={})
        far = Document(page_content="far", metadata={})
        # FAISS 返回的是平方 L2 距离（越小越相似）
        vsm.vectorstore = MagicMock()
        vsm.vectorstore.similarity_search_with_score.return_value = [(near, 0.4), (far, 2.0)]

        results = vsm.similarity_search_with_score("q", k=2, score_threshold=0.7)

        # 0.4 -> 相似度 0.8（保留）；2.0 -> 相似度 0.0（过滤）
        self.assertEqual(len(results), 1)
        doc, score = results[0]
        self.assertEqual(doc.page_content, "near")
        self.assertAlmostEqual(score, 0.8)

    @patch("ragify.core.vectorstore.vectorstores.get_config")
    @patch("ragify.core.vectorstore.vectorstores.EmbeddingGenerator")
    def test_similarity_search_raises_on_backend_error(self, mock_embed, mock_config):
        mock_config.return_value = MagicMock()
        mock_config.return_value.get.side_effect = lambda key, default=None: {
            "vectorstore.type": "faiss",
            "vectorstore.collection_name": "test",
        }.get(key, default)
        from ragify.core.vectorstore.vectorstores import VectorStoreManager

        vsm = VectorStoreManager()
        vsm.vectorstore = MagicMock()
        vsm.vectorstore.similarity_search.side_effect = RuntimeError("faiss broken")
        with self.assertRaises(RuntimeError) as ctx:
            vsm.similarity_search("q")
        self.assertIn("faiss broken", str(ctx.exception))

    @patch("ragify.core.vectorstore.vectorstores.get_config")
    @patch("ragify.core.vectorstore.vectorstores.EmbeddingGenerator")
    def test_add_documents_raises_on_backend_error(self, mock_embed, mock_config):
        mock_config.return_value = MagicMock()
        mock_config.return_value.get.side_effect = lambda key, default=None: {
            "vectorstore.type": "faiss",
            "vectorstore.collection_name": "test",
        }.get(key, default)
        from ragify.core.vectorstore.vectorstores import VectorStoreManager

        vsm = VectorStoreManager()
        vsm.vectorstore_type = "faiss"
        vsm.vectorstore = MagicMock()
        vsm.vectorstore.add_documents.side_effect = RuntimeError("disk full")
        vsm.embedding_generator = MagicMock()
        vsm.embedding_generator.generate_embeddings.return_value = [[0.1, 0.2]]
        with self.assertRaises(RuntimeError) as ctx:
            vsm.add_documents([Document(page_content="hello", metadata={})])
        self.assertIn("disk full", str(ctx.exception))

    @patch("ragify.core.vectorstore.vectorstores.get_config")
    @patch("ragify.core.vectorstore.vectorstores.EmbeddingGenerator")
    def test_get_vectorstore_manager_caches_and_reloads_on_disk_change(self, mock_embed, mock_config):
        mock_config.return_value = MagicMock()
        mock_config.return_value.get.side_effect = lambda key, default=None: {
            "vectorstore.type": "faiss",
            "vectorstore.collection_name": "test",
        }.get(key, default)

        from ragify.core.vectorstore.vectorstores import drop_vectorstore_manager, get_vectorstore_manager

        with tempfile.TemporaryDirectory() as tmp:
            vm1 = get_vectorstore_manager(tmp)
            vm2 = get_vectorstore_manager(tmp)
            self.assertIs(vm1, vm2)

            # 模拟进程外（如 CLI）写入了新的索引文件
            (Path(tmp) / "index.faiss").write_text("x")
            vm3 = get_vectorstore_manager(tmp)
            self.assertIsNot(vm1, vm3)
            drop_vectorstore_manager(tmp)
            self.assertIsNot(get_vectorstore_manager(tmp), vm3)


class TestDocumentLoader(unittest.TestCase):
    """测试文档加载器"""

    @patch("ragify.core.documents.document_loaders.get_config")
    def test_load_file_not_found(self, mock_config):
        mock_config.return_value = MagicMock()
        mock_config.return_value.get.side_effect = lambda key, default=None: {
            "multimodal.enabled": True,
            "multimodal.image_processor.enabled": True,
        }.get(key, default)

        from ragify.core.documents.document_loaders import MultiModalDocumentLoader

        loader = MultiModalDocumentLoader()
        with self.assertRaises(FileNotFoundError):
            loader.load_file("/nonexistent/file.txt")

    @patch("ragify.core.documents.document_loaders.get_config")
    def test_load_directory_not_found(self, mock_config):
        mock_config.return_value = MagicMock()
        mock_config.return_value.get.side_effect = lambda key, default=None: {
            "multimodal.enabled": True,
            "multimodal.image_processor.enabled": True,
        }.get(key, default)

        from ragify.core.documents.document_loaders import MultiModalDocumentLoader

        loader = MultiModalDocumentLoader()
        with self.assertRaises(NotADirectoryError):
            loader.load_directory("/nonexistent/dir")

    @patch("ragify.core.documents.document_loaders.get_config")
    def test_load_file_creates_new_document(self, mock_config):
        mock_config.return_value = MagicMock()
        mock_config.return_value.get.side_effect = lambda key, default=None: {
            "multimodal.enabled": True,
            "multimodal.image_processor.enabled": True,
        }.get(key, default)

        from ragify.core.documents.document_loaders import MultiModalDocumentLoader

        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write("Hello world")
            path = f.name

        try:
            loader = MultiModalDocumentLoader()
            docs = loader.load_file(path)
            self.assertEqual(len(docs), 1)
            self.assertEqual(docs[0].page_content, "Hello world")
            self.assertEqual(docs[0].metadata["file_type"], ".txt")
            self.assertEqual(docs[0].metadata["source"], path)
        finally:
            os.unlink(path)


class TestLanguageModelManager(unittest.TestCase):
    """测试 LanguageModelManager"""

    @patch("ragify.core.llm.language_models.get_config")
    def test_create_rag_prompt_contains_context(self, mock_config):
        mock_config.return_value = MagicMock()
        mock_config.return_value.get.side_effect = lambda key, default=None: {
            "llm.provider": "openai",
            "llm.model_name": "gpt-4",
            "llm.temperature": 0.7,
            "llm.max_tokens": 1024,
        }.get(key, default)

        from ragify.core.llm.language_models import LanguageModelManager

        with patch.object(LanguageModelManager, "_initialize_llm") as mock_init:
            mock_init.return_value = MagicMock()
            lmm = LanguageModelManager()
            docs = [
                Document(page_content="Context 1", metadata={"source": "a.txt"}),
                Document(page_content="Context 2", metadata={"source": "b.txt"}),
            ]
            prompt = lmm.create_rag_prompt("What is this?", docs)
            self.assertIn("Context 1", prompt)
            self.assertIn("Context 2", prompt)
            self.assertIn("What is this?", prompt)

    @patch("ragify.core.llm.language_models.get_config")
    def test_generate_response_no_llm(self, mock_config):
        mock_config.return_value = MagicMock()
        mock_config.return_value.get.side_effect = lambda key, default=None: {
            "llm.provider": "openai",
            "llm.model_name": "gpt-4",
            "llm.temperature": 0.7,
            "llm.max_tokens": 1024,
        }.get(key, default)

        from ragify.core.llm.language_models import LanguageModelManager

        with patch.object(LanguageModelManager, "_initialize_llm") as mock_init:
            mock_init.return_value = None
            lmm = LanguageModelManager()
            with self.assertRaises(RuntimeError) as ctx:
                lmm.generate_response("test")
            self.assertIn("未初始化", str(ctx.exception))

    @patch("ragify.core.llm.language_models.ChatOpenAI")
    @patch("ragify.core.llm.language_models.get_config")
    def test_initialize_llm_uses_provider_preset_and_env_key(self, mock_config, mock_chat):
        values = {
            "llm.provider": "deepseek",
            "llm.model_name": "deepseek-flash",
            "llm.temperature": 0.3,
            "llm.max_tokens": 512,
            "llm.api_key_env": "TEST_DEEPSEEK_KEY",
            "llm.base_url": "https://api.deepseek.com/v1",
        }
        mock_config.return_value.get.side_effect = lambda key, default=None: values.get(key, default)
        with patch.dict(os.environ, {"TEST_DEEPSEEK_KEY": "sk-test-key"}, clear=False):
            from ragify.core.llm.language_models import LanguageModelManager
            lmm = LanguageModelManager()
        self.assertIsNotNone(lmm.llm)
        kwargs = mock_chat.call_args.kwargs
        self.assertEqual(kwargs["api_key"], "sk-test-key")
        self.assertEqual(kwargs["base_url"], "https://api.deepseek.com/v1")
        self.assertEqual(kwargs["model"], "deepseek-flash")

    @patch("ragify.core.llm.language_models.ChatAnthropic")
    @patch("ragify.core.llm.language_models.get_config")
    def test_initialize_llm_anthropic_protocol(self, mock_config, mock_claude):
        values = {
            "llm.provider": "anthropic",
            "llm.model_name": "claude-sonnet-4-5",
            "llm.temperature": 0.7,
            "llm.max_tokens": 1024,
            "llm.api_key_env": "TEST_ANTHROPIC_KEY",
            "llm.base_url": "https://api.anthropic.com",
        }
        mock_config.return_value.get.side_effect = lambda key, default=None: values.get(key, default)
        with patch.dict(os.environ, {"TEST_ANTHROPIC_KEY": "sk-ant-test"}, clear=False):
            from ragify.core.llm.language_models import LanguageModelManager
            lmm = LanguageModelManager()
        self.assertIsNotNone(lmm.llm)
        self.assertEqual(mock_claude.call_args.kwargs["api_key"], "sk-ant-test")


if __name__ == "__main__":
    unittest.main()
