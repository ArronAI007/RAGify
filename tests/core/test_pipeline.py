#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MCP 管道测试
验证 Pipeline 和 PipelineComponent 的核心行为。
"""

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from langchain_core.documents import Document

from ragify.pipelines.base import PipelineComponent, Pipeline


class AddOneComponent(PipelineComponent):
    """测试组件：将 data['value'] 加 1"""

    def run(self, data):
        data["value"] = data.get("value", 0) + 1
        return data


class DoubleComponent(PipelineComponent):
    """测试组件：将 data['value'] 翻倍"""

    def run(self, data):
        data["value"] = data.get("value", 0) * 2
        return data


class TestPipelineComponent(unittest.TestCase):
    """测试 PipelineComponent 基类"""

    def test_execute_runs_run(self):
        comp = AddOneComponent("add_one")
        result = comp.execute({"value": 5})
        self.assertEqual(result["value"], 6)

    def test_disabled_component_skipped(self):
        comp = AddOneComponent("add_one", config={"enabled": False})
        result = comp.execute({"value": 5})
        self.assertEqual(result["value"], 5)

    def test_preprocess_and_postprocess(self):
        class PrePostComponent(PipelineComponent):
            def preprocess(self, data):
                data["pre"] = True
                return data

            def run(self, data):
                data["run"] = True
                return data

            def postprocess(self, data):
                data["post"] = True
                return data

        comp = PrePostComponent("pre_post")
        result = comp.execute({})
        self.assertTrue(result["pre"])
        self.assertTrue(result["run"])
        self.assertTrue(result["post"])

    def test_get_info(self):
        comp = AddOneComponent("add_one")
        info = comp.get_info()
        self.assertEqual(info["name"], "add_one")
        self.assertEqual(info["type"], "AddOneComponent")
        self.assertTrue(info["enabled"])


class TestRetrieverComponent(unittest.TestCase):
    """测试 RetrieverComponent 的分数阈值处理"""

    def _fake_config(self, threshold=0.7):
        values = {"retrieval.k": 3, "retrieval.score_threshold": threshold}
        cfg = MagicMock()
        cfg.get.side_effect = lambda key, default=None: values.get(key, default)
        return cfg

    @patch("ragify.pipelines.components.get_config")
    @patch("ragify.pipelines.components.get_vectorstore_manager")
    def test_none_score_threshold_falls_back_to_config(self, mock_vsm_cls, mock_get_config):
        from ragify.pipelines.components import RetrieverComponent

        mock_get_config.return_value = self._fake_config(0.7)
        mock_vsm = MagicMock()
        mock_vsm.similarity_search_with_score.return_value = [(Document(page_content="d", metadata={}), 0.9)]
        mock_vsm_cls.return_value = mock_vsm

        comp = RetrieverComponent()
        result = comp.run({"query": "q", "score_threshold": None})

        mock_vsm.similarity_search_with_score.assert_called_once_with(
            query="q", k=3, score_threshold=0.7
        )
        self.assertEqual(result["retrieved_documents"][0].metadata["retrieval_score"], 0.9)

    @patch("ragify.pipelines.components.get_config")
    @patch("ragify.pipelines.components.get_vectorstore_manager")
    def test_explicit_score_threshold_overrides_config(self, mock_vsm_cls, mock_get_config):
        from ragify.pipelines.components import RetrieverComponent

        mock_get_config.return_value = self._fake_config(0.7)
        mock_vsm = MagicMock()
        mock_vsm.similarity_search_with_score.return_value = []
        mock_vsm_cls.return_value = mock_vsm

        comp = RetrieverComponent()
        comp.run({"query": "q", "score_threshold": 0.5})

        mock_vsm.similarity_search_with_score.assert_called_once_with(
            query="q", k=3, score_threshold=0.5
        )


class BoomComponent(PipelineComponent):
    def run(self, data):
        raise RuntimeError("boom")


class TestPipelineErrorPropagation(unittest.TestCase):
    """组件失败需要记录到 pipeline_error，索引流水线需要抛错"""

    def test_component_error_recorded(self):
        comp = BoomComponent("boom")
        result = comp.execute({"a": 1})
        self.assertIn("boom", result["pipeline_error"])

    def test_pipeline_run_raises_on_component_error(self):
        pipeline = Pipeline("p")
        pipeline.add_component(BoomComponent("boom"))
        with self.assertRaises(RuntimeError) as ctx:
            pipeline.run({"a": 1})
        self.assertIn("boom", str(ctx.exception))

    @patch("ragify.pipelines.components.MultiModalDocumentLoader")
    def test_loader_missing_file_recorded(self, _mock_loader_cls):
        from ragify.pipelines.components import DocumentLoaderComponent

        comp = DocumentLoaderComponent()
        result = comp.execute({"file_paths": ["/no/such/file.txt"]})
        self.assertIn("不存在", result["pipeline_error"])

    @patch("ragify.pipelines.pipelines.DocumentLoaderComponent")
    @patch("ragify.pipelines.pipelines.DocumentProcessorComponent")
    @patch("ragify.pipelines.pipelines.EmbeddingGeneratorComponent")
    @patch("ragify.pipelines.pipelines.VectorStoreComponent")
    def test_indexing_pipeline_raises_on_component_error(self, *_):
        from ragify.pipelines.pipelines import IndexingPipeline

        pipeline = IndexingPipeline()
        pipeline.components = [BoomComponent("boom")]
        with self.assertRaises(RuntimeError) as ctx:
            pipeline.run({"file_paths": ["x.txt"]})
        self.assertIn("boom", str(ctx.exception))


class TestResponseGeneratorGrounding(unittest.TestCase):
    @patch("ragify.core.LanguageModelManager")
    def test_no_context_raises_insufficient_knowledge(self, mock_lmm_cls):
        from ragify.core.exceptions import InsufficientKnowledgeError
        from ragify.pipelines.components import ResponseGeneratorComponent

        comp = ResponseGeneratorComponent()
        with self.assertRaises(InsufficientKnowledgeError):
            comp.run({"query": "问题", "retrieved_documents": []})
        mock_lmm_cls.return_value.generate_response.assert_not_called()

    @patch("ragify.core.LanguageModelManager")
    def test_strips_source_markers_from_answer(self, mock_lmm_cls):
        from ragify.pipelines.components import ResponseGeneratorComponent

        comp = ResponseGeneratorComponent()
        comp.language_model_manager = MagicMock()
        comp.language_model_manager.generate_response.return_value = (
            "烟雾是含碳物质。[来源: /data/a.pdf]"
        )
        result = comp.run({
            "query": "烟雾是什么",
            "retrieved_documents": [Document(page_content="烟雾是含碳物质", metadata={"source": "/data/a.pdf"})],
        })
        self.assertEqual(result["response"], "烟雾是含碳物质。")


class TestPipeline(unittest.TestCase):
    """测试 Pipeline 类"""

    def test_pipeline_creation(self):
        pipeline = Pipeline("test_pipeline")
        self.assertEqual(pipeline.name, "test_pipeline")
        self.assertEqual(len(pipeline.components), 0)

    def test_add_and_remove_component(self):
        pipeline = Pipeline("test_pipeline")
        comp = AddOneComponent("add_one")
        pipeline.add_component(comp)
        self.assertEqual(len(pipeline.components), 1)

        removed = pipeline.remove_component("add_one")
        self.assertTrue(removed)
        self.assertEqual(len(pipeline.components), 0)

    def test_get_component(self):
        pipeline = Pipeline("test_pipeline")
        comp = AddOneComponent("add_one")
        pipeline.add_component(comp)
        found = pipeline.get_component("add_one")
        self.assertIsNotNone(found)
        self.assertEqual(found.name, "add_one")

    def test_pipeline_execution_order(self):
        pipeline = Pipeline("math_pipeline")
        pipeline.add_component(AddOneComponent("add_one"))  # 5 + 1 = 6
        pipeline.add_component(DoubleComponent("double"))   # 6 * 2 = 12
        result = pipeline.run({"value": 5})
        self.assertEqual(result["value"], 12)

    def test_disabled_pipeline_returns_input(self):
        pipeline = Pipeline("disabled", config={"enabled": False})
        pipeline.add_component(AddOneComponent("add_one"))
        result = pipeline.run({"value": 5})
        self.assertEqual(result["value"], 5)

    def test_pipeline_validation(self):
        pipeline = Pipeline("test")
        pipeline.add_component(AddOneComponent("add_one"))
        pipeline.add_component(DoubleComponent("double"))
        self.assertTrue(pipeline.validate())

    def test_pipeline_validation_duplicate_names(self):
        pipeline = Pipeline("test")
        pipeline.add_component(AddOneComponent("same_name"))
        pipeline.add_component(DoubleComponent("same_name"))
        self.assertFalse(pipeline.validate())


if __name__ == "__main__":
    unittest.main()
