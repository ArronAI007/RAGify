#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""AgenticRAG 的 LangGraph 编排迁移测试（保持现有外部行为不变）。"""

import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph.state import CompiledStateGraph

from ragify.agents.agentic.agent import AgenticRAG
from ragify.core.exceptions import InsufficientKnowledgeError


def _fake_config(overrides: dict | None = None):
    values = {
        "retrieval.k": 3,
        "retrieval.score_threshold": 0.7,
        "agentic.max_iterations": 8,
        "agentic.tools": ["retrieve_docs", "calculator"],
        "agentic.skills": ["summarization", "data_extraction"],
        "agentic.reflection": False,
    }
    values.update(overrides or {})
    cfg = MagicMock()
    cfg.get.side_effect = lambda key, default=None: values.get(key, default)
    return cfg


def _mock_doc(source: str, content: str = "内容"):
    doc = MagicMock()
    doc.metadata = {"source": source}
    doc.page_content = content
    return doc


def _ai_response(content: str = "", tool_calls: list | None = None) -> MagicMock:
    resp = MagicMock()
    resp.content = content
    resp.tool_calls = tool_calls or []
    return resp


class TestAgenticGraph(unittest.TestCase):
    def _patch_env(self, mock_get_config, mock_vsm_cls, mock_lmm_cls, config_overrides=None):
        mock_get_config.return_value = _fake_config(config_overrides)
        mock_vsm = MagicMock()
        mock_vsm.similarity_search_with_score.return_value = [(_mock_doc("kb/doc1.txt"), 0.88)]
        mock_vsm_cls.return_value = mock_vsm
        mock_llm = MagicMock()
        mock_lmm_instance = MagicMock()
        mock_lmm_instance.llm = mock_llm
        mock_lmm_cls.return_value = mock_lmm_instance
        return mock_llm

    @patch("ragify.agents.agentic.agent.LanguageModelManager")
    @patch("ragify.agents.agentic.agent.get_vectorstore_manager")
    @patch("ragify.agents.agentic.agent.get_config")
    def test_agent_exposes_compiled_langgraph(self, mock_get_config, mock_vsm_cls, mock_lmm_cls):
        mock_llm = self._patch_env(mock_get_config, mock_vsm_cls, mock_lmm_cls)
        mock_llm.invoke.return_value = _ai_response("答案")

        agent = AgenticRAG(kb_id="kb1")

        self.assertIsInstance(agent.graph, CompiledStateGraph)

    @patch("ragify.agents.agentic.agent.LanguageModelManager")
    @patch("ragify.agents.agentic.agent.get_vectorstore_manager")
    @patch("ragify.agents.agentic.agent.get_config")
    def test_tool_call_round_trip_appends_ai_and_tool_messages(
        self, mock_get_config, mock_vsm_cls, mock_lmm_cls
    ):
        mock_llm = self._patch_env(mock_get_config, mock_vsm_cls, mock_lmm_cls)
        mock_llm.invoke.side_effect = [
            _ai_response(
                tool_calls=[{"name": "retrieve_docs", "args": {"query": "RAG"}, "id": "call_1"}]
            ),
            _ai_response("最终答案"),
        ]

        agent = AgenticRAG(kb_id="kb1")
        result = agent.run("什么是 RAG")

        second_messages = mock_llm.invoke.call_args_list[1][0][0]
        ai_msgs = [m for m in second_messages if isinstance(m, AIMessage)]
        tool_msgs = [m for m in second_messages if isinstance(m, ToolMessage)]
        self.assertEqual(len(ai_msgs), 1)
        self.assertEqual(ai_msgs[0].tool_calls[0]["name"], "retrieve_docs")
        self.assertEqual(len(tool_msgs), 1)
        self.assertEqual(tool_msgs[0].tool_call_id, "call_1")
        self.assertIn("doc1.txt", tool_msgs[0].content)

        self.assertEqual(result["response"], "最终答案")
        self.assertEqual(result["iterations"], 2)
        self.assertEqual(len(result["tool_calls"]), 1)
        self.assertEqual(result["tool_calls"][0]["tool"], "retrieve_docs")
        self.assertEqual(result["tool_calls"][0]["iteration"], 1)
        self.assertIn("doc1.txt", result["tool_calls"][0]["output"])
        self.assertEqual(result["sources"][0]["source"], "kb/doc1.txt")

    @patch("ragify.agents.agentic.agent.LanguageModelManager")
    @patch("ragify.agents.agentic.agent.get_vectorstore_manager")
    @patch("ragify.agents.agentic.agent.get_config")
    def test_max_iterations_stops_loop(self, mock_get_config, mock_vsm_cls, mock_lmm_cls):
        mock_llm = self._patch_env(
            mock_get_config, mock_vsm_cls, mock_lmm_cls, {"agentic.max_iterations": 2}
        )
        mock_llm.invoke.side_effect = [
            _ai_response(tool_calls=[{"name": "retrieve_docs", "args": {"query": "a"}, "id": "c1"}]),
            _ai_response(tool_calls=[{"name": "retrieve_docs", "args": {"query": "b"}, "id": "c2"}]),
        ]

        agent = AgenticRAG(kb_id="kb1")
        result = agent.run("循环问题")

        self.assertEqual(mock_llm.invoke.call_count, 2)
        self.assertIn("已达到最大工具调用次数", result["response"])
        self.assertEqual(result["iterations"], 2)
        self.assertEqual(len(result["tool_calls"]), 2)
        self.assertEqual(len(result["sources"]), 1)

    @patch("ragify.agents.agentic.agent.LanguageModelManager")
    @patch("ragify.agents.agentic.agent.get_vectorstore_manager")
    @patch("ragify.agents.agentic.agent.get_config")
    def test_unknown_tool_is_logged_not_crashing(self, mock_get_config, mock_vsm_cls, mock_lmm_cls):
        mock_llm = self._patch_env(mock_get_config, mock_vsm_cls, mock_lmm_cls)
        mock_llm.invoke.side_effect = [
            _ai_response(tool_calls=[{"name": "retrieve_docs", "args": {"query": "x"}, "id": "c1"}]),
            _ai_response(tool_calls=[{"name": "nope", "args": {}, "id": "c2"}]),
            _ai_response("完成"),
        ]

        agent = AgenticRAG(kb_id="kb1")
        result = agent.run("问题")

        self.assertEqual(result["tool_calls"][1]["tool"], "nope")
        self.assertEqual(result["tool_calls"][1]["output"], "未知工具: nope")
        self.assertEqual(result["response"], "完成")

    @patch("ragify.agents.agentic.agent.LanguageModelManager")
    @patch("ragify.agents.agentic.agent.get_vectorstore_manager")
    @patch("ragify.agents.agentic.agent.get_config")
    def test_chat_history_included_before_current_query(
        self, mock_get_config, mock_vsm_cls, mock_lmm_cls
    ):
        mock_llm = self._patch_env(mock_get_config, mock_vsm_cls, mock_lmm_cls)
        mock_llm.invoke.side_effect = [
            _ai_response(tool_calls=[{"name": "retrieve_docs", "args": {"query": "q"}, "id": "c1"}]),
            _ai_response("回答"),
        ]

        agent = AgenticRAG(kb_id="kb1")
        agent.run(
            "现在的问题",
            chat_history=[
                {"role": "user", "content": "之前的问题"},
                {"role": "assistant", "content": "之前的回答"},
            ],
        )

        sent = mock_llm.invoke.call_args_list[0][0][0]
        self.assertIsInstance(sent[0], SystemMessage)
        self.assertIsInstance(sent[1], HumanMessage)
        self.assertEqual(sent[1].content, "之前的问题")
        self.assertIsInstance(sent[2], AIMessage)
        self.assertEqual(sent[2].content, "之前的回答")
        self.assertIsInstance(sent[3], HumanMessage)
        self.assertEqual(sent[3].content, "现在的问题")

    @patch("ragify.agents.agentic.agent.LanguageModelManager")
    @patch("ragify.agents.agentic.agent.get_vectorstore_manager")
    @patch("ragify.agents.agentic.agent.get_config")
    def test_tool_execution_failure_raises(self, mock_get_config, mock_vsm_cls, mock_lmm_cls):
        mock_llm = self._patch_env(mock_get_config, mock_vsm_cls, mock_lmm_cls)
        mock_vsm = mock_vsm_cls.return_value
        mock_vsm.similarity_search_with_score.side_effect = RuntimeError("db down")
        mock_llm.invoke.return_value = _ai_response(
            tool_calls=[{"name": "retrieve_docs", "args": {"query": "x"}, "id": "c1"}]
        )

        agent = AgenticRAG(kb_id="kb1")
        with self.assertRaises(RuntimeError) as ctx:
            agent.run("问题")
        self.assertIn("工具 retrieve_docs 执行失败", str(ctx.exception))

    @patch("ragify.agents.agentic.agent.LanguageModelManager")
    @patch("ragify.agents.agentic.agent.get_vectorstore_manager")
    @patch("ragify.agents.agentic.agent.get_config")
    def test_empty_response_without_tool_calls_raises(
        self, mock_get_config, mock_vsm_cls, mock_lmm_cls
    ):
        mock_llm = self._patch_env(mock_get_config, mock_vsm_cls, mock_lmm_cls)
        mock_llm.invoke.return_value = _ai_response("")

        agent = AgenticRAG(kb_id="kb1")
        with self.assertRaises(RuntimeError) as ctx:
            agent.run("问题")
        self.assertIn("智能体未能生成有效的回答", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
