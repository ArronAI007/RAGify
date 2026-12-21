"""Agentic RAG编排：LangGraph StateGraph + OpenAI 兼容 function calling。

使用自建 StateGraph（agent -> tools -> agent ...）而非 LangChain 1.0.5 自带的
create_agent（当前依赖组合下存在 ExecutionInfo 导入错误）。
"""

import logging
import os
import re
import uuid
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from ragify.config import get_config
from ragify.core.exceptions import InsufficientKnowledgeError
from ragify.core.llm.language_models import LanguageModelManager
from ragify.core.vectorstore.vectorstores import get_vectorstore_manager
from ragify.agents.agentic.skills import SkillRegistry

logger = logging.getLogger("ragify.agents.agentic.agent")

MAX_ITERATIONS = 8

# ── OpenAI-compatible tool schema helpers ───────────────────────────


def _tool_to_function_def(tool: dict) -> dict:
    return {
        "type": "function",
        "function": {
            "name": tool["name"],
            "description": tool.get("description", ""),
            "parameters": tool.get("parameters", {"type": "object", "properties": {}}),
        },
    }


# ── Default tools ───────────────────────────────────────────────────


def _retrieve_docs(
    query: str,
    kb_id: str | None = None,
    sink: list[dict] | None = None,
    persist_directory: str | None = None,
) -> str:
    """Search the vector store for relevant documents, filtered by the configured score threshold.

    Real source metadata and relevance scores are appended to `sink` (when given) so the
    caller can report accurate citations instead of guessing from the query text.
    """
    vm = get_vectorstore_manager(persist_directory)
    cfg = get_config()
    k = cfg.get("retrieval.k", 3)
    score_threshold = cfg.get("retrieval.score_threshold")
    results = vm.similarity_search_with_score(query, k=k, score_threshold=score_threshold)
    if not results:
        return (
            "未找到足够相关的文档（低于相关度阈值）。"
            "可以尝试更换关键词，或将问题拆解为更具体/更宽泛的表述后重新检索。"
        )
    parts: list[str] = []
    for i, (doc, score) in enumerate(results, 1):
        src = doc.metadata.get("source", "unknown")
        doc_name = os.path.basename(src) if src else "unknown"
        chunk_index = doc.metadata.get("chunk_index")
        chunk_total = doc.metadata.get("chunk_total")
        parts.append(
            f"[文档 {i}] 文档: {doc_name} 分块: {chunk_index} (相关度分数: {score:.3f})\n{doc.page_content}"
        )
        if sink is not None:
            sink.append({
                "source": src,
                "document": doc_name,
                "chunk_index": chunk_index,
                "chunk_total": chunk_total,
                "content": doc.page_content,
                "score": float(score),
            })
    return "\n\n---\n\n".join(parts)


def _calculator(expression: str) -> str:
    """Safely evaluate a mathematical expression."""
    import ast
    import math
    import operator

    allowed_operators = {
        ast.Add: operator.add, ast.Sub: operator.sub,
        ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
        ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos,
    }

    def _eval(node):
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp):
            op_type = type(node.op)
            if op_type not in allowed_operators:
                raise ValueError(f"不支持的操作符: {op_type.__name__}")
            return allowed_operators[op_type](_eval(node.left), _eval(node.right))
        if isinstance(node, ast.UnaryOp):
            op_type = type(node.op)
            if op_type not in allowed_operators:
                raise ValueError(f"不支持的一元操作符: {op_type.__name__}")
            return allowed_operators[op_type](_eval(node.operand))
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise ValueError("只允许简单函数调用")
            func_name = node.func.id
            allowed_funcs = {"abs": abs, "round": round, "max": max, "min": min, "sum": sum}
            if func_name in allowed_funcs:
                args = [_eval(a) for a in node.args]
                return allowed_funcs[func_name](*args)
            raise ValueError(f"不允许的函数调用: {func_name}")
        if isinstance(node, ast.Attribute):
            if isinstance(node.value, ast.Name) and node.value.id == "math":
                math_attrs = {
                    "sin": math.sin, "cos": math.cos, "tan": math.tan,
                    "sqrt": math.sqrt, "log": math.log, "log10": math.log10,
                    "exp": math.exp, "ceil": math.ceil, "floor": math.floor,
                    "pi": math.pi, "e": math.e,
                }
                if node.attr in math_attrs:
                    return math_attrs[node.attr]
            raise ValueError("只允许访问 math 模块的属性")
        if isinstance(node, ast.Name):
            allowed_names = {"pi": math.pi, "e": math.e}
            if node.id in allowed_names:
                return allowed_names[node.id]
            raise ValueError(f"未定义的名称: {node.id}")
        raise ValueError(f"不支持的表达式类型: {type(node).__name__}")

    try:
        tree = ast.parse(expression, mode="eval")
        result = _eval(tree)
        return f"{expression} = {result}"
    except SyntaxError:
        return f"语法错误: 无法解析表达式 '{expression}'"
    except (ZeroDivisionError, OverflowError, TypeError) as e:
        return f"计算失败: {str(e)}"


def _index_directory(
    directory_path: str,
    clear_existing: bool = False,
    persist_directory: str | None = None,
) -> str:
    from ragify.agents.tools import IndexingTool
    return IndexingTool.index_directory(
        directory_path, clear_existing, persist_directory=persist_directory
    )


def _list_files(directory: str, pattern: str | None = None) -> str:
    from ragify.agents.tools import FileManagementTool
    return FileManagementTool.list_files(directory, pattern)


def _all_tool_defs(
    kb_id: str | None,
    sources_sink: list[dict] | None,
    persist_directory: str | None = None,
) -> dict[str, dict]:
    """Build the full catalogue of tools the agent can be given, keyed by name."""
    return {
        "retrieve_docs": {
            "name": "retrieve_docs",
            "description": "从知识库中检索与查询相关的文档内容。用于查找知识库中的信息。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "检索查询字符串",
                    },
                },
                "required": ["query"],
            },
            "handler": lambda query: _retrieve_docs(
                query, kb_id, sink=sources_sink, persist_directory=persist_directory
            ),
        },
        "calculator": {
            "name": "calculator",
            "description": "计算数学表达式。支持四则运算、math模块函数（sin, cos, sqrt, log等）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "要计算的数学表达式，例如 '2 + 3 * 4' 或 'sqrt(16)'",
                    },
                },
                "required": ["expression"],
            },
            "handler": lambda expression: _calculator(expression),
        },
        "index_directory": {
            "name": "index_directory",
            "description": "将指定目录下的文档索引进知识库，用于用户要求补充/更新知识库内容时。",
            "parameters": {
                "type": "object",
                "properties": {
                    "directory_path": {"type": "string", "description": "待索引的目录路径"},
                    "clear_existing": {
                        "type": "boolean",
                        "description": "是否在索引前清空现有向量库，默认 false",
                    },
                },
                "required": ["directory_path"],
            },
            "handler": lambda directory_path, clear_existing=False: _index_directory(
                directory_path, clear_existing, persist_directory=persist_directory
            ),
        },
        "list_files": {
            "name": "list_files",
            "description": "列出某个目录下的文件，用于探索可供索引的原始文档。",
            "parameters": {
                "type": "object",
                "properties": {
                    "directory": {"type": "string", "description": "目录路径"},
                    "pattern": {"type": "string", "description": "可选的文件匹配模式，例如 '*.pdf'"},
                },
                "required": ["directory"],
            },
            "handler": lambda directory, pattern=None: _list_files(directory, pattern),
        },
    }


def get_agentic_tools(
    kb_id: str | None = None,
    sources_sink: list[dict] | None = None,
    persist_directory: str | None = None,
) -> list[dict]:
    """Assemble the tool set available to the agent, per `agentic.tools` config."""
    cfg = get_config()
    enabled_names = cfg.get("agentic.tools") or ["retrieve_docs", "calculator"]
    catalogue = _all_tool_defs(kb_id, sources_sink, persist_directory)
    return [catalogue[name] for name in enabled_names if name in catalogue]


# ── Agent loop ──────────────────────────────────────────────────────


def _dedupe_sources(sources: list[dict]) -> list[dict]:
    """Collapse repeated citations of the same source, keeping first-seen order."""
    seen: dict[tuple, dict] = {}
    for s in sources:
        seen.setdefault((s.get("source"), s.get("chunk_index")), s)
    return list(seen.values())


BASE_SYSTEM_PROMPT = (
    "你是一个智能知识库助手，只能依据知识库检索到的文档回答用户问题。\n"
    "回答任何问题前必须先使用 retrieve_docs 工具检索知识库文档，禁止使用知识库之外的知识回答。\n"
    "如果检索结果不相关或为空，可以尝试更换关键词、拆解问题后重新检索；仍然没有结果时，"
    "必须明确说明知识库中没有相关资料，不能自行作答。\n"
    "不要在回答正文中输出 [来源: ...] 之类的引用标记，引用来源由系统单独展示。\n"
    "仅在用户明确要求计算时使用 calculator 工具，计算结果不能替代知识库依据。"
)

REFLECTION_PROMPT = (
    "请检查你刚才的回答是否完全基于上面检索到的文档内容，且没有编造未出现过的信息。\n"
    "如果回答准确、有据可查，请原样重复该回答；如果存在不准确或缺乏依据的地方，请给出修正后的回答。\n"
    "直接输出最终回答本身，不要加任何解释或前缀。\n\n"
    f"你的草稿回答:\n{{draft}}"
)


class _AgentState(TypedDict):
    """LangGraph 图中流转的状态。"""

    messages: Annotated[list, add_messages]
    tool_calls: list[dict]
    iterations: int
    final_response: str


def _normalize_tool_calls(raw_tool_calls: Any) -> list[dict]:
    """把 LLM 响应中的 tool_calls 统一成 LangChain 规范的 {name,args,id} 字典。"""
    normalized: list[dict] = []
    for tc in raw_tool_calls or []:
        if isinstance(tc, dict):
            name = tc.get("name", "")
            args = tc.get("args") or {}
            tc_id = tc.get("id") or ""
        else:
            name = getattr(tc, "name", "")
            args = getattr(tc, "args", {}) or {}
            tc_id = getattr(tc, "id", "") or ""
        normalized.append({
            "name": str(name),
            "args": args if isinstance(args, dict) else {},
            "id": str(tc_id) or f"call_{uuid.uuid4().hex}",
        })
    return normalized


class AgenticRAG:
    """基于 LangGraph StateGraph 的 RAG Agent。

    图结构：START -> agent -(-有 tool_calls)-> tools -> (未超限) agent
                       |                         \-> (达到 max_iterations) max_iterations -> END
                       \- (无 tool_calls 且有文本) -> finalize -> END
    """

    def __init__(
        self,
        kb_id: str | None = None,
        tools: list[dict] | None = None,
        max_iterations: int | None = None,
        persist_directory: str | None = None,
    ):
        cfg = get_config()
        self.kb_id = kb_id
        self.persist_directory = persist_directory
        self.retrieved_sources: list[dict] = []
        self.tools = tools or get_agentic_tools(
            kb_id, sources_sink=self.retrieved_sources, persist_directory=persist_directory
        )
        self.max_iterations = max_iterations or cfg.get("agentic.max_iterations", MAX_ITERATIONS)
        self.tool_map = {t["name"]: t["handler"] for t in self.tools}
        self.tool_schemas = [_tool_to_function_def(t) for t in self.tools]
        self.enabled_skills = set(cfg.get("agentic.skills") or [])
        self.reflection_enabled = bool(cfg.get("agentic.reflection", False))

        self.llm_manager = LanguageModelManager()
        self.llm = self.llm_manager.llm
        self.graph = self._build_graph()

    def _build_graph(self):
        """构建并编译 Agentic RAG 的 LangGraph 状态图。"""
        builder = StateGraph(_AgentState)
        builder.add_node("agent", self._agent_node)
        builder.add_node("tools", self._tools_node)
        builder.add_node("finalize", self._finalize_node)
        builder.add_node("max_iterations", self._max_iterations_node)
        builder.add_edge(START, "agent")
        builder.add_conditional_edges(
            "agent",
            self._route_after_agent,
            {"tools": "tools", "finalize": "finalize"},
        )
        builder.add_conditional_edges(
            "tools",
            self._route_after_tools,
            {"agent": "agent", "max_iterations": "max_iterations"},
        )
        builder.add_edge("finalize", END)
        builder.add_edge("max_iterations", END)
        return builder.compile()

    def _build_system_prompt(self, query: str) -> str:
        """Match query keywords against enabled skills and fold their instructions in."""
        matched = [
            s for s in SkillRegistry().match(query)
            if not self.enabled_skills or s.name in self.enabled_skills
        ]
        if not matched:
            return BASE_SYSTEM_PROMPT
        skill_context = "\n".join(
            f"[已激活技能: {s.name}] {s.system_prompt}" for s in matched if s.system_prompt
        )
        return f"{BASE_SYSTEM_PROMPT}\n\n{skill_context}"

    def _agent_node(self, state: _AgentState) -> dict:
        """调用 LLM，把响应规范化为 AIMessage（保留 tool_calls）。"""
        try:
            response = self.llm.invoke(
                state["messages"],
                tools=self.tool_schemas if self.tool_schemas else None,
            )
        except Exception as e:
            logger.exception("LLM call failed at iteration %s", state.get("iterations", 0))
            raise RuntimeError(f"调用模型失败: {e}") from e

        content = getattr(response, "content", "") or ""
        tool_calls = _normalize_tool_calls(getattr(response, "tool_calls", None) or [])
        ai_message = AIMessage(content=str(content), tool_calls=tool_calls)
        return {
            "messages": [ai_message],
            "iterations": state.get("iterations", 0) + 1,
        }

    def _tools_node(self, state: _AgentState) -> dict:
        """依次执行最后一条 AI 消息请求的工具，并把结果作为 ToolMessage 写回。"""
        messages = state["messages"]
        last = messages[-1]
        tool_call_log = list(state.get("tool_calls", []))
        iteration = state.get("iterations", 0)
        new_messages: list = []

        for tc in getattr(last, "tool_calls", []) or []:
            name = tc.get("name", "")
            args = tc.get("args", {}) or {}
            tc_id = tc.get("id", "")
            entry = {
                "tool": name,
                "input": args,
                "output": "",
                "iteration": iteration,
            }
            if name in self.tool_map:
                try:
                    result = self.tool_map[name](**args)
                    entry["output"] = str(result)
                except Exception as e:
                    logger.exception("工具 %s 执行出错", name)
                    raise RuntimeError(f"工具 {name} 执行失败: {e}") from e
            else:
                entry["output"] = f"未知工具: {name}"

            tool_call_log.append(entry)
            new_messages.append(ToolMessage(content=entry["output"], tool_call_id=tc_id))

        return {"messages": new_messages, "tool_calls": tool_call_log}

    @staticmethod
    def _route_after_agent(state: _AgentState) -> str:
        """有 tool_calls 走工具节点；无工具但有文本走收尾；否则报错。"""
        last = state["messages"][-1]
        if getattr(last, "tool_calls", None):
            return "tools"
        if getattr(last, "content", "") or "":
            return "finalize"
        raise RuntimeError("智能体未能生成有效的回答")

    def _route_after_tools(self, state: _AgentState) -> str:
        """工具执行后：未达到迭代上限继续问模型，否则返回上限提示。"""
        if state.get("iterations", 0) >= self.max_iterations:
            return "max_iterations"
        return "agent"

    def _finalize_node(self, state: _AgentState) -> dict:
        """收尾：校验已检索来源、按需反思、清理来源标记。"""
        content = getattr(state["messages"][-1], "content", "") or ""
        sources = _dedupe_sources(list(self.retrieved_sources))
        if not sources:
            raise InsufficientKnowledgeError(
                "知识库中未检索到与问题相关的内容，无法基于知识库生成回答"
            )
        if self.reflection_enabled:
            content = self._reflect(list(state["messages"][:-1]), str(content))
        content = re.sub(r"\s*\[来源[:：][^\]]*\]", "", str(content or "")).strip()
        return {"final_response": content}

    @staticmethod
    def _max_iterations_node(state: _AgentState) -> dict:
        """达到最大迭代次数时的终止提示。"""
        return {"final_response": "已达到最大工具调用次数，请尝试简化你的问题。"}

    def run(self, query: str, chat_history: list[dict] | None = None) -> dict:
        """执行一次 Agentic RAG 问答。

        Args:
            query: 用户当前问题
            chat_history: 历史对话 [{"role": "user"|"assistant", "content": "..."}]

        Returns:
            {response, tool_calls, sources, iterations}
        """
        self.retrieved_sources.clear()
        system_prompt = self._build_system_prompt(query)
        messages: list = [SystemMessage(content=system_prompt)]

        if chat_history:
            for item in chat_history:
                if item.get("role") == "user":
                    messages.append(HumanMessage(content=item.get("content", "")))
                elif item.get("role") == "assistant":
                    messages.append(AIMessage(content=item.get("content", "")))

        messages.append(HumanMessage(content=query))

        final_state = self.graph.invoke(
            {
                "messages": messages,
                "tool_calls": [],
                "iterations": 0,
                "final_response": "",
            },
            config={"recursion_limit": max(25, self.max_iterations * 2 + 5)},
        )

        return {
            "response": final_state.get("final_response", ""),
            "tool_calls": final_state.get("tool_calls", []),
            "sources": _dedupe_sources(list(self.retrieved_sources)),
            "iterations": final_state.get("iterations", 0),
        }

    def _reflect(self, messages: list, draft_answer: str) -> str:
        """One extra LLM pass that checks the draft answer against retrieved context.

        Gated behind `agentic.reflection` since it doubles the LLM calls for the final
        turn — worth it for answer quality, but adds latency/cost, so it defaults to off.
        """
        reflect_messages = messages + [
            HumanMessage(content=REFLECTION_PROMPT.format(draft=draft_answer))
        ]
        try:
            response = self.llm.invoke(reflect_messages)
            revised = (getattr(response, "content", "") or "").strip()
            return revised or draft_answer
        except Exception as e:
            logger.warning(f"Reflection step failed, keeping draft answer: {e}", exc_info=True)
            return draft_answer
