"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { useParams, useRouter, useSearchParams } from "next/navigation";
import {
  Send,
  Loader2,
  Sparkles,
  Brain,
  SlidersHorizontal,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Badge } from "@/components/ui/badge";
import {
  Dialog,
  DialogContent,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import {
  queryRAG,
  agenticQuery,
  listKBs,
  isAbortError,
  getConversation,
  createConversation,
  saveConversation,
  getSystemSettings,
} from "@/lib/api";
import { buildModelInfo, type QAModelInfo } from "@/lib/qa-layout";
import { toast } from "sonner";
import type {
  ChatMessage,
  ConversationMessage,
  KnowledgeBase,
  QAMode,
  TopSource,
} from "@/types";
import { QASettingsPanel } from "@/components/qa/qa-settings-panel";
import { MessageBubble } from "@/components/qa/message-bubble";
import { SourceDrawer } from "@/components/qa/source-drawer";

function generateId() {
  return Math.random().toString(36).slice(2);
}

function toChatMessage(raw: ConversationMessage): ChatMessage {
  const parsed = raw.timestamp ? new Date(raw.timestamp) : new Date();
  return {
    ...raw,
    timestamp: Number.isNaN(parsed.getTime()) ? new Date() : parsed,
  };
}

function toWireMessage(msg: ChatMessage): ConversationMessage {
  const timestamp =
    msg.timestamp instanceof Date ? msg.timestamp.toISOString() : String(msg.timestamp);
  return { ...msg, timestamp };
}


export default function QAPage() {
  const { tenantId } = useParams<{ tenantId: string }>();
  const router = useRouter();
  const searchParams = useSearchParams();
  const conversationParam = searchParams.get("c");
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [k, setK] = useState(3);
  const [kbId, setKbId] = useState<string | null>(null);
  const [kbs, setKBs] = useState<KnowledgeBase[]>([]);
  const [mode, setMode] = useState<QAMode>("standard");
  const [currentConversationId, setCurrentConversationId] = useState<string | null>(null);
  const [sourceDrawer, setSourceDrawer] = useState<{ sources: TopSource[]; index: number } | null>(null);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [modelInfo, setModelInfo] = useState<QAModelInfo>(() => buildModelInfo(null));
  const scrollRef = useRef<HTMLDivElement>(null);
  const sendControllerRef = useRef<AbortController | null>(null);
  const convReqRef = useRef<AbortController | null>(null);
  const tenantRef = useRef(tenantId);

  // 切换工作区时同步清空知识库选中态和聊天记录——否则 agentic 模式会把
  // 上一个工作区的问答历史当作 chat_history 传给新工作区。
  const [lastTenantId, setLastTenantId] = useState(tenantId);
  if (lastTenantId !== tenantId) {
    setLastTenantId(tenantId);
    setKbId(null);
    setMessages([]);
    setLoading(false);
    setCurrentConversationId(null);
    setSourceDrawer(null);
  }

  // URL 中不再带会话 id（例如点击左侧「智能问答」新建会话）时清空当前会话
  const [lastConvParam, setLastConvParam] = useState<string | null>(conversationParam);
  if (lastConvParam !== conversationParam) {
    setLastConvParam(conversationParam);
    if (!conversationParam) {
      setCurrentConversationId(null);
      setMessages([]);
      setLoading(false);
    }
  }

  // 切换工作区/卸载时中止未完成的请求，避免迟到响应被误写进新工作区的对话。
  useEffect(() => {
    tenantRef.current = tenantId;
    sendControllerRef.current?.abort();
    sendControllerRef.current = null;
    convReqRef.current?.abort();
    convReqRef.current = null;
    return () => {
      sendControllerRef.current?.abort();
      convReqRef.current?.abort();
    };
  }, [tenantId]);

  useEffect(() => {
    const controller = new AbortController();
    listKBs(tenantId, controller.signal)
      .then((res) => {
        setKBs(res.knowledge_bases);
        setKbId((prev) =>
          prev ?? (res.knowledge_bases.length > 0 ? res.knowledge_bases[0].id : null)
        );
      })
      .catch((e) => {
        if (isAbortError(e)) return;
        setKBs([]);
        toast.error("加载知识库失败", { description: e instanceof Error ? e.message : "请重试" });
      });
    return () => controller.abort();
  }, [tenantId]);

  useEffect(() => {
    const controller = new AbortController();
    getSystemSettings(tenantId, controller.signal)
      .then((settings) => {
        if (!controller.signal.aborted) setModelInfo(buildModelInfo(settings));
      })
      .catch((e) => {
        if (isAbortError(e) || controller.signal.aborted) return;
        setModelInfo(buildModelInfo(null));
      });
    return () => controller.abort();
  }, [tenantId]);

  const openSettings = () => {
    setSettingsOpen(true);
    getSystemSettings(tenantId)
      .then((settings) => setModelInfo(buildModelInfo(settings)))
      .catch((e) => {
        if (isAbortError(e)) return;
        setModelInfo(buildModelInfo(null));
      });
  };

  const handleShowSources = useCallback((sources: TopSource[], index: number) => {
    setSourceDrawer({ sources, index });
  }, []);

  const resetToNewConversation = useCallback(() => {
    sendControllerRef.current?.abort();
    sendControllerRef.current = null;
    convReqRef.current?.abort();
    convReqRef.current = null;
    setLoading(false);
    setCurrentConversationId(null);
    setMessages([]);
    setInput("");
    setSourceDrawer(null);
  }, []);

  // 左侧栏点击「智能问答」时通过事件通知清空当前会话
  useEffect(() => {
    const handler = () => resetToNewConversation();
    window.addEventListener("ragify:new-conversation", handler);
    return () => window.removeEventListener("ragify:new-conversation", handler);
  }, [resetToNewConversation]);

  // 根据 URL 的 ?c=<会话ID> 加载对应会话（来自左侧栏历史会话点击）
  useEffect(() => {
    if (!conversationParam) return;
    if (conversationParam === currentConversationId) return;
    sendControllerRef.current?.abort();
    convReqRef.current?.abort();
    const controller = new AbortController();
    convReqRef.current = controller;
    (async () => {
      try {
        const detail = await getConversation(tenantId, conversationParam, controller.signal);
        if (controller.signal.aborted) return;
        setCurrentConversationId(detail.id);
        setMessages(detail.messages.map(toChatMessage));
        if (detail.kb_id) setKbId(detail.kb_id);
        if (detail.mode === "standard" || detail.mode === "agentic") {
          setMode(detail.mode);
        }
      } catch (e) {
        if (isAbortError(e)) return;
        toast.error("加载会话失败", {
          description: e instanceof Error ? e.message : "请重试",
        });
      }
    })();
    return () => controller.abort();
  }, [tenantId, conversationParam, currentConversationId]);

  useEffect(() => {
    if (scrollRef.current) {
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
    }
  }, [messages]);

  const persistConversation = useCallback(
    async (
      tenant: string,
      kb: string | null,
      qaMode: QAMode,
      allMessages: ChatMessage[]
    ) => {
      try {
        let convId = currentConversationId;
        if (!convId) {
          const created = await createConversation(tenant, {
            kb_id: kb ?? undefined,
            mode: qaMode,
          });
          convId = created.id;
        }
        const saved = await saveConversation(tenant, convId, {
          messages: allMessages.map(toWireMessage),
          kb_id: kb,
          mode: qaMode,
        });
        if (tenantRef.current !== tenant) return;
        setCurrentConversationId(saved.id);
        window.dispatchEvent(new Event("ragify:conversations-updated"));
        router.replace(`/w/${tenant}/qa?c=${saved.id}`);
      } catch (e) {
        if (isAbortError(e)) return;
        toast.error("保存会话记录失败", {
          description: e instanceof Error ? e.message : "请重试",
        });
      }
    },
    [currentConversationId, router]
  );

  const handleSend = useCallback(async () => {
    const query = input.trim();
    if (!query || loading || !kbId) return;

    const userMsg: ChatMessage = {
      id: generateId(),
      role: "user",
      content: query,
      timestamp: new Date(),
    };

    setMessages((prev) => [...prev, userMsg]);
    setInput("");
    setLoading(true);

    const controller = new AbortController();
    sendControllerRef.current = controller;
    // 只有当前这条用户消息还在对话里才追加回复（切换工作区/清空对话后
    // 旧请求的迟到响应不能写进新会话）。
    const appendIfStillActive = (msg: ChatMessage) => {
      setMessages((prev) =>
        prev.some((m) => m.id === userMsg.id) ? [...prev, msg] : prev
      );
    };
    try {
      let assistantMsg: ChatMessage;
      if (mode === "agentic") {
        const chatHistory = messages.map((m) => ({
          role: m.role,
          content: m.content,
        }));
        const result = await agenticQuery(
          tenantId, query, kbId ?? undefined, chatHistory, controller.signal
        );
        if (controller.signal.aborted) return;
        assistantMsg = {
          id: generateId(),
          role: "assistant",
          content: result.response,
          tool_calls: result.tool_calls,
          sources: result.sources,
          timestamp: new Date(),
        };
      } else {
        const result = await queryRAG(
          tenantId, query, k, undefined, kbId ?? undefined, controller.signal
        );
        if (controller.signal.aborted) return;
        // 引用来源按“知识库 + 文档 + 分块”粒度展示，覆盖全部命中的分块
        const chunkSources: TopSource[] = [];
        const seenChunks = new Set<string>();
        for (const doc of result.retrieved_documents ?? []) {
          const md = doc.metadata ?? {};
          const src = typeof md.source === "string" ? md.source : "";
          const docName = typeof md.document === "string" && md.document
            ? md.document
            : (src ? (src.split("/").pop() ?? "") : "");
          const chunkIndex = typeof md.chunk_index === "number" ? md.chunk_index : undefined;
          const key = `${src}#${chunkIndex ?? ""}`;
          if (seenChunks.has(key)) continue;
          seenChunks.add(key);
          chunkSources.push({
            source: src,
            document: docName,
            kb_id: typeof md.kb_id === "string" ? md.kb_id : undefined,
            kb_name: typeof md.kb_name === "string" ? md.kb_name : undefined,
            chunk_index: chunkIndex,
            chunk_total: typeof md.chunk_total === "number" ? md.chunk_total : undefined,
            content: typeof doc.page_content === "string" ? doc.page_content : undefined,
            score: typeof md.retrieval_score === "number" ? md.retrieval_score : 0,
          });
        }
        const sources = chunkSources.length > 0 ? chunkSources : result.query_summary.top_sources;
        assistantMsg = {
          id: generateId(),
          role: "assistant",
          content: result.response,
          sources,
          timestamp: new Date(),
        };
      }
      if (controller.signal.aborted) return;
      appendIfStillActive(assistantMsg);
      void persistConversation(tenantId, kbId, mode, [
        ...messages,
        userMsg,
        assistantMsg,
      ]);
    } catch (e) {
      if (isAbortError(e)) return;
      const errorMsg: ChatMessage = {
        id: generateId(),
        role: "assistant",
        content: `查询失败：${e instanceof Error ? e.message : "未知错误"}`,
        timestamp: new Date(),
      };
      appendIfStillActive(errorMsg);
      // 失败的问答也保留到历史会话，避免用户提问和错误提示丢失
      void persistConversation(tenantId, kbId, mode, [
        ...messages,
        userMsg,
        errorMsg,
      ]);
    } finally {
      if (sendControllerRef.current === controller) {
        sendControllerRef.current = null;
        setLoading(false);
      }
    }
  }, [input, loading, k, kbId, mode, messages, tenantId, persistConversation]);

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleSend();
    }
  };

  return (
    <div className="flex h-full min-h-0 flex-col">
      <div className="flex shrink-0 items-center justify-between gap-3 px-4 py-3 sm:px-6">
        <div className="min-w-0">
          <div className="flex items-center gap-2">
            <h1 className="text-lg font-semibold tracking-tight sm:text-xl">智能问答</h1>
            {mode === "agentic" && (
              <Badge className="border-chart-2/30 bg-chart-2/10 text-chart-2" variant="outline">
                <Brain className="mr-1 h-3 w-3" />
                Agentic
              </Badge>
            )}
          </div>
          <p className="mt-1 hidden text-xs text-muted-foreground sm:block">
            基于知识库的 RAG 对话，每个回答附带引用来源
          </p>
        </div>
        <Button
          variant="ghost"
          size="icon"
          onClick={openSettings}
          aria-label="设置"
          title="问答设置"
          className="shrink-0"
        >
          <SlidersHorizontal className="h-4 w-4" />
        </Button>
      </div>

      <div className="min-h-0 flex-1 overflow-y-auto" ref={scrollRef}>
          {messages.length === 0 ? (
            <div className="flex min-h-full flex-col items-center justify-center px-4 py-16 text-center">
              <div
                className={`mb-6 rounded-2xl p-6 ${
                  mode === "agentic" ? "bg-chart-2/5" : "glow-amber bg-primary/5"
                }`}
              >
                {mode === "agentic" ? (
                  <Brain className="mx-auto h-10 w-10 text-chart-2" />
                ) : (
                  <Sparkles className="mx-auto h-10 w-10 text-primary" />
                )}
              </div>
              <h3 className="text-lg font-semibold">
                {mode === "agentic" ? "开始 Agentic RAG 对话" : "开始 RAG 对话"}
              </h3>
              <p className="mt-2 max-w-md text-sm text-muted-foreground">
                {mode === "agentic"
                  ? "Agentic RAG 会自主使用工具逐步查找信息。在下方输入问题，系统将进行多步推理并给出精准回答。"
                  : "在下方输入你的问题，系统将从知识库中检索相关文档，并基于检索结果生成精准回答"}
              </p>
            </div>
          ) : (
            <div className="mx-auto w-full max-w-3xl space-y-6 px-4 py-6">
              {messages.map((msg) => (
                <MessageBubble
                  key={msg.id}
                  message={msg}
                  onShowSources={handleShowSources}
                />
              ))}
              {loading && (
                <div className="flex items-center gap-3 px-1">
                  <div className="flex h-8 w-8 items-center justify-center rounded-full bg-primary/10">
                    <Loader2 className="h-4 w-4 animate-spin text-primary" />
                  </div>
                  <span className="text-sm text-muted-foreground">
                    {mode === "agentic" ? "智能体正在思考..." : "正在检索知识库..."}
                  </span>
                </div>
              )}
            </div>
          )}
      </div>

      <div className="shrink-0 px-4 pb-4 pt-2 sm:pb-6">
        <div className="mx-auto flex w-full max-w-3xl items-center gap-2 rounded-2xl border border-border bg-background/80 p-2 shadow-sm">
          <Input
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder={
              !kbId
                ? "请先选择知识库"
                : mode === "agentic"
                  ? "输入你的问题，智能体将逐步分析..."
                  : "输入你的问题，例如：什么是 RAG 系统？"
            }
            disabled={loading || !kbId}
            className="flex-1 border-0 bg-transparent shadow-none focus-visible:ring-0"
          />
          <Button
            size="icon"
            className="h-9 w-9 shrink-0 rounded-xl"
            onClick={handleSend}
            disabled={loading || !input.trim() || !kbId}
            aria-label="发送"
          >
            {loading ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <Send className="h-4 w-4" />
            )}
          </Button>
        </div>
      </div>

      <Dialog open={settingsOpen} onOpenChange={setSettingsOpen}>
        <DialogContent className="max-h-[85vh] overflow-y-auto sm:max-w-md">
          <DialogHeader>
            <DialogTitle>问答设置</DialogTitle>
          </DialogHeader>
          <div className="px-1 pb-1">
            <QASettingsPanel
              mode={mode}
              setMode={setMode}
              kbId={kbId}
              setKbId={setKbId}
              kbs={kbs}
              k={k}
              setK={setK}
              modelInfo={modelInfo}
            />
          </div>
        </DialogContent>
      </Dialog>

      <SourceDrawer
        open={sourceDrawer !== null}
        onOpenChange={(open) => {
          if (!open) setSourceDrawer(null);
        }}
        sources={sourceDrawer?.sources ?? []}
        activeIndex={sourceDrawer?.index ?? 0}
        tenantId={tenantId}
        kbId={kbId}
        kbs={kbs}
      />
    </div>
  );
}
