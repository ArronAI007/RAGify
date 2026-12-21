"use client";

import { memo, useState } from "react";
import {
  Brain,
  Calculator,
  ChevronDown,
  ChevronUp,
  FileText,
  Folder,
  FolderPlus,
  Search,
  Sparkles,
  Wrench,
} from "lucide-react";
import type { ChatMessage, ToolCall, TopSource } from "@/types";

export const MessageBubble = memo(function MessageBubble({
  message,
  onShowSources,
}: {
  message: ChatMessage;
  onShowSources: (sources: TopSource[], index: number) => void;
}) {
  const isUser = message.role === "user";
  const hasToolCalls = message.tool_calls && message.tool_calls.length > 0;
  // 兼容历史记录：答案正文中的 [来源: ...] 标记不展示，来源统一在下方引用区展示
  const displayContent = isUser
    ? message.content
    : message.content.replace(/\s*\[来源[:：][^\]]*\]/g, "");

  return (
    <div className={`flex gap-3 ${isUser ? "justify-end" : ""}`}>
      {!isUser && (
        <div
          className={`flex h-8 w-8 shrink-0 items-center justify-center rounded-full ${
            hasToolCalls ? "bg-chart-2/10" : "bg-primary/10"
          }`}
        >
          {hasToolCalls ? (
            <Brain className="h-4 w-4 text-chart-2" />
          ) : (
            <Sparkles className="h-4 w-4 text-primary" />
          )}
        </div>
      )}
      <div className={`max-w-[80%] ${isUser ? "order-first" : ""}`}>
        {hasToolCalls && <ReasoningTrace toolCalls={message.tool_calls!} />}

        <div
          className={`rounded-2xl px-4 py-3 text-sm leading-relaxed ${
            isUser
              ? "bg-primary text-primary-foreground"
              : hasToolCalls
                ? "glass-strong border-l-2 border-l-chart-2/50"
                : "glass-strong"
          }`}
        >
          <p className="whitespace-pre-wrap">{displayContent}</p>
        </div>

        {message.sources && message.sources.length > 0 && (
          <div className="mt-2 flex flex-wrap items-center gap-1.5">
            <button
              type="button"
              onClick={() => onShowSources(message.sources!, 0)}
              className="inline-flex items-center gap-1 rounded-full border border-border bg-background/60 px-2.5 py-1 text-xs text-muted-foreground transition-colors hover:border-primary/30 hover:text-foreground"
            >
              <FileText className="h-3 w-3" />
              引用来源 {message.sources.length}
            </button>
            {message.sources.map((source: TopSource, i: number) => {
              const docName = source.document
                || (source.source ? source.source.split("/").pop() : "")
                || "未知文档";
              return (
                <button
                  key={`${source.source ?? docName}-${source.chunk_index ?? i}-${i}`}
                  type="button"
                  onClick={() => onShowSources(message.sources!, i)}
                  title={docName}
                  className="inline-flex max-w-[220px] items-center gap-1 truncate rounded-full bg-primary/5 px-2.5 py-1 text-xs text-primary transition-colors hover:bg-primary/10"
                >
                  <span className="shrink-0">[{i + 1}]</span>
                  <span className="truncate">
                    {docName}
                    {typeof source.chunk_index === "number" ? ` #${source.chunk_index + 1}` : ""}
                  </span>
                </button>
              );
            })}
          </div>
        )}
      </div>
      {isUser && (
        <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-secondary text-xs font-medium">
          U
        </div>
      )}
    </div>
  );
});

const TOOL_ICONS: Record<string, React.ComponentType<{ className?: string }>> = {
  retrieve_docs: Search,
  calculator: Calculator,
  index_directory: FolderPlus,
  list_files: Folder,
};

const TOOL_LABELS: Record<string, string> = {
  retrieve_docs: "检索知识库",
  calculator: "计算",
  index_directory: "索引目录",
  list_files: "列出文件",
};

function summarizeToolInput(input: Record<string, unknown>): string {
  const firstValue = Object.values(input)[0];
  return typeof firstValue === "string" ? firstValue : JSON.stringify(input);
}

// Agentic 模式的核心差异化能力：把工具调用过程做成可视化的推理时间线，
// 而不是隐藏在一个折叠按钮背后——用户应该能一眼看出"用了什么工具、查了什么"。
function ReasoningTrace({ toolCalls }: { toolCalls: ToolCall[] }) {
  return (
    <div className="mb-3 overflow-hidden rounded-xl border border-chart-2/20 bg-chart-2/[0.04]">
      <div className="flex items-center gap-2 border-b border-chart-2/15 px-3 py-2">
        <Brain className="h-3.5 w-3.5 text-chart-2" />
        <span className="text-xs font-semibold text-chart-2">推理过程</span>
        <span className="text-xs text-muted-foreground">· {toolCalls.length} 步</span>
      </div>
      <div className="px-3 py-2">
        {toolCalls.map((tc, i) => (
          <TraceStep key={i} toolCall={tc} isLast={i === toolCalls.length - 1} />
        ))}
      </div>
    </div>
  );
}

function TraceStep({ toolCall, isLast }: { toolCall: ToolCall; isLast: boolean }) {
  const [expanded, setExpanded] = useState(false);
  const Icon = TOOL_ICONS[toolCall.tool] ?? Wrench;
  const label = TOOL_LABELS[toolCall.tool] ?? toolCall.tool;

  return (
    <div className="flex gap-2.5">
      <div className="flex flex-col items-center">
        <div className="flex h-6 w-6 shrink-0 items-center justify-center rounded-full bg-chart-2/10">
          <Icon className="h-3 w-3 text-chart-2" />
        </div>
        {!isLast && <div className="my-0.5 w-px flex-1 bg-chart-2/15" />}
      </div>
      <button
        onClick={() => setExpanded(!expanded)}
        className="min-w-0 flex-1 rounded-lg py-1 pr-2 text-left text-xs transition-colors hover:bg-chart-2/5"
      >
        <div className="flex items-center justify-between gap-2">
          <div className="min-w-0">
            <p className="font-medium text-foreground">{label}</p>
            <p className="truncate text-muted-foreground">
              {summarizeToolInput(toolCall.input)}
            </p>
          </div>
          {expanded ? (
            <ChevronUp className="h-3 w-3 shrink-0 text-muted-foreground" />
          ) : (
            <ChevronDown className="h-3 w-3 shrink-0 text-muted-foreground" />
          )}
        </div>
        {expanded && (
          <div className="mt-1.5 space-y-1 rounded-lg border border-border bg-background/60 px-2.5 py-2 text-muted-foreground">
            <div>
              <span className="font-medium">输入: </span>
              {JSON.stringify(toolCall.input)}
            </div>
            <div>
              <span className="font-medium">输出: </span>
              <span className="line-clamp-3">{toolCall.output}</span>
            </div>
          </div>
        )}
      </button>
    </div>
  );
}
