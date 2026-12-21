"use client";

import { Brain, Sparkles } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Separator } from "@/components/ui/separator";
import { Slider } from "@/components/ui/slider";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import type { KnowledgeBase, QAMode } from "@/types";
import type { QAModelInfo } from "@/lib/qa-layout";

interface QASettingsPanelProps {
  mode: QAMode;
  setMode: (mode: QAMode) => void;
  kbId: string | null;
  setKbId: (id: string | null) => void;
  kbs: KnowledgeBase[];
  k: number;
  setK: (k: number) => void;
  modelInfo: QAModelInfo;
}

export function QASettingsPanel({
  mode,
  setMode,
  kbId,
  setKbId,
  kbs,
  k,
  setK,
  modelInfo,
}: QASettingsPanelProps) {
  return (
    <>
      <h4 className="mb-4 text-sm font-semibold">问答模式</h4>
      <div className="flex rounded-lg bg-muted p-1">
        <button
          onClick={() => setMode("standard")}
          className={`flex-1 rounded-md px-3 py-1.5 text-xs font-medium transition-colors ${
            mode === "standard"
              ? "bg-background text-foreground shadow-sm"
              : "text-muted-foreground hover:text-foreground"
          }`}
        >
          <Sparkles className="mr-1 inline h-3 w-3" />
          标准
        </button>
        <button
          onClick={() => setMode("agentic")}
          className={`flex-1 rounded-md px-3 py-1.5 text-xs font-medium transition-colors ${
            mode === "agentic"
              ? "bg-background text-chart-2 shadow-sm"
              : "text-muted-foreground hover:text-foreground"
          }`}
        >
          <Brain className="mr-1 inline h-3 w-3" />
          Agentic
        </button>
      </div>

      <Separator className="my-4" />

      <h4 className="mb-4 text-sm font-semibold">知识库选择</h4>
      <Select value={kbId ?? ""} onValueChange={setKbId}>
        <SelectTrigger>
          <SelectValue placeholder="选择知识库">
            {kbs.find((item) => item.id === kbId)?.name ?? "选择知识库"}
          </SelectValue>
        </SelectTrigger>
        <SelectContent>
          {kbs.map((kb) => (
            <SelectItem key={kb.id} value={kb.id}>
              {kb.name}
            </SelectItem>
          ))}
        </SelectContent>
      </Select>
      {kbs.length === 0 && (
        <p className="mt-2 text-xs text-muted-foreground">
          暂无可用知识库，请先在知识库管理页面创建
        </p>
      )}
      {kbs.length > 0 && !kbId && (
        <p className="mt-2 text-xs text-muted-foreground">
          请选择一个知识库开始问答
        </p>
      )}

      <Separator className="my-4" />

      <h4 className="mb-4 text-sm font-semibold">检索设置</h4>
      <div className="space-y-4">
        {mode === "standard" && (
          <div>
            <div className="mb-2 flex items-center justify-between">
              <label className="text-xs text-muted-foreground">检索数量 (k)</label>
              <span className="text-xs font-medium">{k}</span>
            </div>
            <Slider
              value={[k]}
              onValueChange={(v) => setK(Array.isArray(v) ? v[0] : v)}
              min={1}
              max={10}
              step={1}
              className="w-full"
            />
          </div>
        )}
        {mode === "agentic" && (
          <p className="text-xs text-muted-foreground">
            Agentic 模式下智能体自动决定检索策略，无需手动设置 k 值。
          </p>
        )}
        <Separator />
        <div className="space-y-2">
          <p className="text-xs text-muted-foreground">模型信息</p>
          <div className="flex flex-wrap gap-1.5">
            <Badge variant="outline" className="text-xs">
              大模型：{modelInfo.llmModel}
            </Badge>
            <Badge variant="outline" className="text-xs">
              嵌入模型：{modelInfo.embeddingModel}
            </Badge>
            <Badge variant="outline" className="text-xs">
              向量库：{modelInfo.vectorstoreType}
            </Badge>
            {mode === "agentic" && (
              <Badge variant="outline" className="text-xs border-chart-2/30 text-chart-2">
                Agentic 模式
              </Badge>
            )}
          </div>
        </div>
      </div>
    </>
  );
}
