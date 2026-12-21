"use client";

import Link from "next/link";
import {
  Sheet,
  SheetContent,
  SheetHeader,
  SheetTitle,
} from "@/components/ui/sheet";
import type { KnowledgeBase, TopSource } from "@/types";

export function SourceDrawer({
  open,
  onOpenChange,
  sources,
  activeIndex,
  tenantId,
  kbId,
  kbs,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  sources: TopSource[];
  activeIndex: number;
  tenantId: string;
  kbId: string | null;
  kbs: KnowledgeBase[];
}) {
  return (
    <Sheet open={open} onOpenChange={onOpenChange}>
        <SheetContent side="right" className="flex w-full flex-col gap-0 p-0 sm:max-w-lg">
          <SheetHeader className="border-b border-border px-4 py-4">
            <SheetTitle>引用来源（{sources.length}）</SheetTitle>
          </SheetHeader>
          <div className="flex-1 space-y-3 overflow-y-auto p-4">
            {sources.map((source: TopSource, i: number) => {
              const docName = source.document
                || (source.source ? source.source.split("/").pop() : "")
                || "未知文档";
              const sourceKbId = source.kb_id ?? kbId ?? undefined;
              const kbName = source.kb_name
                || (sourceKbId ? kbs.find((kb) => kb.id === sourceKbId)?.name : undefined)
                || "-";
              const active = i === activeIndex;
              return (
                <div
                  key={`${source.source ?? docName}-${source.chunk_index ?? i}-${i}`}
                  className={`rounded-xl border px-3.5 py-3 text-xs [content-visibility:auto] [contain-intrinsic-size:auto_220px] ${
                    active ? "border-primary/40 bg-primary/5" : "border-border bg-background/50"
                  }`}
                >
                  <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
                    <span className="inline-flex h-5 min-w-5 items-center justify-center rounded-full bg-primary/10 px-1.5 text-[11px] font-medium text-primary">
                      {i + 1}
                    </span>
                    <span className="text-muted-foreground">
                      知识库：
                      {sourceKbId ? (
                        <Link
                          href={`/w/${tenantId}/knowledge-base?kb=${encodeURIComponent(sourceKbId)}`}
                          className="text-primary underline-offset-2 hover:underline"
                        >
                          {kbName}
                        </Link>
                      ) : (
                        <span className="text-foreground">{kbName}</span>
                      )}
                    </span>
                    <span className="text-muted-foreground">
                      文档：<span className="text-primary">{docName}</span>
                    </span>
                    <span className="text-muted-foreground">
                      分块：
                      <span className="text-foreground">
                        {typeof source.chunk_index === "number"
                          ? `#${source.chunk_index + 1}${typeof source.chunk_total === "number" ? `（共 ${source.chunk_total} 块）` : ""}`
                          : "-"}
                      </span>
                    </span>
                    <span className="ml-auto text-muted-foreground">
                      {((source.score ?? 0) * 100).toFixed(0)}% 相关
                    </span>
                  </div>
                  {source.content ? (
                    <div className="mt-2 whitespace-pre-wrap rounded-lg bg-muted/50 px-3 py-2.5 text-sm leading-relaxed text-foreground/90">
                      {source.content}
                    </div>
                  ) : (
                    <p className="mt-2 text-xs text-muted-foreground">
                      历史会话未保存分块内容，重新提问可查看完整引用
                    </p>
                  )}
                </div>
              );
            })}
          </div>
        </SheetContent>
    </Sheet>
  );
}
