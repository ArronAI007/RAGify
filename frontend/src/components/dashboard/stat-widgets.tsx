"use client";

import type { ComponentType } from "react";
import { Card, CardContent } from "@/components/ui/card";

export function MetaStat({
  title,
  value,
  icon: Icon,
  trend,
  tone = "neutral",
}: {
  title: string;
  value: string | number;
  icon: ComponentType<{ className?: string }>;
  trend: string;
  tone?: "neutral" | "positive" | "negative";
}) {
  const toneClass =
    tone === "positive"
      ? "text-emerald-600"
      : tone === "negative"
        ? "text-destructive"
        : "text-foreground";

  return (
    <Card className="glass overflow-hidden transition-colors duration-200 hover:border-primary/25 hover:bg-primary/[0.03]">
      <CardContent className="flex items-center gap-3 py-3.5">
        <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-muted">
          <Icon className="h-3.5 w-3.5 text-muted-foreground" />
        </div>
        <div className="min-w-0 flex-1">
          <p className="truncate text-xs text-muted-foreground">{title}</p>
          <p className={`truncate text-sm font-semibold tracking-tight ${toneClass}`}>{value}</p>
        </div>
        {trend && (
          <span className="hidden shrink-0 truncate text-xs text-muted-foreground/70 lg:block lg:max-w-24">
            {trend}
          </span>
        )}
      </CardContent>
    </Card>
  );
}

export function Step({ index, text }: { index: number; text: string }) {
  return (
    <div className="flex items-start gap-3">
      <span className="flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-primary/10 text-xs font-medium text-primary">
        {index}
      </span>
      <span>{text}</span>
    </div>
  );
}
