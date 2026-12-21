import type { ConversationSummary, SystemSettingsResponse } from "@/types";

/** 会话时间分组键 */
export type ConversationGroupKey = "today" | "yesterday" | "week" | "earlier";

/** 侧栏会话时间分组 */
export interface ConversationGroup {
  key: ConversationGroupKey;
  label: string;
  items: ConversationSummary[];
}

/** 问答设置的模型信息展示项（空值统一为「未配置」） */
export interface QAModelInfo {
  llmModel: string;
  embeddingModel: string;
  vectorstoreType: string;
}

const DAY_MS = 24 * 60 * 60 * 1000;

function startOfLocalDay(date: Date): number {
  return new Date(date.getFullYear(), date.getMonth(), date.getDate()).getTime();
}

/**
 * 按本地时区创建日期将会话分为「今天 / 昨天 / 7 天内 / 更早」四组。
 * 缺失、非法或未来时间归入「更早」；组内保持传入顺序。
 *
 * @param conversations 历史会话摘要列表
 * @param now 当前时间，默认取系统当前时间
 * @returns 固定顺序的四个分组（含空分组）
 */
export function groupConversationsByDate(
  conversations: ConversationSummary[],
  now: Date = new Date()
): ConversationGroup[] {
  const groups: ConversationGroup[] = [
    { key: "today", label: "今天", items: [] },
    { key: "yesterday", label: "昨天", items: [] },
    { key: "week", label: "7 天内", items: [] },
    { key: "earlier", label: "更早", items: [] },
  ];
  const nowStart = startOfLocalDay(now);

  for (const conv of conversations) {
    const created = new Date(conv.created_at);
    let target = groups[3];
    if (!Number.isNaN(created.getTime())) {
      const days = Math.round((nowStart - startOfLocalDay(created)) / DAY_MS);
      if (days === 0) target = groups[0];
      else if (days === 1) target = groups[1];
      else if (days >= 2 && days <= 7) target = groups[2];
    }
    target.items.push(conv);
  }

  return groups;
}


/**
 * 从工作区系统设置派生模型信息展示项；接口失败（null）或字段缺失/空白返回「未配置」。
 *
 * @param settings 工作区系统设置，读取失败时为 null
 * @returns 大模型名称、嵌入模型名称与向量库类型
 */
export function buildModelInfo(
  settings: SystemSettingsResponse | null
): QAModelInfo {
  const pick = (value: unknown): string => {
    if (typeof value !== "string") return "未配置";
    const trimmed = value.trim();
    return trimmed ? trimmed : "未配置";
  };
  if (!settings) {
    return { llmModel: "未配置", embeddingModel: "未配置", vectorstoreType: "未配置" };
  }
  return {
    llmModel: pick(settings.llm?.model_name),
    embeddingModel: pick(settings.embeddings?.model_name),
    vectorstoreType: pick(settings.vectorstore?.type),
  };
}
