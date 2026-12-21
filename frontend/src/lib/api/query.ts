import { fetchJSON } from "./client";
import type { AgenticQueryResult, QueryResult } from "@/types";

// ── Query ─────────────────────────────────────────────────────────

export async function queryRAG(
  tenantId: string,
  query: string,
  k = 3,
  scoreThreshold?: number,
  kbId?: string,
  signal?: AbortSignal
): Promise<QueryResult> {
  return fetchJSON<QueryResult>(`/api/tenants/${tenantId}/query`, {
    method: "POST",
    body: JSON.stringify({
      query,
      k,
      score_threshold: scoreThreshold,
      kb_id: kbId,
    }),
    signal,
  });
}

export async function agenticQuery(
  tenantId: string,
  query: string,
  kbId?: string,
  chatHistory?: { role: string; content: string }[],
  signal?: AbortSignal
): Promise<AgenticQueryResult> {
  return fetchJSON<AgenticQueryResult>(`/api/tenants/${tenantId}/query/agentic`, {
    method: "POST",
    body: JSON.stringify({
      query,
      kb_id: kbId,
      chat_history: chatHistory,
    }),
    signal,
  });
}
