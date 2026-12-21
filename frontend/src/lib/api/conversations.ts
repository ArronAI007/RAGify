import { fetchJSON } from "./client";
import type { ConversationDetail, ConversationMessage, ConversationSummary } from "@/types";

// ── Conversations ────────────────────────────────────────────────

export async function listConversations(
  tenantId: string,
  signal?: AbortSignal
): Promise<{ conversations: ConversationSummary[] }> {
  return fetchJSON<{ conversations: ConversationSummary[] }>(
    `/api/tenants/${tenantId}/conversations`,
    { signal }
  );
}

export async function createConversation(
  tenantId: string,
  payload: { kb_id?: string; mode: "standard" | "agentic"; title?: string }
): Promise<ConversationDetail> {
  return fetchJSON<ConversationDetail>(`/api/tenants/${tenantId}/conversations`, {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export async function getConversation(
  tenantId: string,
  conversationId: string,
  signal?: AbortSignal
): Promise<ConversationDetail> {
  return fetchJSON<ConversationDetail>(
    `/api/tenants/${tenantId}/conversations/${conversationId}`,
    { signal }
  );
}

export async function saveConversation(
  tenantId: string,
  conversationId: string,
  payload: {
    messages: ConversationMessage[];
    kb_id?: string | null;
    mode?: "standard" | "agentic";
    title?: string;
  }
): Promise<ConversationDetail> {
  return fetchJSON<ConversationDetail>(
    `/api/tenants/${tenantId}/conversations/${conversationId}`,
    { method: "PUT", body: JSON.stringify(payload) }
  );
}

export async function deleteConversation(
  tenantId: string,
  conversationId: string
): Promise<{ success: boolean }> {
  return fetchJSON<{ success: boolean }>(
    `/api/tenants/${tenantId}/conversations/${conversationId}`,
    { method: "DELETE" }
  );
}
