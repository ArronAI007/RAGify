import { fetchJSON } from "./client";
import type { KBListResponse, KnowledgeBase } from "@/types";

// ── Knowledge Bases ──────────────────────────────────────────────

export async function listKBs(tenantId: string, signal?: AbortSignal): Promise<KBListResponse> {
  return fetchJSON<KBListResponse>(`/api/tenants/${tenantId}/knowledge-bases`, { signal });
}

export async function createKB(
  tenantId: string,
  name: string,
  description?: string
): Promise<KnowledgeBase> {
  return fetchJSON<KnowledgeBase>(`/api/tenants/${tenantId}/knowledge-bases`, {
    method: "POST",
    body: JSON.stringify({ name, description }),
  });
}

export async function deleteKB(tenantId: string, id: string): Promise<{ success: boolean }> {
  return fetchJSON<{ success: boolean }>(`/api/tenants/${tenantId}/knowledge-bases/${id}`, {
    method: "DELETE",
  });
}
