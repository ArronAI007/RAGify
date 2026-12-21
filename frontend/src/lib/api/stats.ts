import { fetchJSON } from "./client";
import type { HealthStatus, SystemStats } from "@/types";

// ── Stats & Health ────────────────────────────────────────────────

export async function getStats(
  tenantId: string,
  kbId?: string,
  signal?: AbortSignal
): Promise<SystemStats> {
  const params = kbId ? `?kb_id=${encodeURIComponent(kbId)}` : "";
  return fetchJSON<SystemStats>(`/api/tenants/${tenantId}/stats${params}`, { signal });
}

// 全局健康检查，不挂在任何工作区维度下，故意不加 tenantId 参数。
export async function getHealth(signal?: AbortSignal): Promise<HealthStatus> {
  return fetchJSON<HealthStatus>("/api/health", { signal });
}
