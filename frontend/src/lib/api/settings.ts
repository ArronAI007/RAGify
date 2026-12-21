import { fetchJSON } from "./client";
import type { SystemSettingsResponse, SystemSettingsUpdate } from "@/types";

// ── System Settings ───────────────────────────────────────────────

export async function getSystemSettings(
  tenantId: string,
  signal?: AbortSignal
): Promise<SystemSettingsResponse> {
  return fetchJSON<SystemSettingsResponse>(`/api/tenants/${tenantId}/settings`, { signal });
}

export async function updateSystemSettings(
  tenantId: string,
  payload: SystemSettingsUpdate
): Promise<SystemSettingsResponse> {
  return fetchJSON<SystemSettingsResponse>(`/api/tenants/${tenantId}/settings`, {
    method: "PUT",
    body: JSON.stringify(payload),
  });
}
