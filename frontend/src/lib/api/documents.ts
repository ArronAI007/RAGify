import { fetchJSON } from "./client";
import type { ChunkListResponse, DocumentList } from "@/types";



export async function getDocuments(
  tenantId: string,
  kbId?: string,
  signal?: AbortSignal
): Promise<DocumentList> {
  const params = kbId ? `?kb_id=${encodeURIComponent(kbId)}` : "";
  return fetchJSON<DocumentList>(`/api/tenants/${tenantId}/documents${params}`, { signal });
}

export async function deleteDocument(
  tenantId: string,
  source: string,
  kbId: string
): Promise<{ success: boolean }> {
  return fetchJSON<{ success: boolean }>(`/api/tenants/${tenantId}/documents`, {
    method: "DELETE",
    body: JSON.stringify({ kb_id: kbId, source }),
  });
}

export interface UploadResult {
  saved: string[];
  rejected: string[];
  upload_dir: string;
}

// 注意：/api/upload 这个代理路由不走 callBackend/resolveCurrentTenant，是
// 直接把文件写到 Next.js 服务器本地磁盘的 ../data/{kb_id}/ 目录（Phase 1
// 遗留下来的实现，URL 本身不改）。但这里必须传 tenantId：路由内部要用它
// 校验 kb_id 确实属于这个工作区，否则任何登录用户都能往别的工作区的
// kb_id 目录里写文件，构成跨租户投毒。

export async function uploadFiles(
  tenantId: string,
  files: File[],
  kbId?: string
): Promise<UploadResult> {
  const formData = new FormData();
  for (const f of files) {
    formData.append("files", f);
  }
  formData.append("tenant_id", tenantId);
  if (kbId) {
    formData.append("kb_id", kbId);
  }
  const res = await fetch("/api/upload", {
    method: "POST",
    body: formData,
  });
  if (res.status === 401) {
    window.location.href = "/login";
    throw new Error("未登录");
  }
  if (!res.ok) {
    const body = await res.text();
    let message = body || `${res.status} ${res.statusText}`;
    try {
      const parsed = JSON.parse(body);
      if (parsed && typeof parsed.error === "string") message = parsed.error;
    } catch {
      // 非 JSON 响应，直接用原始文本
    }
    throw new Error(message);
  }
  return res.json();
}

// ── Chunks ──────────────────────────────────────────────────────

export async function getChunks(
  tenantId: string,
  source: string,
  kbId?: string,
  signal?: AbortSignal
): Promise<ChunkListResponse> {
  const params = new URLSearchParams({ source });
  if (kbId) params.set("kb_id", kbId);
  return fetchJSON<ChunkListResponse>(`/api/tenants/${tenantId}/chunks?${params}`, { signal });
}

export async function updateChunk(
  tenantId: string,
  chunkId: string,
  content: string,
  kbId?: string
): Promise<{ success: boolean }> {
  return fetchJSON<{ success: boolean }>(`/api/tenants/${tenantId}/chunks`, {
    method: "PUT",
    body: JSON.stringify({ chunk_id: chunkId, content, kb_id: kbId }),
  });
}
