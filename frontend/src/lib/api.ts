import type {
  IndexingSummary,
  IndexJobStatus,
  SystemSettingsResponse,
  SystemSettingsUpdate,
  ConversationDetail,
  ConversationMessage,
  ConversationSummary,
  QueryResult,
  AgenticQueryResult,
  SystemStats,
  HealthStatus,
  DocumentList,
  KnowledgeBase,
  KBListResponse,
  ChunkListResponse,
} from "@/types";

export interface UploadResult {
  saved: string[];
  rejected: string[];
  upload_dir: string;
}

export function isAbortError(e: unknown): boolean {
  return e instanceof Error && e.name === "AbortError";
}

export async function fetchJSON<T>(url: string, options?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...options,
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
      if (typeof parsed.detail === "string") message = parsed.detail;
      else if (typeof parsed.error === "string") message = parsed.error;
    } catch {
      // 非 JSON 响应，直接用原始文本
    }
    throw new Error(message);
  }
  return res.json();
}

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

// ── Indexing ─────────────────────────────────────────────────────

async function waitForIndexJob(
  tenantId: string,
  jobId: string,
  kbId?: string
): Promise<IndexingSummary> {
  const params = new URLSearchParams({ job_id: jobId });
  if (kbId) params.set("kb_id", kbId);
  const deadline = Date.now() + 30 * 60 * 1000;
  while (Date.now() < deadline) {
    const job = await fetchJSON<IndexJobStatus>(
      `/api/tenants/${tenantId}/index/status?${params.toString()}`
    );
    if (job.status === "succeeded") {
      return (job.summary ?? {}) as IndexingSummary;
    }
    if (job.status === "failed") {
      throw new Error(job.error || "索引失败");
    }
    await new Promise((resolve) => setTimeout(resolve, 1000));
  }
  throw new Error("索引超时，请稍后刷新查看结果");
}

export async function indexDocuments(
  tenantId: string,
  directoryPath: string,
  clearVectorstore = false,
  kbId?: string
): Promise<IndexingSummary> {
  const data = await fetchJSON<{ job_id: string }>(
    `/api/tenants/${tenantId}/index`,
    {
      method: "POST",
      body: JSON.stringify({
        directory_path: directoryPath,
        clear_vectorstore: clearVectorstore,
        kb_id: kbId,
      }),
    }
  );
  return waitForIndexJob(tenantId, data.job_id, kbId);
}

export async function indexFiles(
  tenantId: string,
  filePaths: string[],
  clearVectorstore = false,
  kbId?: string
): Promise<IndexingSummary> {
  const data = await fetchJSON<{ job_id: string }>(
    `/api/tenants/${tenantId}/index`,
    {
      method: "POST",
      body: JSON.stringify({
        file_paths: filePaths,
        clear_vectorstore: clearVectorstore,
        kb_id: kbId,
      }),
    }
  );
  return waitForIndexJob(tenantId, data.job_id, kbId);
}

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

// ── Index management ──────────────────────────────────────────────

export async function clearIndex(tenantId: string, kbId?: string): Promise<{ success: boolean }> {
  return fetchJSON<{ success: boolean }>(`/api/tenants/${tenantId}/index`, {
    method: "DELETE",
    body: JSON.stringify({ kb_id: kbId }),
  });
}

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

// ── File Upload ───────────────────────────────────────────────────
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
