import { fetchJSON } from "./client";
import type { IndexingSummary, IndexJobStatus } from "@/types";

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

// ── Index management ──────────────────────────────────────────────

export async function clearIndex(tenantId: string, kbId?: string): Promise<{ success: boolean }> {
  return fetchJSON<{ success: boolean }>(`/api/tenants/${tenantId}/index`, {
    method: "DELETE",
    body: JSON.stringify({ kb_id: kbId }),
  });
}
