export interface IndexingSummary {
  total_documents_loaded: number;
  total_documents_processed: number;
  total_chunks_generated: number;
  total_documents_indexed: number;
  vectorstore_total_docs: number;
  vectorstore_type: string;
}
export interface IndexJobStatus {
  job_id?: string;
  kb_id?: string;
  status: "idle" | "running" | "succeeded" | "failed";
  summary?: IndexingSummary | null;
  error?: string | null;
}
export interface SystemStats {
  store_type: string;
  collection_name: string;
  doc_count: number;
}
export interface HealthStatus {
  status: "healthy" | "degraded" | "unhealthy";
  version: string;
  llm_provider: string;
  vectorstore_type: string;
}
export interface DocumentInfo {
  name: string;
  source: string;
  file_type: string;
  chunks: number;
}
export interface ChunkInfo {
  chunk_id: string;
  content: string;
  metadata: {
    source: string;
    file_type: string;
  };
}
export interface ChunkListResponse {
  chunks: ChunkInfo[];
  total: number;
}
export interface DocumentList {
  documents: DocumentInfo[];
  total: number;
}
export interface KnowledgeBase {
  id: string;
  name: string;
  description: string;
  created_at: string;
  doc_count?: number;
}
export interface KBListResponse {
  knowledge_bases: KnowledgeBase[];
}
