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

export interface ProviderPreset {
  id: string;
  name: string;
  type: string;
  llm_base_url: string;
  llm_models: string[];
  llm_api_key_env: string;
  requires_key: boolean;
  embeddings_supported: boolean;
  embeddings_base_url: string;
  embeddings_models: string[];
}

export interface SystemSettingsResponse {
  llm: {
    provider: string;
    model_name: string;
    base_url: string;
    temperature: number;
    max_tokens: number;
    api_key_set: boolean;
    api_key_masked: string | null;
  };
  embeddings: {
    provider: string;
    model_name: string;
    base_url: string;
    dimensions: number;
    api_key_set: boolean;
    api_key_masked: string | null;
  };
  vectorstore: {
    type: string;
    persist_directory: string;
    collection_name: string;
    embedding_dimensions: number;
  };
  retrieval: {
    k: number;
    score_threshold: number;
    chunk_size: number;
    chunk_overlap: number;
  };
  multimodal: { enabled: boolean };
  providers: ProviderPreset[];
}

export interface SystemSettingsUpdate {
  llm: {
    provider: string;
    model_name: string;
    base_url: string;
    temperature: number;
    max_tokens: number;
    api_key?: string;
  };
  embeddings: {
    provider: string;
    model_name: string;
    base_url: string;
    dimensions: number;
    api_key?: string;
  };
  vectorstore: SystemSettingsResponse["vectorstore"];
  retrieval: SystemSettingsResponse["retrieval"];
  multimodal: SystemSettingsResponse["multimodal"];
}

export interface QueryResult {
  response: string;
  response_generated: boolean;
  retrieved_documents: RetrievedDocument[];
  query_summary: {
    query: string;
    documents_retrieved: number;
    avg_retrieval_score: number;
    response_generated: boolean;
    top_sources: TopSource[];
  };
}

export interface RetrievedDocument {
  page_content: string;
  metadata: {
    source: string;
    file_type: string;
    retrieval_score: number;
    chunk_index?: number;
    [key: string]: unknown;
  };
}

export interface TopSource {
  source?: string;
  document?: string;
  kb_id?: string;
  kb_name?: string;
  chunk_index?: number;
  chunk_total?: number;
  content?: string;
  score: number;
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

export interface ToolCall {
  tool: string;
  input: Record<string, unknown>;
  output: string;
  iteration: number;
}

export interface AgenticQueryResult {
  response: string;
  tool_calls: ToolCall[];
  sources: TopSource[];
  iterations: number;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  sources?: TopSource[];
  tool_calls?: ToolCall[];
  timestamp: Date;
}

export interface ConversationMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  sources?: TopSource[];
  tool_calls?: ToolCall[];
  timestamp: string;
}

export interface ConversationSummary {
  id: string;
  kb_id: string | null;
  mode: "standard" | "agentic";
  title: string;
  created_at: string;
  updated_at: string;
  message_count: number;
}

export interface ConversationDetail extends ConversationSummary {
  messages: ConversationMessage[];
}

export interface LLMConfig {
  provider: string;
  model_name: string;
  base_url: string;
  temperature: number;
  max_tokens: number;
}

export interface EmbeddingConfig {
  provider: string;
  model_name: string;
  base_url: string;
  dimensions: number;
}

export interface VectorStoreConfig {
  type: "faiss" | "chromadb";
  persist_directory: string;
  collection_name: string;
}

export interface RetrievalConfig {
  k: number;
  score_threshold: number;
  chunk_size: number;
  chunk_overlap: number;
}
