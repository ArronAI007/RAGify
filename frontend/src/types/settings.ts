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
