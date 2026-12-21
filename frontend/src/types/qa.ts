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

export type QAMode = "standard" | "agentic";
