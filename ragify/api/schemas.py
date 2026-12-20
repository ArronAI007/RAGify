"""Pydantic 请求体模型，一一对应 frontend route.ts 发过来的 JSON 形状。"""

from pydantic import BaseModel, EmailStr, Field


class CreateKBRequest(BaseModel):
    name: str
    description: str = ""


class QueryRequest(BaseModel):
    query: str
    k: int = 3
    score_threshold: float | None = None
    kb_id: str | None = None


class AgenticQueryRequest(BaseModel):
    query: str
    kb_id: str | None = None
    chat_history: list[dict] | None = None
    max_iterations: int | None = None


class IndexRequest(BaseModel):
    directory_path: str | None = None
    file_paths: list[str] | None = None
    clear_vectorstore: bool | None = None
    kb_id: str | None = None


class ClearIndexRequest(BaseModel):
    kb_id: str | None = None


class DeleteDocRequest(BaseModel):
    kb_id: str
    source: str


class UpdateChunkRequest(BaseModel):
    kb_id: str | None = None
    chunk_id: str
    content: str


class RegisterRequest(BaseModel):
    email: EmailStr
    password: str
    name: str


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


class CreateTenantRequest(BaseModel):
    name: str


class UpdateMemberRoleRequest(BaseModel):
    role: str


class CreateInvitationRequest(BaseModel):
    email: EmailStr
    role: str


class LLMSettingsRequest(BaseModel):
    provider: str
    model_name: str
    base_url: str | None = None
    api_key: str | None = None
    temperature: float = Field(default=0.7, ge=0, le=2)
    max_tokens: int = Field(default=1024, ge=1, le=131072)


class EmbeddingsSettingsRequest(BaseModel):
    provider: str
    model_name: str
    base_url: str | None = None
    api_key: str | None = None
    dimensions: int = Field(default=1024, ge=1, le=8192)


class VectorStoreSettingsRequest(BaseModel):
    type: str
    persist_directory: str
    collection_name: str
    embedding_dimensions: int = Field(ge=1, le=8192)


class RetrievalSettingsRequest(BaseModel):
    k: int = Field(ge=1, le=50)
    score_threshold: float = Field(ge=0, le=1)
    chunk_size: int = Field(ge=50, le=20000)
    chunk_overlap: int = Field(ge=0, le=10000)


class MultimodalSettingsRequest(BaseModel):
    enabled: bool = True


class SystemSettingsRequest(BaseModel):
    llm: LLMSettingsRequest
    embeddings: EmbeddingsSettingsRequest
    vectorstore: VectorStoreSettingsRequest
    retrieval: RetrievalSettingsRequest
    multimodal: MultimodalSettingsRequest


class CreateConversationRequest(BaseModel):
    kb_id: str | None = None
    mode: str = "standard"
    title: str | None = None


class UpdateConversationRequest(BaseModel):
    messages: list[dict]
    kb_id: str | None = None
    mode: str | None = None
    title: str | None = None
