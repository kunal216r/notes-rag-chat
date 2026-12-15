from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    llm_provider: str
    embedding_model: str
    collection_name: str
    document_count: int


class UploadResponse(BaseModel):
    message: str
    files: list[str]
    chunks_added: int
    total_documents: int


class SourceDocument(BaseModel):
    source: str
    page: Optional[int] = None
    chunk: Optional[int] = None
    score: Optional[float] = None
    snippet: str = ""


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    top_k: Optional[int] = Field(default=None, ge=1, le=10)
    provider: Optional[Literal["gemini", "ollama"]] = None


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceDocument]
    provider: str
    model: str


class DocumentsResponse(BaseModel):
    total_documents: int
    sources: list[dict[str, Any]]


class ClearResponse(BaseModel):
    message: str
    total_documents: int
