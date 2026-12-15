"""FastAPI backend for the Notes RAG application."""

from contextlib import asynccontextmanager
from typing import List

from fastapi import FastAPI, File, HTTPException, Request, UploadFile

from .config import settings
from .loaders import validate_file_name
from .models import (
    ChatRequest,
    ChatResponse,
    ClearResponse,
    DocumentsResponse,
    HealthResponse,
    SourceDocument,
    UploadResponse,
)
from .rag import RAGService


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.rag = RAGService()
    yield


app = FastAPI(title="Notes RAG API", version="1.0.0", lifespan=lifespan)


def get_rag(request: Request) -> RAGService:
    rag = getattr(request.app.state, "rag", None)
    if rag is None:
        raise HTTPException(status_code=503, detail="Backend not initialized")
    return rag


@app.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    rag = get_rag(request)
    return HealthResponse(
        status="ok",
        llm_provider=settings.llm_provider,
        embedding_model=settings.embedding_model,
        collection_name=settings.collection_name,
        document_count=rag.count_documents(),
    )


@app.post("/upload", response_model=UploadResponse)
async def upload(request: Request, files: List[UploadFile] = File(...)):
    rag = get_rag(request)
    saved: List[str] = []
    total_chunks = 0
    try:
        for file in files:
            name = file.filename or ""
            validate_file_name(name)
            dest = settings.upload_path / name
            content = await file.read()
            dest.write_bytes(content)
            chunks = rag.ingest_file(dest, name)
            total_chunks += chunks
            saved.append(name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except HTTPException:
        raise
    except Exception as exc:  # pragma: no cover - unexpected failures
        raise HTTPException(status_code=500, detail=f"Upload failed: {exc}")
    return UploadResponse(
        message=f"Ingested {len(saved)} file(s)",
        files=saved,
        chunks_added=total_chunks,
        total_documents=rag.count_documents(),
    )


@app.post("/chat", response_model=ChatResponse)
def chat(payload: ChatRequest, request: Request):
    rag = get_rag(request)
    try:
        result = rag.ask(
            question=payload.question,
            top_k=payload.top_k,
            provider=payload.provider,
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Chat failed: {exc}")

    sources = [
        SourceDocument(
            source=s["source"],
            page=s["page"],
            score=s["score"],
            snippet=s["snippet"],
        )
        for s in result["sources"]
    ]
    return ChatResponse(
        answer=result["answer"],
        sources=sources,
        provider=result["provider"],
        model=result["model"],
    )


@app.get("/documents", response_model=DocumentsResponse)
def list_documents(request: Request):
    rag = get_rag(request)
    total = rag.count_documents()
    sources = rag.list_documents()
    return DocumentsResponse(total_documents=total, sources=sources)


@app.post("/clear", response_model=ClearResponse)
def clear(request: Request):
    rag = get_rag(request)
    rag.clear()
    return ClearResponse(
        message="All documents cleared",
        total_documents=rag.count_documents(),
    )
