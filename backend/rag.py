"""RAG service: ingestion, retrieval and chat generation."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import settings
from .loaders import extract_text_from_file, validate_file_name
from .llm import get_llm


class RAGService:
    """Orchestrates document ingestion, vector storage and Q&A."""

    def __init__(self) -> None:
        # Import here to keep import time light; model loads on first use.
        from langchain_chroma import Chroma
        from langchain_huggingface import HuggingFaceEmbeddings

        self.settings = settings
        self.embeddings = HuggingFaceEmbeddings(model_name=self.settings.embedding_model)
        self.vectorstore = Chroma(
            collection_name=self.settings.collection_name,
            embedding_function=self.embeddings,
            persist_directory=str(self.settings.chroma_path),
        )

    # ------------------------------------------------------------------ ingest

    def ingest_file(self, file_path: Path, file_id: str) -> int:
        """Extract, split and store a file. Returns number of chunks added."""
        validate_file_name(file_id)
        pages = extract_text_from_file(file_path)
        # Re-uploading the same file replaces its previous chunks.
        self._delete_source(file_id)

        docs: List[Document] = []
        for page_no, page_text in enumerate(pages, start=1):
            for chunk_text in self._split_text(page_text):
                docs.append(
                    Document(
                        page_content=chunk_text,
                        metadata={"source": file_id, "page": page_no},
                    )
                )
        if docs:
            self.vectorstore.add_documents(docs)
        return len(docs)

    def _split_text(self, text: str) -> List[str]:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )
        chunks = splitter.split_text(text)
        if not chunks and text.strip():
            chunks = [text.strip()]
        return [c for c in chunks if c.strip()]

    def _delete_source(self, source: str) -> None:
        """Remove all chunks whose metadata source matches `source`."""
        data = self.vectorstore.get()
        ids = data.get("ids") or []
        metadatas = data.get("metadatas") or []
        to_delete = [
            doc_id
            for doc_id, meta in zip(ids, metadatas)
            if meta and meta.get("source") == source
        ]
        if to_delete:
            self.vectorstore.delete(ids=to_delete)

    # --------------------------------------------------------------- retrieval

    def retrieve(self, question: str, top_k: Optional[int] = None) -> List[Dict[str, Any]]:
        """Return relevant chunks with source info and similarity scores."""
        k = top_k if top_k is not None else self.settings.top_k
        if k < 1:
            k = 1
        results = self.vectorstore.similarity_search_with_score(question, k=k)
        sources: List[Dict[str, Any]] = []
        for doc, distance in results:
            relevance = 1.0 / (1.0 + distance)
            sources.append(
                {
                    "source": doc.metadata.get("source", "unknown"),
                    "page": doc.metadata.get("page"),
                    "score": round(relevance, 4),
                    "snippet": doc.page_content[:300],
                    "content": doc.page_content,
                }
            )
        return sources

    # -------------------------------------------------------------------- chat

    def ask(
        self,
        question: str,
        top_k: Optional[int] = None,
        provider: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Answer a question using retrieved context and an LLM."""
        sources = self.retrieve(question, top_k=top_k)
        context = "\n\n".join(self._format_source(s) for s in sources)

        llm_provider = provider or self.settings.llm_provider
        llm = get_llm(llm_provider)

        prompt = (
            "You are a helpful assistant for a RAG application over the user's own notes.\n"
            "Answer the question using ONLY the provided context.\n"
            "If the context does not contain the answer, say you don't know.\n"
            "Do not invent sources or facts.\n\n"
            f"Context:\n{context if context else '(no context)'}\n\n"
            f"Question: {question}\n"
            "Answer:"
        )
        response = llm.invoke(prompt)
        answer = self._extract_answer(response)
        return {
            "answer": answer,
            "sources": sources,
            "provider": llm_provider,
            "model": self.settings.gemini_model if llm_provider == "gemini" else self.settings.ollama_model,
        }

    @staticmethod
    def _extract_answer(response) -> str:
        msgs = None
        to_messages = getattr(response, "to_messages", None)
        if callable(to_messages):
            try:
                msgs = to_messages()
            except Exception:
                msgs = None
        if msgs is None:
            msgs = getattr(response, "messages", None)
        if msgs is None:
            content = getattr(response, "content", None)
            if content is not None:
                msgs = [SimpleNamespace(content=content)]
        if not msgs:
            return str(response).strip()
        parts = []
        for m in msgs:
            c = getattr(m, "content", None)
            if c is None:
                c = str(m)
            parts.append(str(c))
        return "\n".join(p for p in parts if p.strip()).strip()

    @staticmethod
    def _format_source(s: Dict[str, Any]) -> str:
        label = f"[Source: {s.get('source')}"
        if s.get("page"):
            label += f", page {s['page']}"
        label += "]"
        return f"{label}\n{s.get('snippet', '')}"

    # ------------------------------------------------------------- utilities

    def count_documents(self) -> int:
        data = self.vectorstore.get()
        return len(data.get("ids") or [])

    def list_documents(self) -> List[Dict[str, Any]]:
        data = self.vectorstore.get()
        docs: List[Dict[str, Any]] = []
        for meta in data.get("metadatas") or []:
            if meta:
                docs.append(
                    {
                        "source": meta.get("source"),
                        "page": meta.get("page"),
                        "chunk": meta.get("chunk"),
                    }
                )
        # Deduplicate by (source, page)
        seen = set()
        unique: List[Dict[str, Any]] = []
        for d in docs:
            key = (d["source"], d["page"])
            if key not in seen:
                seen.add(key)
                unique.append(d)
        return unique

    def clear(self) -> None:
        data = self.vectorstore.get()
        ids = data.get("ids") or []
        if ids:
            self.vectorstore.delete(ids=ids)
