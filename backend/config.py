from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables / .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Server
    backend_host: str = "127.0.0.1"
    backend_port: int = 8000

    # LLM
    llm_provider: Literal["gemini", "ollama"] = "ollama"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-1.5-flash"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1"

    # Embeddings
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # Storage
    chroma_dir: str = "./data/chroma_db"
    collection_name: str = "notes_rag"
    upload_dir: str = "./data/uploads"

    # Retrieval / chunking
    chunk_size: int = Field(default=1000, ge=200, le=4000)
    chunk_overlap: int = Field(default=200, ge=0, le=1000)
    top_k: int = Field(default=4, ge=1, le=10)

    @property
    def base_dir(self) -> Path:
        return Path(__file__).resolve().parent.parent

    @property
    def chroma_path(self) -> Path:
        path = (self.base_dir / self.chroma_dir).resolve()
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def upload_path(self) -> Path:
        path = (self.base_dir / self.upload_dir).resolve()
        path.mkdir(parents=True, exist_ok=True)
        return path


settings = Settings()
