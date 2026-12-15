"""LLM factory supporting Gemini and Ollama via LangChain."""

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama

from .config import settings


def get_llm(provider: str) -> BaseChatModel:
    """Create and return a LangChain chat model for the given provider."""
    if provider == "gemini":
        return ChatGoogleGenerativeAI(
            model=settings.gemini_model,
            google_api_key=settings.gemini_api_key,
        )
    if provider == "ollama":
        return ChatOllama(
            model=settings.ollama_model,
            base_url=settings.ollama_base_url,
        )
    raise ValueError(f"Unknown LLM provider: {provider!r}")
