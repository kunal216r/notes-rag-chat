"""Streamlit frontend for the Notes RAG application."""

import requests
import streamlit as st

BACKEND_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="Chat With Your Own Notes",
    page_icon="📝",
    layout="wide",
)

st.markdown(
    """
    <style>
    .app-header { font-size: 2.2rem; font-weight: 700; }
    .chat-box { border-radius: 16px; padding: 1rem 1.25rem; }
    .msg-user { background: linear-gradient(135deg, #6366f1, #8b5cf6); color: white; }
    .msg-assistant { background: #f1f5f9; color: #0f172a; }
    .source-chip { font-size: 0.85rem; color: #475569; }
    </style>
    """,
)

# ---------------------------------------------------------------- backend check
def check_backend() -> dict | None:
    try:
        r = requests.get(f"{BACKEND_URL}/health", timeout=3)
        if r.status_code == 200:
            return r.json()
    except Exception:
        pass
    return None


status = check_backend()
if status is None:
    st.warning(
        f"⚠️ Backend not reachable at `{BACKEND_URL}`. "
        "Start it with `uvicorn backend.main:app` from the project root. "
        "Uploads and chat will not work until it is running."
    )

provider = st.sidebar.selectbox("LLM provider", ["ollama", "gemini"])
if provider == "gemini":
    st.sidebar.caption("Gemini requires GEMINI_API_KEY in the backend `.env`")
else:
    st.sidebar.caption("Ollama requires a running Ollama server (default http://localhost:11434)")

uploaded = st.sidebar.file_uploader(
    "Upload notes (PDF, DOCX, TXT, MD)",
    accept_multiple_files=True,
    help="Files are extracted, split into chunks and stored in the vector database.",
)

if uploaded is not None and len(uploaded) > 0:
    files = [(f.name, f) for f in uploaded]
    try:
        r = requests.post(f"{BACKEND_URL}/upload", files=files, timeout=120)
        if r.status_code == 200:
            data = r.json()
            st.sidebar.success(data["message"])
            st.sidebar.caption(f"Chunks added: {data['chunks_added']} | Total docs: {data['total_documents']}")
        else:
            st.sidebar.error(f"Upload failed ({r.status_code}): {r.text}")
    except Exception as exc:
        st.sidebar.error(f"Upload failed: {exc}")

st.sidebar.divider()

if "messages" not in st.session_state:
    st.session_state.messages = []

# ------------------------------------------------------------------ chat UI
st.title("📝 Chat With Your Own Notes")
st.markdown(
    "Upload your PDFs, documents or text files, then ask questions. "
    "Answers are generated from your own content and include source references."
)

question = st.text_input("Ask a question about your notes...", key="question")

if st.button("Send", type="primary") and question.strip():
    payload = {"question": question.strip(), "provider": provider}
    st.session_state.messages.append({"role": "user", "content": question.strip()})
    try:
        r = requests.post(f"{BACKEND_URL}/chat", json=payload, timeout=180)
        if r.status_code != 200:
            detail = r.text[:500]
            st.error(f"Chat request failed ({r.status_code}): {detail}")
            st.session_state.messages.append(
                {"role": "assistant", "content": f"Error: {r.status_code} {detail}"}
            )
        else:
            data = r.json()
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": data["answer"],
                    "sources": data.get("sources", []),
                    "provider": data.get("provider"),
                    "model": data.get("model"),
                }
            )
    except Exception as exc:
        st.error(f"Chat failed: {exc}")
        st.session_state.messages.append(
            {"role": "assistant", "content": f"Error: {exc}"}
        )

# Render full history
st.divider()
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "user":
            st.markdown(msg["content"])
        else:
            st.markdown(msg["content"])
            for s in msg.get("sources", []):
                page_info = f" (page {s.get('page')})" if s.get("page") is not None else ""
                st.markdown(f"- Source: **{s.get('source')}**{page_info} — relevance {s.get('score')}")

# Sidebar: clear all data
if st.sidebar.button("Clear all stored documents"):
    try:
        r = requests.post(f"{BACKEND_URL}/clear", timeout=30)
        if r.status_code == 200:
            st.sidebar.success(r.json()["message"])
            st.session_state.messages = []
        else:
            st.sidebar.error(f"Clear failed: {r.text}")
    except Exception as exc:
        st.sidebar.error(f"Clear failed: {exc}")
