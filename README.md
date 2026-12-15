# 📝 Chat With Your Own Notes (RAG)

An AI-powered **Chat With Your Own Notes** application. Upload PDFs, Word documents, text files or Markdown notes, they are extracted, split into chunks, embedded with Hugging Face sentence-transformers, and stored in a **ChromaDB** vector database. Then ask questions in a chat UI; the backend retrieves the most relevant chunks, builds a context-aware prompt, and generates answers with **Gemini** or **Ollama** (via LangChain).

Features:

- 📤 Upload `.pdf`, `.docx`, `.txt`, `.md`
- ✂️ Recursive character text splitting (configurable chunk size / overlap)
- 🧮 Hugging Face embeddings (`sentence-transformers/all-MiniLM-L6-v2` by default)
- 🗄️ Persistent ChromaDB vector store
- 💬 Chat interface (Streamlit) with chat history (session state)
- 🔗 Source references (file, page, relevance score) shown with every answer
- 🧰 Gemini **or** Ollama LLM backends
- 🛡️ Error handling for bad file types, failed requests, LLM errors, etc.

## Project structure

```
notes-rag-chat/
├── .env.example              # Template for environment variables
├── .gitignore
├── requirements.txt
├── README.md
├── backend/
│   ├── __init__.py
│   ├── config.py             # Settings (pydantic-settings) loaded from .env
│   ├── loaders.py            # PDF / DOCX / TXT / MD extraction
│   ├── models.py             # Pydantic request/response models
│   ├── llm.py                # LLM factory (Gemini via langchain-google-genai, Ollama via langchain-ollama)
│   ├── rag.py                # RAG service: ingest, retrieve, ask
│   └── main.py               # FastAPI app (health, upload, chat, documents, clear)
├── frontend/
│   └── app.py                # Streamlit chat UI
└── data/
    ├── uploads/              # Uploaded files (kept on disk)
    └── chroma_db/            # ChromaDB persistence (created at runtime)
```

## Architecture

```
Streamlit UI (frontend/app.py)
        │  HTTP (requests)
        ▼
FastAPI backend (backend/main.py)
        │
        ├── POST /upload      -> extract text, split, embed, store in Chroma
        ├── POST /chat       -> retrieve top-k chunks, build prompt, call Gemini/Ollama
        ├── GET  /documents  -> list stored sources
        ├── POST /clear      -> delete all stored chunks
        └── GET  /health     -> service status
```

## Prerequisites

- Python 3.10+ (3.11–3.13 recommended)
- [pip](https://pip.pypa.io/en/stable/installation/)
- For Ollama: [Ollama](https://ollama.com/download) installed and running
- For Gemini: a Google AI Studio API key

## Step-by-step setup (VS Code)

1. **Get the code.** Download/clone this project folder (or copy the `notes-rag-chat` folder) into a folder, e.g.:

   ```bash
   # from a terminal in the parent folder
   git clone <repo-url> notes-rag-chat
   cd notes-rag-chat
   ```

2. **Open the project in VS Code.** `code "C:\path\to\notes-rag-chat"` or open the folder via the VS Code UI (`File > Open Folder`).

3. **Create a virtual environment** (in the integrated terminal, `Ctrl+` `):

   ```bash
   python -m venv .venv
   # Windows (cmd)
   .venv\Scripts\activate.bat
   # macOS / Linux
   source .venv/bin/activate
   ```

4. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

5. **Configure the environment.** Copy the template and edit it:

   ```bash
   cp .env.example .env
   ```

   - **Gemini mode** — set `LLM_PROVIDER=gemini` and put your key:

     ```
     LLM_PROVIDER=gemini
     GEMINI_API_KEY=your_gemini_api_key
     GEMINI_MODEL=gemini-1.5-flash
     ```

   - **Ollama mode** (default) — install Ollama, then:

     ```
     LLM_PROVIDER=ollama
     OLLAMA_BASE_URL=http://localhost:11434
     OLLAMA_MODEL=llama3.1
     ```

     (Pull a model with `ollama pull llama3.1`.)

   Optional tuning: `CHUNK_SIZE`, `CHUNK_OVERLAP`, `TOP_K`, `EMBEDDING_MODEL`.

6. **Run the backend** (terminal 1, from the project root):

   ```bash
   uvicorn backend.main:app --reload
   ```

   You should see `Application startup complete.` The API docs are at `http://127.0.0.1:8000/docs`.

7. **Run the Streamlit UI** (terminal 2, from the project root, same venv):

   ```bash
   streamlit run frontend/app.py
   ```

   Then open `http://localhost:8501` in your browser.

8. **Try it:**
   - Upload a `.txt`, `.md`, `.pdf` or `.docx` file via the sidebar.
   - Ask a question in the chat box. Each assistant answer lists the relevant sources (file, page, relevance).
   - Use the sidebar provider selector to switch between Ollama and Gemini.

## API reference

| Method | Path          | Description |
|--------|---------------|-------------|
| GET    | `/health`    | Service status, model info, document count |
| POST   | `/upload`    | Multipart upload of one or more files (`files[]`) |
| POST   | `/chat`      | JSON body `{"question": "...", "top_k": 4, "provider": "ollama" \| "gemini"}` |
| GET    | `/documents` | List stored document sources |
| POST   | `/clear`     | Delete all stored chunks |

## Notes

- Re-uploading a file with the same name replaces its previous chunks.
- Chunk size/overlap and top-k are configurable via `.env`.
- The ChromaDB data is persisted under `data/chroma_db`.
- Chat history lives in the Streamlit session (browser refresh clears it).
