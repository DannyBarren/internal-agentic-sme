# SME Team Bot – Grok + CrewAI SME Chat with RAG and Flask UI

This project is an **internal subject-matter expert (SME) chatbot** that combines:

- **CrewAI** for multi‑agent orchestration
- **xAI Grok (`xai/grok-4.1-fast`)** as the primary reasoning model
- **OpenAI embeddings + ChromaDB** for retrieval‑augmented generation (RAG)
- A **Flask + Socket.IO** dark‑mode chat UI with **drag‑and‑drop document uploads**

It is designed so that:

- Your **canonical knowledge base** (curated PDFs/DOCs/MD in `knowledge_bank/`) is indexed into a persistent Chroma collection and treated as the **source of truth**.
- **Per‑chat uploads** go into `chat_documents/` and a separate Chroma collection, so they **never contaminate** the main DB.
- A three‑agent **Crew** (Researcher, Analyst, Guardian) collaborates to answer each question, grounded on RAG results and prior conversation context.

---

## 1. Project layout and responsibilities

From the repo root (`c:\Users\16144\sme-team-bot`):

```text
.
├── app.py             # Flask + Socket.IO web server and endpoints
├── config.py          # LLM configuration (Grok via CrewAI LLM wrapper)
├── crew.py            # CrewAI agents, tasks, and orchestration
├── ingest.py          # RAG tools and Chroma re‑ingestion utilities
├── requirements.txt   # Python dependencies
├── RUN.md             # Quickstart for running UI and agents
├── test_crew.py       # Simple CLI test of the crew (no UI)
├── .env.example       # Example env vars (copy to .env)
├── knowledge_bank/    # Long‑term KB docs (PDF, DOCX, MD, etc.)
├── chat_documents/    # Per‑chat uploaded docs (isolated RAG collection)
├── chroma_db/         # ChromaDB storage (vector DB on disk)
└── templates/
    └── index.html     # Dark‑mode, chat‑style web UI
```

At a high level:

- **`app.py`**: entrypoint and runtime for the web UI, WebSocket events, and file uploads.
- **`config.py`**: configures the underlying LLM (Grok) used by all agents.
- **`ingest.py`**: defines **RagTool** instances for both long‑term KB and per‑chat docs, plus a helper to re‑index chat uploads.
- **`crew.py`**: defines the three agents (Researcher, Analyst, Guardian), their goals/backstories, and the sequential three‑task pipeline.
- **`templates/index.html`**: renders the UI and wires the buttons, text area, drag‑and‑drop, and Socket.IO client calls.

---

## 2. Environment and dependencies

### 2.1 `requirements.txt`

```text
crewai>=1.10
crewai-tools
flask
flask-socketio
eventlet
python-dotenv
chromadb
pypdf
python-docx
```

**What each piece is for:**

- **CrewAI** (`crewai`) and **crewai-tools**:
  - Provide the `LLM` abstraction, `Agent`, `Task`, and `Crew` classes.
  - Provide `RagTool` and related config types for RAG.
- **Flask**, **Flask‑SocketIO**, **eventlet**:
  - Flask serves the HTML UI and REST endpoints.
  - Flask‑SocketIO adds WebSocket support (via Socket.IO).
  - Eventlet is the async worker used by Flask‑SocketIO on development.
- **python‑dotenv**:
  - Loads `.env` to populate environment variables (API keys, etc.).
- **ChromaDB**:
  - Local vector database used by the RAG tools.
- **pypdf**, **python‑docx**:
  - PDF and DOCX parsing; used underneath by CrewAI RAG tools when ingesting your documents.

### 2.2 Environment variables – `.env.example`

```text
XAI_API_KEY=your_xai_key_here
OPENAI_API_KEY=your_openai_key_here_for_embeddings
```

- **`XAI_API_KEY`**: used by CrewAI’s `LLM` wrapper in `config.py` to talk to `xai/grok-4.1-fast`.
- **`OPENAI_API_KEY`**: used by the RAG tools in `ingest.py` (`text-embedding-3-small`) to embed documents and queries into vectors for ChromaDB.

You can:

- Run the **UI with no keys** (for pure UI testing): the backend will return a clearly marked *“UI‑only demo mode”* response and skip all LLM / RAG calls.
- Run the full pipeline by:
  - Copying `.env.example` → `.env`.
  - Supplying real keys.
  - Optionally installing `litellm` so CrewAI can talk to xAI Grok via LiteLLM (as suggested by CrewAI’s error message).

---

## 3. LLM configuration and how agent calls are made – `config.py`

```12:13:c:\Users\16144\sme-team-bot\config.py
from crewai import LLM
import os
from dotenv import load_dotenv

load_dotenv()

llm = LLM(
    model="xai/grok-4.1-fast",           # best agentic model in March 2026
    api_key=os.getenv("XAI_API_KEY"),
    temperature=0.15,
    max_tokens=8192,
    top_p=0.95
)
```

**What this does:**

- Loads environment variables from `.env` early.
- Configures a **single shared LLM instance** for all agents.
- Uses **xAI Grok 4.1 Fast** via CrewAI’s `LLM` class.
- Sets:
  - **Temperature 0.15** → stable, low‑variance outputs for process documentation.
  - **Max tokens 8192** → headroom for multi‑step reasoning and rich answers.
  - **Top‑p 0.95** → moderate diversity while still constrained.

**How it’s used:**

- `llm` is imported in `crew.py` and provided to every `Agent`.
- Under the hood, CrewAI:
  - Embeds the agent’s **role**, **goal**, and **backstory** into prompts.
  - Conducts **tool‑calling** (e.g., to `RagTool`) and uses the LLM to decide *when* to call tools and how to interpret results.
  - Drives each `Task` prompt and passes intermediate outputs between tasks.

---

## 4. Retrieval, embeddings, and ChromaDB – `ingest.py`

### 4.1 Absolute paths and directory layout

```1:20:c:\Users\16144\sme-team-bot\ingest.py
from crewai_tools import RagTool
from crewai_tools.tools.rag import RagToolConfig, VectorDbConfig, ProviderSpec
import os

# Absolute paths based on this file's directory; overridable for app context.
CHROMA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "chroma_db"))
KB_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "knowledge_bank"))
CHAT_DOCS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "chat_documents"))
```

The ingestion functions always resolve paths **relative to `ingest.py` itself**, not relative to the current working directory. This makes them safe to use from:

- CLI (`python ingest.py`).
- Web app (`app.py`), which may have a different working directory.

### 4.2 Main knowledge base RAG tool (`knowledge_bank/` → `team_processes`)

```22:44:c:\Users\16144\sme-team-bot\ingest.py
def get_rag_tool(
    persist_directory: str | None = None,
    knowledge_bank_path: str | None = None,
) -> RagTool:
    persist = persist_directory or CHROMA_DIR
    kb_path = knowledge_bank_path or KB_DIR
    vectordb: VectorDbConfig = {
        "provider": "chroma",
        "config": {
            "persist_directory": persist,
            "collection_name": "team_processes",
        },
    }
    embedding_model: ProviderSpec = {
        "provider": "openai",
        "config": {"model_name": "text-embedding-3-small"},
    }

    config = RagToolConfig(vectordb=vectordb, embedding_model=embedding_model)
    rag_tool = RagTool(config=config, summarize=True)

    if os.path.exists(kb_path) and os.listdir(kb_path):
        rag_tool.add(data_type="directory", path=kb_path)
        print(f"✅ Ingested {len(os.listdir(kb_path))} files from knowledge_bank/")
    else:
        print("⚠️  knowledge_bank/ is empty — add documents and re-run ingest.py")

    return rag_tool
```

**What happens here:**

1. `RagToolConfig` tells CrewAI to use:
   - `provider="chroma"` with `persist_directory=CHROMA_DIR`.
   - Chroma collection `"team_processes"`.
2. It specifies OpenAI’s `text-embedding-3-small` as the embedding model.
3. `RagTool.add(data_type="directory", path=kb_path)`:
   - Walks the `knowledge_bank/` folder.
   - Extracts text from each file (PDF, DOCX, MD, etc.).
   - Splits text into chunks, embeds, and stores in Chroma.

When an agent later calls this tool, CrewAI:

- Encodes the user’s **question** into an embedding.
- Asks Chroma for the **most similar documents** (semantic search).
- Returns structured passages + metadata that the agent can read and reason over.

### 4.3 Session‑scoped RAG (`chat_documents/` → `chat_documents`)

```46:73:c:\Users\16144\sme-team-bot\ingest.py
def get_chat_rag_tool(
    persist_directory: str | None = None,
    chat_documents_path: str | None = None,
) -> RagTool:
    """RAG tool for per-chat uploaded documents in ./chat_documents.

    Uses a separate Chroma collection so the main knowledge base remains isolated.
    """
    persist = persist_directory or CHROMA_DIR
    chat_path = chat_documents_path or CHAT_DOCS_DIR
    vectordb: VectorDbConfig = {
        "provider": "chroma",
        "config": {
            "persist_directory": persist,
            "collection_name": "chat_documents",
        },
    }
    embedding_model: ProviderSpec = {
        "provider": "openai",
        "config": {"model_name": "text-embedding-3-small"},
    }

    config = RagToolConfig(vectordb=vectordb, embedding_model=embedding_model)
    rag_tool = RagTool(config=config, summarize=True)

    if os.path.exists(chat_path) and os.listdir(chat_path):
        rag_tool.add(data_type="directory", path=chat_path)
        print(f"✅ Ingested {len(os.listdir(chat_path))} files from chat_documents/")
    else:
        print("ℹ️  chat_documents/ is empty — drag and drop files in the UI to use ad-hoc context.")

    return rag_tool
```

This tool is identical in structure but:

- Uses a **different Chroma collection** (`"chat_documents"`).
- Reads from **`chat_documents/`** instead of `knowledge_bank/`.
- Is intended to be **short‑lived and per‑session**: you can drop in ad‑hoc docs without polluting your canonical knowledge base.

### 4.4 Re‑indexing chat docs after uploads

```75:103:c:\Users\16144\sme-team-bot\ingest.py
def reingest_chat_documents(
    persist_directory: str | None = None,
    chat_documents_path: str | None = None,
) -> None:
    """Clear the chat_documents Chroma collection and re-add all files from disk.

    Call this after uploads so the SME crew can search newly added files.
    Uses the same persist dir and collection name as get_chat_rag_tool().
    """
    import chromadb

    persist = persist_directory or CHROMA_DIR
    chat_path = chat_documents_path or CHAT_DOCS_DIR
    client = chromadb.PersistentClient(path=persist)
    try:
        coll = client.get_collection("chat_documents")
        existing = coll.get(include=[])
        ids = existing.get("ids") if existing else []
        if ids:
            coll.delete(ids=ids)
    except Exception:
        pass  # collection may not exist yet
    get_chat_rag_tool(persist_directory=persist, chat_documents_path=chat_path)
```

**Why this is important:**

- If you upload more files or replace an existing one, you want the vector store to reflect the **current** contents of `chat_documents/`, not accumulate stale embeddings.
- This helper:
  - Connects directly to Chroma via `PersistentClient`.
  - Deletes all existing vectors for the `chat_documents` collection (if any).
  - Calls `get_chat_rag_tool()` to rebuild the vector index from the folder.

---

## 5. Agents, tasks, and memory – `crew.py`

```1:33:c:\Users\16144\sme-team-bot\crew.py
from crewai import Agent, Task, Crew, Process
from config import llm
from ingest import get_rag_tool, get_chat_rag_tool

kb_rag_tool = get_rag_tool()
chat_rag_tool = get_chat_rag_tool()

researcher = Agent(
    role="Knowledge Researcher",
    goal="Find every relevant piece of information from the team's knowledge bank and any ad-hoc chat documents",
    backstory="You are the team's living documentation expert. Retrieve exact excerpts — never guess.",
    llm=llm,
    tools=[kb_rag_tool, chat_rag_tool],
    verbose=True,
    memory=True,
)

analyst = Agent(
    role="Process SME Analyst",
    goal="Turn retrieved info into clear, accurate, professional answers",
    backstory="You deeply understand our internal processes and create high-quality responses.",
    llm=llm,
    verbose=True,
    memory=True,
)

guardian = Agent(
    role="Quality Guardian",
    goal="Eliminate hallucinations, enforce citations, ensure 100% fidelity to source material",
    backstory="You are extremely strict. If the answer is not supported, clearly state that we don't have the information yet.",
    llm=llm,
    verbose=True,
)
```

### 5.1 Agent roles

- **`researcher`**:
  - Has direct access to **both** RAG tools.
  - Responsible for **finding relevant excerpts** and **annotating sources**.
  - Because `memory=True`, CrewAI tracks its intermediate reasoning and tool calls across tasks in a single crew run.

- **`analyst`**:
  - Consumes the researcher’s output (through CrewAI’s internal memory).
  - Responsible for drafting a **clear, concise, professional answer** aimed at internal users.

- **`guardian`**:
  - Final reviewer.
  - Enforces **no hallucinations** and **proper citations**.
  - If the RAG results are empty / irrelevant, must answer “I don’t have sufficient information…” rather than guessing.

### 5.2 Task pipeline and data flow

```35:71:c:\Users\16144\sme-team-bot\crew.py
def create_sme_crew(question: str, chat_history: str = "") -> Crew:
    task1 = Task(
        description=(
            f"Research this question thoroughly using the knowledge bank:\n"
            f"Question: {question}\n"
            f"Previous conversation context (if any):\n{chat_history}"
        ),
        agent=researcher,
        expected_output="List of relevant excerpts with file/source references",
    )

    task2 = Task(
        description=f"Synthesize a clear, concise, professional answer based ONLY on the research results for:\n{question}",
        agent=analyst,
        expected_output="Draft answer including inline citations where appropriate",
    )

    task3 = Task(
        description=(
            "Perform final review:\n"
            "- Verify every claim is supported by retrieved content\n"
            "- Add proper citations (filename or section)\n"
            "- If nothing relevant was found, respond with 'I don't have sufficient information in our current knowledge base to answer this yet.'\n"
            "- Return only the final polished answer — no reasoning trace."
        ),
        agent=guardian,
        expected_output="Final clean answer ready to show the user",
    )

    crew = Crew(
        agents=[researcher, analyst, guardian],
        tasks=[task1, task2, task3],
        process=Process.sequential,
        memory=True,
        verbose=2,
    )
    return crew
```

**How user questions are processed:**

1. **Input**: the UI sends a `question` and a text `chat_history` summary.
2. `create_sme_crew` builds:
   - `task1` with full question + previous conversation context.
   - `task2` to write a draft answer **only from research results**.
   - `task3` to validate and finalize.
3. `Crew(..., process=Process.sequential, memory=True)` ensures:
   - Tasks run **one after the other**.
   - Outputs from earlier tasks are available to later tasks via CrewAI’s internal memory store.

**Data & memory:**

- **Short‑term / intra‑run memory**:
  - Housed inside the `Crew` object created per user request.
  - Contains the question, RAG results, intermediate drafts, and final answer.
- **Long‑term data**:
  - The **document embeddings** live in Chroma’s `team_processes` and `chat_documents` collections.
  - The raw docs live on disk under `knowledge_bank/` and `chat_documents/`.

---

## 6. Web app and UI wiring – `app.py` and `templates/index.html`

### 6.1 Flask + Socket.IO backend – `app.py`

High‑level responsibilities:

- Serve the UI HTML.
- Manage **file uploads** into `chat_documents/` and trigger re‑ingest into Chroma.
- Expose a Socket.IO endpoint for **user messages**, which:
  - Either runs the full crew, or
  - Returns a **demo response** if no LLM key is configured.

Key flows were described earlier in section 4; the important part is the **Socket.IO event**:

- `"user_message"` → `handle_user_message`:
  - Validates input.
  - If no `XAI_API_KEY` → returns demo message, no crew run.
  - Otherwise imports `create_sme_crew`, runs `crew.kickoff()`, and emits the final answer as `"bot_message"`.

### 6.2 Frontend UI – `templates/index.html`

The HTML template creates:

- A **two‑panel layout**:
  - Left: chat stream + input area.
  - Right: session docs panel with drag‑and‑drop.
- A fully wired **Socket.IO client**:
  - Connects to the backend.
  - Emits `"user_message"` with `{ message, history }`.
  - Listens for `"bot_message"` and appends chat bubbles (user vs bot).
- A **drag‑and‑drop handler**:
  - Wraps dropped or selected files into a `FormData`.
  - Sends to `POST /upload`.
  - On success, updates the docs list and shows a meta bot message: “Added N file(s) to this chat context.”
- A **history builder**:
  - Walks the existing bubbles and summarizes as text like:
    - `User: How do I request PTO?`
    - `Bot: [answer]`
  - This history is sent along with each new message so the crew can see conversational context.

**Data flow from the user’s perspective:**

1. User opens `http://127.0.0.1:5000` → Flask renders `index.html`.
2. The frontend calls `GET /uploaded` → initial list of session docs (if any) is shown.
3. User drags a PDF into the Session docs panel:
   - Browser POSTs file(s) to `/upload`.
   - Backend saves into `chat_documents/` and re‑indexes `chat_documents` collection.
   - Frontend refreshes docs list and shows confirmation in chat.
4. User types a question and presses **Enter** or clicks **Send**:
   - Frontend emits `"user_message"` over Socket.IO with `message` and `history`.
   - Backend runs `create_sme_crew(...)` and `crew.kickoff()` (if keys are set).
   - Final answer is emitted back as `"bot_message"` and appended to the chat.

---

## 7. CLI smoke test – `test_crew.py`

```1:13:c:\Users\16144\sme-team-bot\test_crew.py
from crew import create_sme_crew

if __name__ == "__main__":
    print("Testing CrewAI SME bot...\n")
    test_question = "How do we submit a vacation request?"
    crew = create_sme_crew(test_question)
    print(f"Running with question: {test_question}\n")
    result = crew.kickoff()
    print("\n" + "="*60)
    print("FINAL ANSWER:")
    print(result.raw)
    print("="*60)
```

This script allows you to:

- Test the **crew logic** independently of the web UI.
- Verify that the LLM, RAG tools, and agent sequence are wired correctly.

Run it from the project root:

```bash
python test_crew.py
```

If you have no documents yet, the **Guardian** should eventually respond that there is **insufficient information** in the current knowledge base, which is expected.

---

## 8. How data, memory, and answers fit together

Putting it all together:

1. **Storage:**
   - Raw documents:
     - `knowledge_bank/` → curated policies, procedures, etc.
     - `chat_documents/` → ad‑hoc, session‑level uploads via the UI.
   - Vector database:
     - `chroma_db/` → houses:
       - `team_processes` collection (for `knowledge_bank/`).
       - `chat_documents` collection (for `chat_documents/`).
2. **Embeddings and RAG:**
   - `ingest.py` uses `RagTool` + OpenAI `text-embedding-3-small`.
   - On ingest or re‑ingest, it:
     - Reads raw docs.
     - Chunks, embeds, and stores them in Chroma.
3. **Agent reasoning:**
   - `config.py` sets up Grok via CrewAI’s LLM wrapper.
   - `crew.py` defines three agents and three tasks in a sequential crew.
   - When asked a question:
     - The crew queries both Chroma collections via tools.
     - The Analyst synthesizes an answer based only on retrieved evidence.
     - The Guardian enforces fidelity and citations.
4. **Web UI and real‑time flow:**
   - `app.py` and `templates/index.html` implement:
     - A dark‑mode chat frontend.
     - Drag‑and‑drop document uploads.
     - Socket.IO messaging between browser and backend.
   - You can run everything in **demo mode** (no keys) or **full SME mode** (with keys configured).

This architecture cleanly separates:

- **Presentation** (Flask + Socket.IO + HTML/CSS/JS).
- **Orchestration logic** (CrewAI agents and tasks).
- **Retrieval infrastructure** (RagTool + ChromaDB + OpenAI embeddings).
- **Provider‑specific LLM configuration** (xAI Grok via `LLM` in `config.py`).

As you add more documents into `knowledge_bank/` and upload ad‑hoc files via the UI, the crew will automatically incorporate them into its RAG pipeline—while still clearly communicating when the knowledge base does **not yet** contain enough information to answer a question.

