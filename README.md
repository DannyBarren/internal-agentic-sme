# SME Team Bot – Grok + CrewAI Internal SME Chatbot with RAG and Flask UI

Hey, this is the internal SME chatbot I built so the team can ask questions about our processes and actually get accurate, grounded answers instead of made-up stuff. It’s using CrewAI to run a multi-agent setup, Grok as the main brain, proper RAG so we stay factual, and a clean Flask + Socket.IO chat UI with drag-and-drop uploads.

### What it combines
- **CrewAI** for orchestrating multiple agents
- **xAI Grok** (`xai/grok-4.1-fast`) as the core reasoning / tool-calling model
- **OpenAI embeddings** (`text-embedding-3-small`) + **ChromaDB** for RAG
- **Flask + Socket.IO** dark-mode chat UI that supports drag-and-drop document uploads

### Design goals / how it behaves
- The **canonical knowledge base** lives in `knowledge_bank/` (PDFs, DOCX, MD, etc.). That folder is indexed into a persistent Chroma collection and treated as the single source of truth.
- **Per-chat / ad-hoc uploads** from the UI go into `chat_documents/` and use a completely separate Chroma collection — no risk of messing up the main KB.
- Every question runs through a three-agent **Crew** (Researcher → Analyst → Guardian) that collaborates to pull relevant info via RAG and produce a clean, cited answer (or admit when we don’t have the info yet).

### 1. Project layout and what each file does

From the repo root (`c:\Users\16144\sme-team-bot`):

```
.
├── app.py                  # Flask + Socket.IO server, handles UI, WebSocket events, file uploads
├── config.py               # LLM setup — points Grok at the CrewAI wrapper
├── crew.py                 # Defines the three agents, tasks, and the sequential crew
├── ingest.py               # RagTool factories for main KB + chat docs, plus re-index helpers
├── requirements.txt        # All the Python deps
├── RUN.md                  # Quickstart guide (you’re reading a version of this)
├── test_crew.py            # Simple CLI test of the agents (no UI needed)
├── .env.example            # Copy this to .env and fill in your keys
├── knowledge_bank/         # Drop your real process docs here (PDF, DOCX, MD, etc.)
├── chat_documents/         # Where per-session uploaded files land
├── chroma_db/              # Chroma’s on-disk vector storage (auto-created)
└── templates/
    └── index.html          # The dark-mode chat UI with drag-and-drop panel
```

Quick responsibilities:
- `app.py`: main entrypoint for the web app, serves HTML, handles uploads, runs the crew on messages
- `config.py`: sets up the shared Grok LLM instance all agents use
- `ingest.py`: creates the two RagTool objects (one for each collection) and has the re-ingest logic for chat uploads
- `crew.py`: defines Researcher, Analyst, Guardian + the three-task pipeline
- `templates/index.html`: the frontend — chat stream, input, drag-drop zone, Socket.IO wiring

### 2. Environment and dependencies

#### 2.1 requirements.txt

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

What everything is for:
- `crewai` + `crewai-tools`: agents, tasks, Crew orchestration, and the RagTool + config classes
- `flask` / `flask-socketio` / `eventlet`: web server + real-time WebSocket chat
- `python-dotenv`: loads your `.env` file for API keys
- `chromadb`: local persistent vector DB for the RAG collections
- `pypdf` + `python-docx`: file parsing so RagTool can read PDFs and Word docs

#### 2.2 Environment variables (.env.example → .env)

```text
XAI_API_KEY=your_xai_key_here
OPENAI_API_KEY=your_openai_key_here_for_embeddings
```

- `XAI_API_KEY`: lets CrewAI talk to `grok-4.1-fast`
- `OPENAI_API_KEY`: only needed for embeddings (`text-embedding-3-small`)

If keys are missing → UI still works but returns a “demo mode – no LLM configured” message and skips crew/RAG calls.  
Full mode: copy `.env.example` to `.env`, add real keys. (Sometimes CrewAI suggests `litellm` for xAI routing — can install if you hit connection issues.)

### 3. LLM setup – config.py

```python
from crewai import LLM
import os
from dotenv import load_dotenv

load_dotenv()

llm = LLM(
    model="xai/grok-4.1-fast",           # best agentic model right now (March 2026)
    api_key=os.getenv("XAI_API_KEY"),
    temperature=0.15,
    max_tokens=8192,
    top_p=0.95
)
```

- Loads `.env` early
- Creates one shared LLM instance for all agents
- Low temp (0.15) for stable, low-variance answers on process docs
- High max tokens (8192) so it has room for reasoning + long responses
- `top_p=0.95` keeps some diversity but stays controlled

CrewAI uses this LLM to:
- Embed agent role/goal/backstory into prompts
- Decide when to call tools (like RagTool)
- Interpret tool outputs
- Generate each task’s response

### 4. Retrieval & RAG – ingest.py

#### 4.1 Absolute paths (makes it robust)

All paths are resolved relative to `ingest.py`’s location — safe whether run from CLI or Flask.

#### 4.2 Main KB RagTool (`knowledge_bank/` → `team_processes` collection)

`get_rag_tool()` configures Chroma + OpenAI embeddings, then calls `.add(directory=...)` if files exist → chunks, embeds, stores.

When Researcher calls it → query embedded → semantic search → returns relevant chunks + metadata.

#### 4.3 Chat uploads RagTool (`chat_documents/` → `chat_documents` collection)

`get_chat_rag_tool()` is almost identical but uses separate collection so main KB stays clean.

Intended for short-lived / session-specific docs — drag-drop in UI without polluting canonical stuff.

#### 4.4 Re-index after upload (`reingest_chat_documents()`)

- Connects to Chroma directly
- Deletes **all** vectors in `chat_documents` collection
- Re-calls `get_chat_rag_tool()` to re-add everything currently on disk
→ Vector store always matches folder contents exactly (no stale embeddings)

### 5. Agents, tasks, memory – crew.py

Three agents:

- **Researcher**: tools = both RagTools; finds excerpts, cites sources
- **Analyst**: drafts clean, professional answer from research only
- **Guardian**: final check — no hallucinations, proper citations, says “don’t have info yet” if nothing matches

`create_sme_crew(question, chat_history)` builds three sequential tasks:
1. Research (includes chat_history if frontend sends it)
2. Synthesize draft
3. Review & finalize

`Crew(..., memory=True, process=sequential)` → tasks share intermediate outputs internally during one run.

Short-term memory: inside the Crew object (per request)  
Long-term: just the document embeddings in Chroma + raw files on disk

### 6. Web app & UI – app.py + templates/index.html

**Backend (app.py)**:
- Serves UI
- Handles `/upload` → saves files to `chat_documents/`, calls reingest
- Socket.IO `"user_message"` → gets question + history summary → runs crew → emits `"bot_message"`

**Frontend (index.html)**:
- Two-panel: left = chat, right = session docs with drag-drop
- Builds history string from visible bubbles → sends with each message
- POSTs uploads → refreshes doc list + shows confirmation bubble
- Real-time appends bot answers

User flow:
1. Open localhost:5000
2. Drag files → saved + re-indexed
3. Ask question → crew runs (if keys present) → answer streams back

### 7. CLI test – test_crew.py

Run `python test_crew.py` → asks sample question, prints final Guardian answer.  
No docs → Guardian should say insufficient info (expected).

### 8. How everything connects

- **Storage**: raw files in `knowledge_bank/` and `chat_documents/`; vectors in `chroma_db/` (two collections)
- **Embeddings/RAG**: `ingest.py` + RagTool + OpenAI embeddings
- **Reasoning**: Grok via `config.py`; three-agent sequential crew in `crew.py`
- **UI flow**: Flask/Socket.IO → real-time chat + uploads
- **Separation**: main KB never touched by chat uploads; Guardian enforces grounding

As we drop more docs into `knowledge_bank/` and people upload one-offs in the UI, the bot gets smarter automatically — and still tells you clearly when something’s missing.

Danny
