from crewai_tools import RagTool
from crewai_tools.tools.rag import RagToolConfig, VectorDbConfig, ProviderSpec
import os

# Absolute paths based on this file's directory; overridable for app context.
CHROMA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "chroma_db"))
KB_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "knowledge_bank"))
CHAT_DOCS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "chat_documents"))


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


if __name__ == "__main__":
    tool = get_rag_tool()
    print("RagTool ready (collection persists in ./chroma_db)")
