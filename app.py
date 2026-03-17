import os
from flask import Flask, render_template, request, jsonify
from flask_socketio import SocketIO, emit
from werkzeug.utils import secure_filename

# Crew/config are imported only when handling a message with XAI_API_KEY set,
# so the UI can start and be tested without any LLM key or LiteLLM.

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHAT_DOCS_DIR = os.path.join(BASE_DIR, "chat_documents")

os.makedirs(CHAT_DOCS_DIR, exist_ok=True)

ALLOWED_EXTENSIONS = {"pdf", "md", "txt", "docx"}


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


app = Flask(__name__)
app.config["SECRET_KEY"] = "sme-team-bot-secret"  # replace with env-based secret for production
socketio = SocketIO(app, cors_allowed_origins="*")


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/uploaded")
def list_uploaded():
    """Return filenames currently in chat_documents so the UI can show them on load."""
    if not os.path.isdir(CHAT_DOCS_DIR):
        return jsonify({"files": []})
    allowed = {f for f in os.listdir(CHAT_DOCS_DIR) if os.path.isfile(os.path.join(CHAT_DOCS_DIR, f)) and allowed_file(f)}
    return jsonify({"files": sorted(allowed)})


@app.route("/upload", methods=["POST"])
def upload():
    """Handle drag-and-drop document uploads for the current chat session."""
    if "files" not in request.files:
        return jsonify({"success": False, "error": "No files part in request"}), 400

    files = request.files.getlist("files")
    saved_files = []

    for file in files:
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            save_path = os.path.join(CHAT_DOCS_DIR, filename)
            file.save(save_path)
            saved_files.append(filename)

    # Re-index chat_documents into the RAG collection so the crew can search new files.
    if saved_files:
        try:
            from ingest import reingest_chat_documents
            reingest_chat_documents(
                persist_directory=os.path.join(BASE_DIR, "chroma_db"),
                chat_documents_path=CHAT_DOCS_DIR,
            )
        except Exception as e:
            # Files are saved; indexing may fail if OPENAI_API_KEY is missing.
            app.logger.warning("Chat documents re-ingest failed: %s", e)

    return jsonify({"success": True, "files": saved_files})


@socketio.on("user_message")
def handle_user_message(data):
    """Receive a user question, run the SME crew, and emit the final answer."""
    question = (data or {}).get("message", "").strip()
    chat_history = (data or {}).get("history", "").strip()
    xai_key = os.getenv("XAI_API_KEY", "").strip()

    if not question:
        emit("bot_message", {"message": "Please enter a question."})
        return

    # If no LLM key is configured, short-circuit with a mocked response so the
    # UI can be exercised without calling any external models.
    if not xai_key:
        emit(
            "bot_message",
            {
                "message": (
                    "UI-only demo mode:\n\n"
                    "- No XAI_API_KEY is configured, so the SME crew is not being called.\n"
                    "- The chat interface, drag-and-drop uploads, and Socket.IO wiring are all active.\n\n"
                    "To enable real answers, create a .env file, set XAI_API_KEY and OPENAI_API_KEY, "
                    "restart the server, and ask your question again."
                ),
                "meta": False,
            },
        )
        return

    # Optionally, you could stream intermediate status updates here.
    emit("bot_message", {"message": "Thinking...", "meta": True})

    try:
        from crew import create_sme_crew
        crew = create_sme_crew(question=question, chat_history=chat_history)
        result = crew.kickoff()
        emit("bot_message", {"message": result.raw, "meta": False})
    except Exception as e:
        emit(
            "bot_message",
            {
                "message": (
                    "The SME crew could not run. Common causes:\n"
                    "- Install LiteLLM for xAI/Grok: pip install litellm\n"
                    "- Or set OPENAI_API_KEY for embeddings.\n\n"
                    f"Error: {e!s}"
                ),
                "meta": False,
            },
        )


if __name__ == "__main__":
    # For development only; production should use a proper WSGI/WebSocket server.
    socketio.run(app, host="0.0.0.0", port=5000, debug=True)

