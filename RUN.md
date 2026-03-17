# Running the SME Team Bot UI

## Run the UI (no API key needed)

1. **Use the folder that contains `app.py`** (this project root).  
   If you see "No such file or directory" for `app.py`, run:
   ```bash
   dir
   ```
   You should see `app.py`, `config.py`, `crew.py`, `requirements.txt`, `templates/`, etc. If not, `cd` into the correct project folder (e.g. the one from Cursor where the repo lives).

2. Install dependencies (once):
   ```bash
   pip install -r requirements.txt
   ```

3. Start the app (no `.env` or API keys required to test the UI):
   ```bash
   python app.py
   ```

4. Open **http://localhost:5000** in your browser. You can use the chat and drag-and-drop; without `XAI_API_KEY` the bot will reply with a short "UI-only demo" message.

## Enable real SME answers

- Copy `.env.example` to `.env` and set `XAI_API_KEY` and `OPENAI_API_KEY`.
- For xAI/Grok, install LiteLLM: `pip install litellm`
- Restart the app and ask a question; the crew will run and answer from your knowledge base.
