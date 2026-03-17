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
