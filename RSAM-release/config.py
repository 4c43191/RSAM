"""Runtime configuration loaded from environment variables.

No credentials or private service endpoints are stored in the repository.
Copy `.env.example` to your preferred environment manager and export the
variables before running scripts that call an LLM service.
"""

import os


QWEN_CHAT_BASE_URL = os.getenv("QWEN_CHAT_BASE_URL", "")
QWEN_CHAT_API_KEY = os.getenv("QWEN_CHAT_API_KEY", "")
QWEN_CHAT_MODEL = os.getenv("QWEN_CHAT_MODEL", "Qwen3.6-27B-Instruct")

GPT4O_MINI_BASE_URL = os.getenv("GPT4O_MINI_BASE_URL", "https://api.openai.com/v1")
GPT4O_MINI_API_KEY = os.getenv("GPT4O_MINI_API_KEY", "")
GPT4O_MINI_MODEL = os.getenv("GPT4O_MINI_MODEL", "gpt-4o-mini")

LLAMA3_BASE_URL = os.getenv("LLAMA3_BASE_URL", "http://127.0.0.1:8000/v1")
LLAMA3_API_KEY = os.getenv("LLAMA3_API_KEY", "EMPTY")
LLAMA3_MODEL = os.getenv("LLAMA3_MODEL", "Meta-Llama-3-8B-Instruct")
