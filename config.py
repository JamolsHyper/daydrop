import os
from dotenv import load_dotenv

load_dotenv()

TELEGRAM_TOKEN = os.environ["TELEGRAM_TOKEN"]
OPENROUTER_API_KEY = os.environ["OPENROUTER_API_KEY"]
TIMEZONE = os.getenv("TIMEZONE", "UTC")
LLM_MODEL = "google/gemini-2.0-flash-001"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DB_PATH = "daydrop.db"
LOW_CONFIDENCE_THRESHOLD = 0.75
