import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
CHAT_MODEL = os.getenv("CHAT_MODEL", "llama3.2:3b")
TOP_K = 4
MIN_SIM = float(os.getenv("MIN_SIM", "0.45"))
IMG_MIN_SIM = float(os.getenv("IMG_MIN_SIM", "0.50"))
MAX_BYTES = 20 * 1024 * 1024
# Keep the original cosine gate; ranking changes only ordering.
HYBRID_SEARCH = os.getenv("HYBRID_SEARCH", "1") != "0"
VERIFY_ANSWERS = os.getenv("VERIFY_ANSWERS", "1") != "0"
