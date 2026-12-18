# Copy to config.py and fill in. config.py holds secrets and is git-ignored.
# Any setting can also come from an environment variable of the same name,
# which wins over this file. Prefer env vars for API keys.

# Which LLM to use: "claude", "ollama", "gemini", or "auto"
# (auto = Claude if a key is set, else Ollama if reachable, else Gemini).
LLM_BACKEND = "auto"

# Anthropic Claude
ANTHROPIC_API_KEY = None            # or set ANTHROPIC_API_KEY in the environment
ANTHROPIC_MODEL_NAME = "claude-sonnet-5-5"

# Local LLM through Ollama's OpenAI-compatible endpoint
LOCAL_LLM_URL = "http://localhost:11434/v1"
LOCAL_LLM_MODEL_NAME = None         # e.g. "llama3.1:8b"; run `ollama list` to see yours
LOCAL_LLM_API_KEY = "ollama"

# Google Gemini (google-genai SDK)
GOOGLE_API_KEY = None               # or set GOOGLE_API_KEY in the environment
GOOGLE_MODEL_NAME = "gemini-helium"

LOG_LEVEL = "WARNING"
DELAY_SECONDS = 2
MAX_RETRIES = 3
