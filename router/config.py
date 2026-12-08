"""Central configuration. Everything can be overridden via environment variables or a .env file."""
import os

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:  # python-dotenv is only needed to read .env
    pass

PROVIDER = os.getenv("PROVIDER", "anthropic").lower()  # anthropic | google | ollama | mock

# Default models and USD prices per 1M tokens for each provider.
# Prices are assumptions: check provider pricing pages and override via .env if different.
_DEFAULTS = {
    "anthropic": dict(cheap="claude-haiku-5-5", strong="claude-sonnet-5-5",
                      cheap_in=1.0, cheap_out=5.0, strong_in=3.0, strong_out=15.0),
    # Free-tier Gemini models (reference paid-tier prices keep dashboard savings maths meaningful).
    "google": dict(cheap="gemini-3.5-flash-lite", strong="gemini-3-flash-preview",
                   cheap_in=0.30, cheap_out=2.50, strong_in=0.50, strong_out=3.00),
    # Local models cost nothing, so these are "virtual prices" used to exercise the dashboard maths.
    "ollama": dict(cheap="llama3.2:3b", strong="qwen2.5:7b",
                   cheap_in=0.05, cheap_out=0.10, strong_in=0.50, strong_out=1.00),
    "mock": dict(cheap="mock-cheap", strong="mock-strong",
                 cheap_in=1.0, cheap_out=5.0, strong_in=3.0, strong_out=15.0),
}
if PROVIDER not in _DEFAULTS:
    raise ValueError(f"PROVIDER must be one of {list(_DEFAULTS)}, got {PROVIDER!r}")
_d = _DEFAULTS[PROVIDER]

CHEAP_MODEL = os.getenv("CHEAP_MODEL", _d["cheap"])
STRONG_MODEL = os.getenv("STRONG_MODEL", _d["strong"])

PRICING = {  # USD per 1M tokens
    CHEAP_MODEL: {"in": float(os.getenv("CHEAP_PRICE_IN", _d["cheap_in"])),
                  "out": float(os.getenv("CHEAP_PRICE_OUT", _d["cheap_out"]))},
    STRONG_MODEL: {"in": float(os.getenv("STRONG_PRICE_IN", _d["strong_in"])),
                   "out": float(os.getenv("STRONG_PRICE_OUT", _d["strong_out"]))},
}

CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.75"))
MAX_INPUT_WORDS_FOR_CHEAP = int(os.getenv("MAX_INPUT_WORDS_FOR_CHEAP", "1200"))
SELF_CONSISTENCY = os.getenv("SELF_CONSISTENCY", "0") == "1"
MAX_TOKENS = int(os.getenv("MAX_TOKENS", "800"))
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
TASK_TYPES = ["classification", "extraction", "summarisation", "qa"]
