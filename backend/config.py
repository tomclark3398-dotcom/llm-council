"""Configuration for the LLM Council."""

# Council members - Claude Code model aliases or full model names
COUNCIL_MODELS = [
    "opus",
    "sonnet",
    "haiku",
]

# Chairman model - synthesizes final response
CHAIRMAN_MODEL = "opus"

# Data directory for conversation storage
DATA_DIR = "data/conversations"
