import os

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_EMBED_MODEL = "text-embedding-3-small"

# max values for OpenAI's embedding model
MAX_TOKENS_SINGLE_INPUT = 8192
MAX_TOKENS_BATCH_INPUT = 300_000
MAX_BATCH_SIZE = 2048
