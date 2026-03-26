import os
from pathlib import Path

# == Embeddings model ==
EMBEDDING_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_MODEL_MAX_INPUT_LENGTH = 384

# == VECTOR Database ==
VECTOR_DB_OUTPUT_COLLECTION_NAME = "alpaca_financial_news"
VECTOR_DB_SEARCH_TOPK = 1

# == LLM Provider ==
# Set LLM_PROVIDER to "minimax" (or other cloud providers) to skip local GPU requirements.
# Default is "huggingface" for the original local fine-tuned Falcon pipeline.
LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "huggingface")

# == LLM Model (HuggingFace / Local) ==
LLM_MODEL_ID = "tiiuae/falcon-7b-instruct"
LLM_QLORA_CHECKPOINT = "iusztinpaul/fin-falcon-7b-lora:1.0.5"


LLM_INFERNECE_MAX_NEW_TOKENS = 500
LLM_INFERENCE_TEMPERATURE = 1.0


# == MiniMax Cloud LLM ==
MINIMAX_API_BASE = "https://api.minimax.io/v1"
MINIMAX_MODEL_ID = "MiniMax-M2.7"
MINIMAX_MODEL_HIGHSPEED_ID = "MiniMax-M2.7-highspeed"

# == Prompt Template ==
TEMPLATE_NAME = os.environ.get("LLM_TEMPLATE", "falcon")

# === Misc ===
CACHE_DIR = Path.home() / ".cache" / "hands-on-llms"
