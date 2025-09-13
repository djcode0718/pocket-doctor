# # backend/embeddings.py
# from typing import List
# import numpy as np
# from ollama import Client
# import logging

# logger = logging.getLogger("mediscan.embeddings")

# # Configure model name here: the ollama model you installed (mistral or a specific name)
# EMBED_MODEL = "mistral"  # change if your Ollama model name is different

# _client = None

# def _get_client():
#     global _client
#     if _client is None:
#         _client = Client()
#     return _client

# def get_embedding(text: str) -> np.ndarray:
#     """
#     Get a single embedding vector for text using ollama client.
#     Returns float32 1-D numpy array.
#     """
#     if not text:
#         return np.zeros((1,), dtype=np.float32)
#     client = _get_client()
#     # Ollama embedding call (previous usage: client.embeddings(model=MODEL_NAME, prompt=text))
#     # The exact shape and key may differ depending on your ollama client version; adjust if necessary.
#     try:
#         resp = client.embeddings(model=EMBED_MODEL, prompt=text)
#         emb = np.array(resp["embedding"], dtype=np.float32)
#         return emb
#     except Exception as e:
#         logger.exception("Failed to get embedding from Ollama: %s", e)
#         # fallback: return small random vector (not ideal) — but better to raise in practice
#         raise

# def get_embeddings_batch(texts: List[str]) -> np.ndarray:
#     """Return array shape (N, dim)."""
#     vects = [get_embedding(t) for t in texts]
#     return np.vstack(vects)

# if __name__ == "__main__":
#     text = "hello world"
#     emb = get_embedding(text)
#     print("Embedding shape:", emb.shape)


# backend/embeddings.py
from typing import List
import numpy as np
import logging
from sentence_transformers import SentenceTransformer

logger = logging.getLogger("mediscan.embeddings")

# Use SentenceTransformers for 384-d embeddings
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Load model once
_model = SentenceTransformer(EMBED_MODEL)

def get_embedding(text: str) -> np.ndarray:
    """
    Get a single embedding vector for text.
    Returns float32 1-D numpy array.
    """
    if not text:
        return np.zeros((384,), dtype=np.float32)
    try:
        emb = _model.encode(text, convert_to_numpy=True, normalize_embeddings=True)
        return emb.astype(np.float32)
    except Exception as e:
        logger.exception("Failed to get embedding: %s", e)
        raise

def get_embeddings_batch(texts: List[str]) -> np.ndarray:
    """Return array shape (N, dim)."""
    try:
        vects = _model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
        return vects.astype(np.float32)
    except Exception as e:
        logger.exception("Batch embedding failed: %s", e)
        raise

if __name__ == "__main__":
    text = "hello world"
    emb = get_embedding(text)
    print("Embedding shape:", emb.shape)  # should be (384,)
