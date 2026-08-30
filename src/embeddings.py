"""
Embeddings via Ollama's local embedding models (no torch/sentence-transformers
dependency needed -- everything runs through the same Ollama server as the
LLM). The model name is a single swappable string so
tests/experiments/compare_embeddings.py can A/B models on the same pipeline.
"""

import numpy as np
import ollama

DEFAULT_MODEL = "all-minilm"        # 46MB, ~23M params -- fast baseline
ALT_MODEL = "nomic-embed-text"      # 274MB, ~137M params -- larger, longer context


def _normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    norms[norms == 0] = 1.0
    return vectors / norms


class Embedder:
    def __init__(self, model_name: str = DEFAULT_MODEL):
        self.model_name = model_name

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        response = ollama.embed(model=self.model_name, input=texts)
        return _normalize(np.asarray(response["embeddings"], dtype=np.float32))

    def embed_query(self, text: str) -> np.ndarray:
        response = ollama.embed(model=self.model_name, input=[text])
        return _normalize(np.asarray(response["embeddings"], dtype=np.float32))[0]
