"""Minimal Ollama HTTP client for embeddings and generation."""
from __future__ import annotations

import os

import httpx


class OllamaError(RuntimeError):
    """Ollama is unreachable, timed out, or returned something unusable."""


class Ollama:
    provider = "ollama"

    def __init__(self, base_url: str | None = None, embed_model: str | None = None, gen_model: str | None = None,
                 timeout_s: float | None = None):
        self.base_url = (base_url or os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")).rstrip("/")
        self.embed_model = embed_model or os.getenv("OWNAI_EMBED_MODEL", "nomic-embed-text")
        self.gen_model = gen_model or os.getenv("OWNAI_GEN_MODEL", "llama3.2")
        self.timeout = timeout_s or float(os.getenv("OWNAI_OLLAMA_TIMEOUT_S", "120"))
        self._client = httpx.Client(base_url=self.base_url, timeout=httpx.Timeout(self.timeout, connect=3.0))

    def available(self) -> bool:
        try:
            return self._client.get("/api/tags", timeout=2.0).status_code == 200
        except httpx.HTTPError:
            return False

    def models(self) -> list[str]:
        try:
            r = self._client.get("/api/tags", timeout=3.0)
            r.raise_for_status()
            return [m.get("name", "") for m in r.json().get("models", [])]
        except (httpx.HTTPError, ValueError):
            return []

    def _post(self, path: str, payload: dict) -> dict:
        try:
            r = self._client.post(path, json=payload)
        except httpx.TimeoutException as exc:
            raise OllamaError(f"Ollama timed out after {self.timeout:.0f}s.") from exc
        except httpx.HTTPError as exc:
            raise OllamaError(f"Ollama is not reachable at {self.base_url}.") from exc
        if r.status_code == 404:
            raise OllamaError(f"Model not found in Ollama. Run: ollama pull {payload.get('model')}")
        if r.status_code >= 400:
            raise OllamaError(f"Ollama returned HTTP {r.status_code}.")
        try:
            return r.json()
        except ValueError as exc:
            raise OllamaError("Ollama returned invalid JSON.") from exc

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch with /api/embed. Validates count and a consistent dimension."""
        if not texts or any(not t.strip() for t in texts):
            raise ValueError("Cannot embed empty text.")
        data = self._post("/api/embed", {"model": self.embed_model, "input": texts})
        vecs = data.get("embeddings")
        if not isinstance(vecs, list) or len(vecs) != len(texts) or not all(vecs):
            raise OllamaError("Ollama returned an empty or mismatched embedding response.")
        dims = {len(v) for v in vecs}
        if len(dims) != 1:
            raise OllamaError(f"Inconsistent embedding dimensions: {sorted(dims)}.")
        return vecs

    def generate(self, prompt: str) -> str:
        data = self._post("/api/generate", {"model": self.gen_model, "prompt": prompt, "stream": False,
                                            "options": {"temperature": 0.2}})
        text = (data.get("response") or "").strip()
        if not text:
            raise OllamaError("Ollama returned an empty response.")
        return text
