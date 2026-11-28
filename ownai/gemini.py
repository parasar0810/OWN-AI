"""Google Gemini client with the same interface as ``Ollama`` (embed / generate / available).

Used by the public demo, which has no machine large enough to run a local model. The API key
is read from GEMINI_API_KEY and sent only in the ``x-goog-api-key`` header, never in a URL,
log line or error message.
"""
from __future__ import annotations

import os
import time

import httpx

from .ollama import OllamaError as LLMError

API = "https://generativelanguage.googleapis.com/v1beta"
BATCH = 100  # batchEmbedContents accepts up to 100 requests per call


def _key_from_env() -> str:
    """GEMINI_API_KEY, or the contents of the file named by GEMINI_API_KEY_FILE (secret mounts)."""
    key = os.getenv("GEMINI_API_KEY", "").strip()
    path = os.getenv("GEMINI_API_KEY_FILE", "")
    if not key and path and os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            key = f.read().strip()
    return key


class Gemini:
    provider = "gemini"

    def __init__(self, api_key: str | None = None, embed_model: str | None = None, gen_model: str | None = None,
                 dims: int | None = None, timeout_s: float | None = None, transport: httpx.BaseTransport | None = None):
        self._key = api_key if api_key is not None else _key_from_env()
        self.embed_model = embed_model or os.getenv("OWNAI_GEMINI_EMBED_MODEL", "gemini-embedding-001")
        self.gen_model = gen_model or os.getenv("OWNAI_GEMINI_GEN_MODEL", "gemini-3.5-flash-lite")
        self.dims = int(dims or os.getenv("OWNAI_GEMINI_DIMS", "768"))
        self.timeout = timeout_s or float(os.getenv("OWNAI_LLM_TIMEOUT_S", "60"))
        self._client = httpx.Client(base_url=API, timeout=httpx.Timeout(self.timeout, connect=5.0), transport=transport,
                                    headers={"x-goog-api-key": self._key, "Content-Type": "application/json"})
        self._checked: tuple[float, bool] = (0.0, False)

    def __repr__(self) -> str:  # never show the key
        return f"Gemini(embed_model={self.embed_model!r}, gen_model={self.gen_model!r})"

    def available(self) -> bool:
        """Key present and the generation model reachable. Cached for 5 minutes."""
        if not self._key:
            return False
        at, ok = self._checked
        if time.monotonic() - at < 300:
            return ok
        try:
            ok = self._client.get(f"/models/{self.gen_model}", timeout=5.0).status_code == 200
        except httpx.HTTPError:
            ok = False
        self._checked = (time.monotonic(), ok)
        return ok

    def models(self) -> list[str]:
        return [self.embed_model, self.gen_model] if self.available() else []

    def _post(self, path: str, payload: dict) -> dict:
        if not self._key:
            raise LLMError("GEMINI_API_KEY is not set.")
        try:
            r = self._client.post(path, json=payload)
        except httpx.TimeoutException as exc:
            raise LLMError(f"Gemini timed out after {self.timeout:.0f}s.") from exc
        except httpx.HTTPError as exc:
            raise LLMError("Gemini is not reachable.") from exc
        if r.status_code == 429:
            raise LLMError("The Gemini free-tier quota is exhausted for now; try again in a minute.")
        if r.status_code in (401, 403):
            raise LLMError("Gemini rejected the API key.")
        if r.status_code >= 400:
            raise LLMError(f"Gemini returned HTTP {r.status_code}.")
        try:
            return r.json()
        except ValueError as exc:
            raise LLMError("Gemini returned invalid JSON.") from exc

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts or any(not t.strip() for t in texts):
            raise ValueError("Cannot embed empty text.")
        out: list[list[float]] = []
        for i in range(0, len(texts), BATCH):
            chunk = texts[i:i + BATCH]
            data = self._post(f"/models/{self.embed_model}:batchEmbedContents", {"requests": [
                {"model": f"models/{self.embed_model}", "content": {"parts": [{"text": t}]}, "outputDimensionality": self.dims}
                for t in chunk]})
            vecs = [e.get("values") for e in data.get("embeddings", [])]
            if len(vecs) != len(chunk) or not all(vecs):
                raise LLMError("Gemini returned an empty or mismatched embedding response.")
            out.extend(vecs)
        if len({len(v) for v in out}) != 1:
            raise LLMError("Inconsistent embedding dimensions.")
        return out

    def generate(self, prompt: str) -> str:
        data = self._post(f"/models/{self.gen_model}:generateContent", {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.2, "maxOutputTokens": 512}})
        try:
            parts = data["candidates"][0]["content"]["parts"]
            text = "".join(p.get("text", "") for p in parts).strip()
        except (KeyError, IndexError, TypeError):
            text = ""
        if not text:
            raise LLMError("Gemini returned an empty response (it may have been blocked by safety filters).")
        return text
