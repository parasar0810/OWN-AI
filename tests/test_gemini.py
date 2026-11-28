"""Gemini client: request shape and error handling with a fake transport (always run), plus a
real end-to-end RAG test that runs only when GEMINI_API_KEY is set."""
import json
import os

import httpx
import pytest

from ownai.gemini import Gemini
from ownai.ollama import OllamaError
from ownai.rag import DocumentIndex

KEY = "test-key-not-real"


def fake(handler):
    return Gemini(api_key=KEY, transport=httpx.MockTransport(handler))


def test_embed_batches_and_sends_key_only_in_header():
    seen = []

    def handler(req):
        seen.append(req)
        body = json.loads(req.content)
        return httpx.Response(200, json={"embeddings": [{"values": [0.1] * 768} for _ in body["requests"]]})

    vecs = fake(handler).embed([f"text {i}" for i in range(150)])
    assert len(vecs) == 150 and len(vecs[0]) == 768
    assert len(seen) == 2  # 100 + 50
    for r in seen:
        assert r.headers["x-goog-api-key"] == KEY and KEY not in str(r.url)
        assert json.loads(r.content)["requests"][0]["outputDimensionality"] == 768


def test_generate_and_errors_never_leak_the_key():
    g = fake(lambda r: httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "An answer [1]."}]}}]}))
    assert g.generate("q") == "An answer [1]."
    for status, msg in [(429, "quota"), (403, "rejected"), (500, "HTTP 500")]:
        with pytest.raises(OllamaError, match=msg) as e:
            fake(lambda r, s=status: httpx.Response(s, json={})).generate("q")
        assert KEY not in str(e.value)
    with pytest.raises(OllamaError, match="empty"):
        fake(lambda r: httpx.Response(200, json={"candidates": []})).generate("q")
    assert KEY not in repr(g)


def test_missing_key_is_unavailable():
    g = Gemini(api_key="")
    assert g.available() is False
    with pytest.raises(OllamaError, match="GEMINI_API_KEY"):
        g.embed(["x"])


DOC = ("OWN-AI builds an HNSW graph with M equal to 16 and ef_construction equal to 200. "
       "Documents are split into chunks of 250 words with an overlap of 30 words before embedding.")


@pytest.mark.skipif(not os.getenv("GEMINI_API_KEY"), reason="needs GEMINI_API_KEY")
def test_real_gemini_rag_end_to_end():
    g = Gemini()
    assert g.available()
    idx = DocumentIndex(g)
    assert idx.add_document("OWN-AI notes", DOC)["dims"] == 768
    a = idx.ask("What value of M does the HNSW graph use?")
    assert a.grounded and "16" in a.answer, a.answer
    assert any(s["cited"] for s in a.sources)
    assert idx.ask("Who won the 1998 football World Cup final?").grounded is False
