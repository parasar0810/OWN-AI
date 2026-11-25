"""Ollama failure modes (always run) and a real end-to-end RAG test (runs only with a local Ollama)."""
import os
import socket
import threading

import pytest

from ownai.ollama import Ollama, OllamaError
from ownai.rag import DocumentIndex


def test_unreachable_ollama_is_reported():
    o = Ollama(base_url="http://127.0.0.1:9", timeout_s=2)
    assert o.available() is False
    with pytest.raises(OllamaError, match="not reachable"):
        o.embed(["hello"])


def test_ollama_timeout_is_reported():
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    conns = []
    stop = threading.Event()

    def accept_and_hang():
        srv.settimeout(5)
        try:
            conns.append(srv.accept()[0])  # accept, never answer
        except OSError:
            pass
        stop.wait(5)

    t = threading.Thread(target=accept_and_hang, daemon=True)
    t.start()
    try:
        o = Ollama(base_url=f"http://127.0.0.1:{srv.getsockname()[1]}", timeout_s=0.5)
        with pytest.raises(OllamaError, match="timed out"):
            o.embed(["hello"])
    finally:
        stop.set()
        for c in conns:
            c.close()
        srv.close()


GEN_MODEL = os.getenv("OWNAI_TEST_GEN_MODEL", "llama3.2")
_real = Ollama(gen_model=GEN_MODEL)
_has_models = _real.available() and {"nomic-embed-text", GEN_MODEL} <= {m.split(":latest")[0] for m in _real.models()}

DOC = (
    "OWN-AI builds an HNSW graph with M equal to 16 and ef_construction equal to 200. "
    "The KD-tree uses leaf buckets of 16 points and splits on the widest dimension at the median. "
    "Documents are split into chunks of 250 words with an overlap of 30 words before embedding. "
    "Retrieval keeps only passages whose cosine distance to the question is at most 0.7."
)


@pytest.mark.skipif(not _has_models, reason=f"needs a local Ollama with nomic-embed-text and {GEN_MODEL}")
def test_real_rag_end_to_end():
    idx = DocumentIndex(_real)
    doc = idx.add_document("OWN-AI notes", DOC)
    assert doc["dims"] == 768

    passages, _ = idx.retrieve("What value of M does the HNSW graph use?")
    assert passages and passages[0]["relevant"]

    ans = idx.ask("What value of M does the HNSW graph use?")
    assert ans.answer and "16" in ans.answer
    assert ans.grounded, ans.answer
    assert any(s["cited"] for s in ans.sources)
    assert all(1 <= s["n"] <= len(ans.sources) for s in ans.sources)

    off_topic = idx.ask("Who won the 1998 football World Cup final?")
    assert off_topic.grounded is False
