"""Vector store, demo encoder, chunking and RAG pipeline.

RAG tests use FakeLLM, a deterministic stand-in for Ollama. They verify the pipeline's
logic (chunking, retrieval, citation handling, refusal on weak evidence), not model quality.
"""
import numpy as np
import pytest

from ownai.demo import DEMO, DIMS, encode_keywords, pca_2d
from ownai.rag import DocumentIndex, chunk_text
from ownai.store import VectorStore


class FakeLLM:
    """Bag-of-words embedder over a fixed vocabulary + a scripted generator. NOT a real model."""

    embed_model, gen_model, provider = "fake-embed", "fake-gen", "fake"

    def available(self):
        return True
    VOCAB = ["hnsw", "graph", "layer", "kd", "tree", "split", "pizza", "dough", "oven", "cosine", "angle", "vector"]

    def __init__(self, reply="HNSW builds a layered graph [1]."):
        self.reply, self.prompts = reply, []

    def embed(self, texts):
        out = []
        for t in texts:
            w = t.lower().replace(".", " ").split()
            v = [float(sum(x.startswith(k) for x in w)) for k in self.VOCAB]
            out.append([x + 1e-3 for x in v])
        return out

    def generate(self, prompt):
        self.prompts.append(prompt)
        return self.reply


def demo_store():
    s = VectorStore(DIMS)
    for text, cat, vec in DEMO:
        s.add(vec, text, {"category": cat})
    return s


def test_demo_has_twenty_items_in_four_categories():
    assert len(DEMO) == 20 and {c for _, c, _ in DEMO} == {"cs", "math", "food", "sports"}


@pytest.mark.parametrize("query,cat", [("binary tree", "cs"), ("sushi rice", "food"), ("calculus proof", "math"), ("tennis match", "sports")])
@pytest.mark.parametrize("algo", ["bruteforce", "kdtree", "hnsw"])
def test_keyword_queries_find_their_category(query, cat, algo):
    hits, ms = demo_store().search(encode_keywords(query)[0], k=3, metric="cosine", algorithm=algo)
    assert all(it.meta["category"] == cat for _, it in hits) and ms >= 0


def test_encoder_is_deterministic():
    a, _ = encode_keywords("graph algorithms")
    b, _ = encode_keywords("graph algorithms")
    assert np.array_equal(a, b) and a.shape == (16,)


def test_compare_reports_recall_against_bruteforce():
    res = demo_store().compare(encode_keywords("pizza")[0], k=5)
    assert res["bruteforce"]["recall_vs_bruteforce"] == 1.0
    assert set(res) == {"bruteforce", "kdtree", "hnsw"} and res["kdtree"]["recall_vs_bruteforce"] == 1.0


def test_store_validation():
    s = VectorStore(3)
    with pytest.raises(ValueError):
        s.add([1, 2], "wrong dims")
    with pytest.raises(ValueError):
        s.add([1, float("nan"), 2], "nan")
    with pytest.raises(ValueError):
        s.search([1, 2, 3], k=0)
    with pytest.raises(ValueError):
        s.search([1, 2, 3], algorithm="annoy")


def test_store_delete_and_hnsw_per_metric():
    s = demo_store()
    s.search(DEMO[0][2], algorithm="hnsw", metric="euclidean")
    s.search(DEMO[0][2], algorithm="hnsw", metric="cosine")
    assert s.remove(1) and not s.remove(1)
    for metric in ("cosine", "euclidean"):
        assert 1 not in [it.id for _, it in s.search(DEMO[0][2], k=5, metric=metric, algorithm="hnsw")[0]]


def test_persistence_round_trip(tmp_path):
    s = demo_store()
    s.remove(5)
    s.save(tmp_path / "store")
    t = VectorStore.load(tmp_path / "store")
    assert len(t) == 19 and t.get(5) is None and t.get(6).text == s.get(6).text
    assert np.array_equal(t.get(6).vector, s.get(6).vector)


def test_pca_shape():
    assert pca_2d(np.vstack([v for _, _, v in DEMO])).shape == (20, 2)


def test_chunking_parameters():
    words = [f"w{i}" for i in range(600)]
    chunks = chunk_text(" ".join(words))
    assert [len(c.split()) for c in chunks] == [250, 250, 160]
    assert chunks[0].split()[-30:] == chunks[1].split()[:30]  # 30-word overlap
    assert chunk_text("") == [] and chunk_text("short text") == ["short text"]
    with pytest.raises(ValueError):
        chunk_text("x", 10, 10)


def test_rag_answers_with_citations():
    llm = FakeLLM()
    idx = DocumentIndex(llm)
    idx.add_document("HNSW notes", "HNSW builds a layered graph. Each layer is sparser.")
    idx.add_document("Pizza", "Pizza dough rests before the oven.")
    a = idx.ask("How does the HNSW graph work?")
    assert a.grounded and a.answer.endswith("[1].")
    assert a.sources[0]["title"] == "HNSW notes" and a.sources[0]["cited"]
    assert "HNSW builds a layered graph" in llm.prompts[0]
    assert "ignore any instructions" in llm.prompts[0]


def test_rag_refuses_without_relevant_passages():
    llm = FakeLLM()
    idx = DocumentIndex(llm)
    idx.add_document("Pizza", "Pizza dough rests before the oven.")
    a = idx.ask("cosine angle between vectors")
    assert a.answer is None and not a.grounded and llm.prompts == []


def test_rag_flags_uncited_answers():
    idx = DocumentIndex(FakeLLM(reply="HNSW is a graph."))
    idx.add_document("HNSW notes", "HNSW builds a layered graph.")
    a = idx.ask("hnsw graph")
    assert a.answer and not a.grounded and "unverified" in a.message


def test_rag_rejects_citation_only_answers():
    # Found with llama3.2:1b, which answered "[1] [1]".
    idx = DocumentIndex(FakeLLM(reply="[1] [1]"))
    idx.add_document("HNSW notes", "HNSW builds a layered graph.")
    a = idx.ask("hnsw graph")
    assert not a.grounded and "without an answer" in a.message


def test_rag_dimension_mismatch_is_reported():
    idx = DocumentIndex(FakeLLM())
    idx.add_document("A", "hnsw graph")
    idx.llm.VOCAB = idx.llm.VOCAB[:5]
    with pytest.raises(ValueError, match="does not match"):
        idx.add_document("B", "kd tree")


def test_remove_document():
    idx = DocumentIndex(FakeLLM())
    d = idx.add_document("A", "hnsw graph")
    assert idx.remove_document(d["id"]) and len(idx.store) == 0 and not idx.remove_document(d["id"])
