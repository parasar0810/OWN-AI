"""HTTP API tests. Document/RAG endpoints use FakeLLM (see test_store_rag) — not real Ollama."""
import httpx
import pytest
from fastapi.testclient import TestClient
from test_store_rag import FakeLLM

import ownai.api as api
from ownai.ollama import Ollama, OllamaError


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(api, "llm", FakeLLM())
    api._doc_sandboxes.clear()
    api._global_hits.clear()
    api._hits.clear()
    api.reset_demo()
    return TestClient(api.app)


def test_health(client):
    assert client.get("/api/health").json()["status"] == "ok"


def test_items_include_pca_coordinates(client):
    items = client.get("/api/items").json()
    assert len(items) == 20 and len(items[0]["xy"]) == 2 and len(items[0]["vector"]) == 16


@pytest.mark.parametrize("algo", ["bruteforce", "kdtree", "hnsw"])
def test_search_text_query(client, algo):
    r = client.post("/api/search", json={"query": "binary search tree", "k": 3, "algorithm": algo}).json()
    assert [x["category"] for x in r["results"]] == ["cs"] * 3
    assert r["latency_ms"] >= 0 and "not a learned embedding" in r["encoder"]


def test_search_validation(client):
    assert client.post("/api/search", json={"k": 3}).status_code == 422
    assert client.post("/api/search", json={"query": "x", "k": 99}).status_code == 422
    assert client.post("/api/search", json={"query": "x", "metric": "hamming"}).status_code == 422
    assert client.post("/api/search", json={"vector": [0.1] * 5}).status_code == 422


def test_compare(client):
    r = client.post("/api/compare", json={"query": "pizza", "k": 5}).json()["results"]
    assert r["kdtree"]["recall_vs_bruteforce"] == 1.0


def test_insert_delete_and_cap(client, monkeypatch):
    new = client.post("/api/items", json={"text": "heap sort algorithm"}).json()["id"]
    assert any(i["id"] == new for i in client.get("/api/items").json())
    assert client.delete(f"/api/items/{new}").status_code == 200
    assert client.delete(f"/api/items/{new}").status_code == 404
    monkeypatch.setattr(api, "MAX_DEMO_ITEMS", 20)
    assert client.post("/api/items", json={"text": "x"}).status_code == 409


def test_builtin_items_cannot_be_deleted(client):
    r = client.delete("/api/items/1")
    assert r.status_code == 403 and r.json()["error"]["code"] == "builtin_item"
    assert len(client.get("/api/items").json()) == 20


def test_reset_removes_user_items(client):
    client.post("/api/items", json={"text": "extra item"})
    assert client.post("/api/demo/reset").json()["items"] == 20


def test_rate_limit_key_ignores_spoofed_forwarded_for(monkeypatch):
    from fastapi import HTTPException
    from starlette.requests import Request

    monkeypatch.setattr(api, "TRUST_PROXY", True)
    monkeypatch.setattr(api, "LLM_RATE", 1)
    api._hits.clear()

    def req(xff):
        return Request({"type": "http", "headers": [(b"x-forwarded-for", xff.encode())], "client": ("10.0.0.1", 1)})

    api.rate_limit(req("1.1.1.1, 203.0.113.9"))
    # Same real client (appended by the proxy), different spoofed left-most value: still limited.
    with pytest.raises(HTTPException) as e:
        api.rate_limit(req("2.2.2.2, 203.0.113.9"))
    assert e.value.status_code == 429
    api.rate_limit(req("1.1.1.1, 198.51.100.7"))  # a different real client has its own budget
    api._hits.clear()


def test_index_explorer_endpoints(client):
    h = client.get("/api/index/hnsw?metric=euclidean").json()
    assert h["nodes_per_layer"][0] == 20 and h["layers"][0]["edges"]
    k = client.get("/api/index/kdtree").json()
    assert k["size"] == 20 and k["nodes"]


def test_benchmarks_endpoint(client):
    j = client.get("/api/benchmarks").json()
    assert "available" in j


def test_rag_flow_with_fake_llm(client):
    assert client.post("/api/documents", json={"title": "HNSW notes", "text": "HNSW builds a layered graph."}).status_code == 201
    a = client.post("/api/ask", json={"question": "how does the hnsw graph work"}).json()
    assert a["grounded"] and a["sources"][0]["title"] == "HNSW notes"


def test_llm_rate_limit(client, monkeypatch):
    monkeypatch.setattr(api, "LLM_RATE", 2)
    codes = [client.post("/api/retrieve", json={"question": "graph"}).status_code for _ in range(3)]
    assert codes == [200, 200, 429]


def test_ollama_down_returns_503(client, monkeypatch):
    dead = Ollama(base_url="http://127.0.0.1:9", timeout_s=1)
    monkeypatch.setattr(api, "llm", dead)
    api._doc_sandboxes.clear()
    r = client.post("/api/documents", json={"title": "t", "text": "some text"})
    assert r.status_code == 503 and r.json()["error"]["code"] == "llm_unavailable"


def test_documents_are_private_per_visitor(client):
    assert client.post("/api/documents", json={"title": "Secret", "text": "HNSW builds a layered graph."}).status_code == 201
    assert "ownai_docs" in client.cookies
    other = TestClient(api.app)  # a second visitor (own cookie jar)
    assert other.get("/api/documents").json() == []
    assert other.post("/api/retrieve", json={"question": "hnsw graph"}).json()["passages"] == []
    assert other.get("/api/status").json()["documents"]["docs"] == 0
    assert [d["title"] for d in client.get("/api/documents").json()] == ["Secret"]
    forged = TestClient(api.app, cookies={"ownai_docs": "not-a-uuid"})
    assert forged.get("/api/documents").json() == []


def test_doc_sandboxes_are_capped(client, monkeypatch):
    monkeypatch.setattr(api, "MAX_DOC_SANDBOXES", 2)
    visitors = [TestClient(api.app) for _ in range(3)]
    for v in visitors:
        v.get("/api/documents")
    assert len(api._doc_sandboxes) == 2


def test_document_size_cap(client, monkeypatch):
    monkeypatch.setattr(api, "MAX_DOC_CHARS", 10)
    r = client.post("/api/documents", json={"title": "t", "text": "x" * 11})
    assert r.status_code == 413 and r.json()["error"]["code"] == "too_large"


def test_global_model_quota(client, monkeypatch):
    monkeypatch.setattr(api, "LLM_GLOBAL_RATE", 2)
    codes = [TestClient(api.app).post("/api/retrieve", json={"question": "graph"}).status_code for _ in range(3)]
    assert codes == [200, 200, 429]


def test_status_reports_provider(client):
    s = client.get("/api/status").json()
    assert s["llm"]["provider"] == "fake" and s["llm"]["available"] and s["documents"]["private"]


def test_ollama_client_errors():
    def handler(request):
        if request.url.path == "/api/embed":
            return httpx.Response(200, json={"embeddings": [[0.1, 0.2], [0.3]]})
        return httpx.Response(404)
    o = Ollama(base_url="http://x")
    o._client = httpx.Client(base_url="http://x", transport=httpx.MockTransport(handler))
    with pytest.raises(OllamaError, match="Inconsistent"):
        o.embed(["a", "b"])
    with pytest.raises(OllamaError, match="not found"):
        o.generate("hi")
    with pytest.raises(ValueError):
        o.embed([" "])


@pytest.mark.skipif(not Ollama().available(), reason="Ollama not running locally")
def test_real_ollama_embedding_dimension():
    """Runs only when a real Ollama with the configured embed model is reachable."""
    v = Ollama().embed(["vector search"])[0]
    assert len(v) == 768


def test_client_ip_behind_render(monkeypatch):
    """Render sends X-Forwarded-For = "<client>, <Cloudflare edge>, <Render internal>"."""
    from starlette.requests import Request
    monkeypatch.setattr(api, "TRUST_PROXY", True)
    monkeypatch.setattr(api, "PROXY_HOPS", 3)

    def req(xff):
        return Request({"type": "http", "headers": [(b"x-forwarded-for", xff.encode())], "client": ("10.28.0.12", 1)})

    assert api.client_ip(req("203.0.113.9, 104.23.1.71, 10.28.0.12")) == "203.0.113.9"
    # a client-supplied prefix can't change the key
    assert api.client_ip(req("6.6.6.6, 203.0.113.9, 104.23.1.71, 10.28.0.12")) == "203.0.113.9"


def test_rate_limit_follows_the_visitor_across_ip_changes(client, monkeypatch):
    monkeypatch.setattr(api, "TRUST_PROXY", True)
    monkeypatch.setattr(api, "LLM_RATE", 2)
    client.get("/api/documents")  # get a sandbox cookie
    codes = [client.post("/api/retrieve", json={"question": "graph"}, headers={"x-forwarded-for": f"198.51.100.{i}"}).status_code
             for i in range(3)]
    assert codes == [200, 200, 429]
