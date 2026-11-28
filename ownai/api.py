"""FastAPI service: vector search playground, index explorer, benchmarks and RAG."""
from __future__ import annotations

import json
import os
import threading
import time
import uuid
from collections import OrderedDict, defaultdict, deque
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import __version__
from .demo import DEMO, DIMS, encode_keywords, pca_2d
from .gemini import Gemini
from .ollama import Ollama, OllamaError
from .rag import DocumentIndex
from .store import VectorStore

ROOT = Path(__file__).resolve().parent.parent
BENCH_FILE = ROOT / "benchmarks" / "results.json"
FRONTEND = ROOT / "frontend" / "dist"
MAX_DEMO_ITEMS = int(os.getenv("OWNAI_MAX_DEMO_ITEMS", "200"))
LLM_RATE = int(os.getenv("OWNAI_LLM_RATE_PER_MIN", "10"))
TRUST_PROXY = os.getenv("OWNAI_TRUST_PROXY", "0") == "1"
# Number of trusted proxies in front of the app. The client IP is the entry they appended,
# counted from the right; left-most entries are client-controlled and can be spoofed.
# On Render: X-Forwarded-For = "client, Cloudflare edge, Render internal", so use 3.
PROXY_HOPS = max(1, int(os.getenv("OWNAI_PROXY_HOPS") or ("3" if os.getenv("RENDER") else "1")))
LLM_GLOBAL_RATE = int(os.getenv("OWNAI_LLM_GLOBAL_PER_MIN", "30"))  # protects a shared API quota
MAX_DOC_CHARS = int(os.getenv("OWNAI_MAX_DOC_CHARS", "200000"))
MAX_DOC_SANDBOXES = int(os.getenv("OWNAI_MAX_DOC_SANDBOXES", "100"))
DOC_SANDBOX_TTL_S = int(os.getenv("OWNAI_DOC_SANDBOX_TTL_MIN", "30")) * 60
DOC_COOKIE = "ownai_docs"
SECURE_COOKIE = os.getenv("OWNAI_SECURE_COOKIE", "0") == "1"

Metric = Literal["cosine", "euclidean", "manhattan"]
Algorithm = Literal["bruteforce", "kdtree", "hnsw"]

app = FastAPI(title="OWN-AI", version=__version__, docs_url="/api/docs", redoc_url=None, openapi_url="/api/openapi.json")


def make_llm():
    """OWNAI_LLM_PROVIDER: "ollama" (default, local models) or "gemini" (hosted, for the public demo)."""
    return Gemini() if os.getenv("OWNAI_LLM_PROVIDER", "ollama").lower() == "gemini" else Ollama()


llm = make_llm()
# Each visitor gets a private document collection (cookie-keyed), so nobody can retrieve text
# another visitor pasted. Least-recently-used first; capped and expired after idle time.
_doc_sandboxes: OrderedDict[str, list] = OrderedDict()  # id -> [DocumentIndex, last_seen]
_doc_lock = threading.Lock()
_global_hits: deque = deque()
_demo_lock = threading.Lock()
_hits: dict[str, deque] = defaultdict(deque)


def build_demo() -> VectorStore:
    s = VectorStore(DIMS)
    for text, cat, vec in DEMO:
        s.add(vec, text, {"category": cat, "builtin": True})
    return s


demo = build_demo()


def err(status: int, code: str, message: str):
    raise HTTPException(status, {"code": code, "message": message})


@app.exception_handler(HTTPException)
async def _http(_: Request, exc: HTTPException):
    d = exc.detail if isinstance(exc.detail, dict) else {"code": "http_error", "message": str(exc.detail)}
    return JSONResponse(status_code=exc.status_code, content={"error": d})


@app.exception_handler(ValueError)
async def _value(_: Request, exc: ValueError):
    return JSONResponse(status_code=422, content={"error": {"code": "invalid_input", "message": str(exc)}})


@app.middleware("http")
async def headers(request: Request, call_next):
    r = await call_next(request)
    r.headers.setdefault("X-Content-Type-Options", "nosniff")
    r.headers.setdefault("X-Frame-Options", "DENY")
    return r


def client_ip(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for") if TRUST_PROXY else None
    hops = [h.strip() for h in fwd.split(",") if h.strip()] if fwd else []
    return hops[-min(PROXY_HOPS, len(hops))] if hops else (request.client.host if request.client else "?")


def rate_limit(request: Request) -> None:
    """Per-visitor limit, keyed by client IP and (if present) the visitor's sandbox cookie, so
    a client whose public IP changes between requests is still limited."""
    keys = [f"ip:{client_ip(request)}"]
    if request.cookies.get(DOC_COOKIE):
        keys.append(f"sb:{request.cookies[DOC_COOKIE][:64]}")
    now = time.monotonic()
    for key in keys:
        q = _hits[key]
        while q and now - q[0] > 60:
            q.popleft()
        if len(q) >= LLM_RATE:
            err(429, "rate_limited", f"Limit is {LLM_RATE} model requests per minute.")
    for key in keys:
        _hits[key].append(now)


# ------------------------------------------------------------------ models
class SearchIn(BaseModel):
    query: str | None = Field(None, max_length=500)
    vector: list[float] | None = Field(None, min_length=DIMS, max_length=DIMS)
    k: int = Field(5, ge=1, le=20)
    metric: Metric = "cosine"
    algorithm: Algorithm = "hnsw"
    ef: int = Field(50, ge=1, le=500)


class ItemIn(BaseModel):
    text: str = Field(..., min_length=1, max_length=200)
    category: str = Field("custom", max_length=20)
    vector: list[float] | None = Field(None, min_length=DIMS, max_length=DIMS)


class DocIn(BaseModel):
    title: str = Field(..., min_length=1, max_length=120)
    text: str = Field(..., min_length=1, max_length=200_000)


class AskIn(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)
    k: int = Field(3, ge=1, le=8)


def query_vector(body: SearchIn) -> tuple[np.ndarray, dict | None]:
    if body.vector is not None:
        return np.asarray(body.vector, dtype=np.float64), None
    if body.query and body.query.strip():
        v, scores = encode_keywords(body.query)
        return v, scores
    err(422, "invalid_input", "Provide either a text query or a 16-dimensional vector.")


def item_json(it, dist: float | None = None) -> dict:
    d = {"id": it.id, "text": it.text, "category": it.meta.get("category"), "builtin": it.meta.get("builtin", False),
         "vector": [round(float(x), 4) for x in it.vector]}
    if dist is not None:
        d["distance"] = round(float(dist), 6)
    return d


# ------------------------------------------------------------------ demo vector store
@app.get("/api/health")
def health():
    return {"status": "ok", "version": __version__}


def visitor_docs(request: Request, response: Response) -> DocumentIndex:
    sid = request.cookies.get(DOC_COOKIE, "")
    try:
        sid = str(uuid.UUID(sid, version=4))
    except ValueError:
        sid = str(uuid.uuid4())
    now = time.monotonic()
    with _doc_lock:
        for old, (_, seen) in list(_doc_sandboxes.items()):
            if now - seen > DOC_SANDBOX_TTL_S:
                del _doc_sandboxes[old]
        entry = _doc_sandboxes.pop(sid, None)
        if entry is None:
            while len(_doc_sandboxes) >= MAX_DOC_SANDBOXES:
                _doc_sandboxes.popitem(last=False)
            entry = [DocumentIndex(llm), now]
        entry[1] = now
        _doc_sandboxes[sid] = entry
    response.set_cookie(DOC_COOKIE, sid, max_age=DOC_SANDBOX_TTL_S, httponly=True, samesite="lax", secure=SECURE_COOKIE)
    return entry[0]


@app.get("/api/status")
def status(request: Request, response: Response):
    up = llm.available()
    docs = visitor_docs(request, response)
    info = {"provider": llm.provider, "available": up, "embed_model": llm.embed_model, "gen_model": llm.gen_model,
            "max_doc_chars": MAX_DOC_CHARS}
    if llm.provider == "ollama":
        info |= {"url_configured": bool(os.getenv("OLLAMA_URL")), "installed_models": llm.models() if up else []}
    return {"llm": info,
            "demo": {"items": len(demo), "dims": DIMS, "max_items": MAX_DEMO_ITEMS},
            "documents": {"docs": len(docs.docs), "chunks": len(docs.store), "dims": docs.store.dims, "private": True}}


@app.get("/api/items")
def items():
    its = demo.items()
    xy = pca_2d(np.vstack([i.vector for i in its])) if its else np.zeros((0, 2))
    return [item_json(it) | {"xy": [round(float(a), 4), round(float(b), 4)]} for it, (a, b) in zip(its, xy)]


@app.post("/api/items", status_code=201)
def add_item(body: ItemIn):
    with _demo_lock:
        if len(demo) >= MAX_DEMO_ITEMS:
            err(409, "limit_reached", f"The demo collection is capped at {MAX_DEMO_ITEMS} items. Reset it to continue.")
        vec = body.vector if body.vector is not None else encode_keywords(body.text)[0]
        return {"id": demo.add(vec, body.text, {"category": body.category, "builtin": False})}


@app.delete("/api/items/{item_id}")
def delete_item(item_id: int):
    it = demo.get(item_id)
    if it is not None and it.meta.get("builtin"):
        err(403, "builtin_item", "Built-in demo items can't be deleted; add your own items to experiment.")
    if not demo.remove(item_id):
        err(404, "not_found", "No such item.")
    return {"deleted": item_id}


@app.post("/api/demo/reset")
def reset_demo():
    global demo
    with _demo_lock:
        demo = build_demo()
    return {"items": len(demo)}


@app.post("/api/search")
def search(body: SearchIn):
    q, scores = query_vector(body)
    hits, ms = demo.search(q, body.k, body.metric, body.algorithm, body.ef)
    return {"results": [item_json(it, d) for d, it in hits], "latency_ms": round(ms, 4), "algorithm": body.algorithm,
            "metric": body.metric, "query_vector": [round(float(x), 4) for x in q], "keyword_scores": scores,
            "encoder": "keyword demo encoder (not a learned embedding)" if body.vector is None else "raw vector"}


@app.post("/api/compare")
def compare(body: SearchIn):
    q, _ = query_vector(body)
    return {"metric": body.metric, "k": body.k, "items": len(demo), "results": demo.compare(q, body.k, body.metric, body.ef)}


@app.get("/api/index/hnsw")
def hnsw_info(metric: Metric = "cosine"):
    g = demo.hnsw(metric)
    return {"metric": metric, **g.layer_stats(), **g.graph()}


@app.get("/api/index/kdtree")
def kdtree_info():
    demo._ensure()
    return demo._kd.structure()


@app.get("/api/benchmarks")
def benchmarks():
    if not BENCH_FILE.is_file():
        return {"available": False, "message": "No benchmark has been run. Use: python -m ownai.benchmark"}
    return {"available": True, **json.loads(BENCH_FILE.read_text(encoding="utf-8"))}


# ------------------------------------------------------------------ documents + RAG
def llm_call(fn, *a):
    now = time.monotonic()
    with _doc_lock:
        while _global_hits and now - _global_hits[0] > 60:
            _global_hits.popleft()
        if len(_global_hits) >= LLM_GLOBAL_RATE:
            err(429, "rate_limited", "The demo's shared model quota is busy; try again in a minute.")
        _global_hits.append(now)
    try:
        return fn(*a)
    except OllamaError as exc:
        err(503, "llm_unavailable", str(exc))


@app.get("/api/documents")
def list_docs(request: Request, response: Response):
    docs = visitor_docs(request, response)
    return [{k: v for k, v in d.items() if k != "chunk_ids"} for d in docs.docs.values()]


@app.post("/api/documents", status_code=201)
def add_doc(body: DocIn, request: Request, response: Response):
    rate_limit(request)
    docs = visitor_docs(request, response)
    if len(body.text) > MAX_DOC_CHARS:
        err(413, "too_large", f"Documents are limited to {MAX_DOC_CHARS:,} characters here.")
    if len(docs.docs) >= 50:
        err(409, "limit_reached", "The document collection is capped at 50 documents.")
    return {k: v for k, v in llm_call(docs.add_document, body.title, body.text).items() if k != "chunk_ids"}


@app.delete("/api/documents/{doc_id}")
def delete_doc(doc_id: int, request: Request, response: Response):
    if not visitor_docs(request, response).remove_document(doc_id):
        err(404, "not_found", "No such document.")
    return {"deleted": doc_id}


@app.post("/api/retrieve")
def retrieve(body: AskIn, request: Request, response: Response):
    rate_limit(request)
    passages, ms = llm_call(visitor_docs(request, response).retrieve, body.question, body.k)
    return {"passages": passages, "latency_ms": round(ms, 3)}


@app.post("/api/ask")
def ask(body: AskIn, request: Request, response: Response):
    rate_limit(request)
    a = llm_call(visitor_docs(request, response).ask, body.question, body.k)
    return {"answer": a.answer, "grounded": a.grounded, "sources": a.sources, "model": a.model,
            "embed_model": llm.embed_model, "provider": llm.provider, "message": a.message}


# ------------------------------------------------------------------ web app
if FRONTEND.is_dir():
    app.mount("/assets", StaticFiles(directory=FRONTEND / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        if path.startswith("api/"):
            err(404, "not_found", "Unknown endpoint.")
        f = (FRONTEND / path).resolve()
        if path and FRONTEND.resolve() in f.parents and f.is_file():
            return FileResponse(f)
        return FileResponse(FRONTEND / "index.html")
