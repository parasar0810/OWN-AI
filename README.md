# OWN-AI — a vector database from first principles

Brute-force, KD-tree and HNSW nearest-neighbour search written from scratch in Python and NumPy (no FAISS, no hnswlib), with cosine, euclidean and manhattan distance, a reproducible recall/latency benchmark, a FastAPI service, a React index explorer and a RAG pipeline on local Ollama models.

**Live demo:** https://own-ai-jka3.onrender.com (free hosting; the first request after idle can take up to a minute). Search, the index explorer, benchmarks and the RAG assistant are all live. Online, RAG uses Google Gemini; locally it uses Ollama.

> Built with AI pair-programming assistance. Defects found during development, and the tests that guard them, are listed in [`docs/ENGINEERING_NOTES.md`](docs/ENGINEERING_NOTES.md).

![Index explorer](docs/screenshots/explorer.png)

## What's inside

| Index | Kind | How it works |
|---|---|---|
| Brute force | exact | one vectorised distance call over all vectors, `argpartition` for the top k |
| KD-tree | exact | median split on the widest dimension, leaves of 16, branch-and-bound pruning; cosine runs on L2-normalised vectors because the plane bound isn't valid for cosine directly |
| HNSW | approximate | M = 16 (32 on layer 0), ef_construction = 200, ef = 50, mL = 1/ln M, seed 42; the paper's neighbour-selection heuristic; one graph per metric |

- `ownai/indexes.py`: all three indexes; `ownai/distances.py`: metrics
- `ownai/store.py`: collections and documents; `ownai/rag.py` and `ownai/ollama.py`: RAG
- `ownai/api.py`: FastAPI service, which also serves the built React workbench
- `ownai/benchmark.py`: the benchmark
- `frontend/`: React + TypeScript + Vite workbench (playground, index explorer, RAG assistant, benchmarks, API reference)

## The HNSW fix

Linking each new node to its M closest candidates fragments the graph on clustered data: in a 600-vector test, only **73 of 600** nodes were reachable from the entry point and recall@10 stayed at **0.93** for every `ef`. The neighbour-selection heuristic from Malkov & Yashunin (Algorithm 4, with keepPrunedConnections) keeps the long links between clusters: on the same data **600/600** nodes are reachable and recall@10 is **1.00**. `HNSW(..., heuristic=False)` reproduces the problem, and `tests/test_indexes.py::test_heuristic_prevents_fragmentation` checks both.

## Benchmarks

<!-- BENCH:START -->
Seeded Gaussian clusters (32 centres, sigma 0.35). Recall@k is measured against exact brute-force results. Latency is wall-clock per query, single-threaded Python + NumPy; KD-tree build time includes its lazy first build.

Seed 7, euclidean distance, k = 10, ef = 50, HNSW M = 16, ef_construction = 200. Python 3.12.4, NumPy 2.5.5, Windows-11-10.0.26300-SP0, Intel64 Family 6 Model 154 Stepping 4, GenuineIntel; generated 2026-11-25.

| N × dims | Index | Build | Median query | p95 query | Recall@10 |
|---|---|---|---|---|---|
| 1,000 × 16 | Brute force | < 1 ms | 0.067 ms | 0.162 ms | 1.000 |
| 1,000 × 16 | KD-tree | 2 ms | 0.414 ms | 0.639 ms | 1.000 |
| 1,000 × 16 | HNSW | 31.7 s | 2.430 ms | 6.105 ms | 1.000 |
| 5,000 × 16 | Brute force | 2 ms | 1.293 ms | 1.982 ms | 1.000 |
| 5,000 × 16 | KD-tree | 33 ms | 4.065 ms | 8.437 ms | 1.000 |
| 5,000 × 16 | HNSW | 187.9 s | 1.393 ms | 2.346 ms | 1.000 |
| 10,000 × 16 | Brute force | 4 ms | 1.945 ms | 2.785 ms | 1.000 |
| 10,000 × 16 | KD-tree | 62 ms | 5.721 ms | 13.103 ms | 1.000 |
| 10,000 × 16 | HNSW | 436.4 s | 0.843 ms | 2.571 ms | 1.000 |
| 2,000 × 128 | Brute force | < 1 ms | 1.729 ms | 3.830 ms | 1.000 |
| 2,000 × 128 | KD-tree | 16 ms | 1.673 ms | 4.369 ms | 1.000 |
| 2,000 × 128 | HNSW | 96.9 s | 1.272 ms | 1.986 ms | 1.000 |
| 5,000 × 128 | Brute force | 2 ms | 5.565 ms | 7.877 ms | 1.000 |
| 5,000 × 128 | KD-tree | 108 ms | 13.421 ms | 19.572 ms | 1.000 |
| 5,000 × 128 | HNSW | 179.3 s | 0.865 ms | 4.611 ms | 1.000 |
| 2,000 × 768 | Brute force | < 1 ms | 8.669 ms | 15.803 ms | 1.000 |
| 2,000 × 768 | KD-tree | 183 ms | 4.277 ms | 11.090 ms | 1.000 |
| 2,000 × 768 | HNSW | 49.8 s | 0.620 ms | 0.876 ms | 1.000 |
<!-- BENCH:END -->

Reproduce with `python -m ownai.benchmark` (full grid, about 20 minutes on this laptop, mostly HNSW builds) or `python -m ownai.benchmark --quick`. Raw output: [`benchmarks/results.json`](benchmarks/results.json).

**Reading the numbers.**
- At 1,000 × 16, brute force is fastest (0.067 ms): one vectorised NumPy call beats any Python-level graph or tree walk. At 5,000 × 16 it is still level with HNSW.
- As N or dimensionality grows, brute force grows with N·d (8.7 ms at 2,000 × 768) while HNSW stays between 0.6 and 1.4 ms: 2.3× faster at 10,000 × 16, 6.4× at 5,000 × 128 and 14× at 2,000 × 768.
- HNSW pays for that at build time: 25–45 ms per insert in pure Python (436 s for 10,000 vectors). hnswlib, written in C++, is orders of magnitude faster.
- The KD-tree is exact but slower than brute force in most cells here, because of Python recursion overhead. On this clustered data it beats brute force at 2,000 × 768; on real embeddings that advantage shouldn't be expected.
- Recall@10 is 1.000 everywhere. Well-separated synthetic clusters with ef = 50 are an easy case, so this is not a claim about recall on real embeddings.

## RAG

- Documents are split into 250-word chunks with a 30-word overlap and embedded with Ollama (`nomic-embed-text` by default).
- Retrieval uses brute force below 10 chunks and HNSW above that, keeping only passages within a cosine distance of 0.7.
- The model (`llama3.2` by default) must answer only from the passages and cite them as `[n]`. With no relevant passage it refuses, and an uncited answer is flagged.

**Verified with real models (2026-11-26, Ollama 0.40.18, CPU only):** `nomic-embed-text` returns 768-dimensional unit vectors, and `llama3.2` (3B) answered questions over the sample notes with a correct citation in 2–3 s per answer once loaded (19 s for the first, cold call). An off-topic question was refused. `tests/test_ollama_integration.py` runs this end to end when Ollama is available; CI has no Ollama, so it is skipped there.

![RAG answer with citation from a real local model](docs/screenshots/rag-live.png)

Testing with `llama3.2:1b` found that a citation-only reply (`[1] [1]`) was being accepted as grounded; such replies are now rejected (`test_rag_rejects_citation_only_answers`). The 1B model also sometimes added claims the passage did not support. Citation checks confirm *which* passage is referenced, not that the sentence follows from it, so a 3B or larger model is recommended.

### Hosted provider for the public demo
The free hosting instance can't run a local model, so the public demo sets `OWNAI_LLM_PROVIDER=gemini`: `gemini-embedding-001`, trimmed to 768 dimensions, and `gemini-3.5-flash-lite` (free tier). Retrieval still uses this project's own HNSW, and the same citation check and refusal rules apply. Verified 2026-11-28: a cited, grounded answer, and an off-topic question refused (`tests/test_gemini.py`, which runs when `GEMINI_API_KEY` is set).

Public-demo safeguards:
- Each visitor's documents are private (HttpOnly cookie sandbox, cleared after 30 minutes idle, at most 100 sandboxes).
- Model calls are limited per visitor (`OWNAI_LLM_RATE_PER_MIN`) and in total (`OWNAI_LLM_GLOBAL_PER_MIN`), and documents are capped at `OWNAI_MAX_DOC_CHARS`.
- The API key stays on the server, sent only in a request header.
- The page warns visitors that on Gemini's free tier Google may use submitted content, so they shouldn't paste anything sensitive.

![RAG answer from the public demo's Gemini provider](docs/screenshots/rag-gemini.png)

## Run it

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cd frontend && npm ci && npm run build && cd ..
uvicorn ownai.api:app --port 8000                 # http://localhost:8000
```

Or with Docker:

```bash
docker build -t own-ai .
docker run -p 8000:8000 own-ai
```

To enable the RAG assistant, run Ollama separately (`ollama pull nomic-embed-text && ollama pull llama3.2`) and set `OLLAMA_URL`.

| Variable | Default | Purpose |
|---|---|---|
| `OLLAMA_URL` | `http://127.0.0.1:11434` | Ollama server |
| `OWNAI_EMBED_MODEL` / `OWNAI_GEN_MODEL` | `nomic-embed-text` / `llama3.2` | models |
| `OWNAI_MAX_DEMO_ITEMS` | `200` | cap on the public demo collection |
| `OWNAI_LLM_RATE_PER_MIN` | `10` | per-client limit on model calls |
| `OWNAI_LLM_PROVIDER` | `ollama` | `gemini` uses `GEMINI_API_KEY` (or `GEMINI_API_KEY_FILE`) |
| `OWNAI_LLM_GLOBAL_PER_MIN` / `OWNAI_MAX_DOC_CHARS` | `30` / `200000` | shared model-call cap and document size cap |
| `OWNAI_TRUST_PROXY` | `0` | read the client IP from `X-Forwarded-For` (only behind a trusted proxy) |

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health`, `/api/status` | liveness; index and Ollama status |
| GET / POST / DELETE | `/api/items`, `/api/items/{id}` | demo collection |
| POST | `/api/demo/reset` | restore the 20-vector demo set |
| POST | `/api/search`, `/api/compare` | k-NN with one index, or all three side by side |
| GET | `/api/index/hnsw`, `/api/index/kdtree` | live structure for the explorer |
| GET | `/api/benchmarks` | contents of `benchmarks/results.json` |
| GET / POST / DELETE | `/api/documents`, `/api/documents/{id}` | RAG documents |
| POST | `/api/retrieve`, `/api/ask` | retrieval only; retrieval + generation |

Interactive docs: `/docs`.

## Tests

```bash
pytest          # 78 tests; the real-Ollama and real-Gemini tests skip unless those are available
ruff check .
```

The tests check that the KD-tree and HNSW results match brute force for every metric, the HNSW regression, per-metric graphs, insert/delete, RAG refusal and citation checks, API validation, the demo cap and rate limiting. CI runs ruff, pytest, a quick benchmark and the frontend build.

## Limits

- In-memory, single process: there is no persistence.
- HNSW deletes unlink the node without repairing the graph; after many deletes, rebuild.
- The 16-D demo collection uses a hand-built keyword encoder for visualisation. It is not semantic.
- The public demo's vector collection is shared, so built-in items can't be deleted. RAG documents are private per visitor and live in memory, so a restart clears them.

## Author

Priyanshu Parasar · [GitHub](https://github.com/parasar0810) · [Portfolio](https://priyanshu-portfolio-beryl-theta.vercel.app)
