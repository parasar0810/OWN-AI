# C++ → Python migration (November 2026)

The first version of OWN-AI was a single C++17 server (`legacy/cpp/main.cpp`, cpp-httplib) with a vanilla-JS page. In November 2026 the engine, API and RAG pipeline were reimplemented in Python (NumPy, FastAPI, Pydantic) with AI pair-programming assistance. The C++ code is kept unchanged in `legacy/cpp/`, and `git log --follow legacy/cpp/main.cpp` shows its history.

## What was ported as-is
| Behaviour | C++ | Python |
|---|---|---|
| Distance metrics | cosine (1 − cos, 1.0 for zero vectors), euclidean, manhattan | same definitions, plus vectorised versions |
| Brute force | sort all distances | `argpartition` top-k (same results) |
| HNSW parameters | M = 16, M0 = 32, ef_construction = 200, ef_search = 50, mL = 1/ln M, seed 42 | same defaults |
| 16-D demo collection | 20 vectors, 4 topics | identical vectors |
| Keyword demo encoder | JS `textToEmbedding` with random jitter | same rules, deterministic (no jitter) |
| Chunking | 250-word windows, 30-word overlap | same |
| Retrieval | brute force below 10 chunks, HNSW above; cosine-distance cut-off 0.7 | same |
| Embeddings / generation | Ollama `nomic-embed-text` / `llama3.2` | same defaults, configurable |

## What changed, and why
| # | Original behaviour | Problem | New behaviour | Verified by |
|---|---|---|---|---|
| 1 | KD-tree pruned with `abs(q[ax] − split) < worst` for every metric | That bound is only valid for euclidean and manhattan; cosine searches could miss true neighbours | Cosine search runs on L2-normalised vectors with euclidean distance, converted back (1 − cos = ‖a − b‖²/2). Median splits on the widest dimension, leaf buckets of 16 | `test_kdtree_is_exact_for_every_metric` (identical to brute force, all metrics) |
| 2 | One HNSW graph built with cosine, then searched with whatever metric was requested | Graph neighbourhoods built for one metric don't suit another | One graph per metric, built lazily and maintained on insert/delete | `test_store_delete_and_hnsw_per_metric` |
| 3 | HNSW neighbour selection kept "the M closest" candidates | On clustered data the layer-0 graph fragmented: in a test, only **73 of 600** nodes were reachable from the entry point and recall@10 stayed at **0.93** for every ef | The paper's heuristic (Malkov & Yashunin, Alg. 4, with keepPrunedConnections). Same test: **600/600** reachable, recall@10 **1.00** | `test_heuristic_fixes_original_fragmentation`; `heuristic=False` reproduces the original |
| 4 | RAG prompt: "If [the context] doesn't [contain relevant information], just use your own general knowledge" | Answers could be presented as document-grounded when they weren't | Answer only from passages, cite `[n]`, refuse ("documents do not contain this information") when no passage passes the 0.7 cut-off; uncited answers are flagged | `test_rag_refuses_without_relevant_passages`, `test_rag_flags_uncited_answers` |
| 5 | Hand-rolled JSON parsing; any input accepted | Malformed input could crash or be misread | Pydantic request models with size and range limits; errors as `{"error": {code, message}}` | `test_search_validation` |
| 6 | Server bound `0.0.0.0` with `CORS *`, unlimited inserts | Unsafe for a public demo | Same-origin by default, demo collection capped (200), model endpoints rate-limited | `test_insert_delete_and_cap`, `test_llm_rate_limit` |
| 8 | (found after migration, with a real 1B model) | A reply of only citations, e.g. `[1] [1]`, counted as grounded | Grounded answers must contain text besides citations; the prompt asks for full sentences | `test_rag_rejects_citation_only_answers` |
| 7 | Single HTML page | — | React + TypeScript workbench: playground, index explorer (real graph/tree data), RAG assistant, benchmarks, API | browser checks at 1440/375 px |

## What was not carried over
- The C++ `/benchmark` endpoint timed three algorithms on the 20 demo vectors, where every result is noise. It is replaced by `python -m ownai.benchmark` (seeded clustered data, 1k–10k vectors, recall@k).
- The PCA in the old UI was computed in JavaScript; it is now computed server-side with NumPy SVD.

## Résumé alignment
The résumé describes OWN-AI as "Python using FastAPI, NumPy, and Ollama". That is accurate for the code from this migration onwards. The project began in C++, and the honest description is "built in C++, then reimplemented in Python".
