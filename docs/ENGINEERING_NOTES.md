# Engineering notes

Defects found during development, how they were fixed, and the test that guards each one.

| # | Problem | Fix | Verified by |
|---|---|---|---|
| 1 | The KD-tree pruned with `abs(q[ax] − split) < worst` for every metric. That bound is valid for euclidean and manhattan distance only, so cosine searches could miss true neighbours. | Cosine search runs on L2-normalised vectors with euclidean distance, converted back (1 − cos = ‖a − b‖²/2). Median splits on the widest dimension, leaf buckets of 16. | `test_kdtree_is_exact_for_every_metric` |
| 2 | One HNSW graph was built with cosine and searched with whatever metric was requested. | One graph per metric, built lazily and maintained on insert/delete. | `test_store_delete_and_hnsw_per_metric` |
| 3 | HNSW neighbour selection kept "the M closest" candidates. On clustered data the layer-0 graph fragmented: only **73 of 600** nodes were reachable from the entry point and recall@10 stayed at **0.93** for every ef. | The paper's heuristic (Malkov & Yashunin, Alg. 4, with keepPrunedConnections): **600/600** reachable, recall@10 **1.00**. | `test_heuristic_prevents_fragmentation` (`heuristic=False` reproduces the problem) |
| 4 | The RAG prompt allowed falling back to the model's general knowledge, so answers could look document-grounded when they weren't. | Answer only from passages, cite `[n]`, refuse when no passage passes the 0.7 cut-off; uncited answers are flagged. | `test_rag_refuses_without_relevant_passages`, `test_rag_flags_uncited_answers` |
| 5 | A reply of only citations, e.g. `[1] [1]` (seen with `llama3.2:1b`), counted as grounded. | Grounded answers must contain text besides citations; the prompt asks for full sentences. | `test_rag_rejects_citation_only_answers` |
| 6 | Hand-rolled request parsing accepted any input. | Pydantic request models with size and range limits; errors as `{"error": {code, message}}`. | `test_search_validation` |
| 7 | The server bound `0.0.0.0` with `CORS *` and unlimited inserts. | Same-origin by default, demo collection capped (200), model endpoints rate-limited. | `test_insert_delete_and_cap`, `test_llm_rate_limit` |

The 16-dimensional demo encoder is deterministic (no random jitter), so search results are reproducible. Principal component analysis (PCA) for the explorer is computed server-side with NumPy's SVD (singular value decomposition).
