import { useCallback, useEffect, useState } from "react";
import { api, type AskRes, type Doc, type Status } from "../api";
import { Btn, Card, Err, Pill } from "../ui";

// A short sample written for this demo (not third-party content), so visitors can try RAG without pasting text.
const SAMPLE = {
  title: "Notes on approximate nearest-neighbour search",
  text: `Exact nearest-neighbour search compares a query with every stored vector, which costs time proportional to the number of vectors times their dimension. KD-trees speed this up in low dimensions by splitting space along one coordinate at a time and skipping regions that cannot contain a closer point. In high dimensions almost every region must be visited, so a KD-tree degrades towards a full scan.

HNSW, short for Hierarchical Navigable Small World, builds a multi-layer proximity graph. Upper layers are sparse and act like express lanes; the bottom layer contains every vector. A search starts at a single entry point on the top layer, moves greedily towards the query, drops one layer, and finally runs a beam search whose width is controlled by the ef parameter. Larger ef values raise recall at the cost of latency.

Recall at k measures how many of the true k nearest neighbours an approximate index returns. It is the standard way to compare an approximate method such as HNSW against exact brute-force search.`,
};

export function Rag() {
  const [status, setStatus] = useState<Status | null>(null);
  const [docs, setDocs] = useState<Doc[]>([]);
  const [title, setTitle] = useState("");
  const [text, setText] = useState("");
  const [question, setQuestion] = useState("How does HNSW trade recall for latency?");
  const [ans, setAns] = useState<AskRes | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState<"" | "ingest" | "ask">("");

  const refresh = useCallback(() => {
    api.status().then(setStatus).catch((e) => setError(e.message));
    api.docs().then(setDocs).catch(() => setDocs([]));
  }, []);
  useEffect(() => { refresh(); }, [refresh]);

  const ingest = async (t = title, x = text) => {
    setBusy("ingest"); setError(null);
    try { await api.addDoc(t, x); setTitle(""); setText(""); refresh(); } catch (e) { setError((e as Error).message); } finally { setBusy(""); }
  };
  const ask = async () => {
    setBusy("ask"); setError(null); setAns(null);
    try { setAns(await api.ask(question, 3)); } catch (e) { setError((e as Error).message); } finally { setBusy(""); }
  };

  const up = status?.llm.available;
  const providerName = status?.llm.provider === "gemini" ? "Google Gemini" : "Ollama";
  return (
    <div className="space-y-5">
      <header className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <p className="font-mono text-xs uppercase tracking-[0.14em] text-blue">RAG assistant</p>
          <h1 className="mt-1 text-2xl font-semibold tracking-tight">Ask questions about your own documents</h1>
          <p className="mt-1 max-w-3xl text-sm text-muted">Documents are split into 250-word chunks (30-word overlap), embedded{status ? ` with ${providerName}` : ""}, indexed with this project's own HNSW and retrieved by cosine distance. The model must cite passages; if nothing relevant is retrieved, no answer is generated. Your documents are private to your browser session and cleared after 30 minutes idle.</p>
        </div>
        {status && <Pill tone={up ? "ok" : "warn"}>{up ? `${providerName} · ${status.llm.embed_model} / ${status.llm.gen_model}` : `${providerName} not connected`}</Pill>}
      </header>

      {status && up && status.llm.provider === "gemini" && (
        <div role="note" className="rounded-md border border-line bg-subtle px-4 py-3 text-sm text-ink-2">
          This public demo uses Google’s hosted Gemini API (free tier) because it has no machine large enough for a local model. Don’t paste anything sensitive: on the free tier Google may use submitted content to improve its products. Running locally, OWN-AI uses Ollama instead. Requests are rate-limited and documents are capped at {status.llm.max_doc_chars.toLocaleString()} characters.
        </div>
      )}
      {status && !up && status.llm.provider === "ollama" && (
        <div role="note" className="rounded-md border border-amber-300 bg-amber-50 px-4 py-3 text-sm text-amber-900">
          <p className="font-medium">Live RAG needs a local Ollama server, which this deployment does not run.</p>
          <p className="mt-1">Run it yourself: <code className="font-mono">ollama pull {status.llm.embed_model} && ollama pull {status.llm.gen_model}</code>, then start OWN-AI with <code className="font-mono">OLLAMA_URL=http://127.0.0.1:11434</code>. The vector search playground, index explorer and benchmarks work without it.</p>
        </div>
      )}
      {status && !up && status.llm.provider === "gemini" && <Err>The hosted model is unavailable right now (missing key or quota reached). Vector search, the index explorer and benchmarks still work.</Err>}
      {error && <Err>{error}</Err>}

      <div className="grid gap-5 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.2fr)]">
        <Card title="Documents" sub={status ? `${status.documents.docs} documents · ${status.documents.chunks} chunks${status.documents.dims ? ` · ${status.documents.dims}-D embeddings` : ""}` : ""}>
          <form onSubmit={(e) => { e.preventDefault(); void ingest(); }} className="space-y-2">
            <label className="block text-xs text-muted" htmlFor="t">Title</label>
            <input id="t" value={title} onChange={(e) => setTitle(e.target.value)} maxLength={120} className="w-full rounded-md border border-line-strong px-3 py-2 text-sm" />
            <label className="block text-xs text-muted" htmlFor="x">Text</label>
            <textarea id="x" value={text} onChange={(e) => setText(e.target.value)} rows={6} maxLength={200000} className="w-full rounded-md border border-line-strong px-3 py-2 text-sm" />
            <div className="flex flex-wrap gap-2">
              <Btn primary type="submit" disabled={!up || busy !== "" || !title.trim() || !text.trim()}>{busy === "ingest" ? "Embedding…" : "Embed & add"}</Btn>
              <Btn disabled={!up || busy !== ""} onClick={() => void ingest(SAMPLE.title, SAMPLE.text)}>Add sample notes</Btn>
            </div>
          </form>
          <ul className="mt-4 divide-y divide-line">
            {docs.map((d) => (
              <li key={d.id} className="flex items-start justify-between gap-3 py-2 text-sm">
                <span><span className="font-medium">{d.title}</span><span className="block text-xs text-muted">{d.words} words · {d.chunks} chunk{d.chunks > 1 ? "s" : ""}</span></span>
                <button type="button" className="text-xs text-muted hover:text-red-700" onClick={async () => { await api.deleteDoc(d.id); refresh(); }}>Remove</button>
              </li>
            ))}
            {!docs.length && <li className="py-2 text-sm text-muted">No documents yet.</li>}
          </ul>
        </Card>

        <Card title="Ask">
          <form onSubmit={(e) => { e.preventDefault(); void ask(); }} className="flex flex-wrap gap-2">
            <label className="sr-only" htmlFor="qq">Question</label>
            <input id="qq" value={question} onChange={(e) => setQuestion(e.target.value)} maxLength={1000} className="min-w-0 flex-1 rounded-md border border-line-strong px-3 py-2 text-sm" />
            <Btn primary type="submit" disabled={!up || busy !== "" || !docs.length || !question.trim()}>{busy === "ask" ? "Thinking…" : "Ask"}</Btn>
          </form>
          {busy === "ask" && <p role="status" className="mt-3 text-sm text-muted">Embedding the question, retrieving passages and generating… local models can take 10–30 s.</p>}
          {ans && (
            <div className="mt-4 space-y-3">
              <div className="flex flex-wrap gap-2">
                <Pill tone={ans.grounded ? "ok" : "warn"}>{ans.grounded ? "grounded · cites sources" : "not grounded"}</Pill>
                {ans.model && <Pill>{ans.model}</Pill>}
                <Pill>{ans.embed_model}</Pill>
              </div>
              {ans.answer ? <p className="whitespace-pre-wrap rounded-md bg-subtle p-3 text-sm leading-relaxed">{ans.answer}</p> : null}
              {ans.message && <p className="text-sm text-amber-800">{ans.message}</p>}
              <h3 className="pt-1 text-xs font-medium uppercase tracking-[0.12em] text-muted">Retrieved passages</h3>
              <ol className="space-y-2">
                {ans.sources.map((s) => (
                  <li key={s.id} className="rounded-md border border-line p-3 text-sm">
                    <p className="flex flex-wrap items-center gap-2 text-xs text-muted">
                      {s.n && <span className="font-mono text-ink">[{s.n}]</span>}
                      <span>{s.title} · part {s.chunk}/{s.of}</span>
                      <span className="font-mono">distance {s.distance.toFixed(3)}</span>
                      {s.cited && <Pill tone="blue">cited</Pill>}
                      {!s.relevant && <Pill tone="warn">below relevance cut-off</Pill>}
                    </p>
                    <p className="mt-1.5 line-clamp-4 text-ink-2">{s.text}</p>
                  </li>
                ))}
              </ol>
            </div>
          )}
        </Card>
      </div>
    </div>
  );
}
