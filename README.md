# RAG Application

A Retrieval-Augmented Generation service: upload a PDF, ask questions about it,
get answers grounded in the document's actual content.

**Stack:** FastAPI · Google Gemini (embeddings + generation) · PostgreSQL + pgvector

---

## How it works right now

```
PDF file
   │  PyMuPDF (fitz)
   ▼
Page text
   │  fixed-size chunking, with overlap
   ▼
Text chunks
   │  Gemini embedding (gemini-embedding-001, 768-dim)
   ▼
Chunks + vectors
   │  stored in Postgres (pgvector)
   ▼
                              User query
                                  │  Gemini embedding
                                  ▼
                           Query vector
                                  │  cosine similarity search (top-k)
                                  ▼
                         Top-k relevant chunks
                                  │  stuffed into prompt
                                  ▼
                         Gemini generates answer
```

Two endpoints do the work:

- `POST /api/ingest` — load a PDF, chunk it, embed every chunk, store it
- `POST /api/query` — embed the question, retrieve the closest chunks, ask
  Gemini to answer using only those chunks

This is **Naive RAG** — the simplest working version of the pattern. See
below for what that means and how it compares to more advanced designs.

---

## Types of RAG

RAG designs sit on a spectrum from "embed and retrieve" to "an agent that
plans its own retrieval." Roughly, from simplest to most capable:

### 1. Naive RAG
Embed chunks once, retrieve the top-k most similar chunks for any query,
stuff them into a prompt, generate. One pass, no feedback loop, no query
massaging.

- **Pros:** simple, fast, cheap, easy to debug.
- **Cons:** brittle to vocabulary mismatch between query and documents, no
  way to recover from a bad retrieval, chunk boundaries can cut facts in half.
- **This repo implements this.**

### 2. Advanced RAG
Naive RAG plus pre- and post-retrieval improvements:

- **Query rewriting / expansion** — reformulate the user's query (e.g. make
  it more specific, generate multiple phrasings) before embedding it.
- **Hybrid search** — combine dense vector similarity with sparse keyword
  search (BM25/full-text), since embeddings miss exact terms (IDs, names,
  acronyms) that keyword search catches.
- **Re-ranking** — retrieve a wider candidate set (e.g. top-20), then run a
  cross-encoder re-ranker to reorder by true relevance before picking the
  final top-k. Cross-encoders score (query, chunk) pairs jointly, which is
  slower but much more accurate than vector distance alone.
- **Metadata filtering** — filter candidates by document, date, section,
  etc. before or after the vector search.

### 3. Modular RAG
The pipeline is decomposed into independent, swappable stages — retriever,
re-ranker, generator, each with its own interface — often with a **router**
that picks a different retrieval strategy depending on the query type (e.g.
a factual lookup vs. a summarization request go through different paths).

### 4. Agentic RAG
An LLM-driven agent decides *whether* to retrieve at all, *what* to search
for, and can loop: retrieve, judge if the result is sufficient, retrieve
again with a refined query, or call a different tool entirely (web search,
a calculator, a second database). The generation step can also self-critique
its draft answer against the retrieved sources before returning it.

### 5. Graph RAG
Instead of (or alongside) flat text chunks, retrieval runs over a knowledge
graph of entities and relationships. Better for multi-hop questions
("who manages the manager of X?") that a single similarity search can't
answer, because the answer isn't co-located with the question in any one
chunk.

### 6. Corrective RAG (CRAG)
After retrieval, a grading step scores each chunk for actual relevance to
the query. If the retrieved set is weak, the system falls back to a broader
search (e.g. the public web) instead of generating from poor context.

---

## Strategy: how to build a RAG system, step by step

A practical build order — each step is a separate, testable unit before you
wire them together:

### Step 1 — Ingestion: get text out of your source
Pick a loader for your source format (PDF, HTML, docx, …). Decide what
counts as a "page" or "section" — this becomes your unit of chunking later.
Test: can you extract clean, readable text from a real sample file?

### Step 2 — Chunking: split text into retrievable units
Chunk size is a tradeoff: too small loses context, too large dilutes
relevance and wastes prompt tokens. Use overlap (e.g. 10-20% of chunk size)
so a fact split across a chunk boundary still appears whole in at least one
chunk. Test: do chunk boundaries keep related sentences together for your
actual documents?

### Step 3 — Embedding: turn chunks into vectors
Pick one embedding model and stick with the same model for both documents
and queries — vectors from different models aren't comparable. Know your
model's output dimension; it has to match your vector store's schema
exactly. Test: does a short, obviously-relevant query produce a vector
closer (by cosine similarity) to the right chunk than to an unrelated one?

### Step 4 — Storage: index the vectors for search
A vector database or a vector extension on your existing database
(pgvector, for example) needs: the vector itself, the source text it
came from, and enough metadata to trace it back (document, page, chunk
index). Test: can you insert and then query a vector of the exact
dimension your embedding model produces?

### Step 5 — Retrieval: find the relevant chunks for a query
Embed the incoming query with the *same* embedding model used for
ingestion. Run a similarity search (cosine distance is standard) and take
the top-k. Decide k based on your generation model's context window and
how much redundancy your documents have. Test: for a question with a known
answer in your corpus, does the top-k actually contain the chunk with that
answer?

### Step 6 — Generation: answer using only what was retrieved
Build a prompt that puts the retrieved chunks as context and instructs the
model to answer *from that context only*, with an explicit instruction to
say "I don't know" rather than invent an answer when the context doesn't
contain it. Test: ask a question with no answer in your corpus — does the
model refuse instead of hallucinating?

### Step 7 (optional) — Tighten it up
Once the naive pipeline works end-to-end, measure where it actually fails
(wrong chunks retrieved? right chunks but bad answer? queries phrased
differently than your documents?) and pick the matching upgrade from
"Types of RAG" above — re-ranking for retrieval precision, query rewriting
for vocabulary mismatch, hybrid search for exact-term misses, an agentic
loop for multi-step questions. Don't add these speculatively; add the one
that matches the failure you actually observed.

---

## Project structure

```
app/
├── main.py                   FastAPI app, router mount, startup table creation
├── api/
│   └── routes.py             /api/ingest, /api/query, /api/health
├── services/
│   ├── document_loader.py    PDF → page text (PyMuPDF)
│   ├── chunking.py           page text → overlapping chunks
│   ├── embeddings.py         text → vector (Gemini)
│   ├── ingestion.py          wires loader → chunker → embedder → DB
│   ├── retrieval.py          query → top-k relevant chunks (pgvector)
│   └── generation.py         query + chunks → answer (Gemini)
└── db/
    ├── database.py           SQLAlchemy engine/session
    └── models.py              Document, DocumentChunk tables
```

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # fill in GEMINI_API_KEY and DATABASE_URL
```

Requires a Postgres instance with the `vector` extension available
(the app creates the extension and tables automatically on startup).

## Running

```bash
uvicorn app.main:app --reload
```

```bash
curl -X POST localhost:8000/api/ingest \
  -H "Content-Type: application/json" \
  -d '{"file_path": "documents/your_file.pdf"}'

curl -X POST localhost:8000/api/query \
  -H "Content-Type: application/json" \
  -d '{"query": "your question", "top_k": 3}'
```

## Tests

Plain scripts under `tests/`, run as modules from the project root so the
`app` package resolves:

```bash
python -m tests.test_document_loader
python -m tests.test_ingestion
```
