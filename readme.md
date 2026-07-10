# AskPDF — a RAG app, and the thinking behind it

## Why this project exists

Every fresher resume claims "LLM projects" these days, but most of them are a
five-line OpenAI wrapper with no real retrieval logic behind it. I wanted
something I could actually defend in an interview — explain *why* every piece
is there, not just that it works. So I built a proper RAG (Retrieval-Augmented
Generation) pipeline from scratch: index a PDF, chunk it, embed it, store it,
retrieve relevant pieces for a query, and only then let the LLM answer —
grounded in the document, not its own memory.

This is also the project where I moved from "I've read about LangChain" to
"I've actually wired the pieces together and hit real bugs." That distinction
matters a lot when someone in an interview asks a follow-up question.

## Why LangChain

I could've called the Mistral and Pinecone SDKs directly. I didn't, because
LangChain gives me a consistent interface (`vectorstore.as_retriever()`,
`ChatPromptTemplate`, `.invoke()`) that stays the same even if I swap the LLM
provider or vector DB later. Given I'm applying to companies that expect
familiarity with the LangChain ecosystem, learning its abstractions properly
(instead of avoiding them) was the point, not a shortcut.

## Why Mistral, not OpenAI

Two honest reasons: cost, and access. `mistral-small-2506` is cheap enough to
experiment with repeatedly without worrying about burning credits on every
retry, and `mistral-embed` gives me embeddings from the same provider so I'm
not juggling two API keys and two billing dashboards for one small project.

## Why Pinecone, not Chroma

I actually started assuming I'd use Chroma (it's local, free, zero setup) —
that's still sitting as a leftover dependency in an earlier `requirements.txt`
version, before I cleaned it up. I switched to Pinecone because:

- It's a **managed, serverless** vector DB — closer to what an actual
  production RAG setup looks like, rather than a local file-based store.
- I wanted an excuse to learn index management (`create_index.py`), namespaces,
  and cloud-hosted vector search, since that's more transferable to real work
  than a local-only setup.

The trade-off: it needs a live Pinecone project and API key, so this isn't a
zero-config clone-and-run repo. That's intentional — I wanted the "production
service" flavor, not the "toy demo" flavor.

## Why PyMuPDF for loading

Tried a couple of PDF loaders. PyMuPDF (`fitz` under the hood) parses faster
and handles multi-column academic-style PDFs (like the GenAI paper I tested
with) more cleanly than the plain `pypdf` loader. Since my test document had
mixed text layouts, this mattered more than it would for a simple single-column
PDF.

## Why these chunking numbers (1000 / 100)

`chunk_size=1000, chunk_overlap=100` isn't a magic number — it's a starting
point. Small enough that each chunk stays topically focused (so the LLM
doesn't get a chunk that's half about one concept and half about another), and
the 100-token overlap exists so that a sentence sitting right at a chunk
boundary doesn't lose its context entirely. This is the first thing I'd tune
if retrieval quality felt off.

## Why MMR retrieval, not plain similarity search

Plain top-k similarity search on a PDF that repeats the same concept in
several places (intros, summaries, conclusions) tends to return 5 chunks that
are all *slightly* different rewordings of the same paragraph — technically
relevant, practically redundant. MMR (`search_type="mmr"`) explicitly
balances relevance against diversity (`lambda_mult=0.4`, pulling from
`fetch_k=20` candidates down to the final `k=5`), so the LLM gets a broader
slice of the document instead of five near-duplicate chunks.

## Bugs I actually hit (and why they happened)

Being honest about this because it's the part interviewers actually care
about — not that I got it right first try, but that I understood *why* it
broke:

1. **`splitter.create_documents(docs)` on the chunking step** — this expects
   raw strings, not `Document` objects. `PyMuPDFLoader.load()` returns
   `Document` objects. Using `create_documents` on them either failed or
   silently dropped per-page metadata. Fix: `split_documents(docs)`, which is
   built specifically to take loader output and preserves metadata like page
   numbers.
2. **`score_threshold` passed alongside `search_type="mmr"`** — `score_threshold`
   only means something for `search_type="similarity_score_threshold"`. With
   MMR it's a no-op at best, silently ignored, which gave me false confidence
   that I was filtering out low-relevance chunks when I wasn't. Removed it and
   kept the MMR-specific params (`fetch_k`, `lambda_mult`) instead.
3. **Joining retrieved chunks with `"".join(...)`** — no separator meant the
   tail of one chunk ran directly into the head of the next, sometimes merging
   two unrelated sentences into something that reads like one. Switched to
   `"\n\n".join(...)`.

None of these crashed loudly and obviously — they either failed with a
slightly confusing stack trace or (worse) silently returned degraded results.
That's the real lesson: RAG bugs are quiet. The retriever doesn't throw an
error when it gives you mediocre context, it just gives you a worse answer.

## Architecture, in order of execution

```
create_index.py   → one-time: creates the Pinecone index if it doesn't exist
add_chunks.py      → ingestion: load PDF → split into chunks → embed → upsert to Pinecone
db.py              → shared module: exposes `vectorstore` (Pinecone + Mistral embeddings)
app.py             → runtime: CLI loop → retrieve (MMR) → build prompt → ask Mistral → print answer
```

## What I'd improve next (not done yet, on purpose)

- **No chat history** — every question is answered in isolation right now.
  Multi-turn follow-ups ("what about the second point?") won't work until I
  add `RunnableWithMessageHistory` or manual history injection.
- **No empty-retrieval handling** — if the retriever returns nothing relevant,
  the LLM still gets an empty context string and has to infer that from the
  prompt instructions alone, rather than the code short-circuiting explicitly.
- **CLI only** — this needs a Streamlit front end before it's demo-able to
  anyone who isn't comfortable in a terminal.
- **Hardcoded PDF filename in `add_chunks.py`** — fine for one document while
  testing, but should take a file path argument before I call the ingestion
  step "reusable."

## Setup

```bash
pip install -r requirements.txt
```

`.env` needs:
```
MISTRAL_API_KEY=...
PINECONE_API_KEY=...
PINECONE_INDEX_NAME=...
```

Then, in order:
```bash
python create_index.py   # once, to create the Pinecone index
python add_chunks.py      # once per new PDF, to ingest it
python app.py             # run the Q&A loop
```

> **Note:** `add_chunks.py` currently has the PDF filename hardcoded
> (`PyMuPDFLoader("genai.pdf")`). Before running it on your own document,
> manually open `add_chunks.py` and change that path to point to your PDF.
> This isn't dynamic yet — see the "what I'd improve next" section above.