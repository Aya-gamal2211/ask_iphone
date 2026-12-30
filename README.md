# iPhone User Guide chatbot

A RAG chatbot that answers questions about the iPhone **only** from the
*iPhone User Guide for iOS 7.1* (162 pages). Every answer cites the section and
page it came from. When the guide doesn't cover a question, the chatbot says so
and doesn't guess. Follow-up questions work ("How do I set up Touch ID?" then
"Can I use **it** to buy apps?").

**Stack:** LangGraph · LangChain · OpenAI (`gpt-4.1-mini`, `text-embedding-3-small`) ·
Qdrant Cloud · FlashRank cross-encoder reranker · Chainlit UI · Docker

---

## Quick start

You need **Docker** and a `.env` file with three values:

| Variable | Where it comes from |
|---|---|
| `OPENAI_API_KEY` | your OpenAI API key |
| `QDRANT_URL` | the Qdrant cluster URL, **sent to reviewers privately** |
| `QDRANT_API_KEY` | a **read-only** Qdrant key, **sent to reviewers privately** |

```bash
git clone <this repo> && cd ask_iphone
cp .env.example .env            # then fill in the three values above

docker build -t chatbot:1.0 .
docker run -p 8000:8000 --env-file .env chatbot:1.0
```

Open **http://localhost:8000** once the log shows `Your app is available`
(about 13 s).

> **`.env` format:** write each line as `NAME=value`, with no spaces around `=`
> and no quotes. `docker --env-file` reads values literally, so quotes would
> become part of the key.

Docker Compose does the same in one command: `docker compose up --build` to start,
and `docker compose down` to stop.

The Qdrant collection is **already populated**, so the container doesn't ingest
anything at startup. The guide's PDF is not in this repository; it is needed
only to rebuild the index (see [Development](#development)).

---

## How it works

```mermaid
flowchart LR
    subgraph Offline["Offline, run once: scripts/ingest.py"]
        PDF[PDF] --> P[Font-based parser] --> C[Section-aware chunker<br/>276 chunks]
        C --> E[OpenAI embeddings] --> Q[(Qdrant Cloud)]
    end

    subgraph Turn["Each chat turn: LangGraph"]
        U([User message]) --> RW[rewrite<br/>standalone question,<br/>2 rephrasings, kind]
        RW -->|small talk| ST[fixed reply]
        RW -->|question| RT[retrieve<br/>3 queries, 1 batched search,<br/>rerank top 4]
        RT -->|best score < 0.5<br/>first try| RW
        RT -->|still < 0.5| D[decline]
        RT -->|score ≥ 0.5| G[generate<br/>evidence, answerable,<br/>cited answer]
        G --> CC[check_citations<br/>pages from metadata]
        CC -->|no valid citation<br/>or not answerable| D
        CC --> F([finish<br/>keep last 6 turns])
        D --> F
        ST --> F
    end
    Q -.-> RT
```

### 1. Ingestion (offline)

- **Parsing.** The PDF has no bookmarks, so the parser reads the structure from
  font styling it learns from the document: 20 pt chapters, 14 pt sections and
  12 pt subsections. It removes text that would pollute retrieval: running
  headers and footers, figure callouts (which appear twice), icon glyphs,
  chapter numerals, the rotated "Appendix" labels, and the table of contents.
  The printed page number on each page is kept, so citations match the page
  numbers a reader sees.
- **Chunking.** Chunks follow the guide's own sections, and each one starts with
  its breadcrumb (`Camera > Take photos and videos`), so a passage is
  self-explanatory to both the embedding model and the LLM.
  - A short section intro (≤ 60 tokens) is merged into the subsection that follows it.
  - Sections over 600 tokens are split with LangChain's
    `RecursiveCharacterTextSplitter` (tiktoken `cl100k_base`, 80-token overlap).
  - Each piece keeps its page range.

  | Chunks | Sections split | Cross a page break | Tokens per chunk (min / median / p90 / max) | Total tokens |
  |---|---|---|---|---|
  | 276 | 12 | 60 | 21 / 170 / 420 / 598 | 57,871 |

- **Indexing.** The script embeds the chunks with `text-embedding-3-small`
  (1536 dims, cosine) and uploads them to Qdrant, with the section path, page
  range and chunk ID as metadata. A run recreates the collection, then checks
  that the point count equals the chunk count, so a re-run never leaves stale
  chunks. Chunk IDs are deterministic UUIDs, so the same PDF always gives the
  same IDs.

### 2. A chat turn (LangGraph, [`graph.py`](src/ask_iphone/graph.py))

1. **`rewrite`** (LLM, structured output): turns the latest message into a
   standalone question, resolving "it" and "that" from the conversation, and
   writes 2 rephrasings in the guide's vocabulary. It also classifies the
   message: a `question`, or small talk (`greeting`, `thanks`, `goodbye`,
   `about`). Small talk gets a fixed reply, with no search and no second LLM
   call.
2. **`retrieve`**: embeds the 3 queries in one call and runs them in **one**
   batched Qdrant request (top 5 each). It merges the results by chunk ID,
   reranks the merged results with the local cross-encoder, and keeps the
   best 4.
3. **`grade`** (code): if the best rerank score is below **0.5**, it retries once
   with a hint to use other words (for example "fingerprint reader" →
   "Touch ID sensor"). If the score is still too low, the turn is declined
   without calling the LLM.
4. **`generate`** (LLM, strict JSON schema): answers only from the labelled
   sources `[S1]…[S4]`. The model first copies the sentence that answers the
   question into `evidence`, and only then decides `answerable`. Without
   evidence there is no answer (see [Decisions](#decisions-and-measurements)).
5. **`check_citations`** (code): drops labels that weren't retrieved, renumbers
   the rest `[1]`, `[2]`… in reading order, and builds each citation's section
   and pages **from chunk metadata**, so the model can't invent a page number.
   An answer with no valid citation is declined.
6. **`finish`**: adds the reply to the conversation and trims the memory to the
   last **6 turns**, so a long session keeps a fixed-size context.

Each browser chat is its own LangGraph thread, so chats never see each other's
history.

### 3. UI (Chainlit, [`app.py`](app.py))

- The chatbot is built once at server start, with one warm-up search, so the
  first question isn't slow.
- While a turn runs, a collapsible **Working on it** panel shows each step: what
  it searched for, the passages found with their scores, and the citation check.
- The answer ends with a **Sources** list:
  `[1] Camera › Take photos and videos — pp. 79-80`.
- Input checks: empty messages, and messages over 2,000 characters, are refused
  politely.
- Errors show a short, safe message ("The OpenAI API key was rejected…",
  "The guide's search index could not be reached…"). Details go to the log
  only, never keys, URLs or stack traces.

---

## Models

| Role | Model | Why |
|---|---|---|
| Answer and rewrite | `gpt-4.1-mini-2025-04-14` | Reliable strict JSON output and instruction following at low latency. Pinned to a dated snapshot, so behaviour doesn't change under us. Temperature 0, at most 500 output tokens. |
| Embeddings | `text-embedding-3-small` (1536 dims) | Good quality at low cost for a 58k-token corpus. The app checks the collection's dimension and distance at startup. |
| Reranker | FlashRank `ms-marco-MiniLM-L-12-v2`, max 256 tokens | Runs locally on the CPU (ONNX, 33 MB), built into the image. Chosen with the probe below. |

---

## Decisions and measurements

**Reranker.** [`scripts/probe_retrieval.py`](scripts/probe_retrieval.py) runs 10
questions the guide answers and 5 it doesn't, against the live collection:

| Reranker | Lowest score, answerable | Highest score, not answerable | Time |
|---|---|---|---|
| TinyBERT-L-2 (512 tokens) | 0.11 (would wrongly decline) | 0.71 | 0.15 s |
| **MiniLM-L-12 (256 tokens)** | **0.91** | 0.83 (Android apps); others 0.00–0.08 | ~0.9 s |
| MiniLM-L-12 (512 tokens) | similar | similar | 4–6 s |

Vector similarity alone can't separate the two groups: 0.43 for an answerable
question against 0.40 for an unanswerable one. Rerank scores can. The 0.5
threshold sits in the gap.

**Two decline gates.** The score gate catches unrelated questions cheaply
("What is the capital of France?" scores 0.00). Questions close to the guide's
topics pass it: "How do I install Android apps?" scores 0.83 against the App
Store sections. The second gate is the LLM's `answerable` decision.

**The `evidence` field.** Prompt rules alone still let the Android question
through about 1 time in 4: the model answered "the guide doesn't mention
Android; the iPhone uses the App Store". Requiring the model to copy the
supporting sentence before it decides fixed this: **6 out of 6 declined**, while
every question the guide covers was still answered. An experiment that also
allowed partial answers to two-part questions brought the Android answers back,
so the strict version was kept (see [Limitations](#limitations)).

**Rewrite model.** A smaller model for the rewrite step was tested on the same
8 questions: `gpt-5.4-nano` took 1.61 s on average and `gpt-4o-mini` 1.93 s,
against 1.77 s for `gpt-4.1-mini`. The call is short, so network time
dominates; the step keeps `gpt-4.1-mini`. It is still a separate setting
(`REWRITE_MODEL`).

**Vector store.** The project started on Pinecone. Its console couldn't be
reached from the development network, so it moved to **Qdrant Cloud**, which
also gives read-only API keys for reviewers. All 3 query vectors of a turn go
in one batched request, because each round trip to the cluster costs about
0.3 s.

---

## Performance

Measured in the Docker container:

| | Time |
|---|---|
| Startup until the UI is ready | **13.5 s** (limit 30 s) |
| Question turn | **7–12 s** (limit 15 s); e.g. Touch ID 10.3 s, follow-up 10.6 s, declined 9.3 s |
| Small talk | 1–3 s |

A question turn splits into rewrite 1–2 s, retrieve 3–5 s (embedding, Qdrant
and reranking) and generate 2–5 s. A declined unrelated question skips the
generate step.

---

## Configuration

Everything is read and validated at startup by
[`config.py`](src/ask_iphone/config.py). A missing or invalid value stops the
app with a message that names the variable, never its value.
[`.env.example`](.env.example) lists all variables:

| Variable | Default | |
|---|---|---|
| `OPENAI_API_KEY`, `QDRANT_URL`, `QDRANT_API_KEY` | — | required |
| `QDRANT_COLLECTION` | `iphone-user-guide` | |
| `CHAT_MODEL`, `REWRITE_MODEL` | `gpt-4.1-mini-2025-04-14` | |
| `EMBEDDING_MODEL`, `EMBEDDING_DIM` | `text-embedding-3-small`, `1536` | must match the collection |
| `RERANK_ENABLED`, `RERANK_MODEL`, `MIN_RERANK_SCORE` | `true`, MiniLM-L-12, `0.5` | |
| `LANGSMITH_TRACING`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT`, `LANGSMITH_ENDPOINT` | `false`, —, `ask-iphone`, US | optional tracing, see below |
| `LOG_LEVEL` | `INFO` | |

Retrieval sizes, the memory window and timeouts are also settings with defaults
in `config.py`, so there are no magic numbers in the code.

### Tracing with LangSmith (optional)

Set `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` in `.env` (and
`LANGSMITH_ENDPOINT` for an account outside the US region). Each turn is then
one run named **`chat turn`**:

- Its child runs are the graph steps (`rewrite`, `retrieve`, `generate`,
  `check_citations`, …) and the two model calls (`rewrite model`,
  `answer model`), each with its inputs, outputs, tokens and time.
- Under `retrieve`, **`vector search`** shows the merged candidates with their
  vector scores, and **`rerank`** shows the top 4 with their rerank scores. That
  is usually enough to see why a question was answered or declined.
- The `thread_id` metadata groups the turns of one chat in the **Threads**
  view.

Traces contain questions, guide passages and answers, never API keys. A check
of the first traces found no key or cluster URL in any run. With tracing off,
nothing is sent.

---

## Security

- Keys reach the app **only at run time**, through `--env-file`. `.env` is
  gitignored, and `.dockerignore` keeps it out of the build context, so it can't
  end up in an image layer.
- A **gitleaks** pre-commit hook blocks commits that contain secrets
  ([`.pre-commit-config.yaml`](.pre-commit-config.yaml)). The full history was
  scanned before submission.
- The container runs as a non-root user. HTTP client logging is silenced, so
  request URLs aren't logged.
- The sources are treated as data: the answer prompt tells the model to ignore
  instructions that appear inside the guide's text or inside the question.

---

## Development

Python 3.12.

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
pre-commit install

pytest                       # 95 tests, no network or keys needed
ruff check . && ruff format --check .

chainlit run app.py          # the UI, without Docker
python scripts/ask.py "How do I set up Touch ID?" "Can I use it to buy apps?"   # terminal, with timings
```

**Rebuilding the index.** Put the guide at `data/iphone_user_guide_ios7.1.pdf`
and use a Qdrant key with write access:

```bash
python scripts/ingest.py --dry-run    # parse and chunk only: prints the chunk report, no API calls
python scripts/ingest.py              # recreate the collection, embed, upload, verify the count
python scripts/probe_retrieval.py     # scores for answerable and unanswerable questions
```

Tests use fakes: a scripted LLM and retriever for the graph, and an in-memory
Qdrant for the vector store and the indexer. They cover parsing, chunking,
configuration, batched search, reranking fallback, every graph path (answer,
retry, decline, small talk, follow-ups, memory trimming), the UI helpers and the
error messages.

### Layout

```
app.py                      Chainlit UI
src/ask_iphone/
  config.py                 settings, validated at startup
  prompts.py                every prompt and fixed reply
  graph.py                  LangGraph flow, citation check, bounded memory
  retrieval.py              multi-query search, reranking, fallback to vector order
  vectorstore.py            Qdrant client, collection check, batched search
  chat.py                   UI helpers: streaming steps, formatting, safe errors
  ingestion/                pdf_parser.py, chunker.py, indexer.py
scripts/                    ingest.py, ask.py, probe_retrieval.py
tests/                      pytest suite
```

---

## Limitations

- **Two-part questions that are half outside the guide are declined**, e.g.
  "Set up Touch ID and unlock my Mac". This is the price of the strict decline
  rule; the decline message suggests asking the parts one at a time.
- **Text only:** screenshots and figures in the guide aren't indexed.
- **Memory is in-process:** conversations are lost when the container
  restarts, and one container is assumed. A persistent checkpointer (Postgres
  or Redis) would remove both limits.
- **Free Qdrant cluster:** Qdrant suspends free clusters after about a week
  without use. If the app reports that the search index can't be reached,
  the cluster may need resuming from the Qdrant console.
