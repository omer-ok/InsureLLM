# InsureLLM

InsureLLM is a conversational retrieval-augmented generation (RAG) application for answering questions about company-specific documentation. It builds a searchable knowledge base from Markdown files, retrieves relevant excerpts for each question, and uses those excerpts to help an LLM compose an answer. Conversation history helps resolve follow-up questions, while displayed source excerpts let users inspect the material supplied to the model.

Company information can be too specific or too current to expect a general-purpose model to know it. RAG addresses this by retrieving relevant company documents at question time and placing their content in the generation prompt. Retrieval and answer quality are also measured with an included benchmark and dashboard; the returned sources are context for inspection, not verified inline citations.

## Contents

- [Key features](#key-features)
- [System architecture](#system-architecture)
- [Document ingestion](#document-ingestion)
- [Retrieval and answer generation](#retrieval-and-answer-generation)
- [Evaluation framework](#evaluation-framework)
- [Evaluation results](#evaluation-results)
- [Technology stack](#technology-stack)
- [Project structure](#project-structure)
- [Installation and setup](#installation-and-setup)
- [Future improvements](#future-improvements)

## Key features

- **LLM-guided chunking:** a structured model response divides each document into topical passages with requested overlap.
- **Contextual enrichment:** each passage is paired with a generated headline and summary before embedding.
- **Semantic search:** OpenAI embeddings and a persistent local ChromaDB collection find semantically similar chunks.
- **Conversational retrieval:** the system searches with both the original question and a history-aware rewrite.
- **LLM reranking:** GPT-4.1-mini ranks the merged candidates; the best 10 become answer context.
- **Grounded generation and sources:** the answer prompt includes retrieved extracts, and the UI displays the selected excerpts and metadata.
- **Automated evaluation:** a 150-question benchmark scores keyword-based retrieval proxies and uses an LM judge for answer quality. The dashboard shows progress, aggregate scores, and individual results.

## System architecture

```mermaid
flowchart LR
    Docs[Company Markdown documents] --> Ingest[Ingestion pipeline]
    Ingest --> Chunks[Chunk and enrich]
    Chunks --> Embed[Generate embeddings]
    Embed --> DB[(ChromaDB)]
    UI[Next.js frontend] --> API[FastAPI backend]
    API --> RAG[Retrieval, reranking and generation]
    DB --> RAG
    RAG --> API
    API --> Eval[Evaluation pipeline]
    Eval --> RAG
    Eval --> UI
```

The frontend sends chat and evaluation requests through Next.js API rewrites to FastAPI. The backend calls the Python RAG pipeline, which queries the local Chroma collection and OpenAI APIs. Evaluation runs the same answer pipeline against the benchmark and records the results locally.

## Document ingestion

[`ingest.py`](ingest.py) builds the `docs` collection in `preprocessed_db/`:

1. **Load documents.** The loader traverses each immediate directory under `knowledge-base/` recursively for `*.md` files and reads UTF-8 text. It records the file path as `source` and the immediate directory name as `type`. The included directories cover company information, contracts, employees, and products.
2. **Chunk and enrich.** The default ingestion model, `gpt-4.1-mini`, receives the complete document and is asked to cover it with meaningful overlapping chunks, typically with about 25% overlap or 50 words. Its suggested chunk count is based on document character length divided by 100; the prompt allows the model to choose a different count. Pydantic `Chunk` and `Chunks` schemas request a headline, summary, and unchanged original text for each passage via structured output. These coverage, overlap, and exact-text properties are requested from the model, not independently verified by the loader. Document processing uses three worker processes and retries failed model calls up to three times.
3. **Embed.** Each chunk's headline, summary, and original passage are concatenated as its searchable content. The default `text-embedding-3-large` model embeds these strings in batches of 32; responses are checked for one correctly indexed vector per input. Chunking is parallel; embedding batches are issued sequentially.
4. **Store and replace.** After all vectors have been generated, ingestion writes documents, vectors, and `source`/`type` metadata into a temporary persistent Chroma collection, respecting Chroma's insertion batch limit. It renames the existing `docs` collection to a backup before promoting the staged collection. If promotion fails, it attempts to restore the old name and removes the incomplete stage; if backup cleanup fails after promotion, the backup is retained. Provider failures before staging leave the serving collection untouched.

```mermaid
flowchart TD
    MD[Markdown documents] --> Load[Load text, source and type]
    Load --> Chunk[LLM: overlapping chunks]
    Chunk --> Enrich[Headline + summary + original text]
    Enrich --> Emb[Embed in batches of 32]
    Emb --> Stage[Write staged Chroma collection]
    Stage --> Promote[Promote to docs; retain or restore backup on failure]
    Promote --> DB[(Persistent ChromaDB)]
```

A headline and summary can add useful subject and terminology to a passage that would otherwise be hard to identify in isolation. The embedding therefore represents both the passage and its generated context; enrichment can also introduce model-generated inaccuracies, so the original passage remains available for inspection.

## Retrieval and answer generation

[`answer.py`](answer.py) handles each question as follows:

1. The API passes the current question and prior user/assistant messages to the pipeline. The chat model rewrites the question as a short, specific query informed by the history, including for an empty history.
2. The original question and rewritten query are embedded separately using the configured embedding model. ChromaDB returns up to **20 candidates per query** from `docs`.
3. The original-query results come first. Rewritten-query results whose `page_content` already occurs in the original results are omitted; the remaining candidates are appended. This can yield up to 40 candidates.
4. The default chat model, `gpt-4.1-mini`, receives the original question and numbered candidate text. It returns a Pydantic `RankOrder` containing the ordered IDs. This is **LLM-based reranking**, not a separate cross-encoder. If the ordering is incomplete or invalid, valid unique IDs are retained and omitted candidates are appended in their previous order.
5. The first **10** reranked chunks, or fewer if fewer are available, are inserted into the system prompt with their source paths. The model receives that context, the conversation history, and the original question; it is instructed to answer accurately and say when it does not know.
6. The API returns the answer and selected enriched chunks with metadata. The frontend displays these as source excerpts. Chat responses sanitize local filesystem paths before returning metadata.

```mermaid
flowchart TD
    Q[Question + conversation history] --> Rewrite[Rewrite question with history]
    Q --> Original[Original question]
    Rewrite --> EmbedR[Embed rewritten query]
    Original --> EmbedO[Embed original query]
    EmbedR --> SearchR[Chroma search: up to 20]
    EmbedO --> SearchO[Chroma search: up to 20]
    SearchR --> Merge[Merge and deduplicate]
    SearchO --> Merge
    Merge --> Rank[LLM reranks candidate IDs]
    Rank --> Select[Select top 10 chunks]
    Select --> Generate[Generate answer with context and history]
    Q --> Generate
    Select --> Sources[Return source excerpts and metadata]
    Generate --> Response[Return answer]
```

**Retrieval** finds candidate information by vector similarity. **Reranking** asks the language model to prioritize those candidates for the original question. **Generation** uses the selected passages and conversation to produce an answer; including context does not guarantee that every claim is supported.

Provider calls retry rate limits and certain transient connection, timeout, and server errors, up to four attempts per call. Rate-limit delays use provider hints when available; insufficient quota, oversized requests, and long waits are not retried indefinitely. The API reports an empty knowledge base as unavailable and returns a generic error for other chat failures.

## Evaluation framework

[`evaluation/tests.jsonl`](evaluation/tests.jsonl) contains 150 JSON Lines records. Each record has `question`, `category`, a list of expected `keywords`, and a `reference_answer`; [`evaluation/test.py`](evaluation/test.py) loads them into a Pydantic schema. The current dataset has 70 `direct_fact`, 20 `temporal`, 20 `spanning`, and 10 each of `comparative`, `numerical`, `relationship`, and `holistic` questions.

The dashboard evaluates the benchmark sequentially. For each question, it generates an answer, sends the question, generated answer, and reference answer to the judge, and scores the **same selected chunks** for retrieval. Per-question records include scores, feedback, generated answer, sources, and any error. Aggregates are arithmetic means across successful questions only. The CLI evaluates one zero-based row and runs retrieval and answer evaluation separately, so it makes separate retrieval calls.

```mermaid
flowchart TD
    Dataset[JSONL benchmark] --> Case[Question, keywords and reference answer]
    Case --> RAG[Run retrieval and answer generation]
    RAG --> Chunks[Selected chunks]
    Chunks --> Metrics[Keyword retrieval metrics]
    RAG --> Answer[Generated answer]
    Case -->|Question and reference answer| Judge[LLM judge]
    Answer --> Judge
    Metrics --> Results[Per-question and aggregate results]
    Judge --> Results
    Results --> Checkpoint[Checkpoint progress]
    Results --> Dashboard[Evaluation dashboard]
```

The backend checkpoints before the first case and after each case. Transient case failures receive up to four attempts and a further pass after the rest of the dataset; failures are recorded and excluded from aggregate scores. A compatible interrupted or incomplete run can resume successful cases. Compatibility checks the dataset, selected question count, collection ID and count, and configured chat, embedding, and judge models; incompatible checkpoints are archived. A fully successful run replaces `evaluation/results/latest.json`; an incomplete run retains its checkpoint and does not replace the last successful result.

### Retrieval metrics

These metrics are **case-insensitive keyword-substring proxies** computed over the selected retrieved chunks. They are not human-labelled relevance judgments or comprehensive corpus-wide recall. For a question with `N` expected keywords, each metric is first calculated per keyword and then averaged across keywords; a question with no keywords receives zero. The dashboard then averages the per-question scores across successful cases.

- **Mean Reciprocal Rank (MRR):** for each keyword `j`, find the first selected chunk containing it at one-based rank `r_j`. Its reciprocal rank is `1 / r_j`, or zero if absent. The question score is `MRR = (1 / N) * sum(RR_j)`. Multiple expected keywords therefore each contribute separately; a keyword appearing early is rewarded more.
- **nDCG@10:** for each keyword, assign chunk `i` binary relevance `rel_i = 1` if its text contains the keyword, otherwise `0`. `DCG@10 = sum(rel_i / log2(i + 1))` for one-based ranks `i` up to 10. `IDCG@10` applies the same calculation to those observed relevance values sorted in descending order. The keyword's nDCG is `DCG / IDCG`, or zero if `IDCG` is zero; the question score averages these keyword scores. Earlier matching chunks receive more weight. The ideal ranking is derived from matches within the retrieved set, not from labels across the corpus.
- **Keyword coverage:** `100 * (number of expected keywords found in at least one selected chunk / N)` percent. It measures the fraction of expected strings present in the selected context, not the fraction of all relevant documents retrieved.

### Answer-quality metrics

The default judge is `gpt-4.1-mini`, with a structured `AnswerEval` response containing feedback and scores on a **1–5 scale**:

- **Accuracy:** factual correctness compared with the reference answer; the prompt requires a score of 1 for a wrong answer.
- **Completeness:** coverage of the question and information in the reference answer.
- **Relevance:** how directly the answer addresses the question without extra information.

The judge is instructed to reserve 5/5 for perfect answers. Its inputs are the question, generated answer, and reference answer. Although a schema description mentions retrieved context, the judge prompt does **not** provide it, so these scores do not directly measure faithfulness to retrieved documents. LLM judgments can vary between runs.

## Evaluation results

The following comparison uses supplied historical baseline results and the improved pipeline's completed benchmark. The baseline used LangChain's `RecursiveCharacterTextSplitter` and `text-embedding-3-large`; the improved pipeline combines LLM-guided chunking, contextual enrichment, the same named embedding model, dual-query retrieval, LLM reranking, and top-10 context selection.

| Metric | Original implementation | Improved implementation |
|---|---:|---:|
| MRR | 0.7945 | 0.92 |
| nDCG | 0.7957 | 0.91 |
| Keyword Coverage | 93.0% | 97.0% |
| Accuracy | 4.42/5 | 4.73/5 |
| Completeness | 4.06/5 | 4.42/5 |
| Relevance | 4.61/5 | 4.57/5 |

Using the displayed comparison values, MRR increased by **0.1255**, approximately **15.8%** relative to the baseline. nDCG increased by **0.1143**, approximately **14.4%** relative; keyword coverage rose by **4.0 percentage points**. Accuracy rose by 0.31 points and completeness by 0.36 points, while relevance decreased by 0.04 points on the five-point scale.

The improved run completed **150/150 questions with zero failures**. Its saved unrounded summary is approximately 0.9185 MRR, 0.9100 nDCG, 96.56% coverage, 4.7267 accuracy, 4.42 completeness, and 4.5733 relevance; the table uses the supplied rounded values. The baseline is historical, and the repository does not establish that the two runs used identical datasets or configurations. Several components changed together, so this is an observed overall pipeline comparison and does not isolate the effect of reranking or any other single change.

## Technology stack

| Role | Technologies |
|---|---|
| Models and embeddings | OpenAI Python SDK; GPT-4.1-mini for chunking, chat, reranking, and judging by default; `text-embedding-3-large` by default |
| Data and validation | Python, ChromaDB persistent client, Pydantic, python-dotenv |
| API and execution | FastAPI, Uvicorn, Tenacity, multiprocessing, uv |
| User interface | Next.js, React, TypeScript, Tailwind CSS, react-markdown |
| Evaluation and checks | Python evaluation modules and `unittest`; Next.js/TypeScript build and type checking |

## Project structure

```text
.
├── ingest.py                 # Load, chunk, enrich, embed and index documents
├── answer.py                 # Query rewriting, retrieval, reranking and answers
├── backend/
│   ├── app.py                # FastAPI chat and health endpoints
│   └── evaluation.py         # Evaluation API, checkpoints and results
├── evaluation/
│   ├── eval.py               # Retrieval metrics, judge and single-case CLI
│   ├── test.py               # Dataset schema and loader
│   ├── tests.jsonl           # Evaluation questions and references
│   └── results/              # Saved results and checkpoint artifacts
├── frontend/
│   ├── app/                  # Next.js pages and global styles
│   ├── components/           # Chat, sources and evaluation UI
│   ├── lib/                  # Shared TypeScript types
│   ├── package.json
│   └── next.config.ts        # API proxy rewrite
├── knowledge-base/           # Company, contracts, employees and products
├── preprocessed_db/          # Persistent Chroma database used by the app
├── scripts/dev.py            # Local API and frontend development launcher
├── tests/                    # Python unit tests
├── .env.example              # Environment variable template
├── pyproject.toml            # Python dependencies and supported versions
└── uv.lock                   # Locked Python dependencies
```

## Installation and setup

### Prerequisites

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), Python 3.11–3.13, Node.js 20 or later, and npm. You also need an OpenAI API key with access to the configured models. Ingestion, chat, and evaluation make provider API calls and may incur charges.

### Install dependencies and configure

From a local checkout of this repository:

```sh
uv sync
cp .env.example .env  # Skip if .env already exists.
cd frontend
npm ci
cd ..
```

Set `OPENAI_API_KEY` in `.env`; do not commit credentials. Optional Python model settings are `INGEST_MODEL`, `CHAT_MODEL`, and `EVALUATION_MODEL` (each defaults to `gpt-4.1-mini`), and `EMBEDDING_MODEL` (defaults to `text-embedding-3-large`). The Python modules load `.env` with override enabled. Rebuild the index after changing the embedding model so document and query vectors use the same model.

### Ingest documents

From the repository root:

```sh
uv run python ingest.py
```

This rebuilds and replaces the `docs` collection in `preprocessed_db/`. Run it before starting the API and restart the API after re-ingestion so its collection handle picks up the new collection.

### Start the application

From `frontend/`, start the development launcher:

```sh
npm run dev
```

Open the URL printed by Next.js, normally <http://localhost:3000>. The launcher starts or reuses a local API at `127.0.0.1:8000`. Alternatively, run the services separately in two terminals:

```sh
# From the repository root
uv run uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

```sh
# From frontend/
npm run dev:web
```

Next.js forwards `/api/*` to `http://127.0.0.1:8000` by default. Set the server-side `API_BACKEND_URL` before starting the frontend to point to another backend; when set, the development launcher does not start a local API. The API exposes `GET /api/health`, `POST /api/chat`, `GET /api/evaluation`, and `POST /api/evaluation/run`. The health endpoint checks the API process, not provider access or the index. The API has no authentication and is intended for local use; add appropriate access controls before exposing it to a network.

### Run evaluation and checks

Open **Evaluation** in the chat header and start a run to evaluate the full dataset. Progress and individual cases appear in the dashboard. If a run is interrupted or incomplete, start it again to resume compatible progress. The evaluation API also accepts an optional `limit` from 1 to 150.

To inspect a single zero-based dataset row in the command line:

```sh
uv run python -m evaluation.eval 0
```

Run the project's checks with:

```sh
uv run python -m unittest discover -s tests -v
cd frontend
npm run typecheck
npm run build
```

## Future improvements

The following are suggested experiments, not implemented benchmark claims:

- Run controlled ablations with reranking enabled and disabled, and compare chunking strategies independently.
- Create human-labelled retrieval relevance data and measure Precision@K and Recall@K against those labels.
- Evaluate answer faithfulness directly against retrieved context, including unsupported claims.
- Benchmark retrieval latency and API cost alongside quality across models and configurations.
