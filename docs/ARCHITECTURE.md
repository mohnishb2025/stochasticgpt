# Architecture

This document describes how StochasticGPT is built: its components, technologies, models, data
flows, and the reasoning behind the main decisions. Every statement refers to code in this
repository; file and symbol names are given so each one can be checked. The data structures and
file formats are covered in [DATA_MODEL.md](DATA_MODEL.md).

## 1. Scope

**What it does**

- Reads a folder of course PDFs, extracts text page by page, splits it into chunks, embeds the
  chunks, and saves a vector index to disk.
- Answers a question by retrieving the most similar chunks and asking a chat model to explain the
  answer step by step from those chunks only, citing them by number.
- Offers two front ends over the same code: a Streamlit web app and a command line tool.

**What it does not do** (none of this exists in the code)

- No user accounts, authentication, or multi-tenant separation. It is a local, single-user app.
- No database server of any kind. Persistent state is three files (see DATA_MODEL.md).
- No conversation memory in the prompt: each question is answered independently.
- No OCR. Image-only PDF pages are skipped.
- No reranking, hybrid keyword search, or query rewriting. Retrieval is one vector search.
- No incremental indexing. Changing the PDFs means rebuilding the whole index.
- No deployment configuration (Docker, cloud hosting). It runs where you install it.

**Constraints that shaped the design**

- Runs on a student laptop without a GPU, so both models are hosted (NVIDIA's API).
- The course textbook is copyrighted, so the repository ships code only and the PDFs and
  derived index stay local and git-ignored.
- Hosted models get retired, so model ids are configuration, and a `doctor` command checks them.

## 2. System context

```mermaid
flowchart LR
    student([Student])
    subgraph local["Your computer"]
        direction TB
        ui["Streamlit web app<br/>app.py"]
        cli["CLI<br/>cli.py"]
        core["stochasticgpt package<br/>service · ingest · vectorstore · tutor · providers · config"]
        pdfs[("data/textbook/<br/>course PDFs")]
        idx[("index/<br/>index.faiss · chunks.jsonl · manifest.json")]
        env[(".env<br/>API key, settings")]
    end
    nvidia["NVIDIA API<br/>integrate.api.nvidia.com/v1<br/>embedding model + chat model"]

    student -->|browser :8501| ui
    student -->|terminal| cli
    ui --> core
    cli --> core
    core -->|read| pdfs
    core <-->|write on ingest / read on start| idx
    core -->|read at start| env
    core <-->|HTTPS: embeddings, chat| nvidia
```

## 3. Components

Source lives in `src/stochasticgpt/`. Dependencies point downward; `config` depends on nothing in
the package.

```mermaid
flowchart TD
    app["app.py<br/>Streamlit UI"] --> service
    cli["cli.py<br/>argparse commands"] --> service
    app --> providers
    cli --> providers
    service["service.py<br/>build_index · load_tutor"] --> ingest
    service --> vectorstore
    service --> tutor
    service --> providers
    tutor["tutor.py<br/>prompt · retrieve · stream"] --> vectorstore
    vectorstore["vectorstore.py<br/>FAISS + JSONL store"] --> ingest
    ingest["ingest.py<br/>PDF → pages → chunks"]
    providers["providers.py<br/>NVIDIA clients · errors"] --> config
    service --> config
    app --> config
    cli --> config
    config["config.py<br/>Settings from env"]
```

| Module | Responsibility | Key symbols |
|---|---|---|
| `config.py` | Read and validate settings from environment variables; hold defaults and URLs. | `Settings`, `Settings.from_env`, `Settings.require_api_key`, `ConfigError`, `DEFAULT_CHAT_MODEL`, `DEFAULT_EMBEDDING_MODEL` |
| `ingest.py` | Find PDFs, extract page text with pypdf, split pages into chunks, hash files. | `find_pdfs`, `load_pages`, `split_pages`, `ingest_directory`, `Page`, `Chunk`, `SourceFile`, `IngestResult` |
| `vectorstore.py` | Embed chunks into a FAISS index; save, load and validate the index directory; similarity search; staleness check. | `VectorStore.build/save/load/search`, `Manifest`, `Hit`, `read_manifest`, `changed_sources`, `StoreError` and subclasses |
| `providers.py` | Build the NVIDIA embedding and chat clients; list the public model catalog; classify and explain API failures. | `make_embeddings`, `make_chat_model`, `list_catalog_models`, `is_api_error`, `explain_api_error` |
| `tutor.py` | Prompt construction, retrieval, and streaming of the answer. | `SYSTEM_PROMPT`, `build_messages`, `source_label`, `Tutor.retrieve/stream/ask`, `Answer` |
| `service.py` | The two operations both front ends need. | `build_index`, `load_tutor`, `NoDocumentsError` |
| `cli.py` | `stochasticgpt ingest/ask/doctor/ui` commands and error-to-exit-code handling. | `main`, `build_parser`, `cmd_*` |
| `app.py` | Streamlit page: sidebar (index status and build), chat, sources. | `main`, `sidebar`, `show_sources`, `get_tutor` |

`service.build_index` and `service.load_tutor` take optional `embeddings` and `llm` arguments.
The front ends pass nothing, so the NVIDIA clients from `providers` are used; the tests pass
fakes. Because `service` calls `providers.make_embeddings` / `providers.make_chat_model` through
the module, tests can also replace them for code paths they do not call directly (the CLI and the
Streamlit app).

## 4. Technology stack

Versions are the ones in `requirements.txt` (generated with `uv pip compile`) for Python 3.12 and
newer; the test suite passed with them on Python 3.10, 3.12 and 3.13.

| Concern | Technology | Version | Used in | Why |
|---|---|---|---|---|
| Language | Python | ≥ 3.10 | everywhere | `pyproject.toml` `requires-python` |
| Web UI | Streamlit | 1.68.0 | `app.py` | Chat widgets (`st.chat_input`, `st.chat_message`), token streaming (`st.write_stream`), LaTeX rendering, headless test harness (`streamlit.testing`). |
| PDF text extraction | pypdf | 7.3.1 | `ingest.load_pages` | Pure Python, no system dependencies. |
| Chunking | langchain-text-splitters | 1.2.0 | `ingest.split_pages` | `RecursiveCharacterTextSplitter` splits on paragraph, line, then word boundaries. |
| Model interfaces | langchain-core | 1.9.4 | `tutor`, `vectorstore`, `service` | `Embeddings` and `BaseChatModel` interfaces, `SystemMessage`/`HumanMessage`. Lets tests substitute fake models. |
| Model clients | langchain-nvidia-ai-endpoints | 1.5.0 | `providers` | `NVIDIAEmbeddings` and `ChatNVIDIA` for NVIDIA's API. |
| Vector search | faiss-cpu | 1.16.1 | `vectorstore` | `IndexFlatIP` exact inner-product search; index serialisation. |
| Numerics | NumPy | 2.5.5 | `vectorstore` | Vector batches, normalisation input. |
| Config | python-dotenv | 1.2.4 | `cli`, `app`, `tests/test_live.py` | Loads `.env`. |
| Packaging | hatchling | ≥ 1.25 | `pyproject.toml` | Builds the `stochasticgpt` package and console script. |
| Tests / lint | pytest, ruff | dev extras | `tests/`, `pyproject.toml` | Offline suite and lint/format rules. |
| CI | GitHub Actions | | `.github/workflows/ci.yml` | Lint, format check and tests on Python 3.10, 3.12, 3.13. |

**Storage:** the only "database" is the FAISS index plus two files, read fully into memory when
the tutor loads. There is no SQL or NoSQL database and no hosted vector database
(see [DATA_MODEL.md](DATA_MODEL.md)).

**Not used:** the `langchain` and `langchain-community` packages (`langchain-community`'s FAISS
and PDF loaders were used by the original prototype; that package is being sunset, and its FAISS
saver stores the docstore with pickle).

## 5. Models

| Role | Default model id | Setting | Called from | Parameters |
|---|---|---|---|---|
| Embeddings | `nvidia/nemotron-3.5-embed-1b` | `STOCHASTICGPT_EMBEDDING_MODEL` | `providers.make_embeddings` | `truncate="END"`; output dimension 2048 (measured). |
| Chat | `nvidia/nemotron-3.5-lightning-30b-a3b` | `STOCHASTICGPT_CHAT_MODEL` | `providers.make_chat_model` | `temperature` 0.2, `max_completion_tokens` 2048, `chat_template_kwargs.enable_thinking` false. |

Both defaults answered real calls on 2026-12-12 (`tests/test_live.py` and `stochasticgpt
doctor --live`). Two observations from choosing them:

- The original prototype's models (`meta/llama3-70b-instruct`, `meta/llama-3.1-405b-instruct`)
  return HTTP 404 now.
- `nvidia/llama-3.2-nv-embedqa-1b-v1` is still listed by `GET /v1/models` but returned HTTP 404
  for a real call. A catalog listing is therefore not proof that a model works, which is why
  `doctor` prints that note and offers `--live`.

The chat model is a reasoning model. With thinking enabled it spent about 300 reasoning tokens on
a one-sentence question before writing any answer text, and with a 200-token limit it returned no
text at all. Thinking is therefore off by default (`STOCHASTICGPT_THINKING`), and `Tutor.stream`
returns `EMPTY_REPLY_ANSWER` instead of an empty reply if a model produces no text.

## 6. Ingestion flow

Triggered by `stochasticgpt ingest` (`cli.cmd_ingest`) or the sidebar button (`app.sidebar`);
both call `service.build_index`.

```mermaid
sequenceDiagram
    autonumber
    participant FE as CLI / web app
    participant S as service.build_index
    participant I as ingest
    participant V as VectorStore
    participant N as NVIDIA embeddings
    participant D as index/ directory

    FE->>S: build_index(settings, on_file, progress)
    S->>I: ingest_directory(data_dir, chunk_size, chunk_overlap)
    loop each PDF (sorted, recursive)
        I->>I: load_pages(): pypdf text per page, drop empty pages
        I->>I: sha256_file()
        Note over I: unreadable or text-less files<br/>go to IngestResult.skipped
    end
    I->>I: split_pages(): split each page separately
    I-->>S: IngestResult(chunks, files, skipped)
    alt no chunks
        S-->>FE: NoDocumentsError (lists skipped files)
    end
    S->>V: VectorStore.build(chunks, embeddings, ...)
    loop batches of 64 chunks
        V->>N: embed_documents(texts)
        N-->>V: vectors
        V-->>FE: progress(done, total)
    end
    V->>V: L2-normalise, IndexFlatIP.add()
    S->>V: save(index_dir)
    V->>D: delete manifest.json, write index.faiss, chunks.jsonl, then manifest.json
    S-->>FE: (VectorStore, IngestResult)
```

Chunks are split per page (`split_pages`), never across a page boundary, so each chunk carries
one exact page number for citations. The cost is that a passage running over a page break is cut
in two.

Measured on the course textbook (12 PDFs, 752 pages) on the author's laptop: 1,833 chunks, about
75 seconds for `stochasticgpt ingest` including the embedding calls.

## 7. Question-answering flow

```mermaid
sequenceDiagram
    autonumber
    participant U as Student
    participant FE as CLI / web app
    participant T as Tutor
    participant V as VectorStore
    participant E as NVIDIA embeddings
    participant C as NVIDIA chat model

    U->>FE: question
    FE->>T: retrieve(question)
    T->>V: search(question, embeddings, top_k)
    V->>E: embed_query(question)
    E-->>V: query vector
    V->>V: L2-normalise, IndexFlatIP.search(k)
    V-->>T: list[Hit] (best first)
    T-->>FE: hits
    FE->>T: stream(question, hits)
    alt no hits
        T-->>FE: NO_CONTEXT_ANSWER (chat model not called)
    else
        T->>C: stream([SystemMessage(SYSTEM_PROMPT), HumanMessage(numbered excerpts + question)])
        loop tokens
            C-->>T: chunk
            T-->>FE: text (written to terminal / st.write_stream)
        end
    end
    FE-->>U: answer, then numbered sources [n] file · PDF page · score
```

**Retrieval.** `VectorStore.search` embeds the question, normalises it, and asks the flat FAISS
index for the `top_k` (default 4) highest inner products, which are cosine similarities. Search is
exact; nothing is approximated.

**Prompt.** `build_messages` numbers the excerpts `[1]..[k]` and labels each with its file and PDF
page (`source_label`). `SYSTEM_PROMPT` tells the model to answer only from the excerpts, to say so
when they are insufficient, to explain step by step for a college student, to write LaTeX, and to
cite excerpts by number only. Numbers replaced file-name labels after a small test: with
file-name labels the model cited a file that was not among the excerpts and a page that had not
been retrieved; with numbers, the same kind of questions produced only numbers that existed. The
front ends print the same numbering next to each source. Citation is an instruction, not an enforced check: the model can still omit
citations.

**Streaming.** `Tutor.stream` yields text as it arrives. The CLI prints it; the web app passes the
generator to `st.write_stream`. `_text` keeps only text parts when a model returns structured
content blocks.

## 8. Error handling

| Failure | Raised as | Where it is turned into a message | What the user sees |
|---|---|---|---|
| Missing or invalid setting | `ConfigError` | `cli.main`, `app.main`, `app.sidebar` | The variable name and how to fix it; a missing key links to the key page. |
| No readable PDFs | `NoDocumentsError` | `cli.main`, `app.sidebar` | The folder searched and why each file was skipped. |
| Index missing, wrong format, wrong embedding model, inconsistent | `StoreError` subclasses | `cli.main`, `app.main` | Run `stochasticgpt ingest`. |
| HTTP error from NVIDIA (401/403, 404, 429, 5xx) | plain `Exception` with `[status]` in its message (how the NVIDIA client reports HTTP errors) | `providers.explain_api_error` | Key rejected / model not found or retired / rate limited / server error, each with the next step. |
| Network failure | `OSError` subclasses (requests, urllib) | `providers.explain_api_error` | "Request to NVIDIA failed: ..." |
| Anything else | | not caught | Normal traceback. |

`providers.is_api_error` decides which exceptions count as API failures (exactly `Exception`, or
an `OSError`), so a programming error such as a `TypeError` is not disguised as a network problem.
A test checks this (`test_programming_errors_are_not_disguised_as_api_errors`).

## 9. State and caching

- **Index:** loaded once per Streamlit server process by `get_tutor` (`st.cache_resource`), keyed
  by the settings and the index's `created_at`, so a rebuild is picked up without a restart.
- **Conversation:** `st.session_state.messages`, per browser session, display only.
- **Settings and `.env`:** read when the CLI starts or when the Streamlit script runs. Because
  `load_dotenv` does not overwrite variables that are already set, editing `.env` takes effect in
  the web app after restarting it.

## 10. Testing

| Layer | How | Files |
|---|---|---|
| Unit | Settings parsing and validation; page extraction and chunking; vector store build/save/load/search, file schemas, mismatch and staleness checks; prompt construction; error classification. | `tests/test_config.py`, `test_ingest.py`, `test_vectorstore.py`, `test_tutor.py`, `test_providers.py` |
| CLI end to end | `main([...])` with fake models: ingest then ask, doctor, error exits, `ui` argument pass-through. | `tests/test_cli.py` |
| Web app | The real `app.py` driven headlessly with `streamlit.testing.v1.AppTest`: missing key, empty index, build index, ask, API error. | `tests/test_app.py` |
| Live | Builds an index and asks a question against the real NVIDIA API. Skipped unless `STOCHASTICGPT_LIVE_TESTS=1`. | `tests/test_live.py` |

The offline tests use `KeywordEmbeddings` (bag-of-words vectors, so related texts really are
closer) and `RecordingChatModel` (fixed reply, records prompts) from `tests/conftest.py`, and
generate small PDFs with `make_pdf`. They make no network calls: the suite was run with all
HTTP(S) traffic pointed at a closed local port and passed.

## 11. Scale and performance

| Quantity | Value | Source |
|---|---|---|
| Course textbook | 12 PDFs, 752 pages → 1,833 chunks | real ingest |
| Index size | `index.faiss` 15.0 MB, `chunks.jsonl` 1.7 MB | real ingest |
| Ingest time | about 75 s (text extraction + embedding calls) | real ingest, one laptop |
| Answer time (CLI) | about 11 s per answer for step-by-step answers | two real questions |
| Search cost | `num_chunks × dimension` multiply-adds per question (about 3.8 million here) | `IndexFlatIP` |
| Memory | about `num_chunks × dimension × 4` bytes for vectors (about 15 MB here) | `IndexFlatIP` |

A flat index is the right choice at this size: exact results, no training step, and search time
far below the model latency. It stays reasonable up to roughly hundreds of thousands of chunks;
beyond that an approximate index (FAISS IVF or HNSW) would be the next step.

## 12. Security and privacy

- The API key is read from the environment or `.env` (git-ignored), never written by the program,
  and excluded from `Settings.__repr__` and from the Streamlit cache key.
- The index format avoids pickle: FAISS's own serialisation plus JSON. Loading an index cannot
  execute code embedded in it.
- Questions and retrieved excerpts are sent to NVIDIA to be answered; chunk text is sent to be
  embedded. The NVIDIA client also sends content-free usage counts unless
  `NVIDIA_USAGE_TELEMETRY_ENABLED=false`.
- The web app has no authentication. Streamlit listens on port 8501; run it only on a network you
  trust.

## 13. Decisions and trade-offs

| Decision | Alternatives | Why this one | Cost |
|---|---|---|---|
| Own small vector store over FAISS (`vectorstore.py`) | `langchain_community.vectorstores.FAISS`; a vector database server | No dependency on a package being sunset; no pickle; explicit manifest with model and file hashes; about 200 lines that are fully tested. | Features such as metadata filtering would have to be written by hand. |
| Exact flat index | IVF, HNSW | Corpus is small; exact; nothing to tune or train. | Linear search cost (irrelevant at this size). |
| Chunk within pages | Chunk across the whole document | Exact page citation for every chunk. | Passages spanning a page break are split. |
| Hosted NVIDIA models | Local models (e.g. via Ollama) | No GPU needed; free tier; strong models. | Needs network and a key; models get retired; text leaves the machine. |
| Thinking off by default | Reasoning on | Faster first token; no empty answers from exhausted budgets. | Possibly weaker multi-step derivations; `STOCHASTICGPT_THINKING=on` restores it. |
| Numbered citations | File-name citations | In a small test, file-name labels produced wrong citations and numbers did not. | The reader maps numbers to the sources list. |
| Full rebuild on change | Incremental add/remove | Simple, always consistent. | Re-embeds everything (about 75 s for the textbook). |
| Single-turn questions | Conversation memory | Retrieval quality: follow-ups like "why?" retrieve poorly without query rewriting. | No follow-up context. |

## 14. Known limitations and what to revisit

- **Math extraction.** pypdf flattens typeset math: superscripts and subscripts lose their
  position (for example `P^2_{00}` comes out as `P2 00`). Answers are still good because the model
  reconstructs notation, but excerpts shown under answers can look garbled. A layout-aware or
  math-aware extractor would help.
- **Citations are requested, not verified.** A post-check that every `[n]` exists, or a
  structured-output answer format, would make them reliable.
- **No reranking.** A reranker over the top 20 vector hits would likely improve precision.
- **No conversation memory.** Adding it needs query rewriting so follow-up questions retrieve the
  right passages.
- **Rebuilds are all-or-nothing.** File hashes are already in the manifest, so incremental
  updates could be added.
- **Model churn.** Defaults will age; `doctor --live` detects it, but the defaults need updating
  by hand.
