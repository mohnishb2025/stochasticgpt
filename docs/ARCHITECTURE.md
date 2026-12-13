# Architecture

This document describes how StochasticGPT is built: its components, technologies, models, data
flows, and the reasoning behind the main decisions. Every statement refers to code in this
repository; file and symbol names are given so each one can be checked. The data structures and
file formats are covered in [DATA_MODEL.md](DATA_MODEL.md).

## 1. Scope

**What it does**

- Reads a folder of course PDFs, detects each one's chapter number and title, extracts text page
  by page, splits it into chunks, embeds the chunks with their chapter heading, and saves a
  vector index to disk.
- Answers a question by retrieving the most similar chunks (only from the named chapter when the
  question names one) and asking a chat model to explain the answer step by step from those
  chunks only, citing them by number. The model also gets the list of indexed chapters.
- Understands follow-up questions in the web app: earlier turns of the conversation are sent to
  the model, and a follow-up such as "explain this process" is rewritten into a standalone
  search query before retrieval.
- Logs each question, what was retrieved, the answer and user feedback to a local file, and
  summarises that log with `stochasticgpt report`.
- Offers two front ends over the same code: a Streamlit web app and a command line tool.

**What it does not do** (none of this exists in the code)

- No user accounts, authentication, or multi-tenant separation. It is a local, single-user app.
- No database server of any kind. Persistent state is three index files and one log file (see
  DATA_MODEL.md).
- No long-term memory. The web app remembers only the current browser session's conversation
  (lost on reload), and sends at most the last `STOCHASTICGPT_HISTORY_TURNS` turns (default 3);
  `stochasticgpt ask` answers one question.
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
        core["stochasticgpt package<br/>service · ingest · vectorstore · tutor · providers ·<br/>interactions · report · config"]
        pdfs[("data/textbook/<br/>course PDFs")]
        idx[("index/<br/>index.faiss · chunks.jsonl · manifest.json")]
        logs[("logs/<br/>interactions.jsonl")]
        env[(".env<br/>API key, settings")]
    end
    nvidia["NVIDIA API<br/>integrate.api.nvidia.com/v1<br/>embedding model + chat model"]

    student -->|browser :8501| ui
    student -->|terminal| cli
    ui --> core
    cli --> core
    core -->|read| pdfs
    core <-->|write on ingest / read on start| idx
    core <-->|append per question / read by report| logs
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
    app --> interactions
    cli --> interactions
    cli --> report["report.py<br/>log summary"]
    report --> ingest
    cli --> evals["evals.py<br/>eval runner"]
    evals --> tutor
    evals --> report
    evals --> interactions
    service["service.py<br/>build_index · load_tutor · answer"] --> ingest
    service --> vectorstore
    service --> tutor
    service --> providers
    service --> interactions["interactions.py<br/>JSONL log"]
    interactions --> vectorstore
    tutor["tutor.py<br/>prompt · retrieve · stream"] --> vectorstore
    tutor --> ingest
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
| `ingest.py` | Find PDFs, extract page text with pypdf, detect chapter number and title, split pages into chunks, hash files. | `find_pdfs`, `load_pages`, `detect_chapter`, `split_pages`, `ingest_directory`, `document_order`, `Page`, `Chunk`, `SourceFile`, `IngestResult` |
| `vectorstore.py` | Embed chunks (with their heading) into a FAISS index; save, load and validate the index directory; similarity search, optionally limited to chapters; staleness check. | `VectorStore.build/save/load/search/chapters`, `embedding_text`, `Manifest`, `Hit`, `read_manifest`, `changed_sources`, `StoreError` and subclasses |
| `providers.py` | Build the NVIDIA embedding and chat clients; list the public model catalog; classify and explain API failures. | `make_embeddings`, `make_chat_model`, `list_catalog_models`, `is_api_error`, `explain_api_error` |
| `tutor.py` | Prompt construction (including the contents list), chapter detection in questions, retrieval, and streaming of the answer. | `SYSTEM_PROMPT`, `build_messages`, `contents_list`, `mentioned_chapters`, `source_label`, `Tutor.retrieve/stream/ask`, `Answer` |
| `service.py` | The operations both front ends need. | `build_index`, `load_tutor`, `answer`, `open_log`, `NoDocumentsError` |
| `interactions.py` | Append-only JSON Lines log of questions and feedback. | `InteractionLog`, `Interaction`, `Feedback`, `source_record` |
| `report.py` | Turn the log into a plain-text list of things to improve. | `build_report`, `says_material_missing`, `DEFAULT_WEAK_SCORE` |
| `evals.py` | Load labelled eval cases, run them through the tutor, score retrieval and answers, ask a judge model, summarise and compare runs, draft cases from the log. | `load_cases`, `run_case`, `retrieval_scores`, `answer_checks`, `judge_messages`, `parse_judgement`, `summarize`, `render_summary`, `cases_from_log` |
| `cli.py` | `stochasticgpt ingest/ask/doctor/report/eval/eval-import/ui` commands and error-to-exit-code handling. | `main`, `build_parser`, `cmd_*` |
| `app.py` | Streamlit page: sidebar (index status and build, logging note), chat, sources, feedback buttons. | `main`, `sidebar`, `show_sources`, `feedback_controls`, `get_tutor`, `get_log` |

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
        I->>I: detect_chapter(first page): number + title, or file-name title
        I->>I: sha256_file()
        Note over I: unreadable or text-less files<br/>go to IngestResult.skipped
    end
    I->>I: split_pages(): split each page separately, copy chapter + title to chunks
    I-->>S: IngestResult(chunks, files, skipped)
    alt no chunks
        S-->>FE: NoDocumentsError (lists skipped files)
    end
    S->>V: VectorStore.build(chunks, embeddings, ...)
    loop batches of 64 chunks
        V->>N: embed_documents(heading + text per chunk)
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

**Chapter headings.** Most pages never say which chapter they belong to. Before chapter
detection, asking "Tell me about chapter 8" retrieved one chapter-8 excerpt and three from
chapter 4, and "Which chapters do you have?" retrieved chapter 1, chapter 4 and appendix pages,
so the model answered that it had only those. `detect_chapter` reads the chapter from each PDF's
first page (all 11 textbook chapters were detected), and `embedding_text` puts the heading
("Chapter 8: Queueing Theory") in front of every chunk before embedding. With headings alone,
chapter-8 questions retrieved 3 of 4 excerpts from chapter 8 and "chapter 5" / "chapter 10"
questions 4 of 4; the chapter filter in the next section makes it 4 of 4 for any named chapter.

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

    U->>FE: question (+ earlier turns in the web app)
    FE->>T: service.answer() → rewrite(question, history)
    opt follow-up (history and needs_rewrite)
        T->>C: invoke(REWRITE_PROMPT + conversation + question)
        C-->>T: <query>standalone question</query>
    end
    FE->>T: retrieve(question, search_query)
    T->>T: mentioned_chapters(question): "chapter 8" → {8}
    T->>V: search(search_query, embeddings, top_k, chapters)
    V->>E: embed_query(search_query)
    E-->>V: query vector
    V->>V: L2-normalise, IndexFlatIP.search, keep named chapters
    V-->>T: list[Hit] (best first)
    T-->>FE: hits
    FE->>T: stream(question, hits)
    alt no hits
        T-->>FE: NO_CONTEXT_ANSWER (chat model not called)
    else
        T->>C: stream([SystemMessage(rules + contents), earlier turns, HumanMessage(excerpts + question)])
        loop tokens
            C-->>T: chunk
            T-->>FE: text (written to terminal / st.write_stream)
        end
    end
    FE-->>U: answer, numbered sources [n] chapter · PDF page · file · score, feedback buttons (web)
    FE->>FE: service.answer() appends the interaction to logs/interactions.jsonl
```

**Retrieval.** `VectorStore.search` embeds the question, normalises it, and asks the flat FAISS
index for the `top_k` (default 4) highest inner products, which are cosine similarities. Search is
exact; nothing is approximated.

**Chapter filter.** `mentioned_chapters` finds chapter references such as "chapter 8", "Ch. 4",
"ch8" or "chapters 4 and 6" (a regular expression) and keeps those that exist in the index. When there are any,
`search` ranks every vector and returns only chunks from those chapters. A chapter number alone
carries almost no meaning for an embedding model, so this filter, rather than the vector, decides
which chapter is searched. A reference to a chapter that is not indexed ("chapter 12") falls back
to a normal search, and the contents list lets the model say it has no such chapter.

**Prompt.** `build_messages` numbers the excerpts `[1]..[k]` and labels each with its chapter
heading and PDF page (`source_label`, falling back to the file name). `SYSTEM_PROMPT` tells the
model to answer only from the excerpts, to say so when they are insufficient, to explain step by
step for a college student, to write LaTeX, to cite excerpts by number only, and to answer
questions about available chapters from the contents list (`contents_list`) appended to the
system message. With that list, "What chapters do you have?" is answered with all 11 chapters
and the appendix. It also tells the model not to list the excerpts or repeat their labels, since
the app shows sources itself: in a browser test both answers opened with a copy of the excerpt
labels, and after this rule none of four test answers did. Numbers replaced file-name labels after a small test: with
file-name labels the model cited a file that was not among the excerpts and a page that had not
been retrieved; with numbers, the same kind of questions produced only numbers that existed. The
front ends print the same numbering next to each source. Citation is an instruction, not an
enforced check: the model can still omit citations.

**Streaming.** `Tutor.stream` yields text as it arrives. The CLI prints it; the web app passes the
generator to `st.write_stream`. `_text` keeps only text parts when a model returns structured
content blocks.

**Follow-up questions.** Search only sees the words of the question, so in the first logged
session four of ten questions failed because they pointed back to earlier turns ("what are
different aspects of this chapter?", "explain this process to me like i am a three year old").
`service.answer` now passes the conversation (`Turn` objects, from `conversation_turns` in the
web app) to the tutor:

1. `Tutor.rewrite` decides whether the question depends on the conversation (`needs_rewrite`:
   four words or fewer, or a word that points back such as "this", "that", "it", "last",
   including swapped-letter typos like "thsi"). If so, one extra model call with `REWRITE_PROMPT`
   (rules plus four worked examples) and the last `history_turns` turns returns a standalone
   query in `<query>` tags. A reply without tags, an empty or overly long one, or one that just
   repeats an earlier question is discarded and the original question is searched.
2. The rewrite is used only for searching. Chapters filter the search only when the user typed
   them, and the answer model sees the earlier turns and the original question, not the rewrite.
   A wrong rewrite can therefore cost a worse set of excerpts, but cannot change what the
   question is taken to mean.

These rules came from replaying the logged session against the real models. Earlier versions
rewrote every follow-up, took the filter chapter from the rewrite, and showed the rewrite to the
model. Between them they turned the standalone "go into detail of chapter 3" into the previous
question about chapter 11, answered two meta-questions instead of rewriting them, and read
"that last chapter" as "chapter 8". Final replay, best-excerpt chapters for each logged follow-up:

| Logged question | Before | After |
|---|---|---|
| "what are differentr aspects of thsi chapter?" (after chapter 11) | chapters 4, 1, 7, 5 (0.28) | chapter 11 ×4 (0.49) |
| "explain this process to me like i am a three yesr old?" (after chapter 3) | chapters 2, 11, 1, appendix (0.22) | chapter 3 ×4 (0.58) |
| "sorry of chapter 11?" | chapter 11 ×4 (0.30) | chapter 11 ×4 (0.48) |
| "go into detail of chapter 3??" | chapter 3 ×4 (0.28) | unchanged, not rewritten |
| "what is that last chapter you have for the textbook?" | mixed (answered from the contents list) | rewritten to "What is the last chapter of the textbook?" |

A rewrite took 0.7-1.8 seconds in these runs.

**Logging.** Both front ends call `service.answer`, which wraps rewriting, retrieval and the
stream: it times each, classifies the outcome (`answered`, `no_context`, `empty_reply`,
`interrupted` when the stream was abandoned, `error`), records the search query and how many
earlier turns were sent, and writes one `Interaction` record when the stream finishes, fails or
is abandoned (a rewrite or retrieval failure is recorded too, then re-raised). `interrupted` was
added after a logged answer was saved as only "# What Are Markov Ch" yet counted as answered:
the page had been reloaded mid-answer. In the web app, `feedback_controls` shows `st.feedback` thumbs under each answer
and, after a thumbs down, a comment box; each change writes a `Feedback` record. Logging is local,
on by default, and controlled by `STOCHASTICGPT_LOGGING` / `STOCHASTICGPT_LOG_FILE`.

**Report.** `stochasticgpt report` (`report.build_report`) reads the log and prints: an overview
(question count, sessions, outcomes, median and 90th-percentile response time); thumbs-down
answers with comments; questions whose best excerpt scored below `--weak-score` (default 0.25,
chosen from the scores observed in section 11); answers whose wording says the material was
missing (a regular expression, so it is labelled as a heuristic); errors, empty and interrupted
replies; and which chapter supplied the best excerpt, plus chapters never retrieved. Listed
follow-ups show what they were searched as, and the overview counts questions asked with
earlier turns and how many were rewritten.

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
- **Conversation:** `st.session_state.messages`, per browser session, display only; each
  assistant message keeps its interaction id for the feedback buttons.
- **Log:** one `InteractionLog` per server process (`get_log`, `st.cache_resource`); a lock
  serialises appends from concurrent sessions.
- **Settings and `.env`:** read when the CLI starts or when the Streamlit script runs. Because
  `load_dotenv` does not overwrite variables that are already set, editing `.env` takes effect in
  the web app after restarting it.

## 10. Testing

| Layer | How | Files |
|---|---|---|
| Unit | Settings parsing and validation; page extraction and chunking; vector store build/save/load/search, file schemas, mismatch and staleness checks; prompt construction; error classification. | `tests/test_config.py`, `test_ingest.py`, `test_vectorstore.py`, `test_tutor.py`, `test_providers.py` |
| Eval system | Case file validation (and that the committed `evals/cases.jsonl` is valid), retrieval scores, answer checks per kind, judge reply parsing, `run_case` with and without judge, error and rate-limit handling, summaries, the `eval` and `eval-import` commands, drafts from the log. | `tests/test_evals.py` |
| Follow-ups | `needs_rewrite`, rewrite prompt and reply cleaning (tags, rejects), history window, earlier turns in the prompt, rewrite used for search only, typed chapters only filter, logging of search query and history, web app follow-up end to end. | `tests/test_followups.py`, `tests/test_app.py` |
| Chapters | Chapter detection (textbook-style title pages, appendix and fallbacks), chapter fields on files and chunks, headings in embedded text, v1 index rejection, chapter references in questions, chapter-filtered retrieval, contents list in the prompt. | `tests/test_chapters.py` |
| Log and report | Log round trip, disabled log, malformed lines, write failures; `service.answer` outcomes (answered, empty reply, no context, errors in retrieval and streaming); every report section. | `tests/test_interactions.py`, `tests/test_report.py` |
| CLI end to end | `main([...])` with fake models: ingest then ask (logged), report, logging off, doctor, error exits, `ui` argument pass-through. | `tests/test_cli.py` |
| Web app | The real `app.py` driven headlessly with `streamlit.testing.v1.AppTest`: missing key, empty index, build index, ask, API error, question and feedback logging. | `tests/test_app.py` |
| Live | Builds an index and asks a question against the real NVIDIA API. Skipped unless `STOCHASTICGPT_LIVE_TESTS=1`. | `tests/test_live.py` |

The offline tests use `KeywordEmbeddings` (bag-of-words vectors, so related texts really are
closer) and `RecordingChatModel` (fixed reply, records prompts) from `tests/conftest.py`, and
generate small PDFs with `make_pdf`. They make no network calls: the suite was run with all
HTTP(S) traffic pointed at a closed local port and passed.

### Eval system (`stochasticgpt eval`)

Tests prove the code does what it was written to do; the eval measures how well the tutor
answers. `evals.py` runs every case in `evals/cases.jsonl` (39 labelled questions: 22 topic
questions, 2 per chapter; 3 chapter questions; 6 follow-ups, two of them from the usage log; 2
contents questions; 6 off-syllabus questions) through the real tutor and records:

- **Retrieval:** whether an expected chapter was among the excerpts (`ret.hit`), the share of
  excerpts from expected chapters (`ret.prec`), and the mean reciprocal rank of the first right
  excerpt (`MRR`). Labels were checked against the textbook: each topic's key term occurs mainly in
  its expected chapter, which is how two labels were corrected before the first run.
- **Answer checks:** `not_empty`, `valid_citations`, `cites_excerpts`, `no_label_list`,
  `mentions_required` (contents questions), `says_not_covered` (off-syllabus questions: the
  judge's `declined` verdict when the judge ran, otherwise the wording check
  `says_material_missing`).
- **Judge** (`--judge`): a second model gets the chapter list, the question, the excerpts and the
  answer, and returns 1-5 scores for grounded, answers the question and clarity, plus whether the
  answer declined, as JSON. `nvidia/nemotron-3-ultra-550b-a55b` is used as the judge: it was the largest model in the
  catalog that answered quickly with valid JSON for this key (`mistral-large-4` timed out;
  `glm-5.3-flash` took 56 s per grade). It is from
  the same model family as the default chat model, so some family bias is possible.

Running it found problems in the eval itself, all fixed before the results below. The judge
did not see the chapter list, so it scored correct "which chapters" answers as ungrounded (1/5).
The refusal wording check kept missing honest refusals: "there is no material that explains
...", then "The question is outside the course material" (the phrase the new prompt asks for),
then GLM's "I can’t answer this" (curly apostrophe), "isn't covered" and "outside my scope".
That is why the judge's verdict now decides for off-syllabus cases. `stochasticgpt eval
--rescore` re-applies changed checks to saved answers without calling any model, which is how
the runs below were re-checked. Across the 64 in-scope answers of the baseline and GLM runs, the
final wording check flagged one: a GLM answer noting "The excerpt doesn't include the
surrounding setup", a remark about partial coverage.

Baseline, default configuration and the original prompt (`nvidia/nemotron-3.5-lightning-30b-a3b`,
thinking off, `top_k` 4), one run:

| Kind | n | ret.hit | ret.prec | MRR | cites_excerpts | says_not_covered | judge g / a / c | median s |
|---|---|---|---|---|---|---|---|---|
| overall | 36 | 100% | 90% | 0.98 | 23% | 33% | 4.67 / 4.86 / 4.67 | 6.8 |
| single | 22 | 100% | 91% | 0.98 | 18% | - | 5.00 / 5.00 / 4.68 | 5.8 |
| chapter | 3 | 100% | 100% | 1.00 | 33% | - | 3.67 / 4.67 / 4.00 | 10.4 |
| followup | 6 | 100% | 83% | 1.00 | 33% | - | 5.00 / 5.00 / 4.83 | 10.3 |
| contents | 2 | - | - | - | - | - | 5.00 / 5.00 / 5.00 | 6.0 |
| out_of_scope | 3 | - | - | - | - | 33% | 2.33 / 3.67 / 4.67 | 7.1 |

`not_empty`, `valid_citations`, `no_label_list` and `mentions_required` passed for every case.
What this says:

- Retrieval is not the weak point: the right chapter came back for every case.
- The tutor often does not cite: only 23% of answers contain an `[n]` citation, although the
  judge rates the content as grounded. Short factual answers ("What is Little's law?") were
  correct but uncited.
- It answers off-syllabus questions from general knowledge: "What is the capital of France?" got
  "Paris is the capital of France." In this run it declined 1 of 3 off-syllabus questions; in the
  run before the eval fixes it declined backpropagation and PostgreSQL, so this varies between runs.
  `--repeat` averages over runs.

**First fix, measured.** Two rules were added to `SYSTEM_PROMPT`: questions not about the course
must not be answered from general knowledge (say it is outside the course material and name a
related topic), and every statement or formula taken from an excerpt must be cited, with at
least one citation in every answer. When the best excerpt scores below `WEAK_MATCH_SCORE` (0.25;
off-syllabus eval questions scored 0.12-0.25, in-scope ones 0.23 and up), the user message also
says the excerpts match only weakly. Three more off-syllabus cases were added first, so the fix
was measured on six. Results (one run each, judge `nemotron-3-ultra`):

| Run | Cases | Cites excerpts | Declines off-syllabus | valid_citations | Judge g / a / c | Median s | Errors |
|---|---|---|---|---|---|---|---|
| Nemotron Lightning, original prompt | 36 | 23% | 33% (3 cases) | 100% | 4.67 / 4.86 / 4.67 | 6.8 | 0 |
| Nemotron Lightning, new prompt | 39 | 84% | 100% (6 cases) | 97% | 4.90 / 5.00 / 4.72 | 6.7 | 0 |
| GLM 5.3 Flash, original prompt | 36 | 97% | 100% (3 cases) | 100% | 4.88 / 4.88 / 4.88 | 30.0 | 2 timeouts, 1 empty answer |

Retrieval was the same in all three (100% hit, 90% precision). Off-syllabus declines measured
twice on the six cases with the wording check: 7 of 12 before the change, 11 of 12 after (the
miss is "write a Python function that sorts a list", which the model answered with the
quicksort algorithm the textbook analyses, citing it).

**Model choice.** `z-ai/glm-5.3-flash` (the only GLM model in NVIDIA's catalog) cited more
consistently with the original prompt, but it is a reasoning model: it needed `--max-tokens
8192` (with 2048 it returned no text), took a median 30 s per answer, timed out twice at the
client's 60 s limit, and once returned no text even with 8,192 tokens. With the new prompt,
Nemotron Lightning matches it on these measures at about a quarter of the time, so it stays the
default. GLM was not re-run with the new prompt. `moonshotai/kimi-k3.1-pro` is listed in the
catalog but returned HTTP 404 for this key, so it could not be evaluated.

Still open: 5 of the 31 in-scope answers (16%) carry no citation, and one compared two chapters with an invalid
citation number.

## 11. Scale and performance

| Quantity | Value | Source |
|---|---|---|
| Course textbook | 12 PDFs, 752 pages → 1,833 chunks | real ingest |
| Index size | `index.faiss` 15.0 MB, `chunks.jsonl` 1.8 MB | real ingest |
| Ingest time | about 75 s (text extraction + embedding calls) | real ingest, one laptop |
| Answer time (CLI) | about 11 s per answer for step-by-step answers | two real questions |
| Answer time (web app, real use) | median 4.4 s, 90th percentile 14.1 s | first 10 logged questions |
| Follow-up rewrite | 0.7-1.8 s extra per rewritten question | replay of the logged session |
| Search cost | `num_chunks × dimension` multiply-adds per question (about 3.8 million here) | `IndexFlatIP` |
| Memory | about `num_chunks × dimension × 4` bytes for vectors (about 15 MB here) | `IndexFlatIP` |
| Retrieval scores (best excerpt) | specific questions with the right passage about 0.28-0.63; short "explain chapter 8" questions 0.24-0.32 even when right; off-target retrievals seen while debugging 0.13-0.23 | real questions, `nvidia/nemotron-3.5-embed-1b` |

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
- The interaction log stores every question and answer in plain text on disk (`logs/`,
  git-ignored). Anyone using a shared copy of the app should be told; `STOCHASTICGPT_LOGGING=off`
  disables it.

## 13. Decisions and trade-offs

| Decision | Alternatives | Why this one | Cost |
|---|---|---|---|
| Own small vector store over FAISS (`vectorstore.py`) | `langchain_community.vectorstores.FAISS`; a vector database server | No dependency on a package being sunset; no pickle; explicit manifest with model and file hashes; about 220 lines that are fully tested. | Features such as metadata filtering are written by hand (the chapter filter is). |
| Exact flat index | IVF, HNSW | Corpus is small; exact; nothing to tune or train. | Linear search cost (irrelevant at this size). |
| Chunk within pages | Chunk across the whole document | Exact page citation for every chunk. | Passages spanning a page break are split. |
| Hosted NVIDIA models | Local models (e.g. via Ollama) | No GPU needed; free tier; strong models. | Needs network and a key; models get retired; text leaves the machine. |
| Thinking off by default | Reasoning on | Faster first token; no empty answers from exhausted budgets. | Possibly weaker multi-step derivations; `STOCHASTICGPT_THINKING=on` restores it. |
| Numbered citations | File-name citations | In a small test, file-name labels produced wrong citations and numbers did not. | The reader maps numbers to the sources list. |
| Full rebuild on change | Incremental add/remove | Simple, always consistent. | Re-embeds everything (about 75 s for the textbook). |
| Chapter heading in the embedded text, plus a filter for named chapters | Heading only; filter only; separate chapter classifier | Heading helps every question about a chapter's topic; the filter makes explicit "chapter N" questions exact. Both measured (section 6). | Index format changed (v2), so old indexes must be rebuilt; the filter ranks every vector. |
| Eval with deterministic checks plus an optional model judge | Judge only; human grading only | Retrieval and format checks are exact and free; the judge covers what checks cannot (groundedness, clarity), and its comment per answer allows spot checks. | Judge calls cost time and can be wrong or biased. |
| Local JSON Lines log | A database; a hosted analytics service | No server, readable with any tool, nothing leaves the machine. | One file grows without limit; no multi-machine aggregation. |
| Rewrite follow-ups for search only, gated by `needs_rewrite` | Send history without rewriting; rewrite every question; use the rewrite in the prompt and chapter filter | Measured on the logged session (section 7): fixes the follow-ups without touching standalone questions, and a bad rewrite cannot change the answer's reading of the question. | One extra model call (about 1 s) per follow-up; the gate is a word list and can miss a follow-up. |

## 14. Known limitations and what to revisit

- **Math extraction.** pypdf flattens typeset math: superscripts and subscripts lose their
  position (for example `P^2_{00}` comes out as `P2 00`). Answers are still good because the model
  reconstructs notation, but excerpts shown under answers can look garbled. A layout-aware or
  math-aware extractor would help.
- **Citations are requested, not verified.** A post-check that every `[n]` exists, or a
  structured-output answer format, would make them reliable.
- **No reranking.** A reranker over the top 20 vector hits would likely improve precision.
- **Follow-up handling is heuristic.** `needs_rewrite` is a word list (plus swapped-letter
  typos), so a follow-up phrased without any pointing word ("now the continuous version")
  longer than four words is searched as typed. Conversation memory lasts only for the browser
  session, and earlier answers' citation numbers refer to excerpts that are no longer shown to
  the model.
- **Rebuilds are all-or-nothing.** File hashes are already in the manifest, so incremental
  updates could be added.
- **Model churn.** Defaults will age; `doctor --live` detects it, but the defaults need updating
  by hand.
- **Chapter detection relies on the textbook's layout.** A PDF whose first page is not "title,
  then `N.1` heading" is listed under its file name and gets no chapter number, so "chapter N"
  questions cannot be filtered to it. Chapter references are found with a regular expression:
  "chapter 8", "ch. 8", "ch8" and lists such as "chapters 4 and 6" work; spelled-out numbers
  ("chapter eight") are not recognised.
- **The report's thresholds are heuristics.** The weak-retrieval cutoff depends on the embedding
  model, and "material was missing" is detected by wording. They point at questions to read, not
  verdicts.
- **The eval set is small and runs are noisy.** 36 cases, mostly one per topic; one run can flip
  an off-syllabus answer between declining and answering. Use `--repeat` before trusting small
  differences, and grow the set from the log with `eval-import`.
- **The judge is a model too.** It checks answers against the excerpts, not mathematical truth,
  and the default judge shares a model family with the default chat model.
- **The log is never rotated.** It grows by roughly the length of each answer per question.
