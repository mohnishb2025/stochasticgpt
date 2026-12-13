# Data model

Every data structure StochasticGPT uses, in memory and on disk, with the code that defines it.
For how the pieces interact, see [ARCHITECTURE.md](ARCHITECTURE.md).

**What is deliberately absent:** there is no relational or document database, no database
server, and no hosted vector database. All persistent state is three files in one directory
(the [index](#on-disk-index)), one append-only log file (the
[interaction log](#interaction-log)), plus the user's PDFs and `.env` file. The vector store is
the FAISS library running inside the Python process.

## In-memory types

All are Python dataclasses. Arrows show which type is built from which.

```mermaid
classDiagram
    direction LR
    class Settings {
      api_key: str | None  (hidden from repr)
      chat_model: str
      embedding_model: str
      data_dir: Path
      index_dir: Path
      chunk_size: int
      chunk_overlap: int
      top_k: int
      temperature: float
      max_tokens: int
      thinking: str
      history_turns: int
      logging: bool
      log_file: Path
    }
    class Page {
      source: str
      page: int
      text: str
    }
    class Chunk {
      id: int
      source: str
      page: int
      text: str
      chapter: int | None
      title: str
      heading (property)
    }
    class SourceFile {
      file: str
      sha256: str
      pages: int
      chapter: int | None
      title: str
      heading (property)
    }
    class IngestResult {
      chunks: list~Chunk~
      files: list~SourceFile~
      skipped: list~tuple~
    }
    class Manifest {
      schema_version: int
      embedding_model: str
      dimension: int
      chunk_size: int
      chunk_overlap: int
      num_chunks: int
      created_at: str
      documents: list~SourceFile~
    }
    class Hit {
      chunk: Chunk
      score: float
    }
    class Answer {
      question: str
      text: str
      sources: list~Hit~
      search_query: str
    }
    class Turn {
      question: str
      answer: str
    }
    class Interaction {
      id: str
      timestamp: str
      question: str
      interface: str
      session_id: str
      sources: list~dict~
      answer: str
      outcome: str
      error: str | None
      search_query: str
      history_turns: int
      rewrite_ms: int
      retrieval_ms: int
      answer_ms: int
    }
    class Feedback {
      interaction_id: str
      rating: str | None
      comment: str
      timestamp: str
    }
    Page --> Chunk : split_pages()
    Chunk --> IngestResult
    SourceFile --> IngestResult
    IngestResult --> Manifest : VectorStore.build()
    Chunk --> Hit : VectorStore.search()
    Hit --> Answer : Tutor.ask()
    Hit --> Interaction : service.answer()
    Turn --> Answer : Tutor.ask(question, history)
    Interaction --> Feedback : interaction_id
```

| Type | Defined in | Produced by | Meaning |
|---|---|---|---|
| `Settings` | `src/stochasticgpt/config.py` | `Settings.from_env()` | Every tunable value. Frozen, validated in `__post_init__`; `api_key` is declared with `repr=False` so it never appears in logs or tracebacks. |
| `Page` | `src/stochasticgpt/ingest.py` | `load_pages()` | Text of one PDF page. `source` is the path relative to the data directory with `/` separators; `page` is the 1-based page index inside that PDF file. Pages with no extractable text are not created. |
| `Chunk` | `src/stochasticgpt/ingest.py` | `split_pages()` | The unit that is embedded and retrieved. `id` is its row number in the FAISS index. Each chunk comes from exactly one page, so every retrieved chunk has an exact file and page. `chapter` and `title` are copied from its file's `SourceFile`; `heading` is "Chapter 8: Queueing Theory", or just the title when there is no chapter number. |
| `SourceFile` | `src/stochasticgpt/ingest.py` | `ingest_directory()` | One PDF that went into the index: relative path, SHA-256 of the file bytes, total page count, and the chapter number and title found by `detect_chapter()` (see below). Stored in the manifest. |
| `IngestResult` | `src/stochasticgpt/ingest.py` | `ingest_directory()` | Output of reading a folder: the chunks, the files used, and `(file, reason)` pairs for files that were skipped. |
| `Manifest` | `src/stochasticgpt/vectorstore.py` | `VectorStore.build()` | Describes how an index was built. Serialised as `manifest.json`. |
| `Hit` | `src/stochasticgpt/vectorstore.py` | `VectorStore.search()` | A retrieved chunk and its cosine similarity to the question (range -1 to 1, higher is closer). |
| `Answer` | `src/stochasticgpt/tutor.py` | `Tutor.ask()` | The question, the full answer text, the hits the answer was generated from, and `search_query` (the question, or its standalone rewrite for a follow-up). |
| `Turn` | `src/stochasticgpt/tutor.py` | `conversation_turns()` in `app.py` | One earlier question and its answer. A list of them, oldest first, is the conversation history passed to `service.answer()` and `Tutor`. |
| `Interaction` | `src/stochasticgpt/interactions.py` | `service.answer()` | One logged question. See [Interaction log](#interaction-log). |
| `Feedback` | `src/stochasticgpt/interactions.py` | the web app's feedback buttons | A rating and optional comment on a logged question. |

**Chapter detection** (`detect_chapter()` in `ingest.py`). A textbook chapter's first page starts
with its title, then its first section heading, for example `Queueing Theory` then
`8.1 Introduction`. The number comes from the first line matching `N.1 ...` (one or two digits)
within the first seven lines, and the title is the lines above it joined with spaces (at most 100
characters). A file that does not follow this pattern, such as the appendix, gets
`chapter = None` and a title made from its file name (`title_from_filename()`). On the course
textbook all 11 chapters were detected and the appendix fell back to "Appendix".

Page numbers are **PDF page indices**, counted from 1 in each file. They match what a PDF viewer
shows in its page box, not necessarily the page number printed on the page.

## On-disk index

`stochasticgpt ingest` (or the app's **Build index** button) writes three files to the index
directory (`index/` by default, `STOCHASTICGPT_INDEX_DIR` to change it). The layout and the
constants naming the files are in `src/stochasticgpt/vectorstore.py`.

```
index/
├── index.faiss     the vectors
├── chunks.jsonl    the text and source of each vector
└── manifest.json   how the index was built
```

The three files are tied together by position:

```
vector i in index.faiss  ⇔  line i of chunks.jsonl  ⇔  Chunk.id == i
```

### `index.faiss`

- A FAISS `IndexFlatIP` (exact, brute-force inner-product search), created in
  `VectorStore.build()`.
- Every vector is L2-normalised before it is added and before a query is searched (`_normalise`),
  so the inner product equals cosine similarity.
- Each vector embeds `embedding_text(chunk)`: the chunk's heading on the first line, then its
  text (for example `Chapter 8: Queueing Theory` followed by the page text). Page text rarely
  says which chapter it belongs to; the heading lets "summarise chapter 8" match chapter 8. The
  heading is only in the vector: `chunks.jsonl` stores the original text.
- Vector type: `float32`; dimension = `manifest.dimension` (2048 for the default embedding model
  `nvidia/nemotron-3.5-embed-1b`); vector count = `manifest.num_chunks`.
- Written with `faiss.serialize_index()` and plain file I/O, read back with
  `faiss.deserialize_index()`. (`faiss.write_index()` cannot open non-ASCII paths on Windows; a
  test saves and loads an index under such a path.)
- A flat index stores the raw vectors, so the file is about `num_chunks × dimension × 4` bytes.
  The course textbook (1,833 chunks × 2048 dimensions) produced a 15,015,981-byte file.

### `chunks.jsonl`

JSON Lines, UTF-8, one object per chunk in `id` order. Fields are exactly those of `Chunk`:

| Field | Type | Meaning |
|---|---|---|
| `id` | integer | Row in the FAISS index; equals the line number counted from 0. |
| `source` | string | PDF path relative to the data directory, `/`-separated. |
| `page` | integer | 1-based PDF page index. |
| `text` | string | The chunk text (at most `chunk_size` characters). |
| `chapter` | integer or null | Chapter number of the source PDF, null if none was detected. |
| `title` | string | Title of the source PDF (chapter title, or one made from the file name). |

Example line (made-up text):

```json
{"id": 0, "source": "chapter5.pdf", "page": 1, "text": "The exponential distribution is memoryless...", "chapter": 5, "title": "The Exponential Distribution and the Poisson Process"}
```

This file holds text extracted from your PDFs, which is why `index/` is git-ignored.

### `manifest.json`

| Field | Type | Meaning |
|---|---|---|
| `schema_version` | integer | Format version of the index directory. Currently `2` (`SCHEMA_VERSION`). Version 2 added `chapter` and `title` and embeds chunk headings; version 1 indexes must be rebuilt. |
| `embedding_model` | string | Model id used to embed the chunks. |
| `dimension` | integer | Length of each vector. |
| `chunk_size` | integer | `STOCHASTICGPT_CHUNK_SIZE` at build time. |
| `chunk_overlap` | integer | `STOCHASTICGPT_CHUNK_OVERLAP` at build time. |
| `num_chunks` | integer | Number of vectors and of lines in `chunks.jsonl`. |
| `created_at` | string | UTC build time, ISO 8601 with seconds, e.g. `2026-12-13T03:00:09+00:00`. |
| `documents` | array | One `{"file", "sha256", "pages", "chapter", "title"}` object per PDF indexed (see `SourceFile`). |

Example, from the real textbook build (document list shortened):

```json
{
  "schema_version": 2,
  "embedding_model": "nvidia/nemotron-3.5-embed-1b",
  "dimension": 2048,
  "chunk_size": 1000,
  "chunk_overlap": 150,
  "num_chunks": 1833,
  "created_at": "2026-12-13T03:48:43+00:00",
  "documents": [
    {"file": "Chapter_1.pdf", "sha256": "<64 hex characters>", "pages": 19,
     "chapter": 1, "title": "Introduction to Probability Theory"}
  ]
}
```

A test (`test_manifest_and_chunk_files_follow_the_documented_schema` in
`tests/test_vectorstore.py`) checks that the files contain exactly the fields listed above.

### Write order and validation

`VectorStore.save()` deletes any old `manifest.json` first, writes `index.faiss` and
`chunks.jsonl`, and writes `manifest.json` last. A build interrupted half way therefore leaves no
manifest, and `read_manifest()` reports "no index" instead of loading a broken one.

`VectorStore.load()` refuses an index when:

| Check | Error |
|---|---|
| `manifest.json` is missing | `IndexNotFoundError` |
| `schema_version` is not `2` | `IndexMismatchError` |
| `embedding_model` differs from the configured `STOCHASTICGPT_EMBEDDING_MODEL` (vectors from different models are not comparable) | `IndexMismatchError` |
| the FAISS index and `chunks.jsonl` hold different numbers of entries | `IndexMismatchError` (raised by the `VectorStore` constructor) |

`VectorStore.search()` additionally raises `IndexMismatchError` if the query vector's dimension
differs from the index's. Each error message tells the user to run `stochasticgpt ingest`.

### Staleness

`changed_sources(manifest, data_dir)` compares the manifest's `documents` with the PDFs currently
in the data directory and returns files that were added, removed, or whose SHA-256 changed. The
web app's sidebar shows them as a warning and `stochasticgpt doctor` reports the index as out of
date. Nothing is rebuilt automatically, and there is no incremental update: a rebuild re-reads
and re-embeds every PDF.

## Data sent to the model API

Requests go to NVIDIA's OpenAI-compatible API at `https://integrate.api.nvidia.com/v1`
(`NVIDIA_BASE_URL` in `config.py`), through the `langchain-nvidia-ai-endpoints` clients built in
`src/stochasticgpt/providers.py`:

Three kinds of request are made:

1. **Embeddings.** `embed_documents()` during ingest (heading plus chunk text, 64 chunks per call from
   `VectorStore.build()`, which the client may split further) and `embed_query()` for each
   question. The client marks the two with `input_type` `"passage"` and `"query"`. `truncate="END"`
   is set so an over-long input is cut instead of failing the request.
2. **Follow-up rewrite.** Only for a question asked with earlier turns that `needs_rewrite()`
   flags: one non-streamed chat request built by `rewrite_messages()`, a system message
   (`REWRITE_PROMPT`: rules and four worked examples) and a user message:

   ```
   Conversation:
   Student: <earlier question>
   Tutor: <earlier answer, whitespace collapsed, first 600 characters>
   ...
   Latest message: <the question>
   ```

   The reply must contain the standalone query in `<query></query>` tags.
3. **Chat.** One streamed request per question, built by `build_messages()` in
   `src/stochasticgpt/tutor.py`: the system message, then each earlier turn as a user message
   and an assistant message (answers cut to 1,500 characters), then the user message with the
   excerpts and the question:

   - **System message:** `SYSTEM_PROMPT`, the tutoring rules (answer only from the excerpts, explain
     step by step for a college student, LaTeX math, cite excerpts by number, answer "which
     chapters" questions from the list below), followed by the list of indexed documents built by
     `contents_list()`:

     ```
     Course material in the index:
     - Chapter 1: Introduction to Probability Theory
     ...
     - Chapter 11: Simulation
     - Appendix
     ```
   - **Earlier turns** (web app follow-ups only): question, answer, question, answer, ...
   - **User message:** (a label falls back to the file name when a chunk has no heading)

     ```
     Course excerpts:
     <excerpts>
     [1] Chapter 5: The Exponential Distribution and the Poisson Process, PDF page 1
     <chunk text>

     [2] Chapter 4: Markov Chains, PDF page 3
     <chunk text>
     </excerpts>

     Question: <the user's question>
     ```

   Request parameters: `temperature` (`STOCHASTICGPT_TEMPERATURE`), `max_completion_tokens`
   (`STOCHASTICGPT_MAX_TOKENS`), and, unless `STOCHASTICGPT_THINKING=default`,
   `chat_template_kwargs: {"enable_thinking": <bool>}`.

Earlier turns are sent only by the web app, which keeps the conversation of the current browser
session; at most `STOCHASTICGPT_HISTORY_TURNS` turns (default 3) are used, and 0 turns history
off. The rewritten query is used for searching only and is not part of this request.

## Configuration

`Settings.from_env()` maps environment variables to `Settings` fields. Blank or unset variables
keep the default. Invalid values raise `ConfigError` naming the variable.

| Variable | Field | Type | Default | Validation |
|---|---|---|---|---|
| `NVIDIA_API_KEY` | `api_key` | str | none | required by `require_api_key()` when a model client is built |
| `STOCHASTICGPT_CHAT_MODEL` | `chat_model` | str | `nvidia/nemotron-3.5-lightning-30b-a3b` | |
| `STOCHASTICGPT_EMBEDDING_MODEL` | `embedding_model` | str | `nvidia/nemotron-3.5-embed-1b` | |
| `STOCHASTICGPT_DATA_DIR` | `data_dir` | Path | `data/textbook` | |
| `STOCHASTICGPT_INDEX_DIR` | `index_dir` | Path | `index` | |
| `STOCHASTICGPT_CHUNK_SIZE` | `chunk_size` | int | `1000` | ≥ 100 |
| `STOCHASTICGPT_CHUNK_OVERLAP` | `chunk_overlap` | int | `150` | ≥ 0 and < chunk size |
| `STOCHASTICGPT_TOP_K` | `top_k` | int | `4` | 1 to 20 |
| `STOCHASTICGPT_TEMPERATURE` | `temperature` | float | `0.2` | 0.0 to 1.0 |
| `STOCHASTICGPT_MAX_TOKENS` | `max_tokens` | int | `2048` | ≥ 1 |
| `STOCHASTICGPT_THINKING` | `thinking` | str | `off` | `off`, `on` or `default` (case-insensitive) |
| `STOCHASTICGPT_HISTORY_TURNS` | `history_turns` | int | `3` | 0 to 10; 0 disables history and rewriting |
| `STOCHASTICGPT_LOGGING` | `logging` | bool | `on` | `on`/`off`, `true`/`false`, `yes`/`no`, `1`/`0` |
| `STOCHASTICGPT_LOG_FILE` | `log_file` | Path | `logs/interactions.jsonl` | |

The CLI and the web app load a `.env` file found by searching upward from the current directory
(`find_dotenv(usecwd=True)`). Values already present in the environment win over `.env`.

## Web app session state

The Streamlit app (`src/stochasticgpt/app.py`) keeps two kinds of state:

- `st.session_state.messages`: the conversation shown on screen, a list of
  `{"role": "user" | "assistant", "content": str, "sources": list[Hit], "id": str}` dicts (only
  assistant messages carry `sources` and `id`, the logged interaction's id used by the feedback
  buttons). It lives in the browser session and is lost on reload; **Clear conversation** empties
  it.
- `st.session_state.session_id`: a random id per browser session, written to each log record.
- `st.session_state["rating-<id>"]` / `["comment-<id>"]`: the feedback widgets' values.
- `get_tutor()`, cached with `st.cache_resource`: the loaded `Tutor` (index, embedding client,
  chat client), shared by all sessions of the server process. Its cache key contains the
  settings (without the API key) and the index's `created_at`, so rebuilding the index replaces
  it.
- `get_log()`, also `st.cache_resource`: one `InteractionLog` per server process, so its lock
  serialises writes from all sessions.

## Interaction log

Written by `InteractionLog` (`src/stochasticgpt/interactions.py`) to `STOCHASTICGPT_LOG_FILE`
(default `logs/interactions.jsonl`, git-ignored) unless `STOCHASTICGPT_LOGGING=off`. JSON Lines,
UTF-8, append-only. Each line is one record; `type` says which kind.

**`"interaction"`**: one per question, written by `service.answer()` once the answer has finished
streaming (or failed). Used by both the CLI (`ask`) and the web app.

| Field | Type | Meaning |
|---|---|---|
| `type` | string | `"interaction"` |
| `id` | string | Random hex id; feedback refers to it. |
| `timestamp` | string | UTC time the question was asked, ISO 8601 with seconds. |
| `question` | string | The question as typed. |
| `interface` | string | `"web"` or `"cli"`. |
| `session_id` | string | Browser session (web) or one id per command run (CLI). |
| `chat_model`, `embedding_model` | string | Models configured at the time. |
| `thinking` | string | `STOCHASTICGPT_THINKING` at the time. |
| `top_k` | integer | Excerpts requested. |
| `sources` | array | One `{"rank", "source", "chapter", "title", "page", "score"}` object per retrieved excerpt, best first (`source_record()`). The excerpt text is not copied; `source` and `page` locate it. |
| `answer` | string | The full answer text as streamed. |
| `outcome` | string | `"answered"`, `"no_context"` (nothing retrieved), `"empty_reply"` (the model produced no text), `"interrupted"` (the answer stopped streaming before the end, e.g. the page was reloaded; `answer` holds the part shown), or `"error"`. |
| `error` | string or null | First 500 characters of the error message when `outcome` is `"error"`. |
| `search_query` | string | What was searched: the question itself, or its standalone rewrite for a follow-up. |
| `history_turns` | integer | Earlier turns sent with the question (0 for a first question or the CLI). |
| `rewrite_ms`, `retrieval_ms`, `answer_ms` | integer | Time spent rewriting (0 when not rewritten), retrieving and generating, in milliseconds. |

**`"feedback"`**: written by the web app when a thumbs button or the comment box changes.

| Field | Type | Meaning |
|---|---|---|
| `type` | string | `"feedback"` |
| `interaction_id` | string | `id` of the interaction rated. |
| `rating` | string or null | `"up"`, `"down"`, or null when the rating was cleared. |
| `comment` | string | Text from the "What was wrong or missing?" box (shown after thumbs down); empty otherwise. |
| `timestamp` | string | UTC time of the feedback. |

Several feedback records can exist for one interaction; `stochasticgpt report` uses the last
rating and the last non-empty comment. A failed write is reported through Python's `logging`
module and never interrupts an answer.

## Eval cases

`evals/cases.jsonl` (committed), read by `load_cases()` in `src/stochasticgpt/evals.py`. JSON
Lines, one case per line. `load_cases` rejects unknown fields, duplicate ids, and the
combinations marked below, naming the line.

| Field | Type | Required | Meaning |
|---|---|---|---|
| `id` | string | yes | Unique name, e.g. `littles-law`. |
| `question` | string | yes | Asked exactly as written (typos included on purpose). |
| `kind` | string | no (default `single`) | `single`, `chapter`, `followup`, `contents` or `out_of_scope`. |
| `expect_chapters` | array of integers | for `single`, `chapter`, `followup`; forbidden otherwise | Chapter(s) the answer should come from. |
| `history` | array of `{"question", "answer"}` | for `followup` only | Earlier turns, oldest first, sent as the conversation. |
| `must_mention` | array of strings | no | Phrases the answer must contain (case-insensitive). For `contents` cases without it, the answer must name every indexed chapter title. |
| `note` | string | no | Where the case came from, or what it tests. |

`stochasticgpt eval-import` writes drafts in the same format to `evals/candidates.jsonl`
(git-ignored) with `expect_chapters` empty, so they fail validation until someone labels them.

## Eval results

`stochasticgpt eval` writes one JSON file per run to `evals/results/` (git-ignored, since it holds
generated answers), named `<UTC time>-<chat model>.json`, via `save_results()`:

- `meta`: `timestamp`, `version`, `chat_model`, `embedding_model`, `judge_model` (null without
  `--judge`), `thinking`, `top_k`, `history_turns`, `max_tokens`, `cases_file`, `cases_sha256`
  (so two runs can be checked to use the same cases), `cases`, `repeat`, `retrieval_only`.
- `summary`: `overall` and `by_kind`, each with `cases`, `errors`, `retrieval_hit`,
  `retrieval_precision`, `retrieval_mrr` (0-1, or null where not applicable), `checks` (pass rate
  per check name), `judge` (mean 1-5 per score), `judge_errors`, `latency_median_s`.
- `cases`: one `CaseResult` per case and run: `id`, `kind`, `question`, `run`, `search_query`,
  `sources` (same shape as in the interaction log), `retrieval` (`hit`, `precision`,
  `reciprocal_rank`), `answer`, `checks`, `judge` (`grounded`, `answers_question`, `clarity`,
  `declined`, `comment`, or `error`), `latency_ms`, `error`.

`stochasticgpt eval --rescore <file>` re-runs the answer checks on a results file's stored
answers (no model calls) and rewrites the file with a `rescored_at` time in `meta`.
