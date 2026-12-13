# Data model

Every data structure StochasticGPT uses, in memory and on disk, with the code that defines it.
For how the pieces interact, see [ARCHITECTURE.md](ARCHITECTURE.md).

**What is deliberately absent:** there is no relational or document database, no database
server, and no hosted vector database. All persistent state is three files in one directory
(the [index](#on-disk-index)), plus the user's PDFs and `.env` file. The vector store is the
FAISS library running inside the Python process.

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
    }
    class SourceFile {
      file: str
      sha256: str
      pages: int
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
    }
    Page --> Chunk : split_pages()
    Chunk --> IngestResult
    SourceFile --> IngestResult
    IngestResult --> Manifest : VectorStore.build()
    Chunk --> Hit : VectorStore.search()
    Hit --> Answer : Tutor.ask()
```

| Type | Defined in | Produced by | Meaning |
|---|---|---|---|
| `Settings` | `src/stochasticgpt/config.py` | `Settings.from_env()` | Every tunable value. Frozen, validated in `__post_init__`; `api_key` is declared with `repr=False` so it never appears in logs or tracebacks. |
| `Page` | `src/stochasticgpt/ingest.py` | `load_pages()` | Text of one PDF page. `source` is the path relative to the data directory with `/` separators; `page` is the 1-based page index inside that PDF file. Pages with no extractable text are not created. |
| `Chunk` | `src/stochasticgpt/ingest.py` | `split_pages()` | The unit that is embedded and retrieved. `id` is its row number in the FAISS index. Each chunk comes from exactly one page, so every retrieved chunk has an exact file and page. |
| `SourceFile` | `src/stochasticgpt/ingest.py` | `ingest_directory()` | One PDF that went into the index: relative path, SHA-256 of the file bytes, total page count. Stored in the manifest. |
| `IngestResult` | `src/stochasticgpt/ingest.py` | `ingest_directory()` | Output of reading a folder: the chunks, the files used, and `(file, reason)` pairs for files that were skipped. |
| `Manifest` | `src/stochasticgpt/vectorstore.py` | `VectorStore.build()` | Describes how an index was built. Serialised as `manifest.json`. |
| `Hit` | `src/stochasticgpt/vectorstore.py` | `VectorStore.search()` | A retrieved chunk and its cosine similarity to the question (range -1 to 1, higher is closer). |
| `Answer` | `src/stochasticgpt/tutor.py` | `Tutor.ask()` | The question, the full answer text, and the hits the answer was generated from. |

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

Example line (made-up text):

```json
{"id": 0, "source": "chapter5.pdf", "page": 1, "text": "The exponential distribution is memoryless..."}
```

This file holds text extracted from your PDFs, which is why `index/` is git-ignored.

### `manifest.json`

| Field | Type | Meaning |
|---|---|---|
| `schema_version` | integer | Format version of the index directory. Currently `1` (`SCHEMA_VERSION`). |
| `embedding_model` | string | Model id used to embed the chunks. |
| `dimension` | integer | Length of each vector. |
| `chunk_size` | integer | `STOCHASTICGPT_CHUNK_SIZE` at build time. |
| `chunk_overlap` | integer | `STOCHASTICGPT_CHUNK_OVERLAP` at build time. |
| `num_chunks` | integer | Number of vectors and of lines in `chunks.jsonl`. |
| `created_at` | string | UTC build time, ISO 8601 with seconds, e.g. `2026-12-13T03:00:09+00:00`. |
| `documents` | array | One `{"file", "sha256", "pages"}` object per PDF indexed (see `SourceFile`). |

Example, from the real textbook build (document list shortened):

```json
{
  "schema_version": 1,
  "embedding_model": "nvidia/nemotron-3.5-embed-1b",
  "dimension": 2048,
  "chunk_size": 1000,
  "chunk_overlap": 150,
  "num_chunks": 1833,
  "created_at": "2026-12-13T03:00:09+00:00",
  "documents": [
    {"file": "Chapter_1.pdf", "sha256": "<64 hex characters>", "pages": 19}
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
| `schema_version` is not `1` | `IndexMismatchError` |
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

Two kinds of request go to NVIDIA's OpenAI-compatible API at `https://integrate.api.nvidia.com/v1`
(`NVIDIA_BASE_URL` in `config.py`), through the `langchain-nvidia-ai-endpoints` clients built in
`src/stochasticgpt/providers.py`:

1. **Embeddings.** `embed_documents()` during ingest (chunk text, 64 chunks per call from
   `VectorStore.build()`, which the client may split further) and `embed_query()` for each
   question. The client marks the two with `input_type` `"passage"` and `"query"`. `truncate="END"`
   is set so an over-long input is cut instead of failing the request.
2. **Chat.** One streamed request per question, made of two messages built by `build_messages()`
   in `src/stochasticgpt/tutor.py`:

   - **System message:** `SYSTEM_PROMPT`, the tutoring rules (answer only from the excerpts, explain
     step by step for a college student, LaTeX math, cite excerpts by number).
   - **User message:**

     ```
     Course excerpts:
     <excerpts>
     [1] chapter5.pdf, PDF page 1
     <chunk text>

     [2] chapter4.pdf, PDF page 3
     <chunk text>
     </excerpts>

     Question: <the user's question>
     ```

   Request parameters: `temperature` (`STOCHASTICGPT_TEMPERATURE`), `max_completion_tokens`
   (`STOCHASTICGPT_MAX_TOKENS`), and, unless `STOCHASTICGPT_THINKING=default`,
   `chat_template_kwargs: {"enable_thinking": <bool>}`.

Earlier questions in the conversation are not sent: each question is answered on its own.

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

The CLI and the web app load a `.env` file found by searching upward from the current directory
(`find_dotenv(usecwd=True)`). Values already present in the environment win over `.env`.

## Web app session state

The Streamlit app (`src/stochasticgpt/app.py`) keeps two kinds of state:

- `st.session_state.messages`: the conversation shown on screen, a list of
  `{"role": "user" | "assistant", "content": str, "sources": list[Hit]}` dicts (only assistant
  messages carry `sources`). It lives in the browser session and is lost on reload; **Clear
  conversation** empties it.
- `get_tutor()`, cached with `st.cache_resource`: the loaded `Tutor` (index, embedding client,
  chat client), shared by all sessions of the server process. Its cache key contains the
  settings (without the API key) and the index's `created_at`, so rebuilding the index replaces
  it.
