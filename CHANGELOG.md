# Changelog

## 0.5.0 (2026-12-13)

### Added

- **Eval system.**
  - `stochasticgpt eval` runs 39 labelled questions (`evals/cases.jsonl`) through the tutor and
    scores retrieval, deterministic answer checks and, with `--judge`, a second model's 1-5
    grades for grounded, answers the question and clarity.
  - It can evaluate a different chat model (`--chat-model`), repeat runs (`--repeat`), and compare
    against an earlier results file (`--baseline`). Results are saved in `evals/results/`.
  - `stochasticgpt eval-import` turns logged questions into draft cases for labelling.
- Results, including a comparison with `z-ai/glm-5.3-flash`, are in `docs/ARCHITECTURE.md`.
  Retrieval found the right chapter for every case.

### Fixed (found by the eval)

- **Off-syllabus questions were answered from general knowledge**, e.g. "What is the capital of
  France?" got "Paris". The prompt now forbids this, and weakly matching excerpts (best score
  below 0.25) come with a note. On 6 off-syllabus cases, declines went from 33% to 100% with
  the judge, and from 7 to 11 of 12 by wording over two runs.
- **Answers rarely cited their excerpts.** The prompt now requires a citation after every
  statement taken from an excerpt. Citations went from 23% to 84% of answers, and judge scores
  went from 4.67/4.86/4.67 to 4.90/5.00/4.72.

### Changed

- The "material is missing" wording check recognises more ways of declining, including curly
  apostrophes. For off-syllabus eval cases the judge's verdict decides.
- `stochasticgpt eval --rescore` re-checks saved answers without model calls.

## 0.4.0 (2026-12-13)

Changes driven by the first real usage log (10 questions).

### Added

- **Follow-up questions in the web app.**
  - The last `STOCHASTICGPT_HISTORY_TURNS` turns (default 3) are sent to the model.
  - A follow-up that points back ("explain this process", "this chapter", short questions) is
    rewritten into a standalone search query by one extra model call.
  - The rewrite is used for searching only, and only chapters the user typed filter the search.
  - Replaying the logged session against the real models: "explain this process to me like i
    am a three year old" after a chapter 3 question went from unrelated excerpts (best score
    0.22) to four chapter 3 excerpts (0.58). Standalone questions are left unchanged.
- The log records `search_query`, `history_turns` and `rewrite_ms`; the report shows what
  follow-ups were searched as.

### Fixed

- An answer cut off mid-stream (page reloaded) was logged as `answered`. It is now `interrupted`
  and listed in the report.
- Answers sometimes opened by copying the excerpt labels; the system prompt now says not to.

## 0.3.0 (2026-12-13)

### Fixed

- **The tutor claimed only some chapters existed.** Asked "Which chapters do you have?", it
  answered from the four excerpts it happened to retrieve (chapters 1 and 4 and the appendix),
  and "Tell me about chapter 8" retrieved three chapter-4 excerpts out of four. All 11 chapters
  were in fact indexed. Now:
  - each PDF's chapter number and title are detected from its first page;
  - chunks are embedded with their chapter heading;
  - questions that name a chapter ("chapter 8", "chapters 4 and 6") search only those chapters;
  - the system prompt lists every indexed chapter.

  Excerpt labels and source lists show "Chapter 8: Queueing Theory, PDF page 3".

### Added

- Local question log (`logs/interactions.jsonl`): question, retrieved excerpts with scores,
  answer, timings, models and outcome, from both the CLI and the web app.
  `STOCHASTICGPT_LOGGING` and `STOCHASTICGPT_LOG_FILE` control it.
- Thumbs up/down under each answer in the web app, with a comment box after thumbs down.
- `stochasticgpt report`: feedback, weak retrievals, answers saying the material was missing,
  errors, response times and chapter usage.

### Changed

- Index format v2 (chapter and title on chunks and documents). Indexes built by 0.2 must be
  rebuilt with `stochasticgpt ingest`.

## 0.2.0 (2026-12-12)

Rewrite of the original two-script prototype (`app.py`, `finalapp.py`) into an installable
package with a web app, a CLI, tests and documentation.

### Problems in the prototype, and what replaced them

Each problem below was confirmed against the previous version of the repository: by running it where possible (the syntax error, the failing imports, the retired models), otherwise by reading its code.

| Problem in the prototype | Effect | Now |
|---|---|---|
| `app.py` passed `api_key` with no value | `SyntaxError`; the script could not start | Removed; the CLI (`stochasticgpt ask`) replaces it. |
| `finalapp.py` set `NVIDIA_API_KEY = ""` in code, overwriting `.env` | Every request was sent with an empty key and rejected | Key is read only from the environment / `.env`; clear message if missing. |
| Imports from `langchain.embeddings`, `langchain.text_splitter`, `langchain.chains` | `ImportError` with current LangChain (four of the imports fail) | Uses `langchain-core`, `langchain-text-splitters`, `langchain-nvidia-ai-endpoints` only. |
| Models `meta/llama3-70b-instruct` and `meta/llama-3.1-405b-instruct` | Both now return HTTP 404 | Current defaults, configurable, checked by `stochasticgpt doctor --live`. |
| Only `docs[:30]` was indexed | Only the first 30 pages were searchable (the textbook has 752) | Every page is indexed (regression test with a 40-page PDF). |
| Asking before clicking "Documents Embedding" | Crash: no vector store in the session | App explains what to do; index is loaded from disk automatically. |
| Index rebuilt in memory every session | Whole book re-embedded on every visit | Index saved to `index/` and reused. |
| Textbook PDFs removed from the repo, loader path hard-coded | Nothing to load | Configurable `data/textbook/` folder for your own PDFs. |
| No dependency list in the repository | No way to install it from the repo alone | `pyproject.toml` with version bounds, plus a fully pinned `requirements.txt`. |

### Added

- `stochasticgpt` package (`src/stochasticgpt/`) with `ingest`, `ask`, `doctor` and `ui` commands.
- Streamlit chat app with index building, progress, and numbered sources under each answer.
- Persistent FAISS index with a manifest (embedding model, chunking, file hashes) and checks for
  model mismatch, format version and out-of-date PDFs.
- Readable messages for API failures (rejected key, retired model, rate limit).
- Offline test suite (fake models, generated PDFs, headless Streamlit tests) and an opt-in live
  API test; ruff configuration; GitHub Actions workflow.
- README with setup instructions, and `docs/ARCHITECTURE.md` and `docs/DATA_MODEL.md`.
