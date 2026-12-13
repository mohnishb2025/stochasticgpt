# Changelog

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
