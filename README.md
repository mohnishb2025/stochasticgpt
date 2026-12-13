# StochasticGPT

A retrieval-augmented (RAG) tutor for **IND ENG 173: Introduction to Stochastic Processes** (UC
Berkeley). Point it at your course PDFs and it answers questions step by step, using only what
those PDFs say, and cites the file and page each answer comes from.

- **Web app** (Streamlit): chat interface, index builder with progress, expandable sources under
  every answer.
- **Command line**: `stochasticgpt ingest | ask | doctor | ui`.
- **Grounded answers**: the model is told to answer only from the retrieved excerpts and to cite
  them as `[file p.N]`; the excerpts it was given are shown under each answer.
- **Persistent index**: the textbook is embedded once and saved to disk (FAISS + JSON Lines), so
  restarting the app does not re-embed anything.
- **Self-checks**: `stochasticgpt doctor --live` verifies your key, PDFs, index and both models
  before you start.
- **Hosted models, no GPU needed**: embeddings and chat run on NVIDIA's API
  ([build.nvidia.com](https://build.nvidia.com/models)), which has a free tier.

How the pieces fit together, the on-disk formats, and every design decision are documented in
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/DATA_MODEL.md](docs/DATA_MODEL.md).

```
 PDFs ──► extract pages ──► split into chunks ──► embed (NVIDIA) ──► FAISS index on disk
                                                                         │
 question ──► embed (NVIDIA) ──► top-k similar chunks ◄──────────────────┘
                                         │
                                         ▼
                      prompt with labelled excerpts ──► chat model (NVIDIA) ──► cited answer
```

## Quick start

### 1. Prerequisites

- Python **3.10 or newer** (tested on 3.10, 3.12 and 3.13)
- Git
- A free NVIDIA account, for the API key (step 3)

### 2. Install

**Windows (PowerShell)**

```powershell
git clone https://github.com/mohnishb2025/stochasticgpt.git
cd stochasticgpt
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt -e .
```

**macOS / Linux**

```bash
git clone https://github.com/mohnishb2025/stochasticgpt.git
cd stochasticgpt
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt -e .
```

`requirements.txt` pins every package to versions the test suite passed with; `-e .` installs
this project and the `stochasticgpt` command.

Activate the environment so you can type `stochasticgpt` directly: `.venv\Scripts\Activate.ps1`
on Windows or `source .venv/bin/activate` on macOS/Linux. If PowerShell refuses to run the
activation script, skip activating and call the command by its path instead:
`.venv\Scripts\stochasticgpt`.

### 3. Get an NVIDIA API key

1. Go to **<https://build.nvidia.com/settings/api-keys>**.
2. Sign in, or create a free NVIDIA account (this joins the NVIDIA Developer Program).
3. Create a new API key and copy it. It starts with `nvapi-`.

Treat the key like a password: it goes in your local `.env` file only, which git ignores.

### 4. Configure

```powershell
copy .env.example .env      # macOS/Linux: cp .env.example .env
```

Open `.env` and replace the placeholder:

```dotenv
NVIDIA_API_KEY=nvapi-your-key-here
```

Every other setting is optional; see [Configuration](#configuration).

### 5. Add your course PDFs

Copy the course PDFs (for example the textbook chapters you have access to) into
`data/textbook/`. Sub-folders are fine. **The PDFs are not part of this repository**: course
material is copyrighted, so `data/textbook/` is git-ignored.

PDFs must contain real text. Scanned pages that are only images are skipped (and reported),
because there is no OCR step.

### 6. Check, build the index, run

```powershell
stochasticgpt doctor --live   # checks key, PDFs, index and both models
stochasticgpt ingest          # reads the PDFs, embeds them, saves ./index
stochasticgpt ui              # opens the web app at http://localhost:8501
```

`doctor` will report "no index" until you have run `ingest` once; everything else should be
`[ok]`. You can also build the index from the web app's sidebar instead of running `ingest`.

Ask from the terminal instead of the browser:

```powershell
stochasticgpt ask "What is the memoryless property of the exponential distribution?"
```

## Commands

| Command | What it does |
|---|---|
| `stochasticgpt ingest` | Reads every PDF under the data directory, splits pages into chunks, embeds them and writes a fresh index. Run it again whenever you add, remove or change PDFs. |
| `stochasticgpt ask "<question>"` | Answers one question, streaming the reply, then lists the excerpts used. `--no-sources` hides them. |
| `stochasticgpt doctor` | Checks the API key, PDFs, index (and whether it is out of date) and whether both models are in NVIDIA's catalog. `--live` also makes one embedding call and one chat call. Exits with status 1 if anything is wrong. |
| `stochasticgpt ui [streamlit options]` | Starts the Streamlit app. Extra options go to `streamlit run`, for example `stochasticgpt ui --server.port 8600`. |
| `python -m stochasticgpt ...` | Same commands without the console script. |

## Configuration

All settings are environment variables, usually set in `.env`. Paths are relative to the folder
you run the command from.

| Variable | Default | Meaning |
|---|---|---|
| `NVIDIA_API_KEY` | (required) | Your key from build.nvidia.com. |
| `STOCHASTICGPT_CHAT_MODEL` | `nvidia/nemotron-3.5-lightning-30b-a3b` | Model that writes the answers. |
| `STOCHASTICGPT_EMBEDDING_MODEL` | `nvidia/nemotron-3.5-embed-1b` | Model that turns text into vectors. Changing it requires `stochasticgpt ingest` again. |
| `STOCHASTICGPT_DATA_DIR` | `data/textbook` | Where your PDFs are. |
| `STOCHASTICGPT_INDEX_DIR` | `index` | Where the index is saved. |
| `STOCHASTICGPT_CHUNK_SIZE` | `1000` | Maximum characters per chunk (at least 100). |
| `STOCHASTICGPT_CHUNK_OVERLAP` | `150` | Characters shared by neighbouring chunks (smaller than the chunk size). |
| `STOCHASTICGPT_TOP_K` | `4` | Excerpts retrieved per question (1-20). |
| `STOCHASTICGPT_TEMPERATURE` | `0.2` | Sampling temperature (0.0-1.0). |
| `STOCHASTICGPT_MAX_TOKENS` | `2048` | Maximum tokens the chat model may generate per answer. |
| `STOCHASTICGPT_THINKING` | `off` | `off`: answer immediately. `on`: let the model reason first (slower; reasoning tokens count against `MAX_TOKENS`). `default`: send no setting, for chat models that do not accept it. Applies to models whose chat template supports `enable_thinking`, such as the Nemotron family. |
| `NVIDIA_USAGE_TELEMETRY_ENABLED` | (on) | Set to `false` to stop the NVIDIA LangChain client from sending its content-free hourly usage counts. |

Both default models answered real API calls on 2026-12-12. NVIDIA retires hosted models from
time to time; if one disappears, pick another from <https://build.nvidia.com/models> and set the
variable. `stochasticgpt doctor --live` tells you whether the configured models work with your
key.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `NVIDIA rejected the API key (HTTP 403)` | The key is wrong, expired or revoked. Create a new one at <https://build.nvidia.com/settings/api-keys> and update `.env`. Restart `stochasticgpt ui` afterwards: the app reads `.env` when it starts. |
| `could not find one of the configured models (HTTP 404)` | The model was retired or is not available to your account. Run `stochasticgpt doctor --live` and choose another model. A model can be listed in the catalog and still return 404, which is why `--live` exists. |
| `No readable PDFs found` | Put PDFs in `data/textbook/` (or set `STOCHASTICGPT_DATA_DIR`). Image-only scans are skipped. |
| `Index was built with ... but the configured embedding model is ...` | You changed `STOCHASTICGPT_EMBEDDING_MODEL`. Vectors from different models cannot be compared: run `stochasticgpt ingest`. |
| Sidebar says "PDFs changed since the last build" | Rebuild the index (sidebar button or `stochasticgpt ingest`). |
| "The model returned no answer text" | A reasoning model used the whole token budget thinking. Raise `STOCHASTICGPT_MAX_TOKENS` or set `STOCHASTICGPT_THINKING=off`. |
| `HTTP 429` | Free-tier rate limit. Wait a minute and retry. |

## Project layout

```
stochasticgpt/
├── src/stochasticgpt/
│   ├── config.py        Settings dataclass, read from environment variables
│   ├── ingest.py        PDF discovery, page text extraction, chunking
│   ├── vectorstore.py   FAISS index + chunks.jsonl + manifest.json: build, save, load, search
│   ├── providers.py     NVIDIA embedding and chat clients, catalog lookup, error messages
│   ├── tutor.py         Prompt, retrieval and answer streaming
│   ├── service.py       build_index() and load_tutor(), shared by the CLI and the app
│   ├── cli.py           `stochasticgpt` command
│   ├── app.py           Streamlit web app
│   └── __main__.py      `python -m stochasticgpt`
├── tests/               Offline test suite (fake models) + one opt-in live API test
├── docs/                Architecture and data model documentation
├── data/textbook/       Your PDFs go here (git-ignored)
├── .env.example         Template for your local .env
├── pyproject.toml       Package metadata, dependencies, tool settings
└── requirements.txt     Fully pinned dependency set (generated with `uv pip compile`)
```

## Development

```powershell
.venv\Scripts\python -m pip install -e ".[dev]"
pytest                     # offline: fake embedding/chat models, generated PDFs
ruff check src tests       # lint
ruff format src tests      # format
```

The offline suite covers configuration, PDF extraction, chunking, the vector store and its file
formats, the tutor, the CLI and the Streamlit app (driven headlessly with
`streamlit.testing`). One test calls the real NVIDIA API and is skipped unless you opt in:

```powershell
$env:STOCHASTICGPT_LIVE_TESTS = "1"; pytest -m live      # macOS/Linux: STOCHASTICGPT_LIVE_TESTS=1 pytest -m live
```

## Course material and copyright

This repository contains code only. Bring your own course PDFs: they stay on your machine, and
`.gitignore` keeps `data/textbook/` and the built `index/` (which contains text extracted from
the PDFs) out of git. Questions, and the excerpts retrieved for them, are sent to NVIDIA's API to
be embedded and answered.
