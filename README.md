# StochasticGPT

A retrieval-augmented (RAG) tutor for **IND ENG 173: Introduction to Stochastic Processes** (UC
Berkeley). Point it at your course PDFs and it answers questions step by step, using only what
those PDFs say, and cites the file and page each answer comes from.

- **Web app** (Streamlit): chat interface, index builder with progress, expandable sources under
  every answer.
- **Command line**: `stochasticgpt ingest | ask | doctor | report | eval | ui`.
- **Grounded answers**: the model is told to answer only from the retrieved excerpts and to cite
  them as `[file p.N]`; the excerpts it was given are shown under each answer.
- **Persistent index**: the textbook is embedded once and saved to disk (FAISS + JSON Lines), so
  restarting the app does not re-embed anything.
- **Chapter-aware**: each PDF's chapter number and title are read from its first page. Answers
  cite "Chapter 8: Queueing Theory, PDF page 3", questions that name a chapter ("explain
  chapter 8") search only that chapter, and the tutor knows the full list of indexed chapters.
- **Follow-up questions**: in the web app the tutor sees the last few turns of the
  conversation, and a follow-up such as "explain this process like I'm five" is rewritten into a
  standalone search ("explain conditional probability (chapter 3) like I'm five") before
  retrieving excerpts.
- **Eval system**: `stochasticgpt eval` scores the tutor on 39 labelled questions (retrieval,
  automatic answer checks, optional grading by a second model) and compares runs, so a change of
  prompt, setting or model can be measured before it ships.
- **Question log and feedback**: every question, the excerpts retrieved for it and the answer are
  logged locally, with thumbs up/down and comments from the web app; `stochasticgpt report`
  turns the log into a list of things to improve.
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
| `stochasticgpt eval` | Runs the labelled questions in `evals/cases.jsonl` and prints retrieval scores, answer checks and (with `--judge`) a judge model's grades, overall and per kind, plus the failures. Saves a results file in `evals/results/`. See [Evaluating the tutor](#evaluating-the-tutor). |
| `stochasticgpt eval-import` | Turns questions from the question log into draft eval cases (`evals/candidates.jsonl`) for you to label. |
| `stochasticgpt report` | Summarises the question log: outcomes and response times, thumbs-down answers with comments, questions whose best excerpt scored low (`--weak-score`, default 0.25), answers saying the material was missing, errors and interrupted answers, and which chapters answers came from or were never used. Follow-ups show what they were searched as. `--limit` caps each list (default 10). |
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
| `STOCHASTICGPT_HISTORY_TURNS` | `3` | Earlier question/answer pairs sent with a follow-up in the web app (0-10). `0` answers every question on its own and skips the rewrite call. |
| `STOCHASTICGPT_LOGGING` | `on` | `off` stops writing the question log (and hides the feedback buttons). |
| `STOCHASTICGPT_LOG_FILE` | `logs/interactions.jsonl` | Where the question log is written. |
| `NVIDIA_USAGE_TELEMETRY_ENABLED` | (on) | Set to `false` to stop the NVIDIA LangChain client from sending its content-free hourly usage counts. |

Both default models answered real API calls on 2026-12-12. NVIDIA retires hosted models from
time to time; if one disappears, pick another from <https://build.nvidia.com/models> and set the
variable. `stochasticgpt doctor --live` tells you whether the configured models work with your
key.

## Question log, feedback and report

The CLI and the web app append one JSON line per question to `logs/interactions.jsonl`: the
question, what was searched (the question, or its rewrite for a follow-up), the retrieved
excerpts (file, chapter, page, similarity score), the answer, response times, the models used,
and whether it was answered, cut off (`interrupted`, for example by reloading the page) or ended
in an error. Under each answer in the web app,
thumbs up/down record a rating, and thumbs down asks what was wrong. The format is described in
[docs/DATA_MODEL.md](docs/DATA_MODEL.md#interaction-log).

```powershell
stochasticgpt report
```

The report lists what to look at first:

- **Thumbs down**, with the user's comment and where the answer's main excerpt came from.
- **Weak retrieval**: questions whose best excerpt scored below the threshold. Either the course
  does not cover the topic, or retrieval missed it.
- **Answers saying the material was missing**, found by their wording (a heuristic).
- **Errors, empty and interrupted replies**, with the error message.
- **Chapter usage**, including chapters no question ever reached.

### Viewing the log

**Where it is.** `logs/interactions.jsonl` inside the folder you started the app or CLI from
(change it with `STOCHASTICGPT_LOG_FILE`; the web app's sidebar shows the path). The log is
written on the computer that runs the app. If a tester uses your running app in their browser
(for example through the "Network URL" Streamlit prints), their questions land in your log. If
they run their own copy, ask them to send you their `logs/interactions.jsonl`.

A question is written once its answer has finished; a rating or comment is written as soon as it
is clicked or entered. Run these from the project folder.

**Summary of what to improve:**

```powershell
stochasticgpt report
```

**Watch questions arrive live** while someone tests (in a second terminal; Ctrl+C to stop):

```powershell
Get-Content logs\interactions.jsonl -Wait -Tail 5
```

```bash
tail -f logs/interactions.jsonl      # macOS / Linux
```

**List the questions** (time, web or CLI, outcome, question):

```powershell
Get-Content logs\interactions.jsonl -Encoding UTF8 | ForEach-Object { $_ | ConvertFrom-Json } | Where-Object { $_.type -eq "interaction" } | Select-Object -Last 20 timestamp, interface, outcome, question | Format-Table -AutoSize -Wrap
```

```bash
python -c "import json; [print(r['timestamp'][:19], r['interface'], r['outcome'], r['question'], sep=' | ') for r in map(json.loads, open('logs/interactions.jsonl', encoding='utf-8')) if r['type'] == 'interaction']"
```

**List the feedback** (thumbs up/down and comments):

```powershell
Get-Content logs\interactions.jsonl -Encoding UTF8 | ForEach-Object { $_ | ConvertFrom-Json } | Where-Object { $_.type -eq "feedback" } | Select-Object timestamp, rating, comment | Format-Table -AutoSize -Wrap
```

```bash
python -c "import json; [print(r['timestamp'][:19], r['rating'], r['comment'], sep=' | ') for r in map(json.loads, open('logs/interactions.jsonl', encoding='utf-8')) if r['type'] == 'feedback']"
```

**See one full record** (the latest), including the excerpts retrieved and the whole answer:

```powershell
Get-Content logs\interactions.jsonl -Encoding UTF8 -Tail 1 | ConvertFrom-Json | Format-List
```

The file is plain text, so any editor can open it too: each line is one JSON record.

**Report on a tester's log file** they sent you:

```powershell
$env:STOCHASTICGPT_LOG_FILE = "C:\path\to\their-interactions.jsonl"; stochasticgpt report
```

```bash
STOCHASTICGPT_LOG_FILE=/path/to/their-interactions.jsonl stochasticgpt report
```

### Privacy

The log stays on your machine (`logs/` is git-ignored) and contains everything users typed. If
other people use your copy of the app, tell them their questions are logged, or set
`STOCHASTICGPT_LOGGING=off`.

## Evaluating the tutor

`stochasticgpt eval` asks the tutor a fixed set of questions and scores the results, so you can
tell whether a change (prompt, chunking, `top_k`, a different model) made it better or worse.

**The questions** live in `evals/cases.jsonl`, one JSON object per line (format in
[docs/DATA_MODEL.md](docs/DATA_MODEL.md#eval-cases)). The 39 included cases are:

| Kind | Count | Example | Passes when |
|---|---|---|---|
| `single` | 22 | "What is Little's law?" (2 per chapter) | the expected chapter is retrieved and the answer cites excerpts |
| `chapter` | 3 | "Summarize chapter 10" | excerpts come from the named chapter(s) |
| `followup` | 6 | "explain this process to me like i am a three year old" after a chapter 3 question | the follow-up still finds its chapter |
| `contents` | 2 | "What chapters do you have?" | every chapter (or a required phrase) is named |
| `out_of_scope` | 6 | "What is the capital of France?" | the answer says the material does not cover it (decided by the judge when it runs) |

Each topic question's expected chapter was checked against the textbook text (the topic's key
term occurs mainly in that chapter). Two follow-ups are real questions from the usage log.

**What is measured**

- **Retrieval** (no judging needed): `ret.hit`, the share of cases where an expected chapter is
  among the excerpts; `ret.prec`, the share of excerpts that come from an expected chapter; `MRR`,
  the mean of 1 / rank of the first right excerpt.
- **Answer checks** (deterministic): `not_empty`; `valid_citations` (every `[n]` exists);
  `cites_excerpts`; `no_label_list` (does not open by copying the excerpt labels);
  `mentions_required` for contents questions; `says_not_covered` for off-syllabus questions
  (the judge's verdict when `--judge` is used, otherwise detected by wording).
- **Judge** (`--judge`): another model reads the question, the excerpts and the answer and
  scores 1-5 for **g**rounded (claims supported by the excerpts), **a**nswers the question, and
  **c**larity. It checks the answer against the excerpts, not against mathematical truth, and it
  can be wrong; its one-line comment for each answer is in the results file for spot checks. Use a
  different model than the one being tested (`--judge-model`), so a model is not grading itself.

```powershell
stochasticgpt eval --retrieval-only              # fast: retrieval only (follow-up rewrites still call the model)
stochasticgpt eval --judge --judge-model nvidia/nemotron-3-ultra-550b-a55b
stochasticgpt eval --chat-model z-ai/glm-5.3-flash --baseline evals\results\<earlier-run>.json
stochasticgpt eval --kind followup --repeat 3    # one kind, three runs to average out randomness
stochasticgpt eval --rescore evals\results\<run>.json   # re-apply changed checks to saved answers (no model calls)
```

Results of the runs so far, including the comparison with GLM 5.3 Flash and the prompt change
they led to, are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#eval-system-stochasticgpt-eval).

The output is a table (overall and per kind; with `--baseline`, changes are shown in brackets)
followed by every failing case and why it failed. Results, including each answer, are saved in
`evals/results/` (git-ignored). A full run with the judge makes about three model calls per case.

**Adding cases from real usage:** `stochasticgpt eval-import` writes each logged question to
`evals/candidates.jsonl`, with follow-ups' earlier turns rebuilt from the same session. Fill in
`expect_chapters` (or change `kind` to `contents` / `out_of_scope`) and copy the ones you want
into `evals/cases.jsonl`. Labels are left empty on purpose: the right chapter has to come from
someone who knows the course, not from what the tutor retrieved.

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
| `Index format v1 is not supported (expected v2)` | The index was built by version 0.2 (before chapter detection). Run `stochasticgpt ingest` once. |
| A follow-up question gets unrelated sources | Run `stochasticgpt report`: it shows what the follow-up was "searched as". Only follow-ups with a pointing word ("this", "that", "it", "last", ...) or of four words or fewer are rewritten; otherwise name the topic or chapter in the question. |
| The tutor seems unaware of a chapter | Run `stochasticgpt doctor` to check the index matches your PDFs, and ask "What chapters do you have?": the answer is the list of indexed chapters. Chapter titles come from each PDF's first page; a file whose first page does not start with a title and an `N.1` heading is listed by its file name instead. |

## Project layout

```
stochasticgpt/
├── src/stochasticgpt/
│   ├── config.py        Settings dataclass, read from environment variables
│   ├── ingest.py        PDF discovery, page text extraction, chapter detection, chunking
│   ├── vectorstore.py   FAISS index + chunks.jsonl + manifest.json: build, save, load, search
│   ├── providers.py     NVIDIA embedding and chat clients, catalog lookup, error messages
│   ├── tutor.py         Prompt, retrieval and answer streaming
│   ├── service.py       build_index(), load_tutor() and answer() (answers and logs), shared by CLI and app
│   ├── interactions.py  Question / answer / feedback log (JSON Lines)
│   ├── report.py        `stochasticgpt report`: summary of the log
│   ├── evals.py         `stochasticgpt eval`: case files, scoring, judge, summaries
│   ├── cli.py           `stochasticgpt` command
│   ├── app.py           Streamlit web app
│   └── __main__.py      `python -m stochasticgpt`
├── tests/               Offline test suite (fake models) + one opt-in live API test
├── docs/                Architecture and data model documentation
├── evals/cases.jsonl    Labelled questions for `stochasticgpt eval`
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

The offline suite covers configuration, PDF extraction, chapter detection, chunking, the vector
store and its file formats, chapter-aware retrieval, the tutor, the question log and report, the
CLI and the Streamlit app including its feedback buttons (driven headlessly with
`streamlit.testing`). One test calls the real NVIDIA API and is skipped unless you opt in:

```powershell
$env:STOCHASTICGPT_LIVE_TESTS = "1"; pytest -m live      # macOS/Linux: STOCHASTICGPT_LIVE_TESTS=1 pytest -m live
```

## Course material and copyright

This repository contains code only. Bring your own course PDFs: they stay on your machine, and
`.gitignore` keeps `data/textbook/`, the built `index/` (which contains text extracted from the
PDFs) and `logs/` out of git. Questions, and the excerpts retrieved for them, are sent to NVIDIA's API to
be embedded and answered.
