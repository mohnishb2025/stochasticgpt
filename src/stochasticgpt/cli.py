"""Command line interface: ``stochasticgpt ingest | ask | doctor | report | ui``."""

from __future__ import annotations

import argparse
import subprocess
import sys
import textwrap
from pathlib import Path

from dotenv import find_dotenv, load_dotenv

from . import __version__, providers
from .config import API_KEY_URL, ConfigError, Settings
from .ingest import find_pdfs
from .interactions import new_id
from .report import DEFAULT_WEAK_SCORE, build_report
from .service import NoDocumentsError, answer, build_index, load_tutor, open_log
from .tutor import source_label
from .vectorstore import StoreError, changed_sources, read_manifest


def _progress(done: int, total: int) -> None:
    print(f"\r  embedded {done}/{total} chunks", end="", flush=True)
    if done == total:
        print()


def _reading(number: int, total: int, name: str) -> None:
    print(f"  reading {number}/{total}: {name}", flush=True)


def cmd_ingest(settings: Settings, _args: argparse.Namespace) -> int:
    pdfs = find_pdfs(settings.data_dir)
    print(f"Reading {len(pdfs)} PDF(s) from {settings.data_dir.resolve()}")
    store, result = build_index(settings, progress=_progress, on_file=_reading)
    for name, reason in result.skipped:
        print(f"  skipped {name}: {reason}")
    print(
        f"Indexed {store.manifest.num_chunks} chunks from {len(result.files)} file(s) "
        f"with {settings.embedding_model} -> {settings.index_dir.resolve()}"
    )
    return 0


def cmd_ask(settings: Settings, args: argparse.Namespace) -> int:
    question = " ".join(args.question).strip()
    if not question:
        print('Give a question, e.g. stochasticgpt ask "What is a Poisson process?"')
        return 2
    tutor = load_tutor(settings)
    _, hits, stream = answer(
        tutor, question, settings, open_log(settings), interface="cli", session_id=new_id()
    )
    for piece in stream:
        print(piece, end="", flush=True)
    print()
    if args.sources and hits:
        print("\nSources:")
        for number, hit in enumerate(hits, start=1):
            excerpt = textwrap.shorten(hit.chunk.text, width=160, placeholder=" ...")
            print(
                f"  {source_label(number, hit)} · {hit.chunk.source} "
                f"(score {hit.score:.3f}): {excerpt}"
            )
    return 0


def cmd_doctor(settings: Settings, args: argparse.Namespace) -> int:
    """Check every precondition for a working tutor and say how to fix what is missing."""
    problems = 0

    def report(ok: bool, message: str) -> None:
        nonlocal problems
        problems += not ok
        print(f"  [{'ok' if ok else '!!'}] {message}")

    print("Configuration")
    if not settings.api_key:
        report(False, f"NVIDIA_API_KEY is not set (get one at {API_KEY_URL})")
    elif not settings.api_key.startswith("nvapi-"):
        report(False, "NVIDIA_API_KEY is set but does not start with nvapi-")
    else:
        report(True, "NVIDIA_API_KEY is set")
    print(f"       chat model:      {settings.chat_model}")
    print(f"       embedding model: {settings.embedding_model}")

    print("Course PDFs")
    pdfs = find_pdfs(settings.data_dir)
    report(bool(pdfs), f"{len(pdfs)} PDF(s) in {settings.data_dir.resolve()}")

    print("Index")
    manifest = read_manifest(settings.index_dir)
    if manifest is None:
        report(False, f"no index in {settings.index_dir.resolve()} (run `stochasticgpt ingest`)")
    else:
        report(
            True,
            f"{manifest.num_chunks} chunks from {len(manifest.documents)} file(s), "
            f"built {manifest.created_at}",
        )
        report(
            manifest.embedding_model == settings.embedding_model,
            f"built with {manifest.embedding_model}",
        )
        changed = changed_sources(manifest, settings.data_dir)
        report(
            not changed,
            "matches the PDFs on disk"
            if not changed
            else f"out of date, changed files: {', '.join(changed)} (re-run ingest)",
        )

    print("NVIDIA model catalog")
    try:
        catalog = providers.list_catalog_models()
    except OSError as exc:
        report(False, f"could not reach the catalog: {exc}")
    else:
        for model in (settings.chat_model, settings.embedding_model):
            report(model in catalog, f"{model} is {'listed' if model in catalog else 'NOT listed'}")
        if not args.live:
            print("       (a listed model can still refuse calls; `doctor --live` tests them)")

    if args.live:
        print("Live API calls")
        try:
            providers.make_embeddings(settings).embed_query("ping")
            report(True, "embedding call succeeded")
            providers.make_chat_model(settings).invoke("Reply with the word ok.")
            report(True, "chat call succeeded")
        except ConfigError as exc:
            report(False, str(exc))
        except Exception as exc:
            if not providers.is_api_error(exc):
                raise
            report(False, providers.explain_api_error(exc, settings))

    print("\nAll checks passed." if not problems else f"\n{problems} problem(s) found.")
    return 0 if not problems else 1


def cmd_report(settings: Settings, args: argparse.Namespace) -> int:
    log = open_log(settings)
    if not log.enabled:
        print("Logging is off (STOCHASTICGPT_LOGGING=off), so there is nothing to report.")
        return 1
    manifest = read_manifest(settings.index_dir)
    print(f"Interaction log: {settings.log_file.resolve()}\n")
    print(
        build_report(
            log.read(),
            weak_score=args.weak_score,
            limit=args.limit,
            documents=manifest.documents if manifest else None,
        ),
        end="",
    )
    return 0


def cmd_ui(_settings: Settings, args: argparse.Namespace) -> int:
    app = Path(__file__).with_name("app.py")
    command = [sys.executable, "-m", "streamlit", "run", str(app), *args.extra]
    return subprocess.call(command)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stochasticgpt",
        description="RAG tutor for IND ENG 173 that answers from your own course PDFs.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("ingest", help="read the PDFs in the data directory and (re)build the index")

    ask = sub.add_parser("ask", help="ask one question from the terminal")
    ask.add_argument("question", nargs="+", help="the question to ask")
    ask.add_argument(
        "--no-sources",
        dest="sources",
        action="store_false",
        help="do not print the retrieved excerpts after the answer",
    )

    doctor = sub.add_parser("doctor", help="check configuration, PDFs, index and models")
    doctor.add_argument(
        "--live",
        action="store_true",
        help="also make one small embedding and chat call to test the key",
    )

    report = sub.add_parser(
        "report", help="summarise logged questions, answers and feedback: what to improve"
    )
    report.add_argument(
        "--weak-score",
        type=float,
        default=DEFAULT_WEAK_SCORE,
        help=f"list questions whose best excerpt scored below this (default {DEFAULT_WEAK_SCORE})",
    )
    report.add_argument(
        "--limit", type=int, default=10, help="maximum questions listed per section (default 10)"
    )

    sub.add_parser(
        "ui",
        help="start the Streamlit web app (extra arguments go to `streamlit run`)",
    )
    return parser


COMMANDS = {
    "ingest": cmd_ingest,
    "ask": cmd_ask,
    "doctor": cmd_doctor,
    "report": cmd_report,
    "ui": cmd_ui,
}


def main(argv: list[str] | None = None) -> int:
    load_dotenv(find_dotenv(usecwd=True))
    parser = build_parser()
    args, extra = parser.parse_known_args(argv)
    if extra and args.command != "ui":
        parser.error(f"unrecognized arguments: {' '.join(extra)}")
    args.extra = extra
    try:
        settings = Settings.from_env()
        return COMMANDS[args.command](settings, args)
    except (ConfigError, NoDocumentsError, StoreError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        if not providers.is_api_error(exc):
            raise  # a bug, not a network/API problem: keep the traceback
        print(f"error: {providers.explain_api_error(exc, settings)}", file=sys.stderr)
        return 1
