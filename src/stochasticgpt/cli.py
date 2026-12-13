"""Command line interface: ``stochasticgpt ingest | ask | doctor | report | eval | ui``."""

from __future__ import annotations

import argparse
import subprocess
import sys
import textwrap
from pathlib import Path

from dotenv import find_dotenv, load_dotenv

from . import __version__, evals, providers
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


def cmd_eval(settings: Settings, args: argparse.Namespace) -> int:
    from dataclasses import replace

    if args.rescore:
        from .tutor import contents_list

        manifest = read_manifest(settings.index_dir)
        contents = contents_list(manifest.documents) if manifest else ""
        data = evals.rescore(evals.load_results(args.rescore), contents)
        baseline = evals.load_results(args.baseline)["summary"] if args.baseline else None
        print(evals.render_summary(data["summary"], data["meta"], baseline), end="")
        print("\nFailures\n--------")
        print(evals.failures(data["cases"], limit=args.limit), end="")
        evals.save_results(args.rescore, data["meta"], data["summary"], data["cases"])
        print(f"\nRe-checked and updated {args.rescore}")
        return 0
    cases = evals.load_cases(args.cases)
    if args.kind:
        cases = [c for c in cases if c.kind in args.kind]
    if args.chat_model:
        settings = replace(settings, chat_model=args.chat_model)
    if args.thinking:
        settings = replace(settings, thinking=args.thinking)
    if args.max_tokens:
        settings = replace(settings, max_tokens=args.max_tokens)
    tutor = load_tutor(settings)
    judge = None
    if args.judge:
        judge_model = args.judge_model or settings.chat_model
        judge = providers.make_chat_model(replace(settings, chat_model=judge_model, thinking="off"))
    judge_name = (args.judge_model or settings.chat_model) if args.judge else None
    print(
        f"Running {len(cases)} case(s) x {args.repeat} with {settings.chat_model}"
        + (f", judged by {judge_name}" if judge else "")
        + (" (retrieval only)" if args.retrieval_only else "")
    )
    results = []
    for run in range(1, args.repeat + 1):
        for number, case in enumerate(cases, start=1):
            print(f"\r  run {run}: {number}/{len(cases)} {case.id[:40]:40s}", end="", flush=True)
            results.append(
                evals.run_case(
                    tutor, case, judge=judge, retrieval_only=args.retrieval_only, run=run
                )
            )
    print()
    meta = evals.run_meta(settings, args.cases, len(cases), args.repeat, judge_name)
    meta["retrieval_only"] = args.retrieval_only
    summary = evals.summarize(results)
    baseline = evals.load_results(args.baseline)["summary"] if args.baseline else None
    print()
    print(evals.render_summary(summary, meta, baseline), end="")
    print("\nFailures\n--------")
    print(evals.failures(results, limit=args.limit), end="")
    out = args.out or Path("evals/results") / (
        meta["timestamp"].replace(":", "").replace("+0000", "Z")
        + "-"
        + settings.chat_model.replace("/", "_")
        + ".json"
    )
    evals.save_results(out, meta, summary, results)
    print(f"\nSaved {out}")
    return 0


def cmd_eval_import(settings: Settings, args: argparse.Namespace) -> int:
    import json

    log = open_log(settings)
    if not log.enabled:
        print("Logging is off (STOCHASTICGPT_LOGGING=off): there is no log to import.")
        return 1
    drafts = evals.cases_from_log(log.read(), settings.history_turns)
    if not drafts:
        print(f"No questions in {settings.log_file}.")
        return 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        "".join(json.dumps(d, ensure_ascii=False) + "\n" for d in drafts), encoding="utf-8"
    )
    print(
        f"Wrote {len(drafts)} draft case(s) to {args.out}. Fill in 'expect_chapters' for each "
        "(or change 'kind' to contents / out_of_scope), then copy the ones you want into "
        "evals/cases.jsonl."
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

    ev = sub.add_parser("eval", help="score the tutor on labelled questions (evals/cases.jsonl)")
    ev.add_argument(
        "--cases",
        type=Path,
        default=Path("evals/cases.jsonl"),
        help="case file (default evals/cases.jsonl)",
    )
    ev.add_argument(
        "--kind",
        action="append",
        choices=evals.KINDS,
        help="only run cases of this kind (repeatable)",
    )
    ev.add_argument(
        "--retrieval-only",
        action="store_true",
        help="score retrieval only: no answers, no chat calls except follow-up rewrites",
    )
    ev.add_argument(
        "--judge",
        action="store_true",
        help="also have a model grade each answer (grounded, answers question, clarity)",
    )
    ev.add_argument("--judge-model", help="model that grades (default: the chat model)")
    ev.add_argument("--chat-model", help="chat model to evaluate (default: configured one)")
    ev.add_argument(
        "--thinking",
        choices=("off", "on", "default"),
        help="override STOCHASTICGPT_THINKING for this run",
    )
    ev.add_argument("--max-tokens", type=int, help="override STOCHASTICGPT_MAX_TOKENS")
    ev.add_argument("--repeat", type=int, default=1, help="run every case N times (default 1)")
    ev.add_argument("--baseline", type=Path, help="earlier results file to compare against")
    ev.add_argument(
        "--out", type=Path, help="results file (default evals/results/<time>-<model>.json)"
    )
    ev.add_argument("--limit", type=int, default=15, help="failures listed (default 15)")
    ev.add_argument(
        "--rescore",
        type=Path,
        metavar="RESULTS",
        help="re-run the answer checks on a saved results file (no model calls)",
    )

    imp = sub.add_parser("eval-import", help="turn logged questions into draft eval cases")
    imp.add_argument(
        "--out",
        type=Path,
        default=Path("evals/candidates.jsonl"),
        help="draft case file (default evals/candidates.jsonl)",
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
    "eval": cmd_eval,
    "eval-import": cmd_eval_import,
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
    except (ConfigError, NoDocumentsError, StoreError, evals.EvalCaseError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        if not providers.is_api_error(exc):
            raise  # a bug, not a network/API problem: keep the traceback
        print(f"error: {providers.explain_api_error(exc, settings)}", file=sys.stderr)
        return 1
