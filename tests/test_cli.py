import pytest

from stochasticgpt import providers
from stochasticgpt.cli import build_parser, main
from stochasticgpt.vectorstore import MANIFEST_FILE


def test_ingest_then_ask(project_env, fake_models, capsys):
    assert main(["ingest"]) == 0
    out = capsys.readouterr().out
    assert "Reading 3 PDF(s)" in out
    assert "reading 1/3: chapter4.pdf" in out and "reading 3/3: queues/chapter8.pdf" in out
    assert "from 3 file(s) with fake/keyword-embed" in out
    assert (project_env / "index" / MANIFEST_FILE).is_file()

    assert main(["ask", "What", "is", "a", "Poisson", "process?"]) == 0
    out = capsys.readouterr().out
    assert "A Poisson process counts events." in out
    assert "Sources:\n  [1] " in out and "chapter5.pdf, PDF page 1 (score " in out


def test_ask_without_sources(project_env, fake_models, capsys):
    main(["ingest"])
    capsys.readouterr()
    assert main(["ask", "--no-sources", "Poisson"]) == 0
    assert "Sources:" not in capsys.readouterr().out


def test_ask_before_ingest_explains_what_to_do(project_env, fake_models, capsys):
    assert main(["ask", "anything"]) == 1
    assert "Run `stochasticgpt ingest` first" in capsys.readouterr().err


def test_ingest_with_no_pdfs(project_env, fake_models, monkeypatch, capsys, tmp_path):
    monkeypatch.setenv("STOCHASTICGPT_DATA_DIR", str(tmp_path / "empty"))
    assert main(["ingest"]) == 1
    assert "No readable PDFs found" in capsys.readouterr().err


def test_missing_key(project_env, monkeypatch, capsys):
    monkeypatch.setenv("NVIDIA_API_KEY", "")
    assert main(["ingest"]) == 1
    assert "build.nvidia.com" in capsys.readouterr().err


def test_invalid_setting(project_env, monkeypatch, capsys):
    monkeypatch.setenv("STOCHASTICGPT_TOP_K", "lots")
    assert main(["ingest"]) == 1
    assert "STOCHASTICGPT_TOP_K must be an integer" in capsys.readouterr().err


def test_api_failure_becomes_a_readable_message(project_env, monkeypatch, capsys):
    class RejectingEmbeddings:
        def embed_documents(self, texts):
            raise Exception("[403] Forbidden\nAuthorization failed")

    monkeypatch.setattr(providers, "make_embeddings", lambda s: RejectingEmbeddings())
    assert main(["ingest"]) == 1
    assert "NVIDIA rejected the API key (HTTP 403)" in capsys.readouterr().err


def test_programming_errors_are_not_disguised_as_api_errors(project_env, monkeypatch):
    class BuggyEmbeddings:
        def embed_documents(self, texts):
            raise TypeError("a real bug")

    monkeypatch.setattr(providers, "make_embeddings", lambda s: BuggyEmbeddings())
    with pytest.raises(TypeError, match="a real bug"):
        main(["ingest"])


def test_doctor_reports_problems_then_passes(project_env, fake_models, monkeypatch, capsys):
    monkeypatch.setattr(providers, "list_catalog_models", lambda: {"fake/keyword-embed"})
    monkeypatch.setenv("STOCHASTICGPT_CHAT_MODEL", "retired/model")

    assert main(["doctor"]) == 1
    out = capsys.readouterr().out
    assert "[!!] no index" in out
    assert "[!!] retired/model is NOT listed" in out
    assert "[ok] 3 PDF(s)" in out

    monkeypatch.setenv("STOCHASTICGPT_CHAT_MODEL", "fake/keyword-embed")
    main(["ingest"])
    capsys.readouterr()
    assert main(["doctor", "--live"]) == 0
    out = capsys.readouterr().out
    assert "[ok] matches the PDFs on disk" in out
    assert "[ok] chat call succeeded" in out
    assert "All checks passed." in out


def test_doctor_handles_an_unreachable_catalog(project_env, fake_models, monkeypatch, capsys):
    def offline():
        raise OSError("network down")

    monkeypatch.setattr(providers, "list_catalog_models", offline)
    assert main(["doctor"]) == 1
    assert "could not reach the catalog: network down" in capsys.readouterr().out


def test_ui_launches_streamlit_on_the_packaged_app(monkeypatch):
    calls = []
    monkeypatch.setattr("subprocess.call", lambda cmd: calls.append(cmd) or 0)
    assert main(["ui", "--server.port", "8600"]) == 0
    cmd = calls[0]
    assert cmd[1:4] == ["-m", "streamlit", "run"]
    assert cmd[4].replace("\\", "/").endswith("stochasticgpt/app.py")
    assert cmd[5:] == ["--server.port", "8600"]


def test_parser_requires_a_command():
    with pytest.raises(SystemExit):
        build_parser().parse_args([])
