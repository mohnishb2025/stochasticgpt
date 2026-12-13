from pathlib import Path

from conftest import make_pdf
from stochasticgpt.ingest import (
    Page,
    find_pdfs,
    ingest_directory,
    load_pages,
    sha256_file,
    split_pages,
)


def test_find_pdfs_is_recursive_case_insensitive_and_sorted(tmp_path: Path):
    make_pdf(tmp_path / "b.pdf", ["b"])
    make_pdf(tmp_path / "A.PDF", ["a"])
    make_pdf(tmp_path / "sub" / "c.pdf", ["c"])
    (tmp_path / "notes.txt").write_text("not a pdf")
    names = [p.relative_to(tmp_path).as_posix() for p in find_pdfs(tmp_path)]
    assert names == ["A.PDF", "b.pdf", "sub/c.pdf"]


def test_find_pdfs_on_missing_directory_returns_empty(tmp_path: Path):
    assert find_pdfs(tmp_path / "nope") == []


def test_load_pages_keeps_1_based_page_numbers_and_drops_blank_pages(tmp_path: Path):
    pdf = make_pdf(tmp_path / "ch.pdf", ["first page", "", "third page"])
    pages, count = load_pages(pdf, tmp_path)
    assert count == 3
    assert [(p.source, p.page, p.text) for p in pages] == [
        ("ch.pdf", 1, "first page"),
        ("ch.pdf", 3, "third page"),
    ]


def test_split_pages_respects_chunk_size_and_keeps_page_of_origin():
    long_text = " ".join(f"word{i}" for i in range(300))
    pages = [Page("a.pdf", 1, long_text), Page("a.pdf", 2, "short page")]
    chunks = split_pages(pages, chunk_size=200, chunk_overlap=20)
    assert len(chunks) > 2
    assert all(len(c.text) <= 200 for c in chunks)
    assert [c.id for c in chunks] == list(range(len(chunks)))
    assert chunks[-1].page == 2 and chunks[-1].text == "short page"
    assert {c.page for c in chunks[:-1]} == {1}


def test_ingest_directory_reads_every_page_not_just_the_first_30(tmp_path: Path):
    # The original prototype indexed only docs[:30]; make sure page 40 is searchable.
    make_pdf(tmp_path / "big.pdf", [f"page {n} content" for n in range(1, 41)])
    result = ingest_directory(tmp_path, chunk_size=200, chunk_overlap=20)
    assert {c.page for c in result.chunks} == set(range(1, 41))


def test_ingest_directory_records_files_and_skips_bad_ones(tmp_path: Path, textbook_dir: Path):
    (textbook_dir / "broken.pdf").write_bytes(b"this is not a pdf")
    make_pdf(textbook_dir / "scanned.pdf", ["", ""])
    result = ingest_directory(textbook_dir, chunk_size=200, chunk_overlap=20)

    assert [f.file for f in result.files] == [
        "chapter4.pdf",
        "chapter5.pdf",
        "queues/chapter8.pdf",
    ]
    chapter4 = result.files[0]
    assert chapter4.pages == 3
    assert chapter4.sha256 == sha256_file(textbook_dir / "chapter4.pdf")

    skipped = dict(result.skipped)
    assert set(skipped) == {"broken.pdf", "scanned.pdf"}
    assert "could not read PDF" in skipped["broken.pdf"]
    assert "no extractable text" in skipped["scanned.pdf"]
    assert {c.source for c in result.chunks} == {f.file for f in result.files}
