"""Corpus loading and text normalization."""

import logging

import pytest

from neardup.ingest import Document, load_tsv, normalize
from neardup.logging_setup import FORMAT, get_logger


def write(tmp_path, text):
    path = tmp_path / "corpus.tsv"
    path.write_text(text, encoding="utf-8")
    return str(path)


def test_load_tsv_parses_lines_and_skips_blanks(tmp_path):
    path = write(tmp_path, "d1\tHello world\n\nd2\tSecond\tdocument with a tab\n   \nd3\t\n")
    docs = load_tsv(path)
    assert docs == [Document("d1", "Hello world"), Document("d2", "Second\tdocument with a tab"), Document("d3", "")]


def test_documents_are_frozen():
    doc = Document("d1", "x")
    with pytest.raises(Exception):
        doc.text = "y"


def test_line_without_tab_reports_its_line_number(tmp_path):
    path = write(tmp_path, "d1\tok\n\nno tab here\n")
    with pytest.raises(ValueError, match="line 3"):
        load_tsv(path)


def test_duplicate_ids_raise(tmp_path):
    path = write(tmp_path, "d1\tone\nd2\ttwo\nd1\tthree\n")
    with pytest.raises(ValueError, match="line 3 repeats doc_id 'd1'"):
        load_tsv(path)


def test_empty_id_raises(tmp_path):
    path = write(tmp_path, "\ttext\n")
    with pytest.raises(ValueError, match="line 1"):
        load_tsv(path)


def test_normalize():
    assert normalize("Hello, World!") == ["hello", "world"]
    assert normalize("e-mail: A.B@c.com 42") == ["e", "mail", "a", "b", "c", "com", "42"]
    assert normalize("Ünïcode café") == ["n", "code", "caf"]
    assert normalize("") == []
    assert normalize("\t\n  ") == []


def test_logger_format_and_no_duplicate_handlers():
    first = get_logger("neardup.test_ingest", logging.INFO)
    second = get_logger("neardup.test_ingest", logging.DEBUG)
    assert first is second
    assert len(second.handlers) == 1
    assert second.handlers[0].formatter._fmt == FORMAT
    assert second.level == logging.DEBUG
