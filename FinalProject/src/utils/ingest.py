"""Load a corpus from a TSV file and normalize document text.

Corpus format: UTF-8 text, one document per line, ``doc_id<TAB>text``. There
is no header line. Blank lines are skipped. Everything after the first tab is
the text, so the text itself may contain further tabs.

Author:
    Robert Deibel - CSC 5300 Advanced Algorithms, Concordia University Texas.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List

_NON_ALNUM = re.compile(r"[^a-z0-9]+")


@dataclass(frozen=True)
class Document:
    """One document of a corpus.

    Attributes:
        doc_id: The document's identifier, unique within a corpus.
        text: The raw text.

    Examples:
        >>> Document("doc_00000", "Hello world").doc_id
        'doc_00000'
    """

    doc_id: str
    text: str


def load_tsv(path: str) -> List[Document]:
    """Read ``doc_id<TAB>text`` lines into documents, in file order.

    Args:
        path: The TSV file.

    Returns:
        The documents, blank lines skipped.

    Raises:
        ValueError: If a non-blank line has no tab or an empty id (the
            message names the 1-based line number), or if an id repeats.

    Time Complexity:
        O(total characters).

    Space Complexity:
        O(total characters).
    """
    documents: List[Document] = []
    seen = {}
    with open(path, encoding="utf-8") as handle:
        for line_no, raw in enumerate(handle, start=1):
            line = raw.rstrip("\n").rstrip("\r")
            if not line.strip():
                continue
            if "\t" not in line:
                raise ValueError(f"{path}: line {line_no} has no tab between doc_id and text")
            doc_id, text = line.split("\t", 1)
            doc_id = doc_id.strip()
            if not doc_id:
                raise ValueError(f"{path}: line {line_no} has an empty doc_id")
            if doc_id in seen:
                raise ValueError(
                    f"{path}: line {line_no} repeats doc_id {doc_id!r} (first on line {seen[doc_id]})"
                )
            seen[doc_id] = line_no
            documents.append(Document(doc_id, text))
    return documents


def normalize(text: str) -> List[str]:
    """Lowercase, turn every character outside ``[a-z0-9]`` into a space, and split.

    Args:
        text: Raw text.

    Returns:
        The tokens, in order.

    Time Complexity:
        O(len(text)).

    Examples:
        >>> normalize("Hello, World! It's 2026.")
        ['hello', 'world', 'it', 's', '2026']
        >>> normalize("   ")
        []
    """
    return _NON_ALNUM.sub(" ", text.lower()).split()
