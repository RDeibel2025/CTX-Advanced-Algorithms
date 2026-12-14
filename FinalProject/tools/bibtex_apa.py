#!/usr/bin/env python3
r"""Format ``docs/references.bib`` as the APA 7 reference list used in the report.

Run from ``FinalProject/``::

    python tools/bibtex_apa.py                    # the list for docs/references.bib
    python tools/bibtex_apa.py path/to/other.bib  # any other bib file

The output is Markdown: one paragraph per entry, entries separated by a blank
line, sorted by the first author's surname (case-insensitive, letters only, so
"scikit-learn developers" sorts under S), with italics written as ``*...*``. It
is meant to match, character for character, the hand-checked list under
"## References" in ``docs/final_report_draft.src.md``.

The parser covers what references.bib uses: ``@article``, ``@book``,
``@inproceedings`` and ``@misc`` entries; brace, quote, number and month-macro
values joined with ``#``; LaTeX accents such as ``{\"e}`` and ``{\'E}``;
brace-protected words such as ``{Web}``; corporate authors in double braces;
and ``%`` comment lines. ``@string`` macros are not expanded.

Where the verified list departs from what the bib fields alone would give, the
change is written down in ``OVERRIDES`` below, keyed by citation key.

Author:
    Robert Deibel - CSC 5300 Advanced Algorithms, Concordia University Texas.
"""

from __future__ import annotations

import argparse
import re
import unicodedata
from collections.abc import Callable
from pathlib import Path

Entry = dict[str, str]
Name = dict[str, str]

DEFAULT_BIB = Path(__file__).resolve().parent.parent / "docs" / "references.bib"

# Hand-made corrections, keyed by citation key, for the places where the verified
# list in docs/final_report_draft.src.md departs from what the bib fields alone
# would give. Each value replaces the bib field of the same name before
# formatting (bib syntax, braces allowed); an empty string drops the field.
OVERRIDES: dict[str, Entry] = {
    # The 1995 ICML proceedings are an edited book (Prieditis & Russell, Eds.), so
    # the book's own title is in sentence case, while the conference named after
    # the colon is a proper noun and keeps its capitals. The bib keeps the
    # publisher's title case.
    "lang1995newsweeder": {
        "booktitle": (
            "Machine learning proceedings 1995: "
            "Proceedings of the Twelfth International Conference on Machine Learning"
        ),
    },
    # The verified list cites the ACL 2022 proceedings by title alone, without
    # the three volume editors recorded in the bib.
    "lee2022deduplicating": {"editor": ""},
}

_MONTH_NAMES = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]
_MONTH_MACROS = {name[:3].lower(): name for name in _MONTH_NAMES}

# LaTeX accent commands and the Unicode combining marks they stand for.
_ACCENTS = {
    "`": "\u0300",
    "'": "\u0301",
    "^": "\u0302",
    "~": "\u0303",
    "=": "\u0304",
    "u": "\u0306",
    ".": "\u0307",
    '"': "\u0308",
    "r": "\u030a",
    "H": "\u030b",
    "v": "\u030c",
    "c": "\u0327",
    "k": "\u0328",
}
_ACCENT_BODY = (
    r"\\(?P<cmd>[`'^~=.\"]|[uvHrck](?=[\s{]))\s*"  # accent command
    r"(?:\{(?P<a>[A-Za-z])\}|(?P<b>[A-Za-z]))"  # the letter it applies to
)
_BRACED_ACCENT = re.compile(r"\{" + _ACCENT_BODY + r"\}")
_BARE_ACCENT = re.compile(_ACCENT_BODY)

_ENTRY_START = re.compile(r"@(?P<type>[A-Za-z]+)\s*\{")
_FIELD_START = re.compile(r"\s*,?\s*(?P<name>[A-Za-z][\w-]*)\s*=\s*")
_BARE_VALUE = re.compile(r"[^\s,#}]+")

# howpublished shapes for online documentation, e.g. "datasketch 2.0.0 documentation"
# and "scikit-learn user guide, section 9.2.2 (version 1.9.1)".
_VERSIONED_DOCS = re.compile(r"(?P<site>.+?) (?P<version>\d+(?:\.\d+)+) documentation")
_VERSIONED_PART = re.compile(r"(?P<site>\S+) (?P<part>.+?) \(version (?P<version>[^)]+)\)")

# ACM-style short names that the bib appends to proceedings titles, e.g.
# "(STOC '02)". They are not part of the published title, so APA drops them.
# IEEE's "(ICDE'06)" is part of the published title, has no space, and stays.
_SHORT_NAME = re.compile(r"\s+\([A-Z][A-Za-z]* '\d{2}\)$")


def parse_bib(path: str | Path) -> list[Entry]:
    """Read a BibTeX file into a list of entries.

    Args:
        path: The ``.bib`` file to read.

    Returns:
        One dict per entry, in file order. ``"ENTRYTYPE"`` holds the lower-case
        entry type and ``"ID"`` the citation key; every other key is a lower-case
        field name whose value keeps its LaTeX markup (braces, accents) with runs
        of whitespace collapsed to one space. Month macros such as ``sep`` become
        full month names.

    Raises:
        ValueError: If an entry's braces are unbalanced.
    """
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    text = "\n".join(line for line in lines if not line.lstrip().startswith("%"))
    entries: list[Entry] = []
    pos = 0
    while (start := _ENTRY_START.search(text, pos)) is not None:
        close = _matching_brace(text, start.end() - 1)
        pos = close + 1
        kind = start["type"].lower()
        if kind in {"comment", "preamble", "string"}:
            continue
        key, _, body = text[start.end() : close].partition(",")
        entry: Entry = {"ENTRYTYPE": kind, "ID": key.strip()}
        i = 0
        while (field := _FIELD_START.match(body, i)) is not None:
            entry[field["name"].lower()], i = _read_value(body, field.end())
        entries.append(entry)
    return entries


def format_entry(entry: Entry) -> str:
    """Format one parsed entry as an APA 7 reference in Markdown.

    Args:
        entry: An entry from :func:`parse_bib`. Any ``OVERRIDES`` for its
            citation key are applied first.

    Returns:
        The reference as one line, e.g. ``Bloom, B. H. (1970). Space/time
        trade-offs ... *Communications of the ACM*, *13*(7), 422-426. https://doi.org/...``.

    Raises:
        ValueError: If the entry type is not one of article, book,
            inproceedings or misc, or the entry has no author.
    """
    entry = _with_overrides(entry)
    formatter = _FORMATTERS.get(entry["ENTRYTYPE"])
    if formatter is None:
        raise ValueError(f"{entry['ID']}: unsupported entry type @{entry['ENTRYTYPE']}")
    authors = _end(_author_list(_names(entry, "author")))
    head = f"{authors} ({_plain(entry.get('year', '')) or 'n.d.'})."
    return " ".join(part for part in [head, *formatter(entry)] if part)


def reference_list(path: str | Path) -> str:
    """Build the full APA 7 reference list for a BibTeX file.

    Args:
        path: The ``.bib`` file to read.

    Returns:
        Every entry formatted by :func:`format_entry`, sorted by the first
        author's surname (then the whole author list, year and title), joined
        by blank lines.
    """
    entries = sorted(parse_bib(path), key=_sort_key)
    return "\n\n".join(format_entry(entry) for entry in entries)


# ---------------------------------------------------------------- bib parsing


def _matching_brace(text: str, start: int) -> int:
    """Index of the ``}`` that closes the ``{`` at ``text[start]``."""
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return i
    raise ValueError(f"unbalanced braces starting at: {text[start:start + 60]!r}")


def _read_value(text: str, i: int) -> tuple[str, int]:
    """Read one field value (pieces joined by ``#``) starting at ``text[i]``.

    Args:
        text: The entry body.
        i: Index just after the field's ``=``.

    Returns:
        The value with whitespace collapsed, and the index just after it.
    """
    pieces: list[str] = []
    while True:
        while i < len(text) and text[i].isspace():
            i += 1
        if text[i] == "{":
            end = _matching_brace(text, i)
            pieces.append(text[i + 1 : end])
            i = end + 1
        elif text[i] == '"':
            end, depth = i + 1, 0
            while text[end] != '"' or depth > 0:
                depth += {"{": 1, "}": -1}.get(text[end], 0)
                end += 1
            pieces.append(text[i + 1 : end])
            i = end + 1
        else:
            word = _BARE_VALUE.match(text, i)
            if word is None:
                raise ValueError(f"cannot read value at: {text[i:i + 60]!r}")
            pieces.append(_MONTH_MACROS.get(word.group().lower(), word.group()))
            i = word.end()
        while i < len(text) and text[i].isspace():
            i += 1
        if i >= len(text) or text[i] != "#":
            return " ".join("".join(pieces).split()), i
        i += 1


def _with_overrides(entry: Entry) -> Entry:
    """Copy of ``entry`` with its ``OVERRIDES`` applied (empty values drop the field)."""
    merged = {**entry, **OVERRIDES.get(entry["ID"], {})}
    return {field: value for field, value in merged.items() if value != ""}


# ---------------------------------------------------------------- LaTeX to text


def _accent(match: re.Match[str]) -> str:
    """Unicode letter for one matched LaTeX accent command."""
    return unicodedata.normalize("NFC", (match["a"] or match["b"]) + _ACCENTS[match["cmd"]])


def _decode_accents(text: str) -> str:
    """Replace ``{\\"e}``, ``\\"{e}`` and ``\\"e`` style accents with Unicode letters."""
    return _BARE_ACCENT.sub(_accent, _BRACED_ACCENT.sub(_accent, text))


def _plain(text: str) -> str:
    """Turn a LaTeX field value into plain text (accents, escapes, dashes, braces).

    Args:
        text: A raw field value from :func:`parse_bib`.

    Returns:
        The text with accents decoded, ``\\&``-style escapes unescaped, ``~`` as a
        space, ``--`` as ``-``, TeX quotes as ``"``, and all braces removed.
    """
    text = _decode_accents(text)
    text = re.sub(r"\\([&%$#_{}])", r"\1", text)
    text = text.replace("~", " ").replace("``", '"').replace("''", '"')
    text = re.sub(r"-{2,3}", "-", text)
    text = text.replace("{", "").replace("}", "")
    return " ".join(text.split())


def _sentence_case(text: str) -> str:
    """APA sentence case for an article, book or web-page title.

    Lower-cases every letter outside braces except the first letter of the title
    and the first letter after a colon (the subtitle), as BibTeX's ``"t"`` case
    change does. Brace-protected text such as ``{Web}`` or ``{P}ython`` keeps its
    case.

    Args:
        text: A raw title from :func:`parse_bib`.

    Returns:
        The title in sentence case, as plain text.
    """
    out: list[str] = []
    depth, keep_next = 0, True
    for ch in _decode_accents(text):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        elif ch.isalpha():
            out.append(ch if keep_next or depth > 0 else ch.lower())
            keep_next = False
            continue
        elif ch == ":" and depth == 0:
            keep_next = True
        out.append(ch)
    return _plain("".join(out))


def _fold(text: str) -> str:
    """Drop diacritics (combining marks), so an E with an acute accent becomes a plain E."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def _end(text: str) -> str:
    """Add a closing period unless the text (ignoring italics) already ends in ``.?!``."""
    return text if text.rstrip("*").endswith((".", "?", "!")) else text + "."


# ---------------------------------------------------------------- names


def _split_top(text: str, separator: str) -> list[str]:
    """Split ``text`` on a regex, ignoring matches inside braces; drop empty parts."""
    pattern = re.compile(separator)
    parts: list[str] = []
    depth = start = i = 0
    while i < len(text):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
        elif depth == 0 and (match := pattern.match(text, i)) and match.end() > i:
            parts.append(text[start:i])
            start = i = match.end()
            continue
        i += 1
    parts.append(text[start:])
    return [part.strip() for part in parts if part.strip()]


def _parse_name(raw: str) -> Name:
    """Split one BibTeX name into surname, given names and suffix.

    Args:
        raw: One name from an author or editor field, as ``Last, First``,
            ``Last, Jr, First``, ``First von Last`` or ``{Corporate Name}``.

    Returns:
        ``{"corporate": ...}`` for a fully braced name, otherwise ``{"last": ...,
        "initials": ..., "suffix": ...}`` with APA initials such as ``"A. Z."``
        (hyphenated given names give ``"J.-P."``; diacritics are kept, as APA 7
        does, so ``{\\'E}douard`` gives ``"\u00c9."``).
    """
    raw = _decode_accents(raw.strip())
    if raw.startswith("{") and _matching_brace(raw, 0) == len(raw) - 1:
        return {"corporate": _plain(raw)}
    parts = _split_top(raw, r",\s*")
    suffix = ""
    if len(parts) == 1:
        words = _split_top(raw, r"\s+")
        cut = next((i for i, w in enumerate(words[:-1]) if w[:1].islower()), len(words) - 1)
        given, last = words[:cut], words[cut:]
    else:
        last, given = _split_top(parts[0], r"\s+"), _split_top(parts[-1], r"\s+")
        suffix = _plain(parts[1]) if len(parts) == 3 else ""
    initials = " ".join(
        "-".join(piece[0] + "." for piece in _plain(word).split("-") if piece) for word in given
    )
    return {"last": _plain(" ".join(last)), "initials": initials, "suffix": suffix}


def _names(entry: Entry, field: str) -> list[Name]:
    """Parsed names from an author or editor field (empty if the field is absent)."""
    return [_parse_name(raw) for raw in _split_top(entry.get(field, ""), r"\s+and\s+")]


def _author_list(names: list[Name]) -> str:
    """APA author element: ``Last, F. M.``, ``&`` before the last, up to 20 names.

    Args:
        names: Parsed authors.

    Returns:
        E.g. ``"Indyk, P., & Motwani, R."``; with 21 or more authors, the first
        19, an ellipsis, and the last author.

    Raises:
        ValueError: If there are no authors.
    """
    if not names:
        raise ValueError("entry has no author")
    shown = []
    for name in names:
        if "corporate" in name:
            shown.append(name["corporate"])
            continue
        text = f"{name['last']}, {name['initials']}" if name["initials"] else name["last"]
        shown.append(f"{text}, {name['suffix']}" if name["suffix"] else text)
    if len(shown) == 1:
        return shown[0]
    if len(shown) > 20:
        return ", ".join(shown[:19]) + ", . . . " + shown[-1]
    return ", ".join(shown[:-1]) + ", & " + shown[-1]


def _editor_list(names: list[Name]) -> str:
    """APA editor element: ``F. M. Last``, ``(Ed.)``/``(Eds.)``, ``&`` before the last.

    Args:
        names: Parsed editors (at least one).

    Returns:
        E.g. ``"A. Prieditis & S. Russell (Eds.)"``.
    """
    shown = []
    for name in names:
        if "corporate" in name:
            shown.append(name["corporate"])
            continue
        text = f"{name['initials']} {name['last']}".strip()
        shown.append(f"{text}, {name['suffix']}" if name["suffix"] else text)
    if len(shown) == 1:
        joined = shown[0]
    elif len(shown) == 2:
        joined = f"{shown[0]} & {shown[1]}"
    else:
        joined = ", ".join(shown[:-1]) + ", & " + shown[-1]
    return f"{joined} ({'Ed.' if len(shown) == 1 else 'Eds.'})"


def _sort_key(entry: Entry) -> tuple[str, str, bool, str, str]:
    """Reference-list order: first surname, whole author list, year (n.d. first), title."""
    entry = _with_overrides(entry)
    names = _names(entry, "author")

    def letters(text: str) -> str:
        return re.sub(r"[^a-z]", "", _fold(text).lower())

    first = names[0] if names else {"last": ""}
    surname = first.get("corporate", first.get("last", ""))
    year = _plain(entry.get("year", ""))
    title = _plain(entry.get("title", ""))
    authors = _author_list(names) if names else ""
    return letters(surname), letters(authors), year.isdigit(), year, letters(title)


# ---------------------------------------------------------------- source elements


def _link(entry: Entry) -> str:
    """``https://doi.org/...`` when the entry has a DOI, else its URL, else ``""``."""
    doi = entry.get("doi", "").strip()
    if doi:
        return "https://doi.org/" + re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:)", "", doi)
    return entry.get("url", "").strip()


def _pages(raw: str) -> str:
    """``pp. 21-29`` for a range, ``p. 5`` for a single page."""
    pages = _plain(raw)
    return f"pp. {pages}" if re.search(r"[-,]", pages) else f"p. {pages}"


def _edition(raw: str) -> str:
    """``(2nd ed.)`` from an edition field such as ``2nd`` or ``2``."""
    edition = _plain(raw)
    if edition.isdigit():
        number = int(edition)
        teen = 11 <= number % 100 <= 13
        edition += "th" if teen else {1: "st", 2: "nd", 3: "rd"}.get(number % 10, "th")
    return f"({edition} ed.)"


def _booktitle(raw: str) -> str:
    """Proceedings title as published: title case kept, bib-only additions removed.

    An IEEE-style ``Proceedings. Name`` becomes ``Proceedings: Name`` (APA
    separates title and subtitle with a colon), and a trailing ACM-style short
    name such as ``(STOC '02)`` is dropped.

    Args:
        raw: The booktitle field from :func:`parse_bib`.

    Returns:
        The booktitle as plain text.
    """
    title = re.sub(r"^Proceedings\. ", "Proceedings: ", _plain(raw))
    return _SHORT_NAME.sub("", title)


def _retrieved(entry: Entry) -> str:
    """Retrieval date such as ``November 29, 2026``, or ``""`` if none is recorded.

    Uses ``urldate`` (ISO ``YYYY-MM-DD``) when present, else a ``Retrieved
    <Month D, YYYY>`` or ``Accessed YYYY-MM-DD`` phrase in ``note``.

    Args:
        entry: A parsed entry.

    Returns:
        The date in APA form, or ``""``.
    """
    note = _plain(entry.get("note", ""))
    iso = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", entry.get("urldate", "").strip())
    if iso is None and (spelled := re.search(r"Retrieved (\w+ \d{1,2}, \d{4})", note)):
        return spelled.group(1)
    iso = iso or re.search(r"Accessed (\d{4})-(\d{2})-(\d{2})", note)
    if iso is None:
        return ""
    year, month, day = (int(part) for part in iso.groups())
    return f"{_MONTH_NAMES[month - 1]} {day}, {year}"


def _source_details(entry: Entry) -> tuple[str, str, str]:
    """Site name, version and bracketed description for an online source.

    Reads ``howpublished`` in one of two shapes, ``<site> <version> documentation``
    (description "Software documentation") or ``<site> <part> (version <version>)``
    (description from the part, e.g. "User guide section 9.2.2"). Explicit
    ``version`` and ``type`` fields win over what is parsed.

    Args:
        entry: A parsed ``@misc`` entry.

    Returns:
        ``(site, version, description)``; missing parts are ``""``.
    """
    published = _plain(entry.get("howpublished", ""))
    site, version, description = published, "", ""
    if docs := _VERSIONED_DOCS.fullmatch(published):
        site, version, description = docs["site"], docs["version"], "Software documentation"
    elif part := _VERSIONED_PART.fullmatch(published):
        text = part["part"].replace(",", "")
        site, version, description = part["site"], part["version"], text[:1].upper() + text[1:]
    version = _plain(entry.get("version", "")) or version
    description = _plain(entry.get("type", "")) or description
    return site, version, description


# ---------------------------------------------------------------- entry types


def _article(entry: Entry) -> list[str]:
    """Title, then ``*Journal*, *volume*(issue), pages.``, then the link."""
    source = f"*{_plain(entry['journal'])}*"
    if entry.get("volume"):
        source += f", *{_plain(entry['volume'])}*"
        if entry.get("number"):
            source += f"({_plain(entry['number'])})"
    if entry.get("pages"):
        source += f", {_plain(entry['pages'])}"
    return [_end(_sentence_case(entry["title"])), _end(source), _link(entry)]


def _book(entry: Entry) -> list[str]:
    """``*Title* (2nd ed.).``, then the publisher, then the link."""
    title = f"*{_sentence_case(entry['title'])}*"
    if entry.get("edition"):
        title += " " + _edition(entry["edition"])
    publisher = _end(_plain(entry["publisher"])) if entry.get("publisher") else ""
    return [_end(title), publisher, _link(entry)]


def _inproceedings(entry: Entry) -> list[str]:
    """Title, then ``In <editors (Eds.),> *Proceedings* (pp. x-y).``, publisher, link."""
    source = "In "
    editors = _names(entry, "editor")
    if editors:
        source += _editor_list(editors) + ", "
    source += f"*{_booktitle(entry['booktitle'])}*"
    if entry.get("pages"):
        source += f" ({_pages(entry['pages'])})"
    publisher = _end(_plain(entry["publisher"])) if entry.get("publisher") else ""
    return [_end(_sentence_case(entry["title"])), _end(source), publisher, _link(entry)]


def _misc(entry: Entry) -> list[str]:
    """Web documentation: ``*Title* (Version x) [Description].``, site, retrieval, URL."""
    site, version, description = _source_details(entry)
    title = f"*{_sentence_case(entry['title'])}*"
    if version:
        title += f" (Version {version})"
    if description:
        title += f" [{description}]"
    link, retrieved = _link(entry), _retrieved(entry)
    if retrieved and link and not entry.get("doi"):
        link = f"Retrieved {retrieved}, from {link}"
    return [_end(title), _end(site) if site else "", link]


_FORMATTERS: dict[str, Callable[[Entry], list[str]]] = {
    "article": _article,
    "book": _book,
    "inproceedings": _inproceedings,
    "misc": _misc,
}


def main() -> None:
    """Print the APA 7 reference list for a bib file (default ``docs/references.bib``)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("bib", nargs="?", default=DEFAULT_BIB, help="BibTeX file to format")
    print(reference_list(parser.parse_args().bib))


if __name__ == "__main__":
    main()
