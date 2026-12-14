"""A seeded synthetic corpus with planted near-duplicates. No real text is used.

The vocabulary is ``vocab_size`` pronounceable pseudo-words built from
seeded consonant-vowel syllables. Base documents draw their words from a
Zipf-like distribution (``p_i`` proportional to ``1/i`` over a shuffled rank
order), so a few words are very common, as in natural language. For a
``dup_fraction`` share of the base documents, 1 to ``max_variants`` variants
are made; each variant draws an edit rate from [0.02, 0.15] and edits each
word with that probability by substituting it, inserting a word after it,
or deleting it (one third each). The final list is shuffled and given ids
``doc_00000``, ``doc_00001``, ..., so an id does not reveal which documents
are variants.

The planted labels are never used as ground truth: recall is always
measured against the exact pair set (brute force, or the prefix-filter join
in :mod:`algorithms.prefix_filter`, which returns the same pairs), because an
edited variant can fall below the similarity threshold and two documents
that were not planted together can still be similar.

Author:
    Robert Deibel - CSC 5300 Advanced Algorithms, Concordia University Texas.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np

from utils.ingest import Document

_ONSETS = ("b", "d", "f", "g", "k", "l", "m", "n", "p", "r", "s", "t", "v", "z", "h", "j", "w")
_VOWELS = ("a", "e", "i", "o", "u")
_CODAS = ("", "", "", "n", "r", "s", "l")


def make_vocabulary(vocab_size: int, rng: np.random.Generator) -> List[str]:
    """Return ``vocab_size`` distinct pronounceable pseudo-words.

    Each word has 2 or 3 consonant-vowel syllables, sometimes ending in a
    coda consonant.

    Examples:
        >>> words = make_vocabulary(50, np.random.default_rng(0))
        >>> len(words) == len(set(words)) == 50
        True
    """
    words: List[str] = []
    seen = set()
    while len(words) < vocab_size:
        n_syl = 2 if rng.random() < 0.7 else 3
        word = (
            "".join(
                _ONSETS[rng.integers(len(_ONSETS))] + _VOWELS[rng.integers(len(_VOWELS))]
                for _ in range(n_syl)
            )
            + _CODAS[rng.integers(len(_CODAS))]
        )
        if word not in seen:
            seen.add(word)
            words.append(word)
    return words


def _variant(
    words: Sequence[str], vocab: Sequence[str], probs: np.ndarray, rng: np.random.Generator
) -> List[str]:
    """Return an edited copy of ``words``: each word edited with one random rate in [0.02, 0.15]."""
    rate = rng.uniform(0.02, 0.15)
    out: List[str] = []
    for word in words:
        if rng.random() >= rate:
            out.append(word)
            continue
        kind = rng.integers(3)
        if kind == 0:  # substitute
            out.append(vocab[rng.choice(len(vocab), p=probs)])
        elif kind == 1:  # insert after
            out.append(word)
            out.append(vocab[rng.choice(len(vocab), p=probs)])
        # kind == 2: delete
    return out or list(words[:1])


def generate_corpus(
    n_base: int = 400,
    dup_fraction: float = 0.25,
    max_variants: int = 3,
    vocab_size: int = 5000,
    doc_len: Tuple[int, int] = (150, 300),
    seed: int = 42,
) -> List[Document]:
    """Generate a shuffled synthetic corpus with planted near-duplicate variants.

    Args:
        n_base: Number of independent base documents.
        dup_fraction: Share of base documents that get variants.
        max_variants: Each chosen base document gets 1 to this many variants.
        vocab_size: Number of pseudo-words.
        doc_len: Inclusive range of base-document lengths in words.
        seed: Seed of ``numpy.random.default_rng``; the same seed gives the same corpus.

    Returns:
        About ``1.5 * n_base`` documents with the defaults.

    Examples:
        >>> docs = generate_corpus(n_base=20, seed=1)
        >>> docs[0].doc_id, len(docs) >= 20
        ('doc_00000', True)
        >>> generate_corpus(n_base=20, seed=1) == docs
        True
    """
    rng = np.random.default_rng(seed)
    vocab = make_vocabulary(vocab_size, rng)
    weights = 1.0 / np.arange(1, vocab_size + 1)
    probs = (weights / weights.sum())[
        rng.permutation(vocab_size)
    ]  # Zipf-like over a shuffled rank order
    texts: List[List[str]] = []
    for _ in range(n_base):
        length = int(rng.integers(doc_len[0], doc_len[1] + 1))
        texts.append([vocab[i] for i in rng.choice(vocab_size, size=length, p=probs)])
    chosen = rng.choice(n_base, size=int(round(dup_fraction * n_base)), replace=False)
    for b in sorted(chosen.tolist()):
        for _ in range(int(rng.integers(1, max_variants + 1))):
            texts.append(_variant(texts[b], vocab, probs, rng))
    order = rng.permutation(len(texts))
    return [Document(f"doc_{i:05d}", " ".join(texts[j])) for i, j in enumerate(order.tolist())]


def write_tsv(docs: Sequence[Document], path: str) -> None:
    """Write documents as ``doc_id<TAB>text`` lines (UTF-8, no header).

    Raises:
        ValueError: If a document id or text contains a tab or newline.
    """
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        for d in docs:
            if any(c in d.doc_id for c in "\t\n") or "\n" in d.text:
                raise ValueError(f"document {d.doc_id!r} cannot be written as one TSV line")
            handle.write(f"{d.doc_id}\t{d.text}\n")
