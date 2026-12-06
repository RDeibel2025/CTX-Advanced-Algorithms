"""Dataset loaders: ``synthetic`` (seeded generator), ``tsv`` (any corpus file) and ``newsgroups`` (real text).

The real corpus is **20 Newsgroups** (18,846 Usenet posts on 20 topics; the
"bydate" version scikit-learn distributes; Lang, 1995), fetched with
``sklearn.datasets.fetch_20newsgroups(subset="all", remove=())`` into the
git-ignored ``data/cache``. Headers, signatures and quoted replies are kept
on purpose: cross-posts, quoted replies and reposts are where real
near-duplication lives. Nothing downloaded is ever committed.

Author:
    Robert Deibel - CSC 5300 Advanced Algorithms, Concordia University Texas.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

from utils.ingest import Document, load_tsv
from utils.synthetic import generate_corpus

DATASETS_HELP = (
    "synthetic (the seeded generator), tsv (a corpus file) or newsgroups "
    "(20 Newsgroups, downloaded once into data/cache)"
)


class DatasetUnavailable(RuntimeError):
    """Raised when a dataset cannot be loaded (for example, the 20 Newsgroups download fails)."""


def synthetic_of_size(
    n: int, seed: int, synthetic: Optional[Dict[str, Any]] = None
) -> List[Document]:
    """Return exactly ``n`` synthetic documents from the seeded generator.

    The generator makes about 1.5 documents per base document with the
    default settings, so enough base documents are generated and the shuffled
    list is cut to ``n`` (its ids stay ``doc_00000 .. doc_{n-1}``).

    Args:
        n: Number of documents wanted.
        seed: Generator seed.
        synthetic: The config's ``synthetic`` section (generator parameters).

    Returns:
        ``n`` documents.

    Examples:
        >>> len(synthetic_of_size(25, seed=1))
        25
    """
    params = dict(synthetic or {})
    params.pop("n_base", None)
    if "doc_len" in params:
        params["doc_len"] = tuple(params["doc_len"])
    n_base = max(1, math.ceil(n / 1.5) + 5)
    while True:
        docs = generate_corpus(n_base=n_base, seed=seed, **params)
        if len(docs) >= n:
            return docs[:n]
        n_base = math.ceil(n_base * 1.2) + 1


def load_newsgroups(cache_dir: str, limit: Optional[int] = None) -> List[Document]:
    """Return the 20 Newsgroups posts (all 18,846, or the first ``limit``) as documents.

    Raises:
        DatasetUnavailable: If scikit-learn is missing or the download fails.
    """
    try:
        from sklearn.datasets import fetch_20newsgroups
    except ImportError as err:  # pragma: no cover - dependency pinned
        raise DatasetUnavailable(f"scikit-learn is not installed: {err}") from err
    try:
        bunch = fetch_20newsgroups(
            subset="all", data_home=cache_dir, remove=(), download_if_missing=True
        )
    except (
        Exception
    ) as err:  # noqa: BLE001 - network, proxy or archive errors all mean "unavailable"
        raise DatasetUnavailable(
            f"20 Newsgroups could not be loaded into {cache_dir}: {err}"
        ) from err
    texts = bunch.data if limit is None else bunch.data[:limit]
    return [Document(f"ng_{i:05d}", text) for i, text in enumerate(texts)]


def load_dataset(
    name: str, config: Dict[str, Any], n: Optional[int] = None, path: Optional[str] = None
) -> List[Document]:
    """Load a dataset by name.

    Args:
        name: ``"synthetic"``, ``"tsv"`` or ``"newsgroups"``.
        config: The validated configuration.
        n: For ``synthetic``, the number of documents (default: the
            configured ``n_base`` corpus); for ``newsgroups``, an optional limit.
        path: For ``tsv``, the file (default: ``data.synthetic_tsv``).

    Returns:
        The documents.

    Raises:
        ValueError: For an unknown dataset name.
        DatasetUnavailable: If the real corpus cannot be loaded.
    """
    if name == "synthetic":
        syn = config["synthetic"]
        if n is None:
            params = dict(syn)
            params["doc_len"] = tuple(params["doc_len"])
            return generate_corpus(seed=config["seed"], **params)
        return synthetic_of_size(n, config["seed"], syn)
    if name == "tsv":
        return load_tsv(path or config["data"]["synthetic_tsv"])
    if name == "newsgroups":
        return load_newsgroups(config["data"]["cache_dir"], limit=n)
    raise ValueError(f"unknown dataset {name!r}; expected synthetic, tsv or newsgroups")
