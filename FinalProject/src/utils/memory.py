"""``tracemalloc`` helpers: measure what a computation allocates, separately from timing it.

Tracing slows Python allocation-heavy code several times over, so memory is
always measured in its own run, never in a timed one.

Author:
    Robert Deibel - CSC 5300 Advanced Algorithms, Concordia University Texas.
"""

from __future__ import annotations

import tracemalloc
from typing import Any, Callable, Tuple


def peak_kib(function: Callable[..., Any], *args: Any, **kwargs: Any) -> Tuple[Any, float]:
    """Run ``function(*args, **kwargs)`` under tracemalloc; return its result and the peak in KiB.

    Examples:
        >>> result, peak = peak_kib(lambda: [0] * 100_000)
        >>> len(result), peak > 700
        (100000, True)
    """
    tracemalloc.start()
    try:
        result = function(*args, **kwargs)
        return result, tracemalloc.get_traced_memory()[1] / 1024
    finally:
        tracemalloc.stop()


def retained_kib(
    function: Callable[..., Any], *args: Any, **kwargs: Any
) -> Tuple[Any, float, float]:
    """Run ``function`` under tracemalloc; return its result, the memory still held at the end and the peak (KiB).

    The retained figure is what the returned object (and anything else still
    alive) occupies, which is the right measure for "what does storing these
    shingle sets or signatures cost".

    Examples:
        >>> result, kept, peak = retained_kib(lambda: bytearray(1 << 20))
        >>> kept >= 1024 and peak >= kept
        True
    """
    tracemalloc.start()
    try:
        result = function(*args, **kwargs)
        current, peak = tracemalloc.get_traced_memory()
        return result, current / 1024, peak / 1024
    finally:
        tracemalloc.stop()
