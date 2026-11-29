"""One configured logger for the prototype, from the standard ``logging`` module.

Author:
    Robert Deibel - CSC 5300 Advanced Algorithms, Concordia University Texas.
"""

from __future__ import annotations

import logging
from typing import Union

FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def get_logger(name: str = "neardup", level: Union[int, str] = logging.INFO) -> logging.Logger:
    """Return the named logger with one stream handler in the project format.

    Calling it again with the same name changes the level but never adds a
    second handler, so each message is printed once.

    Args:
        name: The logger name.
        level: A ``logging`` level (int or name such as ``"DEBUG"``).

    Returns:
        The configured logger.

    Examples:
        >>> log = get_logger("neardup.doctest", "WARNING")
        >>> log = get_logger("neardup.doctest", "INFO")
        >>> len(log.handlers), log.level == 20
        (1, True)
    """
    logger = logging.getLogger(name)
    if isinstance(level, str):
        level = level.upper()
    logger.setLevel(level)
    if not any(getattr(h, "_neardup", False) for h in logger.handlers):
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(FORMAT))
        handler._neardup = True  # type: ignore[attr-defined]
        logger.addHandler(handler)
    return logger
