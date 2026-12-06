"""Shared pytest setup: put ``FinalProject/src`` on ``sys.path``.

This lets a bare ``pytest -q`` run from ``FinalProject/`` import the
``algorithms``, ``data_structures`` and ``utils`` packages without installing it or setting ``PYTHONPATH``.
"""

import os
import sys

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)


import pytest  # noqa: E402


@pytest.fixture()
def config():
    """The validated default configuration (``configs/default.yaml``), fresh for each test."""
    from main import DEFAULT_CONFIG
    from utils.config import load_config

    return load_config(DEFAULT_CONFIG)
