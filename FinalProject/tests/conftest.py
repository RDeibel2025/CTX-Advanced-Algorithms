"""Shared pytest setup: put ``FinalProject/src`` on ``sys.path``.

This lets a bare ``pytest -q`` run from ``FinalProject/`` import the
``neardup`` package without installing it or setting ``PYTHONPATH``.
"""

import os
import sys

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)
