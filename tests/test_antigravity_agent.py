"""Offline test suite for `autofit.agents.antigravity` in the project workspace."""

from __future__ import annotations

import sys
from pathlib import Path

_UPSTREAM = Path(__file__).resolve().parents[1] / "upstream" / "autofit"
if str(_UPSTREAM) not in sys.path:
    sys.path.insert(0, str(_UPSTREAM))

from tests.core.test_antigravity_agent import *  # noqa: E402, F401, F403
