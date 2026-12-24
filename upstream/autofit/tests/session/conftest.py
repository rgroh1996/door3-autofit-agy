"""Shared setup."""

import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

# The test doubles next to the tests (`fake_tabpfn`, `fake_claude`, `session_helpers`)
# import by bare name, here and in the host processes the tests start.
sys.path.insert(0, str(Path(__file__).parent))


@pytest.fixture(autouse=True)
def _release_host_locks() -> Iterator[None]:
    """Locks a test held for a faked live host end with the test."""
    yield
    from session_helpers import release_host_locks

    release_host_locks()
