"""Setup for every test, set before any test module imports numpy or scikit-learn."""

import os
import tempfile
from pathlib import Path

import pytest

# Each test process and the hosts it spawns fit small models; with one OpenMP
# thread per process they stop competing for cores. The BLAS and OpenMP pools
# read this once, when first loaded, so it is set here, before the test modules
# under `core/` and `session/` load.
os.environ.setdefault("OMP_NUM_THREADS", "1")

# The real Claude Code and Codex must never run from a test (they would use the
# login): a `claude` and a `codex` that refuse come first on PATH. Tests that need
# one put their fake ahead.
_REFUSE = Path(tempfile.mkdtemp(prefix="autofit-tests-bin-"))
for _agent in ("claude", "codex", "agy"):
    (_REFUSE / _agent).write_text(
        f'#!/bin/sh\necho "the real {_agent} must not run in tests" >&2\nexit 97\n'
    )
    (_REFUSE / _agent).chmod(0o755)
os.environ["PATH"] = f"{_REFUSE}:{os.environ['PATH']}"

# Without keys, a test that would reach the TabPFN API or an LLM provider fails
# instead of calling it. Test doubles under tests/ stand in for both.
for _key in (
    "TABPFN_TOKEN",
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "OPENAI_API_KEY",
    "GEMINI_API_KEY",
):
    os.environ.pop(_key, None)
# `autofit doctor` checks a token against the API: here it gets no answer.
os.environ["TABPFN_CLIENT_API_URL"] = "http://127.0.0.1:9"
# Nor the tokens the Claude Code plugin and `autofit login` saved for this user.
os.environ["AUTOFIT_TOKEN_FILE"] = str(_REFUSE / "no_tabpfn_token")
os.environ["AUTOFIT_LOGIN_TOKEN_FILE"] = str(_REFUSE / "no_login_token")
# Nor the user's TabPFN setting and keys: every test runs on the TabPFN API
# (faked) unless it sets an endpoint itself.
os.environ["AUTOFIT_CONFIG_FILE"] = str(_REFUSE / "autofit" / "config.json")
for _key in [k for k in os.environ if k.startswith(("AUTOFIT_TABPFN_", "AWS_"))]:
    os.environ.pop(_key)
os.environ.pop("AUTOFIT_AWS_PROFILE", None)
# Nor the user's AWS sign-in: a SageMaker test fakes the clients.
os.environ["AWS_CONFIG_FILE"] = str(_REFUSE / "no_aws_config")
os.environ["AWS_SHARED_CREDENTIALS_FILE"] = str(_REFUSE / "no_aws_credentials")
os.environ["AWS_EC2_METADATA_DISABLED"] = "true"
# `autofit doctor` runs as from a shell unless a test says it is the plugin's.
os.environ.pop("AUTOFIT_VIA_PLUGIN", None)
# Nor the user's own sessions: a test that names no session root gets an empty
# one, never `~/.autofit/sessions`, where a command could reach a running fit.
os.environ["AUTOFIT_SESSION_ROOT"] = str(_REFUSE / "sessions")
# Nor reports in the checkout: a session started with no report folder writes
# its report to `$CLAUDE_PROJECT_DIR`.
os.environ["CLAUDE_PROJECT_DIR"] = str(_REFUSE / "project")
(_REFUSE / "project").mkdir()


@pytest.fixture(autouse=True)
def _tabpfn_pin_undone(monkeypatch: pytest.MonkeyPatch) -> None:
    """Undo the TabPFN a host in the test's own process pins in its environment.

    Set empty, which counts as unset, so that monkeypatch takes it out again
    after the test, as it does the request limit a check pinned.
    """
    monkeypatch.setenv("AUTOFIT_TABPFN_PINNED", "")
    monkeypatch.setenv("AUTOFIT_TABPFN_CONCURRENCY", "")


@pytest.fixture(autouse=True)
def _refused_variable_forgotten(monkeypatch: pytest.MonkeyPatch) -> None:
    """Forget a TABPFN_TOKEN refused in an earlier test of this process."""
    from autofit import prerequisites

    monkeypatch.setattr(prerequisites, "_refused_variable", None)
