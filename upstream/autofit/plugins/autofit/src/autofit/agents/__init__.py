"""The coding agents Autofit runs headless to write its experiments.

A model belongs to one agent (`claude-*` to Claude Code, `gpt-*` to Codex), so the
model a session picks also picks the agent; the agent's own name picks its default
model (`codex`). See `base.py` for what an agent provides and how to add one.
"""

from __future__ import annotations

from autofit.agents.antigravity import Antigravity
from autofit.agents.base import (
    BASH_TIMEOUT_SECONDS,
    COMMAND_TIMEOUT_SECONDS,
    STEER_INBOX_ENV,
    Agent,
    Check,
    Event,
    Results,
    Said,
    Session,
    TurnEnd,
    child_env,
)
from autofit.agents.claude import Claude
from autofit.agents.codex import Codex

AGENTS: tuple[Agent, ...] = (Claude(), Codex(), Antigravity())
DEFAULT_AGENT = AGENTS[0]
# Every model the loop may run on, the default first.
MODELS = tuple(m for a in AGENTS for m in a.models)
DEFAULT_MODEL = MODELS[0]
EFFORTS = DEFAULT_AGENT.efforts
DEFAULT_EFFORT = "high"

__all__ = [
    "AGENTS",
    "BASH_TIMEOUT_SECONDS",
    "COMMAND_TIMEOUT_SECONDS",
    "DEFAULT_EFFORT",
    "DEFAULT_MODEL",
    "EFFORTS",
    "MODELS",
    "STEER_INBOX_ENV",
    "Agent",
    "Check",
    "Event",
    "Results",
    "Said",
    "Session",
    "TurnEnd",
    "by_name",
    "child_env",
    "effort_level",
    "for_model",
    "model_id",
    "vendor",
]


def by_name(name: str) -> Agent | None:
    """The agent called `name` (`claude`, `codex`), or None."""
    return next((a for a in AGENTS if a.name == str(name).strip().lower()), None)


def for_model(model: str | None) -> Agent:
    """The agent whose model `model` is (any of its models); None is the default.

    Takes what `model_id` takes (`codex`, `opus`), and any model of an agent's,
    offered or not.
    """
    if model is None:
        return DEFAULT_AGENT
    try:
        model = model_id(model)
    except ValueError:
        pass
    for agent in AGENTS:
        if agent.owns(model):
            return agent
    raise ValueError(
        f"no agent runs {model!r}: "
        + "; ".join(f"{a.program} runs {', '.join(a.models)}" for a in AGENTS)
    )


def vendor(model: str | None) -> str:
    """Whose use the agent of `model` is (`Claude`, `Codex`), or the default's."""
    try:
        return for_model(model).vendor
    except ValueError:
        return DEFAULT_AGENT.vendor


def model_id(model: str | None) -> str:
    """The id in MODELS that a model name means; None is the default.

    Takes an id, a looser name for one (`opus`, `Fable 5.2`, `GPT-6.3-Astra`), or
    an agent's name for its default model (`codex`).
    """
    if model is None:
        return DEFAULT_MODEL
    agent = by_name(model)
    if agent is not None:
        return agent.models[0]
    for agent in AGENTS:
        found = agent.model_id(str(model))
        if found is not None:
            return found
    raise ValueError(
        f"the agent runs on {', '.join(MODELS)} (or opus, fable, "
        f"{', '.join(a.name for a in AGENTS)}), not {model!r}"
    )


def effort_level(effort: str | None) -> str:
    """The effort level in EFFORTS that `effort` names; None is the default."""
    if effort is None:
        return DEFAULT_EFFORT
    level = str(effort).strip().lower()
    if level not in EFFORTS:
        raise ValueError(
            f"unknown effort level {effort!r}: one of {', '.join(EFFORTS)}"
        )
    return level
