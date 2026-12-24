# Contributing

Thanks for helping with Autofit. Bug reports, ideas and pull requests are welcome.

## Issues

Open an [issue](https://github.com/PriorLabs/autofit/issues) with what you did,
what you expected and what happened, plus the output of `/af doctor` (or
`autofit doctor`). The feedback zip (`/af feedback`) holds the conversations,
including rows of your data. Before you share it, publicly or privately, make
sure it holds nothing you are not comfortable sharing.

Report security problems privately, as [SECURITY.md](SECURITY.md) describes.

## Pull requests

For anything larger than a small fix, open an issue first so we can agree on the
approach.

## Development

The plugin is the folder `plugins/autofit`: it is all that the marketplace
(`.claude-plugin/marketplace.json`) installs. Everything outside it, such as
tests, QA and CI, stays in the repository. To work on the plugin, load it from
your checkout, from the repository root:

```bash
claude --plugin-dir plugins/autofit
```

Do this once after cloning: the first time Claude Code loads the plugin, it
writes the plugin API's types to `plugins/autofit/.claude-plugin/types/`
(ignored by git), which `tsconfig.json` and your editor need.

| Path | Contents |
| --- | --- |
| `plugins/autofit/src/autofit/core` | The Autofit loop: agent, evaluation, ensemble, TabPFN API calls |
| `plugins/autofit/src/autofit/agents` | The programs the agent can run in (Claude Code, Codex), one module each; standard library only |
| `plugins/autofit/src/autofit/session` | Background host, CLI and MCP server |
| `plugins/autofit/hooks`, `skills`, `.claude-plugin`, `.mcp.json` | The Claude Code plugin |
| `tests/` | Python tests, and the plugin's UI tests in `tests/mod` (`run.sh` runs them) |
| `qa/` | Live test scenarios for `/autofit-qa` |

The Python project (`pyproject.toml`, `uv.lock`) is in the plugin folder, since
the plugin installs itself from it. Run uv from the repository root with the
project set, as CI does:

```bash
export UV_PROJECT=plugins/autofit   # or pass --project plugins/autofit to each uv command
```

Ruff and pytest read their settings from `ruff.toml` and `pytest.ini` at the
root. A checkout from before the plugin moved into `plugins/autofit` has an
unused `.venv` at the root: delete it.

Before you open a pull request:

```bash
uv run ruff check .
uv run ruff format .
uv run pytest -n 4 tests
sh tests/mod/run.sh                         # when you change hooks/register.ts
claude plugin validate plugins/autofit      # when you change the plugin's manifests
claude plugin validate .                    # when you change the marketplace
uv run --only-group zizmor zizmor .github  # when you change .github/
```

CI runs the same checks, with the Python tests on Linux and macOS and on
Python 3.11 and 3.13. Without `GH_TOKEN`, zizmor skips its online audits (for
example, that each pinned SHA belongs to its action's repository); CI runs them
with its read-only token. The tests fake Claude Code, Codex and the TabPFN API, so
they need no keys.

To add another program for the agent to run in, write a module in
`plugins/autofit/src/autofit/agents` with an `Agent` and a `Session` (see
`base.py`; `codex.py` is the shorter example) and add it to `AGENTS` in
`__init__.py`. Add its models to `AgentModel` in `session/mcp_server.py` (a test
checks the two lists match) and its setup checks to `CHECK_TOPICS` in
`hooks/register.ts`, and fake it in the tests as `tests/core/codex_stub.py` does.

To try Autofit live, the way a user does, ask Claude Code in this repository for
`/autofit-qa` (`smoke`, `full`, scenario names, or a test described in your own
words). It starts a clean Claude Code per scenario in a pane of your terminal
tool (Rex, Herdr, tmux or another), acts as the user through the scenarios in
`qa/scenarios`, and writes a report that compares each check with earlier runs.
It needs a Claude Code login and a TabPFN token and uses both for real, so it
costs money; it is optional and CI does not run it. `qa/README.md` covers the
cost, the permission modes and how to write a scenario.

Leave `uv.lock` alone unless your change needs a new dependency; maintainers
update the lock.

## Releasing

Claude Code updates an installed plugin only when the version in
`plugins/autofit/.claude-plugin/plugin.json` changes, so a merge to `main`
reaches people who already have Autofit only with the next release. A new
install gets `main` as it is. Maintainers release:

1. In one pull request, run `uv version --bump patch` (or `minor`, `major`),
   which sets the version in the plugin's `pyproject.toml` and `uv.lock`, and
   set the same version in `plugins/autofit/.claude-plugin/plugin.json`.
   `tests/test_version.py` fails while the three differ.
2. Merge it.
3. Publish a GitHub release on the merge commit, with short notes on what
   changed for users. It creates the tag:

   ```bash
   gh release create vX.Y.Z --target <full SHA of the merge commit> --title vX.Y.Z --notes "..."
   ```

   A saved model loads only with the `src/autofit/core`, Python
   (`.python-version`) and packages (`_MODEL_PACKAGES` in
   `src/autofit/session/sessions.py`) that saved it, all in `plugins/autofit`.
   When one of them changed since the last release, say in the notes that
   sessions saved before it no longer predict or score; that alone does not make
   the release a minor one.

Which number to raise:

- **Patch** (0.1.0 → 0.1.1): fixes and small changes users need not act on.
- **Minor** (0.1.1 → 0.2.0): new features. Before 1.0, also anything that breaks
  what users have: renamed or removed commands or tools, sessions that earlier
  releases saved and this one no longer lists or opens, or a higher minimum
  Claude Code or uv.
- **Major**: from 1.0 on, changes that break what users have.

By contributing, you agree that your contributions are licensed under the
[Apache License 2.0](LICENSE).
