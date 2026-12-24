"""`autofit configure`: flags, the terminal's questions, the MCP tool."""

from __future__ import annotations

import io
import json
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from autofit import configure, login, settings
from autofit.session import feedback, mcp_server
from autofit.session.cli import main
from tests.fake_tabpfn_server import FakeServer, fake_tabpfn_server


@pytest.fixture(autouse=True)
def config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "config.json"
    monkeypatch.setenv("AUTOFIT_CONFIG_FILE", str(path))
    return path


@pytest.fixture
def server() -> Iterator[FakeServer]:
    with fake_tabpfn_server() as s:
        yield s


def _answers(*lines: str) -> tuple[Callable[[str], str], list[str]]:
    """A terminal that answers `lines` in turn, then ends (EOF)."""
    left = list(lines)
    asked: list[str] = []

    def read(prompt: str) -> str:
        asked.append(prompt)
        if not left:
            raise EOFError
        return left.pop(0)

    return read, asked


def _ask(
    *lines: str, sign_in: Callable[[], dict] = lambda: {"text": "Signed in."}
) -> tuple[dict, list]:
    read, asked = _answers(*lines)
    said: list[str] = []
    out = configure.ask(sign_in, read=read, read_secret=read, say=said.append)
    return out, asked


# --- flags -----------------------------------------------------------------------


def test_use_endpoint__checked__saved_with_its_key(server: FakeServer) -> None:
    server.key = "K"
    endpoint = settings.parse(server.url)

    out = configure.use_endpoint(endpoint, key="K")

    assert out["saved"] and out["ok"]
    assert settings.endpoint() == endpoint
    assert settings.tabpfn_key(server.url) == "K"


def test_use_endpoint__failing_check__nothing_saved_and_the_field(
    server: FakeServer,
) -> None:
    server.key = "K"

    out = configure.use_endpoint(settings.parse(server.url), key="WRONG")

    assert not out["saved"] and out["field"] == "key"
    assert settings.endpoint() is None
    assert settings.tabpfn_key(server.url) is None


def test_use_endpoint__an_empty_key__checked_without_the_saved_one(
    server: FakeServer,
) -> None:
    server.key = "K"
    configure.use_endpoint(settings.parse(server.url), key="K")

    out = configure.use_endpoint(settings.parse(server.url), key="")

    assert not out["saved"] and out["field"] == "key"
    assert settings.tabpfn_key(server.url) == "K"


def test_use_endpoint__the_variable_overrides__said(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(settings.URL_VARIABLE, "api")

    out = configure.use_endpoint(settings.parse(server.url))

    assert out["saved"] and settings.URL_VARIABLE in out["text"]


def test_use_endpoint__check_only__saves_nothing(server: FakeServer) -> None:
    out = configure.use_endpoint(settings.parse(server.url), save=False)

    assert out["ok"] and not out["saved"] and settings.endpoint() is None


def test_use_api__drops_the_endpoint_keeps_its_key(server: FakeServer) -> None:
    configure.use_endpoint(settings.parse(server.url), key="K", check=False)

    configure.use_api()

    assert settings.endpoint() is None
    assert configure.show()["text"] == "Autofit uses the Prior Labs TabPFN API."
    # Back on the endpoint, its key is still there.
    configure.use_endpoint(settings.parse(server.url), check=False)
    assert settings.tabpfn_key(server.url) == "K"


@pytest.mark.parametrize("signed_in", [True, False])
def test_configure_tabpfn__the_api_check_only__nothing_changes(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch, signed_in: bool
) -> None:
    from autofit import prerequisites

    token = "T" if signed_in else None
    monkeypatch.setattr(prerequisites, "tabpfn_token", lambda: token)
    monkeypatch.setattr(prerequisites, "token_well_formed", lambda _: True)
    endpoint = settings.parse(server.url)
    configure.use_endpoint(endpoint, key="K", check=False)

    out = mcp_server.configure_tabpfn.__wrapped__(platform="api", check_only=True)

    assert not out["saved"] and out["ok"] is signed_in
    assert ("signed in" if signed_in else "autofit login") in out["text"]
    assert settings.endpoint() == endpoint
    assert settings.tabpfn_key(server.url) == "K"


def test_cli__key_on_stdin_never_argv__exit_1_on_a_failed_check(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    server.key = "K"
    monkeypatch.setattr("sys.stdin", io.StringIO("WRONG\n"))
    argv = ["configure", "--tabpfn-url", server.url, "--tabpfn-key-stdin", "--json"]

    assert main(argv) == 1
    assert json.loads(capsys.readouterr().out)["field"] == "key"

    monkeypatch.setattr("sys.stdin", io.StringIO("K\n"))
    assert main(argv) == 0
    assert settings.tabpfn_key(server.url) == "K"


def test_cli__sagemaker_async_saved_without_a_check(
    capsys: pytest.CaptureFixture,
) -> None:
    argv = ["configure", "--tabpfn-url", "sagemaker://us-east-1/x"]
    code = main(
        [*argv, "--aws-profile", "prod", "--sagemaker-s3", "s3://b/p", "--no-check"]
    )

    assert code == 0
    assert settings.endpoint() == settings.parse(
        "sagemaker://us-east-1/x", aws_profile="prod", s3="s3://b/p"
    )


def test_cli__sagemaker_again_without_its_flags__the_saved_profile_and_s3_kept(
    capsys: pytest.CaptureFixture,
) -> None:
    url = "sagemaker://us-east-1/x"
    flags = ["--aws-profile", "prod", "--sagemaker-s3", "s3://b/p"]
    main(["configure", "--tabpfn-url", url, *flags, "--no-check"])
    capsys.readouterr()

    assert main(["configure", "--tabpfn-url", url, "--no-check", "--json"]) == 0

    said = json.loads(capsys.readouterr().out)["text"]
    assert "(async), signed with the AWS profile prod" in said
    assert settings.endpoint() == settings.parse(url, aws_profile="prod", s3="s3://b/p")


def test_cli__sagemaker_flags_empty__cleared(capsys: pytest.CaptureFixture) -> None:
    url = "sagemaker://us-east-1/x"
    flags = ["--aws-profile", "prod", "--sagemaker-s3", "s3://b/p"]
    main(["configure", "--tabpfn-url", url, *flags, "--no-check"])

    main(["configure", "--tabpfn-url", url, "--aws-profile", "", "--no-check"])
    assert settings.endpoint() == settings.parse(url, s3="s3://b/p")
    main(["configure", "--tabpfn-url", url, "--sagemaker-s3", "", "--no-check"])
    assert settings.endpoint() == settings.parse(url)


def test_parse__another_sagemaker_endpoint__inherits_nothing() -> None:
    settings.save(
        settings.parse("sagemaker://us-east-1/x", aws_profile="prod", s3="s3://b/p")
    )

    assert configure.parse("sagemaker://us-east-1/y") == settings.parse(
        "sagemaker://us-east-1/y"
    )
    assert configure.parse("sagemaker://eu-west-1/x") == settings.parse(
        "sagemaker://eu-west-1/x"
    )


def test_configure_tabpfn__sagemaker_again__the_saved_profile_kept(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    url = "sagemaker://us-east-1/x"
    settings.save(settings.parse(url, aws_profile="prod"))
    checked: list[settings.Endpoint] = []
    monkeypatch.setattr(
        configure, "use_endpoint", lambda endpoint, **_: checked.append(endpoint) or {}
    )

    mcp_server.configure_tabpfn.__wrapped__(url=url)

    assert checked == [settings.parse(url, aws_profile="prod")]


def test_cli__endpoint_flags_without_a_url__refused(
    capsys: pytest.CaptureFixture,
) -> None:
    assert main(["configure", "--platform", "azure"]) == 1
    assert "go with --tabpfn-url" in capsys.readouterr().err


def test_cli__azure_over_http__refused(capsys: pytest.CaptureFixture) -> None:
    code = main(
        ["configure", "--tabpfn-url", "http://x.example", "--platform", "azure"]
    )

    assert code == 1 and "https" in capsys.readouterr().err


# --- the terminal ----------------------------------------------------------------


def test_ask__a_choice_not_on_the_list__asked_again(server: FakeServer) -> None:
    out, asked = _ask("12", "x", "2", server.url, "")

    assert out["saved"] and settings.endpoint() == settings.parse(server.url)
    assert sum(p.startswith("Choose") for p in asked) == 3


def test_ask__a_refused_key__asked_again_from_the_key(server: FakeServer) -> None:
    server.key = "K"

    out, asked = _ask("2", server.url, "WRONG", "y", "K")

    assert out["saved"] and settings.tabpfn_key(server.url) == "K"
    # After the failure, only the key is asked again, the URL kept.
    assert [p for p in asked if p.startswith("The container's URL")] == [
        "The container's URL (such as http://gpu-box:8080): "
    ]


def test_ask__a_settings_file_not_readable__said_and_replaced(
    config: Path, server: FakeServer
) -> None:
    config.write_text("{not json")

    shown = configure.show()
    out, _ = _ask("2", server.url, "")

    assert shown["source"] == "error" and "cannot be read" in shown["text"]
    assert out["saved"] and settings.endpoint() == settings.parse(server.url)


def test_ask__a_url_not_valid__asked_again(server: FakeServer) -> None:
    out, _ = _ask("2", "gpu-box", "", server.url, "")

    assert out["saved"]


def test_ask__the_api__sign_in_asked_before_saving(server: FakeServer) -> None:
    configure.use_endpoint(settings.parse(server.url), check=False)

    out, _ = _ask("1")  # the end of input at the sign-in question

    assert out == {"saved": False, "text": "Nothing changed."}
    assert settings.endpoint() == settings.parse(server.url)


def test_ask__the_api__saved_and_signed_in() -> None:
    out, _ = _ask("1", "")

    assert out["saved"] and out["text"].endswith("Signed in.")


def test_ask__ctrl_c_in_the_sign_in__the_api_said_saved(server: FakeServer) -> None:
    configure.use_endpoint(settings.parse(server.url), check=False)

    def interrupted() -> dict:
        raise KeyboardInterrupt

    out, _ = _ask("1", "", sign_in=interrupted)

    assert out["saved"] and "Sign-in canceled" in out["text"]
    assert settings.endpoint() is None


def test_ask__ctrl_c__nothing_changed() -> None:
    def interrupted(prompt: str) -> str:
        raise KeyboardInterrupt

    out = configure.ask(
        lambda: {}, read=interrupted, read_secret=interrupted, say=print
    )

    assert not out["saved"] and settings.endpoint() is None


# --- elsewhere -----------------------------------------------------------------


def test_mcp__configure_tabpfn__sets_and_checks_an_address_never_a_key(
    server: FakeServer,
) -> None:
    out = mcp_server.configure_tabpfn.__wrapped__(url=server.url)

    assert out["saved"] and settings.endpoint() == settings.parse(server.url)
    assert "key" not in mcp_server.configure_tabpfn.__wrapped__.__annotations__


@pytest.mark.parametrize("plugin", [True, False])
def test_mcp__configure_tabpfn__a_key_needed__not_saved_the_way_to_give_it(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch, plugin: bool
) -> None:
    server.key = "K"
    if plugin:
        monkeypatch.setenv("AUTOFIT_VIA_PLUGIN", "1")
    else:
        monkeypatch.delenv("AUTOFIT_VIA_PLUGIN", raising=False)

    out = mcp_server.configure_tabpfn.__wrapped__(url=server.url)

    assert out["field"] == "key" and not out["saved"]
    assert settings.endpoint() is None
    url = settings.parse(server.url).url
    assert f"autofit configure --tabpfn-url {url}" in out["key_how"]
    # The key card is Claude Code's alone: no slash command for other hosts.
    if plugin:
        assert out["key_command"] == f"/af configure key container {url}"
    else:
        assert "key_command" not in out


def test_mcp__configure_tabpfn__api_and_show(server: FakeServer) -> None:
    configure.use_endpoint(settings.parse(server.url), check=False)

    assert mcp_server.configure_tabpfn.__wrapped__(platform="api")["saved"]
    assert "Prior Labs" in mcp_server.configure_tabpfn.__wrapped__()["text"]


def test_login__on_an_endpoint__nothing_to_sign_in_to() -> None:
    settings.save(settings.parse("http://gpu:8080"))

    out = login.login(open_browser=False, say=print)

    assert out["already"] and "nothing to sign in to" in out["text"]


def test_feedback__endpoint_keys_are_taken_out() -> None:
    settings.save_key("https://a.example", "azure-key-0123456789")

    assert "azure-key-0123456789" in feedback._secrets([])


def test_show__a_keys_file_not_readable__said(server: FakeServer) -> None:
    configure.use_endpoint(settings.parse(server.url), check=False)
    settings.key_file().write_text("{not json")

    shown = configure.show()

    assert shown["key_set"] is None and "cannot be read" in shown["text"]
