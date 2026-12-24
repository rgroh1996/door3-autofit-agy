"""`autofit configure`: set which TabPFN Autofit uses, by flags or in a terminal.

The setting itself lives in `autofit.settings`; an endpoint is checked
(`autofit.core.endpoints.check`) before it is saved. A key is only ever given by
the user: on standard input, at a prompt that does not echo it, or as
`AUTOFIT_TABPFN_KEY`; never as an argument or through the agent.
"""

from __future__ import annotations

import dataclasses
import getpass
from collections.abc import Callable

from autofit import settings

_PLATFORMS = (
    (settings.API, "the Prior Labs TabPFN API (sign in with your account)"),
    (settings.CONTAINER, "your own TabPFN container"),
    (settings.AZURE, "Azure AI Foundry / Azure ML"),
    (settings.SAGEMAKER, "AWS SageMaker"),
)
# What the terminal asks for each platform, in order: the answer's name, the
# question, and whether it is a secret. A failed check asks again from the
# answer its `field` names.
_QUESTIONS: dict[str, list[tuple[str, str, bool]]] = {
    settings.CONTAINER: [
        ("url", "The container's URL (such as http://gpu-box:8080)", False),
        ("key", "Its key, if it takes one (Enter: none)", True),
    ],
    settings.AZURE: [
        (
            "url",
            "The scoring URL, from the deployment's Consume tab (https://...)",
            False,
        ),
        ("key", "The deployment's key, from the same tab", True),
    ],
    settings.SAGEMAKER: [
        ("region", "The AWS region (such as us-east-1)", False),
        ("name", "The SageMaker endpoint's name", False),
        (
            "aws_profile",
            "The AWS profile to sign with (Enter: default credentials)",
            False,
        ),
        (
            "s3",
            "For async inference, s3://<bucket>/<prefix> (Enter: real-time)",
            False,
        ),
    ],
}
_FIELD_ANSWER = {"address": "url", "key": "key", "name": "name", "aws": "aws_profile"}


def show() -> dict:
    """Which TabPFN Autofit uses, where that was set, and whether a key is there.

    A setting that cannot be read is said (`error`), not raised: configuring
    again is how it is repaired.
    """
    try:
        c = settings.choice()
    except settings.SettingsError as e:
        return {
            "tabpfn": None,
            "source": "error",
            "error": str(e),
            "text": f"The TabPFN setting cannot be read ({e}). Set it again here: "
            "saving replaces it.",
        }
    out: dict = {"tabpfn": settings.describe(c), "source": c.source}
    if c.endpoint is not None:
        out["endpoint"] = c.endpoint.to_dict()
        if c.endpoint.url:
            try:
                out["key_set"] = settings.tabpfn_key(c.endpoint.url) is not None
            except settings.SettingsError as e:
                out["key_set"] = None
                out["error"] = str(e)
    out["text"] = f"Autofit uses {out['tabpfn']}."
    if "error" in out:
        out["text"] += (
            f" Its key cannot be read ({out['error']}). Give it again here: "
            "saving replaces the file."
        )
    return out


def parse(
    url: str,
    platform: str | None = None,
    aws_profile: str | None = None,
    s3: str | None = None,
) -> settings.Endpoint:
    """The endpoint `url` names (`settings.parse`), for configuring it again.

    For the SageMaker endpoint already saved, an `aws_profile` or `s3` left out
    (None) keeps the saved one, so naming the endpoint again does not switch it
    to other credentials or to real-time inference; "" clears it.
    """
    endpoint = settings.parse(url, platform, aws_profile, s3)
    if endpoint.platform != settings.SAGEMAKER or None not in (aws_profile, s3):
        return endpoint
    saved = _saved()
    if saved is None or (saved.platform, saved.region, saved.name) != (
        endpoint.platform,
        endpoint.region,
        endpoint.name,
    ):
        return endpoint
    keep: dict = {}
    if aws_profile is None:
        keep["aws_profile"] = saved.aws_profile
    if s3 is None:
        keep.update(s3_bucket=saved.s3_bucket, s3_prefix=saved.s3_prefix)
    return dataclasses.replace(endpoint, **keep)


def _saved() -> settings.Endpoint | None:
    """The endpoint `autofit configure` saved; None for none, or one not valid."""
    try:
        return settings.saved()
    except settings.SettingsError:
        return None


def use_endpoint(
    endpoint: settings.Endpoint,
    *,
    key: str | None = None,
    check: bool = True,
    save: bool = True,
) -> dict:
    """Check `endpoint` and save it once it passes; `key` with it ("" forgets it).

    `ok`, `detail` and `field` (the setting at fault: `address`, `key`, `name`,
    `aws`) say how the check went; `saved` whether it was saved.
    """
    from autofit.core import endpoints

    out: dict = {"tabpfn": endpoint.label, "endpoint": endpoint.to_dict()}
    if check:
        # "" is no key: the check must not pass on the saved one it forgets.
        result = endpoints.check(endpoint, key)
        out.update(ok=result.ok, detail=result.detail, field=result.field)
        if not result.ok:
            return {**out, "saved": False, "text": f"Not saved: {result.detail}."}
    if not save:
        return {**out, "saved": False, "text": f"Checked: {out['detail']}."}
    if key is not None and endpoint.url:
        settings.save_key(endpoint.url, key)
    settings.save(endpoint)
    said = f" {out['detail']}." if check else " Not checked."
    signed = (
        f", signed with the AWS profile {endpoint.aws_profile}"
        if endpoint.aws_profile
        else ""
    )
    text = f"Autofit now uses {endpoint.label}{signed}.{said}{_overridden()}"
    return {**out, "saved": True, "text": text}


def use_api(*, save: bool = True) -> dict:
    """Use the Prior Labs TabPFN API; the saved endpoint is dropped, its keys kept.

    With `save` False, only say whether the API could be used now (a sign-in
    is there); nothing changes.
    """
    if not save:
        from autofit.prerequisites import tabpfn_token, token_well_formed

        token = tabpfn_token()
        ok = token is not None and token_well_formed(token)
        how = "you are signed in" if ok else "sign in first with `autofit login`"
        return {
            "tabpfn": "the Prior Labs TabPFN API",
            "ok": ok,
            "saved": False,
            "text": f"Checked, nothing saved: for the Prior Labs TabPFN API, {how}.",
        }
    settings.save(None)
    return {
        "tabpfn": "the Prior Labs TabPFN API",
        "saved": True,
        "text": "Autofit now uses the Prior Labs TabPFN API. Sign in with "
        f"`autofit login` if you have not.{_overridden()}",
    }


def _overridden() -> str:
    """What still overrides the setting just saved, in this process, if anything."""
    try:
        c = settings.choice()
    except settings.SettingsError:
        return ""
    if c.source not in ("variable", "session"):
        return ""
    return (
        f" Here {settings.describe(c)} still comes first, until "
        f"{settings.URL_VARIABLE} is unset or the session ends."
    )


def ask(
    sign_in: Callable[[], dict],
    read: Callable[[str], str] = input,
    read_secret: Callable[[str], str] = getpass.getpass,
    say: Callable[[str], None] = print,
) -> dict:
    """Ask in a terminal where TabPFN runs and what it needs; check, then save.

    A failed check asks again from the answer at fault, the others kept. Ctrl-C
    or the end of input changes nothing.
    """
    try:
        return _ask(sign_in, read, read_secret, say)
    except (KeyboardInterrupt, EOFError):
        say("")
        return {"saved": False, "text": "Nothing changed."}


def _ask(
    sign_in: Callable[[], dict],
    read: Callable[[str], str],
    read_secret: Callable[[str], str],
    say: Callable[[str], None],
) -> dict:
    say(show()["text"])
    say("Where does TabPFN run?")
    for i, (_, label) in enumerate(_PLATFORMS, 1):
        say(f"  {i}) {label}")
    choice = ""
    while choice not in {str(i) for i in range(1, len(_PLATFORMS) + 1)}:
        choice = read(f"Choose 1-{len(_PLATFORMS)}: ").strip()
    platform = _PLATFORMS[int(choice) - 1][0]
    if platform == settings.API:
        signing_in = read("Sign in now? [Y/n]: ").strip().lower() not in ("n", "no")
        out = use_api()
        if signing_in:
            try:
                out["text"] += " " + sign_in().get("text", "")
            except (KeyboardInterrupt, EOFError):
                # The API is saved already: say so, not "Nothing changed".
                say("")
                out["text"] += " Sign-in canceled: run `autofit login`."
        return out
    questions = _QUESTIONS[platform]
    answers: dict[str, str] = {}
    start = 0
    while True:
        for name, question, secret in questions[start:]:
            kept = answers.get(name, "")
            if secret:
                hint = " (Enter: keep the one given)" if kept else ""
                answers[name] = read_secret(f"{question}{hint}: ").strip() or kept
            else:
                hint = f" [{kept}]" if kept else ""
                answers[name] = read(f"{question}{hint}: ").strip() or kept
        try:
            endpoint = _endpoint_of(platform, answers)
        except settings.SettingsError as e:
            say(f"{e}.")
            start = 0
            continue
        key = answers.get("key") if "key" in answers else None
        say("Checking with a test prediction...")
        out = use_endpoint(endpoint, key=key)
        say(out["text"])
        if out["saved"]:
            return out
        if read("Try again? [Y/n]: ").strip().lower() in ("n", "no"):
            return out
        names = [q[0] for q in questions]
        faulted = _FIELD_ANSWER.get(out.get("field") or "")
        start = names.index(faulted) if faulted in names else 0


def _endpoint_of(platform: str, answers: dict[str, str]) -> settings.Endpoint:
    """The endpoint the terminal's answers name."""
    if platform == settings.SAGEMAKER:
        return settings.parse(
            f"sagemaker://{answers['region']}/{answers['name']}",
            aws_profile=answers.get("aws_profile") or None,
            s3=answers.get("s3") or None,
        )
    return settings.parse(answers["url"], platform)
