"""Downloads the QA datasets into the cache and prepares them.

    uv run python qa/fetch.py [name ...]      # all of `datasets.json` by default

Each dataset lands in `<cache>/data/<name>/` (cache: `$AUTOFIT_QA_HOME`, else
`~/autofit-qa`), checked against its sha256. A dataset with a `holdout`
share is split, the same way every time, into `<file>` (the rows Autofit sees)
and `<stem>_holdout.csv` (labeled rows it never sees). The raw download stays as
`raw.csv`. A dataset with `generate` is written by that function of
`synthetic.py` instead, the same files every time. Stdlib only.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import synthetic  # noqa: E402

MANIFEST = Path(__file__).with_name("datasets.json")


def cache_dir() -> Path:
    """Where datasets and runs live: `$AUTOFIT_QA_HOME`, else `~/autofit-qa`."""
    return Path(os.environ.get("AUTOFIT_QA_HOME", "~/autofit-qa")).expanduser()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _split(raw: Path, out: Path, share: float) -> None:
    with raw.open(newline="") as f:
        rows = list(csv.reader(f))
    header, body = rows[0], rows[1:]
    order = list(range(len(body)))
    random.Random(0).shuffle(order)
    held = set(order[: round(len(body) * share)])
    for path, keep in (
        (out, lambda i: i not in held),
        (out.with_name(f"{out.stem}_holdout.csv"), lambda i: i in held),
    ):
        with path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(row for i, row in enumerate(body) if keep(i))


def fetch(name: str, spec: dict) -> Path:
    """Downloads `name` (once, checked by sha256), prepares it; returns its folder."""
    folder = cache_dir() / "data" / name
    folder.mkdir(parents=True, exist_ok=True)
    if "generate" in spec:
        getattr(synthetic, spec["generate"])(folder)
        return folder
    raw = folder / "raw.csv"
    if not raw.exists() or _sha256(raw) != spec["sha256"]:
        tmp = raw.with_suffix(".part")
        urllib.request.urlretrieve(spec["url"], tmp)
        got = _sha256(tmp)
        if got != spec["sha256"]:
            tmp.unlink()
            raise SystemExit(f"{name}: sha256 {got} does not match the manifest")
        tmp.replace(raw)
    out = folder / spec["file"]
    if "holdout" in spec:
        _split(raw, out, spec["holdout"])
    else:
        out.write_bytes(raw.read_bytes())
    return folder


def main() -> None:
    """Fetches the datasets named on the command line, or all of them."""
    manifest = json.loads(MANIFEST.read_text())
    names = sys.argv[1:] or list(manifest)
    for name in names:
        if name not in manifest:
            raise SystemExit(f"unknown dataset {name!r}; known: {', '.join(manifest)}")
        print(f"{name}: {fetch(name, manifest[name])}")


if __name__ == "__main__":
    main()
