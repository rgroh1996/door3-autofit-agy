"""Download and build the 6-table Olist Brazilian Fulfillment SLA dataset."""

from __future__ import annotations

import json
from pathlib import Path

from autofit_agy.data.olist_multitable import prepare_olist_sla_dataset


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    raw_dir = root / "data" / "raw_olist"
    out_dir = root / "data" / "olist_sla"
    summary = prepare_olist_sla_dataset(
        raw_dir, out_dir, n_train=2000, n_test=1500, n_splits=4
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
