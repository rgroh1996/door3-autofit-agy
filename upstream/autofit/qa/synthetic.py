"""Generated datasets for the QA scenarios: the same files on every run. Stdlib only.

`churn_orders` writes a customer churn table with two lookup tables:

- `customers.csv` (2,000 rows to train on), `customers_holdout.csv` (500, labeled)
  and `customers_new.csv` (300, unlabeled): `customer_id`, `signup_date`, `plan`,
  `region`, `age`, and `churned` (1: no order from July to September 2026).
- `orders.csv`: the orders of the training and holdout customers, January 2025 to
  September 2026. Orders after June 30, 2026 (`CUTOFF`, when the prediction is
  made) are the outcome itself: churned customers have none.
- `support-tickets.csv`: their support tickets, all before the cutoff.
- `orders_new.csv`, `support-tickets_new.csv`: the new customers' orders and
  tickets, before the cutoff.

Churn follows how often and how recently a customer ordered and how many tickets
they opened, so the customer columns alone carry little signal (`plan` some).
"""

from __future__ import annotations

import csv
import itertools
import math
import random
from datetime import date, timedelta
from pathlib import Path

START = date(2025, 1, 1)
CUTOFF = date(2026, 6, 30)
END = date(2026, 9, 30)
DECLINE = date(2026, 3, 1)  # declining customers order less from here on
SEED = 0
GROUPS = {"customers": 2000, "customers_holdout": 500, "customers_new": 300}
REGIONS = ("north", "south", "east", "west", "central")
CATEGORIES = ("grocery", "household", "electronics", "clothing", "garden")
TOPICS = ("billing", "delivery", "quality", "account")


def _poisson(rng: random.Random, mean: float) -> int:
    limit, k, p = math.exp(-mean), 0, rng.random()
    while p > limit:
        k += 1
        p *= rng.random()
    return k


def _day(rng: random.Random, first: date, last: date) -> date:
    return first + timedelta(days=rng.randint(0, (last - first).days))


def _months(first: date, last: date) -> list[tuple[date, date]]:
    """The calendar months from `first` to `last`, each cut to that range."""
    out, start = [], first
    while start <= last:
        following = (start.replace(day=28) + timedelta(days=4)).replace(day=1)
        out.append((start, min(following - timedelta(days=1), last)))
        start = following
    return out


def _write(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def churn_orders(folder: Path) -> None:
    """Write the churn dataset's files into `folder` (see the module docstring)."""
    rng = random.Random(SEED)
    customers: dict[str, list[dict]] = {name: [] for name in GROUPS}
    orders: dict[str, list[dict]] = {"orders": [], "orders_new": []}
    tickets: dict[str, list[dict]] = {
        "support-tickets": [],
        "support-tickets_new": [],
    }
    customer_ids, order_ids, ticket_ids = (itertools.count(1) for _ in range(3))
    for group, size in GROUPS.items():
        new = group == "customers_new"
        for _ in range(size):
            cid = f"C{next(customer_ids):05d}"
            engagement = rng.random()
            declining = rng.random() < 0.35
            signup = _day(rng, date(2023, 1, 1), date(2026, 3, 31))
            plan = rng.choices(
                ("basic", "plus", "pro"), weights=(2 - engagement, 1, 0.3 + engagement)
            )[0]
            first = max(signup, START)

            n_tickets = _poisson(rng, 0.4 + 1.5 * declining)
            for _ in range(n_tickets):
                tickets["support-tickets_new" if new else "support-tickets"].append(
                    {
                        "ticket_id": f"T{next(ticket_ids):06d}",
                        "customer_id": cid,
                        "opened_date": _day(rng, first, CUTOFF).isoformat(),
                        "topic": rng.choice(TOPICS),
                        "resolved": int(rng.random() < 0.8 - 0.3 * declining),
                    }
                )

            logit = -2.0 + 2.6 * declining + 1.4 * (1 - engagement)
            logit += 0.4 * min(n_tickets, 3)
            churned = rng.random() < 1 / (1 + math.exp(-logit))

            rate = 0.4 + 2.6 * engagement  # orders a month
            dates = []
            for month_start, month_end in _months(first, CUTOFF):
                slow = 0.2 if declining and month_start >= DECLINE else 1.0
                for _ in range(_poisson(rng, rate * slow)):
                    dates.append(_day(rng, month_start, month_end))
            if not new and not churned:
                after = max(1, _poisson(rng, rate * 3))
                dates += [
                    _day(rng, CUTOFF + timedelta(days=1), END) for _ in range(after)
                ]
            for day in sorted(dates):
                orders["orders_new" if new else "orders"].append(
                    {
                        "order_id": f"O{next(order_ids):07d}",
                        "customer_id": cid,
                        "order_date": day.isoformat(),
                        "amount": round(
                            max(3.0, rng.gauss(30 + 40 * engagement, 12)), 2
                        ),
                        "category": rng.choice(CATEGORIES),
                    }
                )

            row = {
                "customer_id": cid,
                "signup_date": signup.isoformat(),
                "plan": plan,
                "region": rng.choice(REGIONS),
                "age": rng.randint(18, 75),
            }
            if not new:
                row["churned"] = int(churned)
            customers[group].append(row)

    folder.mkdir(parents=True, exist_ok=True)
    for name, rows in {**customers, **orders, **tickets}.items():
        _write(folder / f"{name}.csv", rows)
