#!/usr/bin/env python3
"""Pull DCP's standard request category for each request from the Register of Community Board Budget Requests.

    python3 pull_categories.py

The app's Title is the board's own title from the Statement PDF. The Register's "request" field is DCP's standard
request category instead ("Reconstruct streets", "Other capital budget request for DEP"), one of about 360 in each
year. One query per agency round to NYC Open Data (vn4m-mk4t) returns only the tracking code and that field, so no
request or answer text comes back. Writes data/register_categories.csv (fy, tracking_code, category, pulled).
q10_boroughs.py and q6_boards.py hold the category fixed when they compare boroughs and boards.
"""
import datetime
import io
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DATA  # noqa: E402
from pull_register import ROUNDS, fetch  # noqa: E402

OUT = os.path.join(DATA, "register_categories.csv")


def main():
    parts = []
    for pub, fy in ROUNDS.items():
        q = f"SELECT tracking_code, request AS category WHERE publication = '{pub}' ORDER BY tracking_code LIMIT 10000"
        c = pd.read_csv(io.BytesIO(fetch(q)), dtype=str, keep_default_na=False)
        c.insert(0, "fy", fy)
        parts.append(c)
        print(f"FY{fy}: {len(c)} requests, {c.category.nunique()} categories")
    d = pd.concat(parts, ignore_index=True)
    d["category"] = d.category.map(lambda s: " ".join(s.split()))
    d["pulled"] = datetime.date.today().isoformat()
    d.to_csv(OUT, index=False)
    print(f"{len(d)} rows -> {os.path.relpath(OUT)}")


if __name__ == "__main__":
    main()
