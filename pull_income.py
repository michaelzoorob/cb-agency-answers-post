#!/usr/bin/env python3
"""Pull median household income for each community district from the Census Bureau, without an API key.

    python3 pull_income.py

The Census API now asks for a key, so this reads two keyless Census Bureau sources instead:
- The American Community Survey 2020-2024 5-year table-based summary file for table B19013 (median household income
  in the past 12 months, in 2024 dollars), one pipe-delimited file covering every geography (about 18 MB). It is
  streamed and only New York State's Public Use Microdata Areas (PUMAs) are kept, so nothing large is stored.
- The names of New York City's 2020 PUMAs, from the Census Bureau's TIGERweb service. Each NYC PUMA is named for the
  community district or districts it covers ("NYC-Bronx Community District 8--Riverdale ... PUMA"), which gives the
  crosswalk. Four PUMAs cover two districts each (Manhattan 1 & 2 and 5 & 6, Bronx 1 & 2 and 3 & 6); those boards
  share one value.

Writes data/district_income.csv: board, puma_geoid, puma_name, shared_puma (1 when the PUMA covers two districts),
median_household_income, moe (90% margin of error), source vintage and pull date.
"""
import csv
import datetime
import io
import json
import os
import re
import sys
import urllib.parse
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DATA  # noqa: E402

VINTAGE = "ACS 2020-2024 5-year"
INCOME_URL = ("https://www2.census.gov/programs-surveys/acs/summary_file/2024/table-based-SF/data/5YRData/"
              "acsdt5y2024-b19013.dat")
PUMA_URL = "https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/PUMA_TAD_TAZ_UGA_ZCTA/MapServer/6/query"
BORO = {"Manhattan": "M", "Bronx": "BX", "Brooklyn": "BK", "Queens": "Q", "Staten Island": "SI"}
OUT = os.path.join(DATA, "district_income.csv")


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "research"})
    return urllib.request.urlopen(req, timeout=300)


def pumas():
    """{GEOID: name} for New York City's PUMAs."""
    q = urllib.parse.urlencode({"where": "STATE='36' AND NAME LIKE 'NYC-%'", "outFields": "GEOID,NAME",
                                "returnGeometry": "false", "f": "json"})
    d = json.load(get(PUMA_URL + "?" + q))
    return {f["attributes"]["GEOID"]: f["attributes"]["NAME"] for f in d["features"]}


def boards_of(name):
    """'NYC-Bronx Community Districts 3 & 6--...' -> ['BXCB3', 'BXCB6']."""
    m = re.match(r"^NYC-(Manhattan|Bronx|Brooklyn|Queens|Staten Island) Community Districts? ([\d &,]+?)--", name)
    assert m, name
    return [f"{BORO[m.group(1)]}CB{int(n)}" for n in re.findall(r"\d+", m.group(2))]


def main():
    names = pumas()
    assert len(names) == 55, len(names)
    income = {}
    with get(INCOME_URL) as r:
        for row in csv.reader(io.TextIOWrapper(r, encoding="utf-8"), delimiter="|"):
            if row and row[0].startswith("795P200US36"):
                income[row[0][len("795P200US"):]] = (row[1], row[2])
    pulled = datetime.date.today().isoformat()
    rows = []
    for geoid, name in sorted(names.items()):
        est, moe = income[geoid]
        bs = boards_of(name)
        for b in bs:
            rows.append(dict(board=b, puma_geoid=geoid, puma_name=name, shared_puma=int(len(bs) > 1),
                             median_household_income=int(est), moe=int(moe), source=f"{VINTAGE}, table B19013",
                             pulled=pulled))
    assert len(rows) == 59 and len({r["board"] for r in rows}) == 59, len(rows)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: r["board"]))
    print(f"{len(rows)} boards from {len(names)} PUMAs -> {os.path.relpath(OUT)}")


if __name__ == "__main__":
    main()
