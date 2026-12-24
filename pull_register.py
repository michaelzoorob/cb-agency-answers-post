#!/usr/bin/env python3
"""Pull counts of each agency's standard replies from the Register of Community Board Budget Requests.

    python3 pull_register.py

Two queries to NYC Open Data (vn4m-mk4t), each classifying a response by how it opens, so no request text comes
back. The first counts replies by agency in the agency rounds of FY2026 (publication 20250116) and FY2027
(20270217, the Register's stamp for the February 2026 round) and writes data/register_answer_counts.csv. The
second gives the reply for each tracking code in each round and writes data/register_fy2026_replies.csv and
data/register_fy2027_replies.csv.
Both record the date of the pull. They are the independent check on the answer categories in the app's files
(check_sources.py).
"""
import datetime
import io
import os
import sys
import time
import urllib.parse
import urllib.request

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REGISTER_COUNTS  # noqa: E402

URL = "https://data.cityofnewyork.us/resource/vn4m-mk4t.csv"
ROUNDS = {"20250116": 2026, "20270217": 2027}
CASES = [("can", "AGENCY SUPPORTS AND CAN"), ("cannot", "AGENCY SUPPORTS BUT CANNOT"),
         ("completed", "THIS REQUEST HAS ALREADY BEEN COMPLETED"), ("alternative", "AGENCY DOES NOT SUPPORT BUT CAN ADDRESS"),
         ("unclear", "THE AGENCY DOES NOT UNDERSTAND"), ("oppose", "AGENCY DOES NOT SUPPORT")]
CASE = "CASE(" + ", ".join(f"starts_with(upper(trim(response)), '{p}'), '{k}'" for k, p in CASES) + ", TRUE, 'other') AS answer"
QUERY = ("SELECT publication, responsible_agency, " + CASE + ", count(*) AS n WHERE publication IN ("
         + ", ".join(f"'{p}'" for p in ROUNDS) + ") GROUP BY publication, responsible_agency, answer "
         "ORDER BY publication, responsible_agency, answer LIMIT 5000")
CODES = {pub: "SELECT tracking_code, " + CASE + f" WHERE publication = '{pub}' ORDER BY tracking_code LIMIT 10000"
         for pub in ROUNDS}
CODE_FILES = {pub: os.path.join(os.path.dirname(REGISTER_COUNTS), f"register_fy{fy}_replies.csv") for pub, fy in ROUNDS.items()}


def fetch(query):
    url = URL + "?" + urllib.parse.urlencode({"$query": query})
    req = urllib.request.Request(url, headers={"User-Agent": "research"})
    for i in range(4):                       # NYC Open Data drops connections now and then
        try:
            return urllib.request.urlopen(req, timeout=180).read()
        except (OSError, TimeoutError) as e:
            if i == 3:
                raise
            print("retrying after", e, file=sys.stderr)
            time.sleep(15 * (i + 1))


def main():
    for pub, path in CODE_FILES.items():
        c = pd.read_csv(io.BytesIO(fetch(CODES[pub])), dtype=str, keep_default_na=False)
        c["pulled"] = datetime.date.today().isoformat()
        c.to_csv(path, index=False)
        print(f"{len(c)} Register replies by tracking code for publication {pub} -> {os.path.relpath(path)}")
    d = pd.read_csv(io.BytesIO(fetch(QUERY)), dtype={"publication": str})
    d.insert(1, "fy", d.publication.map(ROUNDS))
    d["pulled"] = datetime.date.today().isoformat()
    d.to_csv(REGISTER_COUNTS, index=False)
    print(f"{len(d)} rows, {d.n.sum()} requests -> {os.path.relpath(REGISTER_COUNTS)}")
    print(d.groupby(["fy", "answer"]).n.sum().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    main()
