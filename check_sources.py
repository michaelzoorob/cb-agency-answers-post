#!/usr/bin/env python3
"""Check the app's answer categories against the Register's agency rounds (pull_register.py).

    python3 check_sources.py

The app takes FY2026 and FY2027 answers from DCP's Statements of Community District Needs (the Bronx boards'
and Manhattan CB7's FY2026 answers from the Register). The Register's agency rounds are an independent record
of the same replies. The Register files the School Construction Authority's requests under the Department of
Education, so the two are compared together, and its agency names follow the app's mapping
(pipeline/shared.py, REGISTER_AGENCY_NAMES).

It also lines up each FY2026 answer from a Statement with the same request's reply in the Register's January 2025
round (data/register_fy2026_replies.csv, by tracking code). That round uses four of the six replies, with no
"already completed" and no "does not understand".

Writes tables/source_checks.csv, tables/fy2026_statement_vs_register.csv and tables/checks_facts.json.
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ALL_KEYS, DATA, KEYS, REGISTER_COUNTS, TABLES, load, pct, save_facts, short  # noqa: E402

NAMES = {"Department of Parks and Recreation": "Department of Parks & Recreation",
         "Department of Housing Preservation & Development": "Housing Preservation & Development",
         "Department of Health and Mental Hygiene": "Dept. of Health & Mental Hygiene",
         "Transit Authority": "MTA / NYC Transit", "Department of Youth & Community Development": "Youth & Community Development",
         "Housing Authority": "NYC Housing Authority", "Department of Small Business Services": "Small Business Services",
         "Mayor's Office of Management and Budget": "Office of Management & Budget",
         "Health and Hospitals Corporation": "NYC Health + Hospitals", "Queens Borough Public Library": "Queens Public Library"}
EDU = "Education (DOE + SCA)"


def main():
    d = load()
    d["who"] = d.agency.replace({"Department of Education": EDU, "School Construction Authority": EDU})
    app = d.groupby(["fy", "who"]).answer.value_counts().unstack(fill_value=0).reindex(columns=ALL_KEYS, fill_value=0)
    r = pd.read_csv(REGISTER_COUNTS, dtype={"publication": str})
    r["who"] = r.responsible_agency.replace(NAMES).replace({"Department of Education": EDU})
    r["answer"] = r.answer.replace({"other": "none"})           # the Register's 19 "other" FY2026 responses are blank
    reg = r.pivot_table(index=["fy", "who"], columns="answer", values="n", aggfunc="sum", fill_value=0).reindex(columns=ALL_KEYS, fill_value=0)
    top = d[d.fy == 2027].who.value_counts().head(16).index
    rows = []
    for fy in (2026, 2027):
        for w in top:
            a = app.loc[(fy, w)] if (fy, w) in app.index else pd.Series(0, index=ALL_KEYS)
            g = reg.loc[(fy, w)] if (fy, w) in reg.index else pd.Series(0, index=ALL_KEYS)
            row = dict(fy=fy, agency=short(w), app_requests=int(a.sum()), register_requests=int(g.sum()))
            for k in KEYS:
                row[f"app_{k}"], row[f"register_{k}"] = int(a[k]), int(g[k])
            rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(TABLES, "source_checks.csv"), index=False)

    f = {}
    for fy in (2026, 2027):
        a = d[d.fy == fy].answer.value_counts().reindex(ALL_KEYS, fill_value=0)
        g = r[r.fy == fy].groupby("answer").n.sum().reindex(ALL_KEYS, fill_value=0)
        f[f"fy{fy}_app"] = {k: int(a[k]) for k in ALL_KEYS}
        f[f"fy{fy}_register"] = {k: int(g[k]) for k in ALL_KEYS}
        f[f"fy{fy}_identical_totals"] = bool((a == g).all())
    for w in ("Police Department", "Fire Department", "Dept. of Health & Mental Hygiene", EDU, "MTA / NYC Transit",
              "Department of Environmental Protection", "Youth & Community Development"):
        for fy in (2026, 2027):
            g = reg.loc[(fy, w)]
            f[f"register_{short(w)}_fy{fy}"] = {k: int(g[k]) for k in KEYS if g[k]} | {"total": int(g.sum())}
    # FY2026: the Statements' six replies against the Register's four.
    reg = pd.read_csv(os.path.join(DATA, "register_fy2026_replies.csv"), dtype=str, keep_default_na=False)
    reg["answer"] = reg.answer.replace({"other": "none"})
    d6 = d[d.fy == 2026]
    st = d6[(d6.register_format == "0") & (d6.tracking_code != "") & (d6.answer != "none")].merge(reg[["tracking_code", "answer"]], on="tracking_code",
                                                                           suffixes=("", "_register"))
    x = pd.crosstab(st.answer, st.answer_register).reindex(index=ALL_KEYS, columns=ALL_KEYS, fill_value=0)
    x = x.loc[x.sum(axis=1) > 0, x.sum(axis=0) > 0]
    x.rename_axis(index="statement_reply", columns="register_reply").to_csv(os.path.join(TABLES, "fy2026_statement_vs_register.csv"))
    f["fy2026_statement_rows_matched"] = len(st)
    f["fy2026_same_reply_pct"] = pct(int((st.answer == st.answer_register).sum()), len(st))
    f["fy2026_statement_completed_in_register"] = {k: int(v) for k, v in x.loc["completed"].items() if v}
    f["fy2026_statement_unclear_in_register"] = {k: int(v) for k, v in x.loc["unclear"].items() if v}
    lay = d6[d6.register_format == "1"]
    f["fy2026_register_layout_rows"] = len(lay)
    f["fy2026_register_layout_replies"] = lay.answer.value_counts().to_dict()
    f["fy2026_statement_rows_oppose"] = int(((d6.register_format == "0") & (d6.answer == "oppose")).sum())
    # FY2027: the app's reply for each request against the Register's, by tracking code.
    r7 = pd.read_csv(os.path.join(DATA, "register_fy2027_replies.csv"), dtype=str, keep_default_na=False)
    m7 = d[d.fy == 2027].merge(r7[["tracking_code", "answer"]], on="tracking_code", suffixes=("", "_register"))
    f["fy2027_rows_matched"] = len(m7)
    f["fy2027_same_reply"] = int((m7.answer == m7.answer_register).sum())
    q = m7[(m7.agency == "Department of Transportation") & m7.board.str.startswith("Q")
           & m7.text_flags.str.split("|").map(lambda s: "try_this_issue" in s)]
    f["fy2027_queens_transportation_will_try_matched"] = f"{int((q.answer == q.answer_register).sum())} of {len(q)}"
    save_facts("checks", f)
    print("FY2027 totals identical:", f["fy2027_identical_totals"], "| FY2026 identical:", f["fy2026_identical_totals"])
    print("FY2026 app:", f["fy2026_app"]); print("FY2026 Register:", f["fy2026_register"])
    print(out[["fy", "agency", "app_requests", "register_requests", "app_can", "register_can", "app_cannot", "register_cannot",
               "app_completed", "register_completed", "app_oppose", "register_oppose"]].to_string(index=False))


if __name__ == "__main__":
    main()
