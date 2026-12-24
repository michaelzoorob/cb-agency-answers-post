#!/usr/bin/env python3
"""Question 4. Follow-through: for requests the board made in both FY2026 and FY2027, how the FY2027 answer
compares with the FY2026 answer.

    python3 q4_follow_through.py

A request counts as made in both years when the app links its FY2027 row to an FY2026 row (History Years) and
the FY2026 answer was not blank (Prior Response starts with "2026:"). The app links requests across rewordings
(pipeline/enrich_years.py). Boards drop requests that were done and keep those that were not, so the requests
made again are not a random sample of FY2026's answers: refiled_by_fy2026_answer.csv shows how often each FY2026
reply was made again.

Writes tables/transition_fy2026_fy2027.csv (counts and row shares), tables/refiled_by_fy2026_answer.csv and
tables/q4_facts.json.
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ALL_KEYS, KEYS, TABLES, load, pct, save_facts  # noqa: E402

DOHMH = "Dept. of Health & Mental Hygiene"


def main():
    d = load()
    now = d[d.fy == 2027]
    both = now[now.prior_fy == "2026"]
    t = pd.crosstab(both.prior_answer, both.answer).reindex(index=ALL_KEYS, columns=ALL_KEYS, fill_value=0)
    t = t.loc[t.sum(axis=1) > 0, t.sum(axis=0) > 0]
    long = t.stack().rename("requests").reset_index().rename(columns={"prior_answer": "fy2026_answer", "answer": "fy2027_answer"})
    long["pct_of_fy2026_answer"] = (100 * long.requests / long.groupby("fy2026_answer").requests.transform("sum")).round(2)
    long.to_csv(os.path.join(TABLES, "transition_fy2026_fy2027.csv"), index=False)

    old = d[d.fy == 2026].copy()
    old["refiled"] = old.history_years.str.split("|").map(lambda ys: "2027" in ys)
    r = old.groupby("answer").agg(fy2026_requests=("refiled", "size"), made_again_fy2027=("refiled", "sum")).reindex(ALL_KEYS).dropna()
    r["pct_made_again"] = (100 * r.made_again_fy2027 / r.fy2026_requests).round(2)
    r.astype({"fy2026_requests": int, "made_again_fy2027": int}).reset_index().to_csv(
        os.path.join(TABLES, "refiled_by_fy2026_answer.csv"), index=False)

    f = {"fy2027_requests": len(now), "made_in_both_years": len(both),
         "made_in_both_years_pct_of_fy2027": pct(len(both), len(now)),
         "fy2027_2026_in_history_but_no_fy2026_answer": int((now.history_years.str.contains("2026") & (now.prior_fy != "2026")).sum()),
         "fy2026_requests": len(old), "fy2026_made_again": int(old.refiled.sum()),
         "fy2026_made_again_pct": pct(int(old.refiled.sum()), len(old))}
    for k in KEYS:
        row = t.loc[k] if k in t.index else None
        if row is None:
            continue
        f[f"from_{k}_n"] = int(row.sum())
        for k2 in KEYS:
            f[f"from_{k}_to_{k2}_n"] = int(row.get(k2, 0))
            f[f"from_{k}_to_{k2}_pct"] = pct(int(row.get(k2, 0)), int(row.sum()))
        f[f"fy2026_{k}_made_again_pct"] = pct(int(r.loc[k, "made_again_fy2027"]), int(r.loc[k, "fy2026_requests"]))
        f[f"fy2026_{k}_n"] = int(r.loc[k, "fy2026_requests"])
        f[f"fy2026_{k}_made_again_n"] = int(r.loc[k, "made_again_fy2027"])
    f["fy2026_can_total"] = int((old.answer == "can").sum())
    f["from_can_to_completed_dohmh"] = int(((both.prior_answer == "can") & (both.answer == "completed") & (both.agency == DOHMH)).sum())
    # Robustness: only requests whose FY2026 answer came from a Statement (not the Register's four-reply round).
    st = both[both.prior_register_format == "0"]
    c = st[st.prior_answer == "can"]
    f["statement_priors_from_can_n"] = len(c)
    for k in ("can", "cannot", "completed"):
        f[f"statement_priors_from_can_to_{k}_pct"] = pct(int((c.answer == k).sum()), len(c))
    f["diagonal_n"] = int(sum(t.loc[k, k] for k in t.index if k in t.columns))
    f["diagonal_pct"] = pct(f["diagonal_n"], len(both))
    save_facts("q4", f)
    print(t.to_string())
    print(f"Made in both years: {len(both)} of {len(now)} FY2027 requests. FY2026 'can accommodate' -> "
          f"can {f['from_can_to_can_pct']}%, completed {f['from_can_to_completed_pct']}%, cannot {f['from_can_to_cannot_pct']}% "
          f"(n={f['from_can_n']}); same reply both years {f['diagonal_pct']}%.")
    print(r.to_string())


if __name__ == "__main__":
    main()
