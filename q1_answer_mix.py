#!/usr/bin/env python3
"""Question 1. How each agency answers: the mix of DCP's six standard replies, FY2026 and FY2027.

    python3 q1_answer_mix.py

Writes tables/answer_mix_overall.csv, tables/answer_mix_by_agency.csv and tables/q1_facts.json. Shares use
every request to the agency that year as the denominator, blanks included (FY2026 has 12 blank answers, 11 of
them Bronx CB12's, and 3 that say "Pending Agency Response.").
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ALL_KEYS, KEYS, LABEL, TABLES, load, pct, save_facts, short  # noqa: E402

TOP = 15        # the 15 agencies with the most FY2027 requests


def mix(d, by):
    n = d.groupby(by).size().rename("n")
    c = d.groupby(by).answer.value_counts().unstack(fill_value=0).reindex(columns=ALL_KEYS, fill_value=0)
    s = (100 * c.div(n, axis=0)).round(2).add_prefix("pct_")
    return pd.concat([n, c, s], axis=1).reset_index()


def main():
    d = load()
    os.makedirs(TABLES, exist_ok=True)
    overall = mix(d, ["fy"])
    overall.to_csv(os.path.join(TABLES, "answer_mix_overall.csv"), index=False)
    by = mix(d, ["fy", "agency"])
    by.insert(2, "short", by.agency.map(short))
    rank = by[by.fy == 2027].set_index("agency").n.sort_values(ascending=False)
    by["rank_fy2027"] = by.agency.map({a: i + 1 for i, a in enumerate(rank.index)})
    by = by.sort_values(["rank_fy2027", "fy"])
    by.to_csv(os.path.join(TABLES, "answer_mix_by_agency.csv"), index=False)

    facts = {}
    for fy in (2026, 2027):
        o = overall[overall.fy == fy].iloc[0]
        facts[f"fy{fy}_requests"] = int(o.n)
        for k in ALL_KEYS:
            facts[f"fy{fy}_{k}_n"] = int(o[k]); facts[f"fy{fy}_{k}_pct"] = pct(int(o[k]), int(o.n))
    top = by[(by.fy == 2027) & (by.rank_fy2027 <= TOP)].set_index("agency")
    old = by[by.fy == 2026].set_index("agency")
    facts["top15_agencies"] = [short(a) for a in top.index]
    facts["top15_share_of_fy2027_requests_pct"] = pct(int(top.n.sum()), facts["fy2027_requests"])
    rows = []
    for a, r in top.sort_values("pct_can", ascending=False).iterrows():
        rows.append(dict(agency=short(a), n2027=int(r.n), can2027=int(r.can), can_pct2027=pct(int(r.can), int(r.n)),
                         n2026=int(old.loc[a, "n"]), can2026=int(old.loc[a, "can"]), can_pct2026=pct(int(old.loc[a, "can"]), int(old.loc[a, "n"]))))
    facts["top15_can_accommodate"] = rows
    zero = [r["agency"] for r in rows if r["can2027"] == 0]
    facts["top15_zero_can_fy2027"] = zero
    facts["top15_zero_can_fy2027_requests"] = sum(r["n2027"] for r in rows if r["can2027"] == 0)
    for i, r in enumerate(rows[:3]):
        facts[f"most_can_{i + 1}"] = f"{r['agency']}: {r['can2027']} of {r['n2027']} ({r['can_pct2027']}%)"
    save_facts("q1", facts)
    print(f"FY2027: {facts['fy2027_requests']} requests; can accommodate {facts['fy2027_can_pct']}%, "
          f"does not support {facts['fy2027_oppose_pct']}%")
    print("Top 15 agencies by FY2027 requests, ranked by the share they can accommodate:")
    for r in rows:
        print(f"  {r['agency']:<30} FY2027 {r['can2027']:>4}/{r['n2027']:<4} {r['can_pct2027']:>5}%   "
              f"FY2026 {r['can2026']:>4}/{r['n2026']:<4} {r['can_pct2026']:>5}%")


if __name__ == "__main__":
    main()
