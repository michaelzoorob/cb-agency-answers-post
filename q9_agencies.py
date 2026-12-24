#!/usr/bin/env python3
"""Question 9 (descriptive). How do agencies differ in what they reply and in how much they explain?

    python3 q9_agencies.py

For every agency with 30 or more FY2027 requests, in FY2027 and FY2026: the mix of standard replies, the share of
requests that got only the stock reply, the share with any explanation (the contact sentence alone does not count),
the share with a tailored explanation (extract.py, expl_tailored) and the median length of the explanations in
words. Shares are of all the agency's requests that year.

Two other ways of counting tailored explanations check that the agencies' order does not depend on the definition:
counting a sentence as reused only when the agency gave it to another board (expl_tailored_board), and counting an
explanation as tailored only when no other request to the agency that year got the same explanation, ignoring case,
spacing and punctuation (exact).

An agency with more requests has more chances to repeat a sentence, so data/tailored_by_size.csv (extract.py) also
gives each agency's tailored share with the flag recomputed within random samples of 30 of its requests. That share
compares agencies at the same size.

Writes tables/agency_profiles.csv and tables/q9_facts.json.
"""
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DATA, KEYS, TABLES, load, pct, save_facts, short, stock_id  # noqa: E402

MIN_REQUESTS = 30


def measures(g):
    n = len(g)
    expl = g.expl_id != ""
    out = dict(requests=n)
    for k in KEYS:
        out[f"pct_{k}"] = pct(int((g.answer == k).sum()), n)
    out["pct_other_or_blank"] = pct(int(g.answer.isin(["other", "none"]).sum()), n)
    out["stock"] = int((g.reply_loose_id == stock_id()).sum())
    out["pct_stock"] = pct(out["stock"], n)
    out["explained"] = int(expl.sum())
    out["pct_explained"] = pct(out["explained"], n)
    out["tailored"] = int((g.expl_tailored == "1").sum())
    out["pct_tailored"] = pct(out["tailored"], n)
    out["pct_tailored_board"] = pct(int((g.expl_tailored_board == "1").sum()), n)
    shared = g.loc[expl, "expl_id"].map(g.loc[expl, "expl_id"].value_counts())
    out["pct_exact_unique"] = pct(int((shared == 1).sum()), n)
    out["median_words"] = float(g.loc[expl, "expl_words"].astype(int).median()) if expl.any() else None
    return out


def main():
    d = load()
    big = d[d.fy == 2027].agency.value_counts()
    big = big[big >= MIN_REQUESTS].index
    rows = []
    for a in big:
        row = dict(agency=a, short=short(a))
        for fy in (2027, 2026):
            g = d[(d.fy == fy) & (d.agency == a)]
            row.update({f"fy{fy}_{k}": v for k, v in measures(g).items()} if len(g) else {f"fy{fy}_requests": 0})
        rows.append(row)
    t = pd.DataFrame(rows)
    size = pd.read_csv(os.path.join(DATA, "tailored_by_size.csv"))
    for fy in (2027, 2026):
        x = size[size.fy == fy].set_index("agency")
        t[f"fy{fy}_pct_tailored_at_30"] = t.agency.map(x.pct_tailored_in_samples)
        ok = t.agency.isin(x.index)
        assert (t.loc[ok, f"fy{fy}_pct_tailored"].round(1) == t.loc[ok, "agency"].map(x.pct_tailored)).all()
    for m in ("can", "explained", "tailored"):
        t[f"change_pct_{m}"] = (t[f"fy2027_pct_{m}"] - t[f"fy2026_pct_{m}"]).round(1)
    t = t.sort_values("fy2027_pct_tailored_at_30", ascending=False)
    t.to_csv(os.path.join(TABLES, "agency_profiles.csv"), index=False)

    f = {}
    y = d[d.fy == 2027]
    f["fy2027_agencies_30_plus"] = len(t)
    f["fy2027_requests_to_agencies_30_plus"] = f"{int(t.fy2027_requests.sum())} of {len(y)}"
    by = t.set_index("short")
    for name in by.index:
        r = by.loc[name]
        key = re.sub(r"[^a-z0-9]+", "_", name.split(" (")[0].lower()).strip("_")
        f[f"fy2027_{key}"] = (f"{int(r.fy2027_requests)} requests; can {r.fy2027_pct_can}%, cannot {r.fy2027_pct_cannot}%, "
                              f"completed {r.fy2027_pct_completed}%, does not support {r.fy2027_pct_oppose}%; stock {int(r.fy2027_stock)} "
                              f"({r.fy2027_pct_stock}%); explained {int(r.fy2027_explained)} ({r.fy2027_pct_explained}%); "
                              f"tailored {int(r.fy2027_tailored)} ({r.fy2027_pct_tailored}%), {r.fy2027_pct_tailored_at_30}% in samples of 30; median words "
                              + ("none" if pd.isna(r.fy2027_median_words) else f"{r.fy2027_median_words:g}"))
    zero = t[t.fy2027_pct_can == 0]
    f["fy2027_agencies_without_can"] = sorted(zero.short)
    f["fy2027_agencies_without_can_n"] = len(zero)
    f["fy2027_requests_to_agencies_without_can"] = int(zero.fy2027_requests.sum())
    f["fy2027_pct_can_range"] = f"{t.fy2027_pct_can.min()} to {t.fy2027_pct_can.max()}"
    f["fy2027_pct_tailored_range"] = f"{t.fy2027_pct_tailored.min()} to {t.fy2027_pct_tailored.max()}"
    f["fy2027_pct_tailored_at_30_range"] = f"{t.fy2027_pct_tailored_at_30.min()} to {t.fy2027_pct_tailored_at_30.max()}"
    f["fy2027_rank_corr_tailored_vs_at_30"] = round(float(t[["fy2027_pct_tailored", "fy2027_pct_tailored_at_30"]].rank().corr().iloc[0, 1]), 2)
    f["fy2027_rank_corr_tailored_vs_requests"] = round(float(t[["fy2027_pct_tailored", "fy2027_requests"]].rank().corr().iloc[0, 1]), 2)
    f["fy2027_median_words_range"] = f"{t.fy2027_median_words.min():g} to {t.fy2027_median_words.max():g}"
    expl = y.expl_id != ""
    f["fy2027_explained"] = f"{int(expl.sum())} of {len(y)}"
    f["fy2027_tailored"] = f"{int((y.expl_tailored == '1').sum())} of {len(y)}"
    f["fy2027_pct_tailored"] = pct(int((y.expl_tailored == "1").sum()), len(y))
    f["fy2027_tailored_of_explained"] = f"{int((y.expl_tailored == '1').sum())} of {int(expl.sum())}"
    f["fy2027_tailored_board"] = f"{int((y.expl_tailored_board == '1').sum())} of {len(y)}"
    # The agencies' order under the three ways of counting tailored explanations (Spearman, agencies with 30+ requests).
    rk = t[["fy2027_pct_tailored", "fy2027_pct_tailored_board", "fy2027_pct_exact_unique"]].rank()
    c = np.corrcoef(rk.T.to_numpy())
    f["fy2027_rank_corr_tailored_vs_board"] = round(float(c[0, 1]), 2)
    f["fy2027_rank_corr_tailored_vs_exact"] = round(float(c[0, 2]), 2)
    # Explanations shared only among identical requests (from different boards); expl_tailored does not count these as reused.
    e = y[expl]
    grp = e.groupby(["agency", "expl_id"]).request_text_id.agg(["size", "nunique"])
    f["fy2027_answers_sharing_explanation_only_with_identical_requests"] = int(grp.loc[(grp["size"] > 1) & (grp["nunique"] == 1), "size"].sum())
    save_facts("q9", f)
    cols = ["short", "fy2027_requests", "fy2027_pct_can", "fy2027_pct_stock", "fy2027_pct_explained", "fy2027_pct_tailored", "fy2027_pct_tailored_at_30",
            "fy2027_pct_tailored_board", "fy2027_pct_exact_unique", "fy2027_median_words", "fy2026_pct_can", "fy2026_pct_explained",
            "fy2026_pct_tailored"]
    print(t[cols].to_string(index=False))
    for k in ("fy2027_agencies_30_plus", "fy2027_requests_to_agencies_30_plus", "fy2027_agencies_without_can",
              "fy2027_requests_to_agencies_without_can", "fy2027_tailored", "fy2027_rank_corr_tailored_vs_board",
              "fy2027_rank_corr_tailored_vs_exact", "fy2027_answers_sharing_explanation_only_with_identical_requests"):
        print(k, f[k])


if __name__ == "__main__":
    main()
