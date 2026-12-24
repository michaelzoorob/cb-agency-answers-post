#!/usr/bin/env python3
"""Question 11 (descriptive). Do boards in richer or poorer districts get "can accommodate" more often than their mix
of requests predicts?

    python3 q11_income.py

Joins each board's observed and expected "can accommodate" shares and gaps (q6_boards.py, tables/boards_can_accommodate.csv)
to its district's median household income (pull_income.py, data/district_income.csv; ACS 2020-2024 5-year, one PUMA per
district, with four PUMAs shared by two districts each). For FY2027 and FY2026, with all requests and without
Transportation's, it reports the Spearman rank correlation of income with the observed share, the expected share and
the gap, a two-sided p-value from 10,000 shuffles of income across boards, and the mean gap in the lowest-, middle-
and highest-income thirds of boards (20, 19 and 20 boards). Gaps include chance (q6_boards.py), which weakens any
correlation and widens what the data cannot rule out, so it also gives 95% intervals from 2,000 resamples of the 59
boards for the gap correlation and for the difference in mean gap between the highest- and lowest-income thirds.

Writes tables/income_and_gaps.csv and tables/q11_facts.json.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DATA, TABLES, save_facts  # noqa: E402

N_SHUFFLES = 10000
N_BOOT = 2000


def spearman(x, y):
    return float(pd.Series(x).rank().corr(pd.Series(y).rank()))


def shuffle_p(x, y, rng):
    r0 = spearman(x, y)
    rx, ry = pd.Series(x).rank().to_numpy(), pd.Series(y).rank().to_numpy()
    hits = sum(abs(np.corrcoef(rng.permutation(rx), ry)[0, 1]) >= abs(r0) - 1e-12 for _ in range(N_SHUFFLES))
    return r0, (hits + 1) / (N_SHUFFLES + 1)


def main():
    rng = np.random.default_rng(84)
    inc = pd.read_csv(os.path.join(DATA, "district_income.csv"))
    t = pd.read_csv(os.path.join(TABLES, "boards_can_accommodate.csv"))
    t = t.merge(inc[["board", "median_household_income", "moe", "shared_puma"]], on="board", how="left")
    assert t.median_household_income.notna().all()
    t["gap_without_transportation"] = t.pct_can_without_transportation - t.expected_pct_can_without_transportation
    t["income_third"] = t.groupby("fy").median_household_income.transform(
        lambda s: pd.qcut(s.rank(method="first"), 3, labels=["lowest", "middle", "highest"]))
    cols = ["fy", "board", "name", "borough", "median_household_income", "moe", "shared_puma", "requests", "pct_can",
            "expected_pct_can", "gap_points", "pct_can_without_transportation", "expected_pct_can_without_transportation",
            "gap_without_transportation", "income_third"]
    t[cols].sort_values(["fy", "median_household_income"]).to_csv(os.path.join(TABLES, "income_and_gaps.csv"), index=False)

    f = {"boards": int(t.board.nunique()), "pumas": int(inc.puma_geoid.nunique()),
         "boards_in_shared_pumas": int(inc.shared_puma.sum()),
         "shared_pumas": int(inc.loc[inc.shared_puma == 1, "puma_geoid"].nunique()),
         "income_min": int(inc.median_household_income.min()), "income_median": int(inc.median_household_income.median()),
         "income_max": int(inc.median_household_income.max())}
    for fy in (2026, 2027):
        x = t[t.fy == fy]
        for col in ("pct_can", "expected_pct_can", "gap_points", "gap_without_transportation"):
            r, p = shuffle_p(x.median_household_income, x[col], rng)
            f[f"fy{fy}_spearman_income_{col}"] = f"{r:.2f} (shuffle p {p:.3f})"
        for col, name in (("gap_points", "gap"), ("gap_without_transportation", "gap_without_transportation")):
            v, w, th = x.median_household_income.to_numpy(), x[col].to_numpy(), x.income_third.astype(str).to_numpy()
            rs, ds = [], []
            for _ in range(N_BOOT):
                k = rng.integers(0, len(x), len(x))
                rs.append(spearman(v[k], w[k]))
                hi, lo = w[k][th[k] == "highest"], w[k][th[k] == "lowest"]
                ds.append(hi.mean() - lo.mean())
            d0 = w[th == "highest"].mean() - w[th == "lowest"].mean()
            f[f"fy{fy}_spearman_income_{name}_interval"] = f"{np.quantile(rs, 0.025):.2f} to {np.quantile(rs, 0.975):.2f}"
            f[f"fy{fy}_income_{name}_highest_minus_lowest_third"] = (f"{d0:+.1f} points (95% interval {np.quantile(ds, 0.025):+.1f} "
                                                                    f"to {np.quantile(ds, 0.975):+.1f})")
        thirds = x.groupby("income_third", observed=True).agg(boards=("board", "size"), income_low=("median_household_income", "min"),
                                                              income_high=("median_household_income", "max"),
                                                              gap=("gap_points", "mean"), gap_wo=("gap_without_transportation", "mean"))
        for k, r in thirds.iterrows():
            f[f"fy{fy}_income_{k}_third"] = (f"{int(r.boards)} boards, ${int(r.income_low):,} to ${int(r.income_high):,}; mean gap "
                                             f"{r.gap:+.1f} points, {r.gap_wo:+.1f} without Transportation")
    save_facts("q11", f)
    for k in sorted(f):
        print(k, f[k])


if __name__ == "__main__":
    main()
