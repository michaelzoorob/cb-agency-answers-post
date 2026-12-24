#!/usr/bin/env python3
"""Question 10 (descriptive). Within one agency, do replies differ by borough?

    python3 q10_boroughs.py

For each agency with 75 or more FY2027 requests, in FY2027 and FY2026, the share of requests from each borough
that got "can accommodate" and the share that got a tailored explanation (extract.py, expl_tailored).

Boroughs send different kinds of requests, so each share is set beside the share the borough's requests would get
if every request got the agency's rate for its DCP category and type in all five boroughs (data/register_categories.csv;
the 14 FY2026 requests without a tracking code are left out of the expected shares and the tests). The statistic is
a chi-square-like sum over boroughs of (observed - expected)^2 / variance, with expected counts and variances from
those category-and-type rates. Answers to one board's requests may resemble each other, so the main test treats
boards as the unit: it shuffles borough labels among the boards that sent the agency requests, each board's requests
kept together, 50,000 times, and the p-value is the share of shuffles with a statistic as large as the observed one.
Two request-level tests are kept for comparison: shuffling borough labels among requests of the same category and
type, and the generalized Cochran-Mantel-Haenszel test within the same strata. Holm and Benjamini-Hochberg
adjustments run over the FY2027 tests that are not degenerate (an outcome that never or always occurs in every
stratum cannot differ). A gap counts as clear when the board-level test passes Benjamini-Hochberg at 5%; the Holm
values are reported too.
Staten Island sends few requests to most agencies, so the high-low gaps compare only boroughs with 20 or more.

Also counts Environmental Protection's answers that are not the stock reply, by board, in both years, and
Transportation's "can accommodate" replies that cite existing resources or point to a webform, by borough.

Writes tables/boroughs_within_agencies.csv, tables/borough_tests.csv and tables/q10_facts.json.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import chi2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import BORO, DATA, TABLES, load, pct, save_facts, short, stock_id  # noqa: E402

MIN_REQUESTS = 75
MIN_CELL = 20          # boroughs compared in the high-low gaps
N_SHUFFLES = 10000           # request-level shuffles
N_BOARD_SHUFFLES = 50000     # board-level shuffles (fast, and p-values near the Holm line need precision)
BOROS = ["Bronx", "Brooklyn", "Manhattan", "Queens", "Staten Island"]
BOILER = {"existing_resources", "become_available", "webform"}      # as in q7_reply_wording.py
HEDGE = BOILER | {"will_try", "seek_to", "in_part", "as_best", "depend"}  # as in q7_reply_wording.py
DOT, DEP = "Department of Transportation", "Department of Environmental Protection"


def with_categories(d):
    c = pd.read_csv(os.path.join(DATA, "register_categories.csv"), dtype=str, keep_default_na=False)
    c["fy"] = c.fy.astype(int)
    d = d.merge(c[["fy", "tracking_code", "category"]], on=["fy", "tracking_code"], how="left")
    d["category"] = d.category.fillna("")
    d["borough"] = d.board.str.extract(r"^(BX|BK|SI|M|Q)")[0].map(BORO)
    d["can"] = (d.answer == "can").astype(int)
    d["tailored"] = (d.expl_tailored == "1").astype(int)
    d["stratum"] = np.where(d.category != "", d.category + " | " + d.type, "")
    return d


def borough_test(g, y, rng):
    """Observed and expected counts by borough, and the shuffle p-value, holding category and type fixed."""
    g = g[g.stratum != ""]
    s = pd.factorize(g.stratum)[0]
    b = pd.Categorical(g.borough, categories=BOROS).codes
    v = g[y].to_numpy().astype(float)
    rate = pd.Series(v).groupby(s).transform("mean").to_numpy()
    e = np.bincount(b, weights=rate, minlength=5)
    var = np.bincount(b, weights=rate * (1 - rate), minlength=5)
    o = np.bincount(b, weights=v, minlength=5)
    if var.sum() == 0:
        return o, e, None
    ok = var > 0

    def stat(codes):
        oo = np.bincount(codes, weights=v, minlength=5)
        return float(np.sum((oo[ok] - e[ok]) ** 2 / var[ok]))

    t0 = stat(b)
    groups = [np.flatnonzero(s == k) for k in range(s.max() + 1)]
    groups = [x for x in groups if len(x) > 1 and len(set(b[x])) > 1]
    hits = 0
    for _ in range(N_SHUFFLES):
        codes = b.copy()
        for x in groups:
            codes[x] = rng.permutation(codes[x])
        hits += stat(codes) >= t0 - 1e-9
    return o, e, (hits + 1) / (N_SHUFFLES + 1)


def board_test(g, y, rng):
    """The same statistic with borough labels shuffled among boards (each board's requests kept together)."""
    g = g[g.stratum != ""]
    rate = g.groupby("stratum")[y].transform("mean").to_numpy()
    v = g[y].to_numpy().astype(float)
    bd, boards = pd.factorize(g.board)
    o_b = np.bincount(bd, weights=v)
    e_b = np.bincount(bd, weights=rate)
    var_b = np.bincount(bd, weights=rate * (1 - rate))
    lab = pd.Categorical(pd.Series(boards).str.extract(r"^(BX|BK|SI|M|Q)")[0].map(BORO), categories=BOROS).codes

    def stat(codes):
        o, e, var = (np.bincount(codes, weights=w, minlength=5) for w in (o_b, e_b, var_b))
        ok = var > 0
        return float(np.sum((o[ok] - e[ok]) ** 2 / var[ok]))

    if var_b.sum() == 0:
        return None
    t0 = stat(lab)
    hits = sum(stat(rng.permutation(lab)) >= t0 - 1e-9 for _ in range(N_BOARD_SHUFFLES))
    return (hits + 1) / (N_BOARD_SHUFFLES + 1)


def cmh(g, y):
    """Generalized Cochran-Mantel-Haenszel test of borough against a 0/1 outcome within category-and-type strata."""
    g = g[g.stratum != ""]
    diff, cov = np.zeros(5), np.zeros((5, 5))
    for _, x in g.groupby("stratum"):
        n = len(x)
        k = x[y].sum()
        if n < 2 or k in (0, n):
            continue
        nb = x.borough.value_counts().reindex(BOROS, fill_value=0).to_numpy(float)
        ob = x.groupby("borough")[y].sum().reindex(BOROS, fill_value=0).to_numpy(float)
        diff += ob - nb * k / n
        cov += k * (n - k) / (n * n * (n - 1)) * (n * np.diag(nb) - np.outer(nb, nb))
    rank = np.linalg.matrix_rank(cov)
    if rank == 0:
        return None
    q = float(diff @ np.linalg.pinv(cov) @ diff)
    return float(chi2.sf(q, rank))


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for i, k in enumerate(order):
        run = max(run, (len(p) - i) * p[k])
        adj[k] = min(1.0, run)
    return adj


def bh(p):
    p = np.asarray(p, float)
    order = np.argsort(p)[::-1]
    adj = np.empty_like(p)
    run = 1.0
    for i, k in enumerate(order):
        run = min(run, p[k] * len(p) / (len(p) - i))
        adj[k] = run
    return adj


def main():
    d = with_categories(load())
    rng = np.random.default_rng(20270217)
    big = d[d.fy == 2027].agency.value_counts()
    big = list(big[big >= MIN_REQUESTS].index)
    cells, tests = [], []
    for fy in (2027, 2026):
        for a in big:
            g = d[(d.fy == fy) & (d.agency == a)]
            n = g.borough.value_counts().reindex(BOROS, fill_value=0)
            res = {}
            for y in ("can", "tailored"):
                o, e, p = borough_test(g, y, rng)
                p_cmh = cmh(g, y)
                p_board = board_test(g, y, rng)
                n_cat = g[g.stratum != ""].borough.value_counts().reindex(BOROS, fill_value=0).to_numpy()
                res[y] = (o, e, p, n_cat)
                obs = pd.Series({b: pct(int(g.loc[g.borough == b, y].sum()), int(n[b])) for b in BOROS})
                exp = pd.Series({b: pct(e[i], n_cat[i]) for i, b in enumerate(BOROS)})
                big_b = [b for b in BOROS if n[b] >= MIN_CELL]
                hi, lo = obs[big_b].idxmax(), obs[big_b].idxmin()
                adj = (obs - exp)[big_b]
                tests.append(dict(fy=fy, agency=a, short=short(a), outcome=y, requests=len(g), p_board=p_board, p_shuffle=p, p_cmh=p_cmh,
                                  high=hi, high_pct=obs[hi], low=lo, low_pct=obs[lo], gap_points=round(obs[hi] - obs[lo], 1),
                                  adjusted_high=adj.idxmax(), adjusted_low=adj.idxmin(),
                                  adjusted_gap_points=round(float(adj.max() - adj.min()), 1)))
            for i, b in enumerate(BOROS):
                gb = g[g.borough == b]
                cells.append(dict(fy=fy, agency=a, short=short(a), borough=b, requests=len(gb),
                                  can=int(gb.can.sum()), pct_can=pct(int(gb.can.sum()), len(gb)),
                                  expected_pct_can=pct(res["can"][1][i], res["can"][3][i]),
                                  tailored=int(gb.tailored.sum()), pct_tailored=pct(int(gb.tailored.sum()), len(gb)),
                                  expected_pct_tailored=pct(res["tailored"][1][i], res["tailored"][3][i])))
    c, t = pd.DataFrame(cells), pd.DataFrame(tests)
    t["p_board_holm"], t["q_board_bh"], t["p_holm"], t["q_bh"], t["p_cmh_holm"], t["q_cmh_bh"] = (np.nan,) * 6
    real = (t.fy == 2027) & t.p_shuffle.notna()
    assert (real == ((t.fy == 2027) & t.p_cmh.notna())).all(), "the tests disagree on which outcomes can vary"
    assert (real == ((t.fy == 2027) & t.p_board.notna())).all(), "the tests disagree on which outcomes can vary"
    t.loc[real, "p_board_holm"] = holm(t.loc[real, "p_board"]).round(4)
    t.loc[real, "q_board_bh"] = bh(t.loc[real, "p_board"]).round(4)
    t["p_board"] = t.p_board.round(4)
    t.loc[real, "p_holm"] = holm(t.loc[real, "p_shuffle"]).round(4)
    t.loc[real, "q_bh"] = bh(t.loc[real, "p_shuffle"]).round(4)
    t.loc[real, "p_cmh_holm"] = holm(t.loc[real, "p_cmh"]).round(4)
    t.loc[real, "q_cmh_bh"] = bh(t.loc[real, "p_cmh"]).round(4)
    t["p_shuffle"] = t.p_shuffle.round(4)
    t["p_cmh"] = t.p_cmh.map(lambda v: v if v != v else float(f"{v:.3g}"))
    c.to_csv(os.path.join(TABLES, "boroughs_within_agencies.csv"), index=False)
    t.to_csv(os.path.join(TABLES, "borough_tests.csv"), index=False)

    f = {"agencies_75_plus": len(big), "fy2027_tests_not_degenerate": int(real.sum()),
         "fy2027_tests_holm_below_0_05": sorted(f"{r.short} ({r.outcome})" for r in t[real & (t.p_holm < 0.05)].itertuples()),
         "fy2027_tests_bh_below_0_05": sorted(f"{r.short} ({r.outcome})" for r in t[real & (t.q_bh < 0.05)].itertuples()),
         "fy2027_tests_p_0_05_or_more": sorted(f"{r.short} ({r.outcome}) p={r.p_shuffle}" for r in t[real & (t.p_shuffle >= 0.05)].itertuples()),
         "fy2027_tests_cmh_holm_below_0_05": sorted(f"{r.short} ({r.outcome})" for r in t[real & (t.p_cmh_holm < 0.05)].itertuples()),
         "fy2027_tests_clear": sorted(f"{r.short} ({r.outcome}) p={r.p_board}, BH {r.q_board_bh}, Holm {r.p_board_holm}"
                                      for r in t[real & (t.q_board_bh < 0.05)].itertuples()),
         "fy2027_tests_board_p_below_0_05_not_clear": sorted(f"{r.short} ({r.outcome}) p={r.p_board}, BH {r.q_board_bh}" for r in
                                                             t[real & (t.p_board < 0.05) & (t.q_board_bh >= 0.05)].itertuples()),
         "fy2027_tests_board_p_0_05_or_more": sorted(f"{r.short} ({r.outcome}) p={r.p_board}" for r in t[real & (t.p_board >= 0.05)].itertuples())}
    for r in c.itertuples():
        if r.requests:
            key = f"fy{r.fy}_{short(r.agency).split(' (')[0].lower().replace(' ', '_').replace('/', '').replace('.', '')}_{r.borough.lower().replace(' ', '_')}"
            f[key] = (f"can {r.can} of {r.requests} ({r.pct_can}%; expected {r.expected_pct_can}%); "
                      f"tailored {r.tailored} of {r.requests} ({r.pct_tailored}%; expected {r.expected_pct_tailored}%)")
    for r in t[t.fy == 2027].itertuples():
        key = f"fy2027_test_{short(r.agency).split(' (')[0].lower().replace(' ', '_').replace('/', '').replace('.', '')}_{r.outcome}"
        if r.p_shuffle != r.p_shuffle:          # NaN: the outcome never or always occurs within every stratum
            f[key] = "degenerate: the outcome does not vary within any category and type"
        elif r.high == r.low:
            f[key] = (f"boards as the unit p={r.p_board}, Holm {r.p_board_holm}, BH {r.q_board_bh}; requests as the unit p={r.p_shuffle}, "
                      f"Holm {r.p_holm}; CMH p={r.p_cmh}, Holm {r.p_cmh_holm}; no gap among boroughs with {MIN_CELL} or more requests")
        else:
            f[key] = (f"boards as the unit p={r.p_board}, Holm {r.p_board_holm}, BH {r.q_board_bh}; requests as the unit p={r.p_shuffle}, "
                      f"Holm {r.p_holm}; CMH p={r.p_cmh}, Holm {r.p_cmh_holm}; among boroughs with {MIN_CELL} or more requests, {r.high} "
                      f"{r.high_pct}% vs {r.low} {r.low_pct}% ({r.gap_points} points; {r.adjusted_gap_points} points after holding "
                      f"category fixed)")
    # Robustness: Transportation's borough test with its replies citing existing resources or a webform counted as
    # not accommodated (outside the Holm family).
    g = d[(d.fy == 2027) & (d.agency == DOT)].copy()
    g["can_other"] = (g.can.astype(bool) & ~g.text_flags.map(lambda s: bool(set(s.split("|")) & BOILER))).astype(int)
    o, e, p = borough_test(g, "can_other", np.random.default_rng(7))
    pb = board_test(g, "can_other", np.random.default_rng(8))
    ps = t.loc[real, ["short", "outcome", "p_board"]].copy()
    ps.loc[(ps.short == "Transportation") & (ps.outcome == "can"), "p_board"] = pb
    hk = ps.index[(ps.short == "Transportation") & (ps.outcome == "can")][0]
    f["fy2027_test_transportation_can_without_boilerplate_adjusted"] = (
        f"among the {int(real.sum())} tests: Holm {holm(ps.p_board)[list(ps.index).index(hk)]:.2f}, "
        f"BH {bh(ps.p_board)[list(ps.index).index(hk)]:.2f}")
    f["fy2027_tests_board_p_below_0_05_n"] = int((t.loc[real, "p_board"] < 0.05).sum())
    f["fy2027_test_transportation_can_without_boilerplate"] = (f"boards as the unit p={round(pb, 4)}; requests as the unit p={round(p, 4)}; " + ", ".join(
        f"{b} {int(o[i])} of {int((g.borough == b).sum())} ({pct(int(o[i]), int((g.borough == b).sum()))}%)" for i, b in enumerate(BOROS)))
    # Environmental Protection: answers other than the stock reply, by board.
    for fy in (2026, 2027):
        g = d[(d.fy == fy) & (d.agency == DEP)]
        ns = g[g.reply_loose_id != stock_id()]
        f[f"fy{fy}_dep_answers"] = len(g)
        f[f"fy{fy}_dep_not_stock"] = f"{len(ns)} of {len(g)}"
        f[f"fy{fy}_dep_not_stock_by_board"] = {k: int(v) for k, v in ns.board.value_counts().sort_index().items()}
        f[f"fy{fy}_dep_not_stock_types_replies"] = {f"{k[0]} {k[1]}": int(v) for k, v in ns.groupby(["type", "answer"]).size().items()}
        f[f"fy{fy}_dep_staten_island_requests_by_board"] = {k: int(v) for k, v in g[g.borough == "Staten Island"].board.value_counts().sort_index().items()}
        f[f"fy{fy}_dep_stock_pct"] = pct(len(g) - len(ns), len(g))
    # Transportation's "can accommodate" replies that cite existing resources or point to a webform.
    for fy in (2026, 2027):
        g = d[(d.fy == fy) & (d.agency == DOT)]
        boiler = g.text_flags.map(lambda s: bool(set(s.split("|")) & BOILER))
        hedge = g.text_flags.map(lambda s: bool(set(s.split("|")) & HEDGE))
        for b in BOROS:
            gb = g[g.borough == b]
            firm = int((gb.can.astype(bool) & ~boiler[gb.index]).sum())
            f[f"fy{fy}_dot_can_hedged_{b.lower().replace(' ', '_')}"] = (
                f"{int((gb.can.astype(bool) & hedge[gb.index]).sum())} of {int(gb.can.sum())} \"can accommodate\" replies hedge "
                f"(existing resources, a webform, will try, seek to, in part, as best, depend)")
            f[f"fy{fy}_dot_can_{b.lower().replace(' ', '_')}"] = (f"can {int(gb.can.sum())} of {len(gb)} ({pct(int(gb.can.sum()), len(gb))}%); "
                                                                  f"citing existing resources or a webform {int((gb.can.astype(bool) & boiler[gb.index]).sum())}; "
                                                                  f"other can {firm} ({pct(firm, len(gb))}%)")
    save_facts("q10", f)
    show = t[t.fy == 2027][["short", "outcome", "requests", "p_board", "p_board_holm", "q_board_bh", "p_shuffle", "p_holm", "p_cmh_holm", "high", "high_pct", "low", "low_pct", "gap_points", "adjusted_gap_points"]]
    print(show.to_string(index=False))
    for k in sorted(f):
        if "dep" in k or "dot_can" in k or k.startswith("fy2027_tests"):
            print(k, f[k])


if __name__ == "__main__":
    main()
