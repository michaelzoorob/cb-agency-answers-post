#!/usr/bin/env python3
"""Question 6 (descriptive). Do some boards get far more "can accommodate" answers than others?

    python3 q6_boards.py

Boards send different mixes of requests, and agencies differ in how often they say they can accommodate, so the
script compares each board's FY2027 share with the share its mix would get at other boards' rates. The expected
share averages, over the board's requests, the share of "can accommodate" answers that the same agency gave to
the same type of request (capital or expense) at the other 58 boards (the agency's rate at other boards when the
type has none, and the citywide rate when the agency has none). This describes the gaps; it does not explain them.

Three checks on the gaps (observed minus expected share, in percentage points):
- Chance. Even if no board fared better than another, boards with a few dozen requests would show gaps. The script
  simulates that case 2,000 times: every request gets "can accommodate" with the citywide probability for its agency
  and type, and the expected shares and gaps are recomputed from the simulated replies. The spread (standard
  deviation) of the observed gaps is compared with the simulated spreads.
- Persistence. The correlation between each board's FY2026 and FY2027 gaps, also with Transportation's requests left
  out, and with Transportation's "can accommodate" replies that cite existing resources or point to a webform
  (q7_reply_wording.py) counted as not accommodated. The chance benchmark simulates both years independently, as
  above, and recomputes the correlation each time. The same spread benchmark runs for each variant in both years.
- Agency against board. How much a request's chance of "can accommodate" varies with its agency and type (the
  standard deviation of the citywide agency-and-type rate across requests), against how much boards' shares vary
  beyond their agency mix once chance is removed (the square root of the observed gap variance minus the simulated
  one). Linear-probability R-squared values for agency, board, borough and their combinations are also saved.

Requests without an answer (Bronx CB12's 11 FY2026 requests and one of Bronx CB6's) are left out of every board
comparison. A last check recomputes the expected shares with DCP's request category also held fixed (the agency's rate
for the same type and category at other boards, falling back to the agency-and-type rate when no other board sent that
category), with the same chance benchmark.

Writes tables/boards_can_accommodate.csv and tables/q6_facts.json.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import BORO, DATA, TABLES, board_name, load, pct, save_facts  # noqa: E402

N_SIMS = 2000
BOILER = {"existing_resources", "become_available", "webform"}      # as in q7_reply_wording.py
DOT = "Department of Transportation"


def expected(y):
    if "can" not in y:
        y = y.assign(can=(y.answer == "can").astype(int))
    out = {}
    for b in sorted(y.board.unique()):
        mine, rest = y[y.board == b], y[y.board != b]
        cell = rest.groupby(["agency", "type"]).can.mean()
        agency = rest.groupby("agency").can.mean()
        e = [cell.get((a, t), agency.get(a, rest.can.mean())) for a, t in zip(mine.agency, mine.type)]
        out[b] = 100 * float(np.mean(e))
    return out


def gaps(y):
    """Observed minus expected share by board (points), from a frame with a 0/1 column can."""
    exp = expected(y)
    obs = 100 * y.groupby("board").can.mean()
    return pd.Series({b: obs[b] - exp[b] for b in obs.index})


def fast_gaps(agency, typ, board, can):
    """gaps() for arrays, for the simulations: leave-one-board-out agency-and-type rates, falling back to the agency
    rate and then the citywide rate as expected() does."""
    cell = pd.factorize(pd.Series(agency) + "|" + pd.Series(typ))[0]
    ag = pd.factorize(pd.Series(agency))[0]
    bd, boards = pd.factorize(pd.Series(board))
    nc, sc = np.bincount(cell), np.bincount(cell, weights=can)
    na, sa = np.bincount(ag), np.bincount(ag, weights=can)
    out = np.empty(len(boards))
    for k in range(len(boards)):
        m = bd == k
        ncb = nc - np.bincount(cell[m], minlength=len(nc))
        scb = sc - np.bincount(cell[m], weights=can[m], minlength=len(nc))
        nab = na - np.bincount(ag[m], minlength=len(na))
        sab = sa - np.bincount(ag[m], weights=can[m], minlength=len(na))
        city = (can.sum() - can[m].sum()) / (len(can) - m.sum())
        c, a = cell[m], ag[m]
        e = np.where(ncb[c] > 0, scb[c] / np.maximum(ncb[c], 1), np.where(nab[a] > 0, sab[a] / np.maximum(nab[a], 1), city))
        out[k] = 100 * (can[m].mean() - e.mean())
    return pd.Series(out, index=boards)


def r_squared(y, cols):
    """Linear-probability R-squared of can on dummies for the given columns (additive)."""
    X = pd.get_dummies(y[cols].astype(str), drop_first=True).to_numpy(float)
    X = np.column_stack([np.ones(len(y)), X])
    v = y.can.to_numpy(float)
    beta = np.linalg.lstsq(X, v, rcond=None)[0]
    return 1 - np.sum((v - X @ beta) ** 2) / np.sum((v - v.mean()) ** 2)


def answered(d):
    """Requests with an answer; an unanswered request cannot show how an agency treats a board."""
    return d[d.answer != "none"]


def category_check(d, f, rng):
    """The FY2027 gap spread, and the FY2026-FY2027 correlation, with DCP's category also held fixed."""
    c = pd.read_csv(os.path.join(DATA, "register_categories.csv"), dtype=str, keep_default_na=False)
    c["fy"] = c.fy.astype(int)
    d = d.merge(c[["fy", "tracking_code", "category"]], on=["fy", "tracking_code"], how="left")
    d["category"] = d.category.fillna("").replace("", "(none)")
    g = {}
    for fy in (2026, 2027):
        y = d[d.fy == fy]
        key = (y.agency + "|" + y.type).to_numpy()
        g[fy] = fast_gaps(key, y.category.to_numpy(), y.board.to_numpy(), y.can.to_numpy(float))
        if fy == 2027:
            p = y.groupby(["agency", "type", "category"]).can.transform("mean").to_numpy()
            sims = np.array([fast_gaps(key, y.category.to_numpy(), y.board.to_numpy(), (rng.random(len(y)) < p).astype(float)).std(ddof=1)
                             for _ in range(N_SIMS)])
            obs = float(g[fy].std(ddof=1))
            f["fy2027_gap_sd_with_category"] = round(obs, 1)
            f["fy2027_gap_sd_with_category_chance_median"] = round(float(np.median(sims)), 1)
            f["fy2027_gap_sd_with_category_chance_95th"] = round(float(np.quantile(sims, 0.95)), 1)
            f["fy2027_gap_sd_with_category_chance_share_at_least_observed"] = round(float((sims >= obs).mean()), 4)
            share = float((y.groupby(["agency", "type", "category"]).board.transform("nunique") > 1).mean())
            f["fy2027_requests_whose_category_cell_has_another_board_pct"] = round(100 * share, 1)
    both = pd.DataFrame(g).dropna()
    f["gap_corr_fy2026_fy2027_with_category"] = round(float(np.corrcoef(both[2026], both[2027])[0, 1]), 2)


def checks(d, f):
    rng = np.random.default_rng(59)
    d = d.assign(can=(d.answer == "can").astype(int), borough=d.board.str.extract(r"^(BX|BK|SI|M|Q)")[0].map(BORO))
    boiler = d.text_flags.map(lambda s: bool(set(s.split("|")) & BOILER)) & (d.agency == DOT)
    for b in ("QCB12", "MCB4"):
        x = d[(d.fy == 2027) & (d.board == b)]
        f[f"fy2027_{b.lower()}_can"] = (f"{int(x.can.sum())} of {len(x)}; {int((x.can.astype(bool) & boiler[x.index]).sum())} are "
                                        f"Transportation replies citing existing resources or a webform; "
                                        f"{int(x[x.agency == DOT].can.sum())} are Transportation's")
    g = {}
    for fy in (2026, 2027):
        y = d[d.fy == fy]
        g[fy] = gaps(y)
        assert np.allclose(g[fy].sort_index().to_numpy(),
                           fast_gaps(y.agency.to_numpy(), y.type.to_numpy(), y.board.to_numpy(), y.can.to_numpy(float)).sort_index().to_numpy())
        p = y.groupby(["agency", "type"]).can.transform("mean").to_numpy()
        sims = np.array([fast_gaps(y.agency.to_numpy(), y.type.to_numpy(), y.board.to_numpy(),
                                   (rng.random(len(y)) < p).astype(float)).std(ddof=1) for _ in range(N_SIMS)])
        obs_sd = float(g[fy].std(ddof=1))
        f[f"fy{fy}_gap_sd_observed"] = round(obs_sd, 1)
        f[f"fy{fy}_gap_sd_chance_median"] = round(float(np.median(sims)), 1)
        f[f"fy{fy}_gap_sd_chance_95th"] = round(float(np.quantile(sims, 0.95)), 1)
        f[f"fy{fy}_gap_sd_chance_max"] = round(float(sims.max()), 1)
        f[f"fy{fy}_gap_sd_chance_share_at_least_observed"] = round(float((sims >= obs_sd).mean()), 4)
        f[f"fy{fy}_gap_sd_beyond_chance"] = round(float(np.sqrt(max(0.0, obs_sd ** 2 - np.median(sims) ** 2))), 1)
        f[f"fy{fy}_agency_type_rate_sd"] = round(float(100 * np.std(p)), 1)
        f[f"fy{fy}_boards_gap_within_5_points"] = f"{int((g[fy].abs() <= 5).sum())} of {len(g[fy])}"
        f[f"fy{fy}_boards_gap_within_10_points"] = f"{int((g[fy].abs() <= 10).sum())} of {len(g[fy])}"
        f[f"fy{fy}_median_requests_per_board"] = f"{float(y.board.value_counts().median()):g}"
        f[f"fy{fy}_requests_per_board_range"] = f"{int(y.board.value_counts().min())} to {int(y.board.value_counts().max())}"
        for name, cols in {"agency": ["agency"], "board": ["board"], "borough": ["borough"], "agency_type": ["agency", "type"],
                           "agency_plus_board": ["agency", "board"]}.items():
            f[f"fy{fy}_r2_{name}"] = round(float(r_squared(y, cols)), 3)
        f[f"fy{fy}_r2_agency_by_borough"] = round(float(r_squared(y.assign(ab=y.agency + "|" + y.borough), ["ab"])), 3)
    both = pd.DataFrame(g).dropna()
    f["gap_spearman_fy2026_fy2027"] = round(float(both.rank().corr().iloc[0, 1]), 2)
    variants = {"without_transportation": d[d.agency != DOT],
                "transportation_boilerplate_not_can": d.assign(can=np.where(boiler, 0, d.can))}
    variants["both"] = variants["transportation_boilerplate_not_can"][variants["transportation_boilerplate_not_can"].agency != DOT]
    variants = {"all": d, **variants}
    for name, x in variants.items():
        gy = {fy: gaps(x[x.fy == fy]) for fy in (2026, 2027)}      # each year's boards, for the spreads
        gg = pd.DataFrame(gy).dropna()                               # boards in both years, for the correlation
        sim_gaps = {}
        for fy in (2026, 2027):
            y = x[x.fy == fy]
            p = y.groupby(["agency", "type"]).can.transform("mean").to_numpy()
            sim_gaps[fy] = [fast_gaps(y.agency.to_numpy(), y.type.to_numpy(), y.board.to_numpy(),
                                      (rng.random(len(y)) < p).astype(float)) for _ in range(N_SIMS)]
            if name == "all":
                continue
            sims = np.array([s.std(ddof=1) for s in sim_gaps[fy]])
            obs = float(gy[fy].std(ddof=1))
            f[f"gap_sd_fy{fy}_{name}"] = round(obs, 1)
            f[f"gap_sd_fy{fy}_{name}_chance_median"] = round(float(np.median(sims)), 1)
            f[f"gap_sd_fy{fy}_{name}_chance_95th"] = round(float(np.quantile(sims, 0.95)), 1)
            f[f"gap_sd_fy{fy}_{name}_chance_share_at_least_observed"] = round(float((sims >= obs).mean()), 4)
        r_obs = float(np.corrcoef(gg[2026], gg[2027])[0, 1])
        r_sims = np.array([np.corrcoef(a.reindex(gg.index), b.reindex(gg.index))[0, 1]
                           for a, b in zip(sim_gaps[2026], sim_gaps[2027])])
        suffix = "" if name == "all" else f"_{name}"
        f[f"gap_corr_fy2026_fy2027{suffix}"] = round(r_obs, 2)
        f[f"gap_corr_fy2026_fy2027{suffix}_chance_median"] = round(float(np.median(r_sims)), 2)
        f[f"gap_corr_fy2026_fy2027{suffix}_chance_95th"] = round(float(np.quantile(r_sims, 0.95)), 2)
        f[f"gap_corr_fy2026_fy2027{suffix}_chance_share_at_least_observed"] = round(float((r_sims >= r_obs).mean()), 4)
    category_check(d, f, rng)
    g["borough"] = d.drop_duplicates("board").set_index("board").borough
    wo = pd.DataFrame({fy: gaps(variants["without_transportation"][variants["without_transportation"].fy == fy]) for fy in (2026, 2027)})
    for b, x in pd.DataFrame({"gap": g[2027], "gap_wo": wo[2027], "borough": g["borough"]}).dropna().groupby("borough"):
        f[f"fy2027_board_gaps_{b.lower().replace(' ', '_')}"] = (
            f"mean {x.gap.mean():+.1f} points, {int((x.gap > 0).sum())} of {len(x)} boards above; without Transportation "
            f"{x.gap_wo.mean():+.1f}, {int((x.gap_wo > 0).sum())} of {len(x)} above")
    x = d[(d.agency != DOT)]
    g["without_transportation"] = {fy: (x[x.fy == fy].groupby("board").size(), 100 * x[x.fy == fy].groupby("board").can.mean(),
                                        pd.Series(expected(x[x.fy == fy]))) for fy in (2026, 2027)}
    return g


def main():
    d0 = load()
    d = answered(d0)
    rows = []
    for fy in (2026, 2027):
        y = d[d.fy == fy]
        exp = expected(y)
        for b, g in y.groupby("board"):
            n, can = len(g), int((g.answer == "can").sum())
            rows.append(dict(fy=fy, board=b, name=board_name(b), requests=n, can=can, pct_can=round(100 * can / n, 2),
                             expected_pct_can=round(exp[b], 2), gap_points=round(100 * can / n - exp[b], 2)))
    t = pd.DataFrame(rows).sort_values(["fy", "pct_can"], ascending=[True, False])
    t.to_csv(os.path.join(TABLES, "boards_can_accommodate.csv"), index=False)

    f = {}
    for fy in (2026, 2027):
        x = t[t.fy == fy]
        f[f"fy{fy}_boards"] = len(x)
        f[f"fy{fy}_pct_can_min"], f[f"fy{fy}_pct_can_max"] = (pct(int(r.can), int(r.requests)) for r in (x.iloc[-1], x.iloc[0]))
        f[f"fy{fy}_pct_can_median"] = round(float(x.pct_can.median()), 1)
        f[f"fy{fy}_pct_can_p25"], f[f"fy{fy}_pct_can_p75"] = (round(float(x.pct_can.quantile(q)), 1) for q in (0.25, 0.75))
        f[f"fy{fy}_expected_min"], f[f"fy{fy}_expected_max"] = round(float(x.expected_pct_can.min()), 1), round(float(x.expected_pct_can.max()), 1)
        f[f"fy{fy}_gap_sd"] = round(float(x.gap_points.std()), 1)
        f[f"fy{fy}_pct_can_sd"] = round(float(x.pct_can.std()), 1)
        f[f"fy{fy}_top3"] = [f"{r.name}: {r.can} of {r.requests} ({pct(r.can, r.requests)}%; expected {r.expected_pct_can:.1f}%)" for r in x.head(3).itertuples()]
        f[f"fy{fy}_bottom3"] = [f"{r.name}: {r.can} of {r.requests} ({pct(r.can, r.requests)}%; expected {r.expected_pct_can:.1f}%)" for r in x.tail(3).itertuples()]
        g = x.sort_values("gap_points")
        f[f"fy{fy}_gap_top3"] = [f"{r.name}: {r.gap_points:+.1f} points" for r in g.tail(3)[::-1].itertuples()]
        f[f"fy{fy}_gap_bottom3"] = [f"{r.name}: {r.gap_points:+.1f} points" for r in g.head(3).itertuples()]
        f[f"fy{fy}_corr_observed_expected"] = round(float(np.corrcoef(x.pct_can, x.expected_pct_can)[0, 1]), 2)
    w = t.pivot(index="board", columns="fy", values="pct_can").dropna()
    f["corr_pct_can_fy2026_fy2027"] = round(float(np.corrcoef(w[2026], w[2027])[0, 1]), 2)
    f["boards_in_both_years"] = len(w)

    bx = d0[(d0.fy == 2026) & d0.board.str.startswith("BX")]
    f["fy2026_bronx_boards_with_register_answers"] = (f"{bx.loc[bx.register_format == '1', 'board'].nunique()} of "
                                                      f"{bx.board.nunique()}; the other, Bronx CB12, has no FY2026 answers")
    g = checks(d, f)
    t["borough"] = t.board.map(g["borough"])
    for fy in (2026, 2027):
        n, obs, exp = g["without_transportation"][fy]
        m = t.fy == fy
        t.loc[m, "requests_without_transportation"] = t.loc[m, "board"].map(n)
        t.loc[m, "pct_can_without_transportation"] = t.loc[m, "board"].map(obs).round(2)
        t.loc[m, "expected_pct_can_without_transportation"] = t.loc[m, "board"].map(exp).round(2)
    t["requests_without_transportation"] = t.requests_without_transportation.astype(int)
    t.to_csv(os.path.join(TABLES, "boards_can_accommodate.csv"), index=False)
    save_facts("q6", f)
    for k in sorted(f):
        if k.startswith("fy2027") or k.startswith("corr"):
            print(k, f[k])


if __name__ == "__main__":
    main()
