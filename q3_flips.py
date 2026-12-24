#!/usr/bin/env python3
"""Question 3. Flips: agencies whose mix of standard replies changed sharply from FY2026 to FY2027.

    python3 q3_flips.py

The size of an agency's change is the total variation distance between its FY2026 and FY2027 reply mixes (half
the sum of the absolute changes in the eight shares, in percentage points): 0 means the same mix, 100 means no
reply in common. Only agencies with 30 or more requests in both years are ranked.

For requests the board made in both years (the app's History Years and Prior Response), the script also counts
how often the standard reply changed while the explanation stayed the same (extract.py, expl_as_prior).

Writes tables/flips_by_agency.csv, tables/change_by_reply.csv, tables/same_request_changes.csv,
tables/flip_examples.csv and tables/q3_facts.json.
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ALL_KEYS, EXAMPLES, LABEL, TABLES, load, loose, pct, save_facts, short, stock_id, text_id  # noqa: E402

MIN_N = 30
DOHMH, POLICE, FIRE, SCA = ("Dept. of Health & Mental Hygiene", "Police Department", "Fire Department",
                            "School Construction Authority")


def shares(d):
    c = d.groupby(["fy", "agency"]).answer.value_counts().unstack(fill_value=0).reindex(columns=ALL_KEYS, fill_value=0)
    return c, 100 * c.div(c.sum(axis=1), axis=0)


def main():
    d = load()
    c, s = shares(d)
    n = c.sum(axis=1)
    rows = []
    for a in sorted(set(d.agency)):
        if n.get((2026, a), 0) < MIN_N or n.get((2027, a), 0) < MIN_N:
            continue
        p6, p7 = s.loc[(2026, a)], s.loc[(2027, a)]
        diff = p7 - p6
        r = dict(agency=a, short=short(a), n2026=int(n[(2026, a)]), n2027=int(n[(2027, a)]),
                 tvd_points=round(0.5 * diff.abs().sum(), 1),
                 biggest_rise=diff.idxmax(), rise_from=round(p6[diff.idxmax()], 1), rise_to=round(p7[diff.idxmax()], 1),
                 biggest_fall=diff.idxmin(), fall_from=round(p6[diff.idxmin()], 1), fall_to=round(p7[diff.idxmin()], 1))
        for k in ALL_KEYS:
            r[f"pct2026_{k}"], r[f"pct2027_{k}"] = round(p6[k], 2), round(p7[k], 2)
        rows.append(r)
    flips = pd.DataFrame(rows).sort_values("tvd_points", ascending=False)
    flips.to_csv(os.path.join(TABLES, "flips_by_agency.csv"), index=False)

    # How much of the citywide change in each reply comes from each agency.
    cnt = c.stack().rename("n").reset_index().pivot_table(index=["agency", "answer"], columns="fy", values="n", fill_value=0)
    cnt["change"] = cnt[2027] - cnt[2026]
    ch = cnt.reset_index()
    tot = ch.groupby("answer")[[2026, 2027, "change"]].sum()
    parts = []
    for k in ALL_KEYS:
        x = ch[ch.answer == k].sort_values("change", key=lambda v: -v.abs()).head(6)
        parts.append(dict(answer=k, fy2026=int(tot.loc[k, 2026]), fy2027=int(tot.loc[k, 2027]), change=int(tot.loc[k, "change"]),
                          largest_agency_changes="; ".join(f"{short(r.agency)} {int(r.change):+d}" for r in x.itertuples() if r.change)))
    pd.DataFrame(parts).to_csv(os.path.join(TABLES, "change_by_reply.csv"), index=False)

    # Requests made in both years: did the reply change, and did the explanation?
    both = d[(d.fy == 2027) & (d.prior_fy == "2026") & d.prior_answer.isin(ALL_KEYS)].copy()
    both["changed"] = both.answer != both.prior_answer
    both["same_expl"] = both.expl_as_prior == "1"
    g = both.groupby("agency")
    same = pd.DataFrame({"requests_in_both_years": g.size(), "reply_changed": g.changed.sum(),
                         "reply_changed_same_explanation": g.apply(lambda x: int((x.changed & x.same_expl).sum())),
                         "explanation_compared": g.apply(lambda x: int((x.expl_as_prior != "").sum()))}).reset_index()
    same.insert(1, "short", same.agency.map(short))
    same = same.sort_values("requests_in_both_years", ascending=False)
    same.to_csv(os.path.join(TABLES, "same_request_changes.csv"), index=False)

    ex = pd.read_csv(EXAMPLES, dtype=str)
    ex.insert(5, "short", ex.agency.map(short))
    ex.to_csv(os.path.join(TABLES, "flip_examples.csv"), index=False)

    f = {}
    for a, name in ((DOHMH, "dohmh"), (POLICE, "police"), (FIRE, "fire"), (SCA, "sca")):
        for fy in (2026, 2027):
            f[f"{name}_fy{fy}_n"] = int(n[(fy, a)])
            for k in ("can", "cannot", "completed", "oppose"):
                f[f"{name}_fy{fy}_{k}"] = int(c.loc[(fy, a), k])
                f[f"{name}_fy{fy}_{k}_pct"] = round(float(s.loc[(fy, a), k]), 1)
    f["top_flips"] = [f"{r.short}: {r.tvd_points} points ({r.n2026} and {r.n2027} requests); {LABEL[r.biggest_rise]} "
                      f"{r.rise_from}% -> {r.rise_to}%, {LABEL[r.biggest_fall]} {r.fall_from}% -> {r.fall_to}%"
                      for r in flips.head(8).itertuples()]
    t = {k: tot.loc[k] for k in ALL_KEYS}
    three = [POLICE, FIRE, SCA]
    f["oppose_change"] = int(t["oppose"]["change"])
    f["oppose_change_police_fire_sca"] = int(cnt.loc[[(a, "oppose") for a in three], "change"].sum())
    f["oppose_change_police_fire_sca_share_pct"] = pct(f["oppose_change_police_fire_sca"], f["oppose_change"])
    f["cannot_change"] = int(t["cannot"]["change"])
    f["cannot_change_police_fire_sca"] = int(cnt.loc[[(a, "cannot") for a in three], "change"].sum())
    f["completed_change"] = int(t["completed"]["change"])
    f["completed_change_dohmh"] = int(cnt.loc[(DOHMH, "completed"), "change"])
    f["completed_change_dohmh_share_pct"] = pct(f["completed_change_dohmh"], f["completed_change"])
    f["fy2027_completed_dohmh_share_pct"] = pct(int(c.loc[(2027, DOHMH), "completed"]), int(t["completed"][2027]))
    dh = both[(both.agency == DOHMH) & (both.answer == "completed")]
    f["dohmh_completed_with_fy2026_answer"] = len(dh)
    f["dohmh_completed_fy2026_answers"] = dh.prior_answer.value_counts().to_dict()
    f["dohmh_completed_same_expl"] = int(dh.same_expl.sum())
    f["dohmh_completed_expl_compared"] = int((dh.expl_as_prior != "").sum())
    dd = d[(d.fy == 2027) & (d.agency == DOHMH) & (d.answer == "completed")]
    f["dohmh_completed_omb_restates_completed"] = int(((dd.omb_form == "restates") & (dd.omb_position == "completed")).sum())
    # Police, Fire and the SCA: the stock reply in FY2026, explained replies in FY2027.
    d["stock"] = d.reply_loose_id == stock_id()
    three_rows = d[d.agency.isin(three)]
    f["three_fy2026_oppose"] = int(((three_rows.fy == 2026) & (three_rows.answer == "oppose")).sum())
    f["three_fy2026_stock"] = int(((three_rows.fy == 2026) & three_rows.stock).sum())
    f["three_fy2027_oppose"] = int(((three_rows.fy == 2027) & (three_rows.answer == "oppose")).sum())
    f["three_fy2027_cannot"] = int(((three_rows.fy == 2027) & (three_rows.answer == "cannot")).sum())
    f["three_fy2027_n"] = int((three_rows.fy == 2027).sum())
    f["three_fy2027_cannot_pct"] = pct(f["three_fy2027_cannot"], f["three_fy2027_n"])
    p27 = d[(d.fy == 2027) & (d.agency == POLICE)]
    f["police_fy2027_expl_in_fy2025"] = f"{int((p27.expl_in_fy2025 == '1').sum())} of {len(p27)}"
    for fy in (2026, 2027):
        y = d[d.fy == fy]
        f[f"fy{fy}_stock_n"] = int(y.stock.sum())
        f[f"fy{fy}_oppose_with_other_text_n"] = int(((y.answer == "oppose") & ~y.stock).sum())
    # The Health Department: FY2026 answers from the Statements, explanations kept, and OMB's responses.
    h6 = d[(d.fy == 2026) & (d.agency == DOHMH)]
    f["dohmh_fy2026_statement_rows"] = int((h6.register_format == "0").sum())
    f["dohmh_fy2026_statement_completed"] = int(((h6.register_format == "0") & (h6.answer == "completed")).sum())
    with_expl = dh[dh.prior_is_stock != "1"]
    f["dohmh_completed_prior_has_explanation"] = len(with_expl)
    f["dohmh_completed_same_expl_of_those"] = int(with_expl.same_expl.sum())
    f["dohmh_completed_same_expl_prior_cannot"] = int((with_expl.same_expl & (with_expl.prior_answer == "cannot")).sum())
    fl = dd.text_flags.str.split("|")
    for name in ("offers_discussion", "refers_elsewhere", "cites_no_funds"):
        f[f"dohmh_completed_{name}"] = int(fl.map(lambda s: name in s).sum())
    f["dohmh_completed_any_of_three"] = int(fl.map(lambda s: bool({"offers_discussion", "refers_elsewhere", "cites_no_funds"} & set(s))).sum())
    oc = dd.omb_sentences.str.split("|")
    for name, sent in (("further_investigation", "Further investigation is required."),
                       ("not_applicable", "The request does not seem to be applicable to the Responsible Agency."),
                       ("will_try", "The agency will try to accommodate this issue within existing resources.")):
        f[f"dohmh_completed_omb_{name}"] = int(oc.map(lambda ids: text_id(loose(sent)) in ids).sum())
    f["both_years_requests"] = len(both)
    f["both_years_reply_changed"] = int(both.changed.sum())
    f["both_years_reply_changed_pct"] = pct(int(both.changed.sum()), len(both))
    cmp_ = both[both.changed & (both.expl_as_prior != "")]
    f["both_years_changed_expl_compared"] = len(cmp_)
    f["both_years_changed_same_expl"] = int(cmp_.same_expl.sum())
    f["both_years_changed_same_expl_pct"] = pct(int(cmp_.same_expl.sum()), len(cmp_))
    save_facts("q3", f)
    print(flips[["short", "n2026", "n2027", "tvd_points", "biggest_rise", "rise_from", "rise_to", "biggest_fall", "fall_from", "fall_to"]]
          .head(10).to_string(index=False))
    print(f"'Does not support' changed {f['oppose_change']:+d}; Police, Fire and SCA {f['oppose_change_police_fire_sca']:+d} "
          f"({f['oppose_change_police_fire_sca_share_pct']}%). 'Completed' {f['completed_change']:+d}; DOHMH {f['completed_change_dohmh']:+d}.")
    print(f"DOHMH completed with an FY2026 answer: {len(dh)} {f['dohmh_completed_fy2026_answers']}; same explanation "
          f"{f['dohmh_completed_same_expl']} of {f['dohmh_completed_expl_compared']} compared; OMB restates 'completed' for "
          f"{f['dohmh_completed_omb_restates_completed']}")
    print(f"Requests in both years: {len(both)}; reply changed {f['both_years_reply_changed']} ({f['both_years_reply_changed_pct']}%); "
          f"of changed with explanations to compare ({len(cmp_)}), same explanation {f['both_years_changed_same_expl']} "
          f"({f['both_years_changed_same_expl_pct']}%)")


if __name__ == "__main__":
    main()
