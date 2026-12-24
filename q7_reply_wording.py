#!/usr/bin/env python3
"""Same words, different replies: how the six standard replies line up with the explanations after them.

    python3 q7_reply_wording.py

Counts rest on extract.py's text flags (patterns in its FLAGS, matched against the whole answer, case ignored):
- boilerplate: "existing resources" in any phrase ("within", "with", "using"), "as they become available", or a
  referral to Transportation's webform (flags existing_resources, become_available, webform);
- hedged: boilerplate, or "will try", "seek to", "in part", "as best", "depend";
- the sentence "The agency will try to accommodate this issue within existing resources." (try_this_issue) and Fire's
  "will seek to accommodate within existing resources" (seek_within_existing), counted under each reply.

Writes tables/transportation_by_borough.csv, tables/same_words_by_reply.csv, tables/hedged_can_accommodate.csv,
tables/boilerplate_can_by_board.csv and tables/q7_facts.json.
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import BORO, KEYS, TABLES, load, pct, save_facts, short  # noqa: E402

BOILER = {"existing_resources", "become_available", "webform"}
HEDGE = BOILER | {"will_try", "seek_to", "in_part", "as_best", "depend"}
DOT, FDNY, HPD = "Department of Transportation", "Fire Department", "Housing Preservation & Development"


def has(flags, names):
    return flags.str.split("|").map(lambda f: bool(names & set(f)))


def main():
    d = load()
    d["borough"] = d.board.str.extract(r"^(BX|BK|SI|M|Q)CB", expand=False).map(BORO)
    d["boiler"] = has(d.text_flags, BOILER)
    d["hedge"] = has(d.text_flags, HEDGE)
    d["can"] = d.answer == "can"

    rows = []
    for (fy, boro), g in d[d.agency == DOT].groupby(["fy", "borough"]):
        for typ, h in [("All", g)] + list(g.groupby("type")):
            c = h[h.can]
            rows.append(dict(fy=fy, borough=boro, type=typ, requests=len(h), can=len(c), can_boilerplate=int(c.boiler.sum()),
                             can_other=int((~c.boiler).sum()), pct_can=round(100 * len(c) / len(h), 2),
                             pct_can_other=round(100 * int((~c.boiler).sum()) / len(h), 2)))
    tb = pd.DataFrame(rows).sort_values(["fy", "type", "borough"])
    tb.to_csv(os.path.join(TABLES, "transportation_by_borough.csv"), index=False)

    same = []
    for flag, who in (("try_this_issue", None), ("try_this_issue", (DOT, "Queens")), ("seek_within_existing", None)):
        x = d[(d.fy == 2027) & d.text_flags.str.split("|").map(lambda f: flag in f)]
        if who:
            x = x[(x.agency == who[0]) & (x.borough == who[1])]
        same.append(dict(sentence=flag, where="all agencies" if not who else f"{short(who[0])}, {who[1]}",
                         **{k: int((x.answer == k).sum()) for k in KEYS}))
    pd.DataFrame(same).to_csv(os.path.join(TABLES, "same_words_by_reply.csv"), index=False)

    d["dot_boiler"] = d.boiler & (d.agency == DOT)
    bb = d[d.can].groupby(["fy", "board"]).agg(can=("can", "size"), can_boilerplate=("boiler", "sum"),
                                                can_boilerplate_transportation=("dot_boiler", "sum")).reset_index()
    bb.to_csv(os.path.join(TABLES, "boilerplate_can_by_board.csv"), index=False)
    c27 = d[(d.fy == 2027) & d.can]
    hg = c27.groupby("agency").agg(can=("can", "size"), hedged=("hedge", "sum"),
                                   continue_=("text_flags", lambda f: int(f.str.split("|").map(lambda s: "continue" in s).sum())))
    hg = hg.rename(columns={"continue_": "says_continue"}).sort_values("can", ascending=False).reset_index()
    hg.insert(1, "short", hg.agency.map(short))
    hg.to_csv(os.path.join(TABLES, "hedged_can_accommodate.csv"), index=False)

    f = {}
    for fy in (2026, 2027):
        for boro in ("Queens", "Brooklyn", "Manhattan", "Bronx", "Staten Island"):
            r = tb[(tb.fy == fy) & (tb.borough == boro) & (tb.type == "All")].iloc[0]
            f[f"dot_fy{fy}_{boro}"] = (f"can {r.can} of {r.requests} ({pct(r.can, r.requests)}%); boilerplate {r.can_boilerplate}; "
                                       f"other can {r.can_other} ({pct(r.can_other, r.requests)}%)")
        for typ in ("Capital", "Expense"):
            for boro in ("Queens", "Brooklyn"):
                r = tb[(tb.fy == fy) & (tb.borough == boro) & (tb.type == typ)].iloc[0]
                f[f"dot_fy{fy}_{boro}_{typ}"] = f"can {r.can} of {r.requests} ({pct(r.can, r.requests)}%)"
    for r in same:
        f[f"{r['sentence']} ({r['where']})"] = {k: r[k] for k in KEYS if r[k]}
    qb = d[(d.agency == DOT) & (d.borough == "Queens") & d.can & d.boiler]
    for fy in (2026, 2027):
        fl = qb[qb.fy == fy].text_flags.str.split("|").map(set)
        tries = fl.map(lambda s: bool({"will_try", "seek_to"} & s))
        cont = fl.map(lambda s: "continue" in s) & ~tries
        f[f"dot_queens_fy{fy}_boilerplate_split"] = {"will try or seek to": int(tries.sum()), "will continue (no try)": int(cont.sum()),
                                                     "webform or other only": int((~tries & ~cont).sum()), "total": len(fl)}
    f["fy2027_can_n"] = len(c27)
    f["fy2027_can_hedged"] = int(c27.hedge.sum())
    f["fy2027_can_hedged_pct"] = pct(int(c27.hedge.sum()), len(c27))
    h = hg.set_index("agency")
    f["hpd_can_says_continue"] = f"{h.loc[HPD, 'says_continue']} of {h.loc[HPD, 'can']}"
    f["dot_can_hedged"] = f"{h.loc[DOT, 'hedged']} of {h.loc[DOT, 'can']}"
    save_facts("q7", f)
    for k, v in f.items():
        print(k, v)


if __name__ == "__main__":
    main()
