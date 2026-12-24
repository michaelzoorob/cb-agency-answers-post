#!/usr/bin/env python3
"""Question 2. Copy-paste answers: answers whose full text is shared word for word with 10 or more other
requests in the same year, by agency, and the most reused replies.

    python3 q2_copy_paste.py

"Word for word" means the whole answer, standard reply included, is the same text after runs of whitespace are
collapsed (extract.py, reply_id). A looser match that also ignores case and punctuation (reply_loose_id) is
reported alongside. FY2026's Bronx and Manhattan CB7 answers came from the Register in another layout and are
rewritten in the Statements' layout first (extract.py), so FY2026 counts are less exact than FY2027's.

Writes tables/copy_paste_by_agency.csv, tables/top_reused_replies.csv, tables/stock_reply_by_agency.csv and
tables/q2_facts.json.
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DATA, TABLES, TEXTS, load, pct, save_facts, short, stock_id  # noqa: E402

SHARED = 11     # a text used for 11 or more requests is shared with 10 or more other requests
TOP = 10        # the most reused replies: the top 10 and any tied with the 10th


def main():
    every = load()
    d = every[every.reply_id != ""].copy()  # blank answers have no text to share
    for col, out in (("reply_id", "uses"), ("reply_loose_id", "uses_loose")):
        d[out] = d.groupby(["fy", col])[col].transform("size")
    d["shared"] = d.uses >= SHARED
    d["shared_loose"] = d.uses_loose >= SHARED
    d["shared_any"] = d.uses >= 2
    text = pd.read_csv(TEXTS, dtype=str).set_index("id").text

    g = d.groupby(["fy", "agency"])
    by = pd.DataFrame({"answers": g.size(), "shared_10plus": g.shared.sum(), "shared_10plus_loose": g.shared_loose.sum(),
                       "shared_with_any": g.shared_any.sum(), "distinct_texts": g.reply_id.nunique()}).reset_index()
    for c in ("shared_10plus", "shared_10plus_loose", "shared_with_any"):
        by[f"pct_{c}"] = (100 * by[c] / by.answers).round(2)
    by.insert(2, "short", by.agency.map(short))
    by = by.sort_values(["fy", "answers"], ascending=[True, False])
    by.to_csv(os.path.join(TABLES, "copy_paste_by_agency.csv"), index=False)
    split = d[d.shared].groupby(["fy", "agency", "answer"]).size().rename("shared_10plus").reset_index()
    split.insert(2, "short", split.agency.map(short))
    split.to_csv(os.path.join(TABLES, "copy_paste_by_agency_reply.csv"), index=False)

    # The most reused FY2027 replies.
    t = d[d.fy == 2027]
    rows = []
    vc = t.reply_id.value_counts()
    vc = vc[vc >= vc.iloc[TOP - 1]]          # every reply tied with the 10th
    for rid, n in vc.items():
        u = t[t.reply_id == rid]
        ag = u.agency.map(short).value_counts()
        ag = ag.sort_index().sort_values(ascending=False, kind="stable")      # ties in alphabetical order
        rows.append(dict(rank=len(rows) + 1, requests=int(n), boards=int(u.board.nunique()),
                         agencies="; ".join(f"{a} {c}" for a, c in ag.items()), reply_id=rid, text=text[rid]))
    top = pd.DataFrame(rows).sort_values(["requests", "text"], ascending=[False, True]).reset_index(drop=True)
    top["rank"] = top.requests.rank(method="min", ascending=False).astype(int)
    top.to_csv(os.path.join(TABLES, "top_reused_replies.csv"), index=False)

    # The stock reply, "Agency does not support and cannot accommodate. Please contact the agency directly
    # and promptly for more information.", matched on its loose id (FY2027 prints it in capitals).
    stock_loose = stock_id()
    assert t.loc[t.reply_id == top.reply_id[0], "reply_loose_id"].iloc[0] == stock_loose
    every["stock"] = every.reply_loose_id == stock_loose
    d["stock"] = d.reply_loose_id == stock_loose
    s = every.groupby(["fy", "agency"]).agg(requests=("stock", "size"), stock=("stock", "sum")).reset_index()
    s = s.pivot(index="agency", columns="fy", values=["requests", "stock"]).fillna(0).astype(int)
    s.columns = [f"{a}_{fy}" for a, fy in s.columns]
    s = s.reset_index().assign(short=lambda x: x.agency.map(short)).sort_values("stock_2027", ascending=False)
    s.to_csv(os.path.join(TABLES, "stock_reply_by_agency.csv"), index=False)

    facts = {}
    for fy in (2026, 2027):
        y = d[d.fy == fy]
        n = len(y)
        facts[f"fy{fy}_answers"] = n
        facts[f"fy{fy}_shared_10plus_n"] = int(y.shared.sum())
        facts[f"fy{fy}_shared_10plus_pct"] = pct(int(y.shared.sum()), n)
        facts[f"fy{fy}_shared_10plus_texts"] = int(y.loc[y.shared, "reply_id"].nunique())
        facts[f"fy{fy}_shared_10plus_loose_pct"] = pct(int(y.shared_loose.sum()), n)
        facts[f"fy{fy}_shared_with_any_pct"] = pct(int(y.shared_any.sum()), n)
        facts[f"fy{fy}_distinct_texts"] = int(y.reply_id.nunique())
        facts[f"fy{fy}_stock_reply_n"] = int(y.stock.sum())
        facts[f"fy{fy}_requests"] = int((every.fy == fy).sum())
        facts[f"fy{fy}_stock_reply_pct_of_requests"] = pct(int(y.stock.sum()), facts[f"fy{fy}_requests"])
        facts[f"fy{fy}_stock_reply_pct_of_does_not_support"] = pct(int(y.stock.sum()), int((y.answer == "oppose").sum()))
        facts[f"fy{fy}_does_not_support_n"] = int((y.answer == "oppose").sum())
        if fy == 2026:      # the same share for the boards whose FY2026 answers come from the Statements
            reg = {x for x in every.board.unique() if x.startswith("BX")} | {"MCB7"}    # the Bronx boards and Manhattan CB7
            assert set(every.loc[(every.fy == fy) & (every.register_format.astype(str) == "1"), "board"]) <= reg
            st = int(((every.fy == fy) & ~every.board.isin(reg)).sum())
            ys = int(y.loc[~y.board.isin(reg), "stock"].sum())
            facts["fy2026_stock_reply_statements_only"] = f"{ys} of {st}"
            facts["fy2026_stock_reply_statements_only_pct"] = pct(ys, st)
    facts["fy2027_stock_reply_word_for_word_n"] = int(top.requests[0])
    for fy in (2026, 2027):
        y = d[d.fy == fy]
        facts[f"fy{fy}_shared_21plus_pct"] = pct(int((y.uses >= 21).sum()), len(y))
    # The contact sentence over the years (extract.py, data/contact_line_by_year.csv).
    cl = pd.read_csv(os.path.join(DATA, "contact_line_by_year.csv"))
    by_year = cl.groupby("fy")[["contains_contact", "contact_only"]].sum()
    facts["contact_sentence_by_year"] = {int(fy): f"{r.contains_contact} answers contain it, {r.contact_only} consist of it alone"
                                         for fy, r in by_year.iterrows()}
    alone = cl[(cl.fy == 2025) & (cl.contact_only > 0)].sort_values("contact_only", ascending=False)
    facts["fy2025_contact_only_by_agency"] = {short(r.agency): f"{r.contact_only} of {r.requests}" for r in alone.head(4).itertuples()}
    comp = every[(every.fy == 2026) & (every.answer == "completed") & every.text_flags.str.contains("contact")]
    facts["fy2026_completed_with_contact_n"] = len(comp)
    facts["fy2026_completed_with_contact_by_agency"] = comp.agency.map(short).value_counts().head(4).to_dict()
    dy = every[(every.fy == 2026) & (every.agency == "Youth & Community Development") & (every.answer == "completed")]
    facts["fy2026_dycd_completed"] = f"{int(dy.text_flags.str.contains('contact').sum())} of {len(dy)} carry the contact sentence"
    five = ["Police Department", "Fire Department", "School Construction Authority", "Department of Education", "MTA / NYC Transit"]
    for a in five:
        y = every[(every.fy == 2026) & (every.agency == a)]
        answered = y[y.answer.isin(["can", "cannot", "completed", "alternative", "unclear", "oppose"])]
        facts[f"fy2026_stock_of_answered_{short(a)}"] = f"{int(answered.stock.sum())} of {len(answered)} answered ({len(y)} requests)"
    facts["fy2027_stock_reply_text"] = top.text[0]
    facts["fy2027_stock_reply_boards"] = int(top.boards[0])
    for a in ("Department of Environmental Protection", "MTA / NYC Transit", "Department of Education", "Police Department",
              "Fire Department", "School Construction Authority", "Department of Transportation", "Department of Parks & Recreation"):
        r = s.set_index("agency").loc[a]
        facts[f"stock_{short(a)}"] = f"FY2026 {r.stock_2026} of {r.requests_2026}; FY2027 {r.stock_2027} of {r.requests_2027} requests"
    facts["top_reused"] = [f"{r.requests} ({r.boards} boards; {r.agencies}): {r.text}" for r in top.itertuples()]
    a27 = by[(by.fy == 2027) & (by.answers >= 70)].sort_values("pct_shared_10plus", ascending=False)
    facts["fy2027_agencies_70plus_by_shared_pct"] = [f"{r.short}: {r.shared_10plus} of {r.answers} ({pct(r.shared_10plus, r.answers)}%)"
                                                     for r in a27.itertuples()]
    save_facts("q2", facts)
    print(f"FY2027: {facts['fy2027_shared_10plus_n']} of {facts['fy2027_answers']} answers ({facts['fy2027_shared_10plus_pct']}%) "
          f"share their full text with 10+ other requests ({facts['fy2027_shared_10plus_texts']} texts); "
          f"loose {facts['fy2027_shared_10plus_loose_pct']}%. FY2026: {facts['fy2026_shared_10plus_pct']}%.")
    print(f"Stock reply: FY2026 {facts['fy2026_stock_reply_n']} ({facts['fy2026_stock_reply_pct_of_requests']}% of requests), "
          f"FY2027 {facts['fy2027_stock_reply_n']} ({facts['fy2027_stock_reply_pct_of_requests']}%)")
    for line in facts["fy2027_agencies_70plus_by_shared_pct"]:
        print("  ", line)
    for line in facts["top_reused"]:
        print("  ", line[:170])


if __name__ == "__main__":
    main()
