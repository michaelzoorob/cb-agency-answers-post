#!/usr/bin/env python3
"""Question 5. Does OMB's Executive response add anything beyond the agency's answer?

    python3 q5_omb.py

The app takes OMB's text from the Register's Executive round (NYC Open Data vn4m-mk4t) and the agency's answer
from the Statements of Community District Needs. extract.py sorts OMB's text into two forms:
- "restates": the agency's reply and explanation, as in "OMB supports the agency's position as follows: <reply>
  Explanation: <text>";
- "text": OMB's own sentences.
A sentence is stock when OMB used it for 10 or more requests that year. Each OMB response then falls in one class:
1. restates the agency's answer (same reply, same explanation ignoring case and punctuation);
2. restates the agency with a changed reply or explanation;
3. only stock sentences or the agency's text (every sentence is stock or is in the agency's answer);
4. adds wording (at least one sentence that is neither stock nor in the agency's answer);
5. blank.

For FY2027 it also lists (omb_status_and_novel.csv):
- funding statuses in OMB's own sentences (extract.py, OMB_FLAGS) that differ from the agency's reply: "funded"
  where the agency said it cannot accommodate, does not support, does not understand or can meet the need
  another way, or "not funded" where the agency said it can accommodate or the request is completed. The rule
  reads the reply only, so many of these repeat what the agency's explanation already says, such as "This
  request is partially funded." for a project the agency says is partly funded;
- two kinds that contradict the agency's whole answer: "Capital funding was provided" where the agency said
  "funding is not available", and "will accommodate part of this request" where the agency said it cannot
  accommodate;
- the responses in NOVEL. The author read all 11 FY2027 responses with a sentence that no other response uses and
  that is not in the agency's answer. NOVEL lists the 4 that tell the board something the agency's answer does
  not; the other 7 reword the agency, refer the board elsewhere, or do not fit the request.

Writes tables/omb_classes.csv, tables/omb_stock_sentences.csv, tables/omb_status_and_novel.csv and
tables/q5_facts.json.
"""
import collections
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import KEYS, LABEL, TABLES, TEXTS, load, pct, save_facts, short  # noqa: E402

STOCK = 10
NOVEL = {"303202715E": "Parks has not submitted a proposal to increase funding (Manhattan CB3, Parks Enforcement Patrol)",
         "205202701E": "Funding for part is baselined in the agency's expense budget (Brooklyn CB5, library hours)",
         "305202760E": "This program is run by the state (Manhattan CB5, case management for new immigrants)",
         "104202735E": "Capital funding was added for homeownership programs (Bronx CB4, cooperative housing)"}
NOT_YES, YES = {"cannot", "oppose", "unclear", "alternative"}, {"can", "completed"}
CLASSES = ["restates the agency's answer", "restates the agency with a changed reply or explanation",
           "only stock sentences or the agency's text", "adds wording", "blank"]


def classify(d, stock=STOCK):
    uses = collections.Counter()
    for fy, ss in zip(d.fy, d.omb_sentences):
        for s in set(filter(None, ss.split("|"))):
            uses[(fy, s)] += 1

    def one(r):
        if r.omb_form == "blank":
            return CLASSES[4]
        if r.omb_form == "restates":
            return CLASSES[0] if (r.omb_position == r.answer and r.omb_expl_same == "1") else CLASSES[1]
        ids = r.omb_sentences.split("|")
        own = [s for s, inside in zip(ids, r.omb_in_agency) if inside == "0" and uses[(r.fy, s)] < stock]
        return CLASSES[3] if own else CLASSES[2]
    return d.apply(one, axis=1), uses


def main():
    d = load()
    d["omb_class"], uses = classify(d)
    c = pd.crosstab(d.fy, d.omb_class).reindex(columns=CLASSES, fill_value=0)
    out = c.T.rename_axis("omb_class").reset_index()
    for fy in (2026, 2027):
        out[f"pct_{fy}"] = (100 * out[fy] / out[fy].sum()).round(2)
    out.to_csv(os.path.join(TABLES, "omb_classes.csv"), index=False)

    text = pd.read_csv(TEXTS, dtype=str).set_index("id").text
    y = d[d.fy == 2027]
    rows = []
    for (fy, s), n in sorted(uses.items(), key=lambda kv: (-kv[1], text.get(kv[0][1], ""), kv[0][1])):
        if fy != 2027 or n < STOCK:
            continue
        has = y[y.omb_sentences.str.split("|").map(lambda ids: s in ids)]
        mix = has.answer.value_counts()
        rows.append(dict(requests=n, text=text.get(s, ""), **{f"agency_{k}": int(mix.get(k, 0)) for k in KEYS}))
    st = pd.DataFrame(rows)
    st.to_csv(os.path.join(TABLES, "omb_stock_sentences.csv"), index=False)

    f = {}
    for fy in (2026, 2027):
        x = d[d.fy == fy]
        f[f"fy{fy}_requests"] = len(x)
        for i, k in enumerate(CLASSES):
            f[f"fy{fy}_class{i + 1}_n"] = int((x.omb_class == k).sum())
            f[f"fy{fy}_class{i + 1}_pct"] = pct(int((x.omb_class == k).sum()), len(x))
        r = x[x.omb_form == "restates"]
        f[f"fy{fy}_restates_n"] = len(r)
        f[f"fy{fy}_restates_same_reply_n"] = int((r.omb_position == r.answer).sum())
        f[f"fy{fy}_restates_same_expl_n"] = int((r.omb_expl_same == "1").sum())
        f[f"fy{fy}_stock_sentences"] = sum(1 for (y_, s), n in uses.items() if y_ == fy and n >= STOCK)
        f[f"fy{fy}_text_form_n"] = int((x.omb_form == "text").sum())
    f["fy2027_classes_1_and_3_pct"] = round(f["fy2027_class1_pct"] + f["fy2027_class3_pct"], 1)
    # Funding statuses that differ from the agency's reply, contradictions, and responses that say something new.
    flags = y.omb_flags.str.split("|").map(set)
    tflags = y.text_flags.str.split("|").map(set)
    text_form = y.omb_form == "text"
    funded_differs = text_form & flags.map(lambda s: "funded" in s) & y.answer.isin(NOT_YES)
    not_funded_differs = text_form & flags.map(lambda s: "not_funded" in s) & y.answer.isin(YES)
    novel = y.tracking_code.isin(NOVEL)
    unique, _ = classify(y, stock=2)
    assert set(y.loc[novel, "tracking_code"]) == set(NOVEL) and (unique[novel] == CLASSES[3]).all()
    provided = text_form & flags.map(lambda s: "capital_provided" in s) & (y.answer == "cannot") & tflags.map(
        lambda s: "funding_not_available" in s)
    part = text_form & flags.map(lambda s: "accommodate_part" in s) & (y.answer == "cannot")
    listed = funded_differs | not_funded_differs | novel
    up = y[listed].assign(status=lambda x: x.apply(lambda r: "novel" if r.tracking_code in NOVEL else
                                                     ("funded" if "funded" in r.omb_flags.split("|") else "not funded"), axis=1),
                          contradicts=(provided | part)[listed].astype(int))
    up[["fy", "board", "agency", "type", "tracking_code", "answer", "status", "contradicts"]].sort_values(
        ["status", "agency", "board"]).to_csv(os.path.join(TABLES, "omb_status_and_novel.csv"), index=False)
    f["fy2027_omb_capital_provided_vs_not_available_n"] = int(provided.sum())
    f["fy2027_omb_capital_provided_vs_not_available_agencies"] = y[provided].agency.map(short).value_counts().to_dict()
    f["fy2027_omb_accommodate_part_vs_cannot_n"] = int(part.sum())
    f["fy2027_omb_accommodate_part_vs_cannot_agencies"] = y[part].agency.map(short).value_counts().to_dict()
    f["fy2027_omb_funded_differs_n"] = int(funded_differs.sum())
    f["fy2027_omb_not_funded_differs_n"] = int(not_funded_differs.sum())
    f["fy2027_omb_status_differs_n"] = int((funded_differs | not_funded_differs).sum())
    f["fy2027_omb_novel_n"] = int(novel.sum())
    f["fy2027_omb_unique_sentence_n"] = int((unique == CLASSES[3]).sum())
    f["fy2027_omb_funded_differs_by_agency"] = y[funded_differs].agency.map(short).value_counts().head(4).to_dict()
    f["fy2027_omb_as_follows_empty_n"] = int(flags.map(lambda s: "as_follows_empty" in s).sum())
    n27 = {s: n for (fy, s), n in uses.items() if fy == 2027}
    top = [n for n in n27.values() if n >= STOCK]
    f["fy2027_omb_distinct_sentences"] = len(n27)
    f["fy2027_omb_stock_sentences_share_of_uses_pct"] = pct(sum(top), sum(n27.values()))
    # Sensitivity: how many responses add wording when "stock" means fewer uses.
    for th in (2, 5, 20, 50):
        c, _ = classify(d[d.fy == 2027], stock=th)
        f[f"fy2027_adds_wording_if_stock_is_{th}plus_n"] = int((c == CLASSES[3]).sum())
        f[f"fy2027_adds_wording_if_stock_is_{th}plus_pct"] = pct(int((c == CLASSES[3]).sum()), int((d.fy == 2027).sum()))
    x = d[(d.fy == 2027) & (d.omb_class == CLASSES[2])]
    f["fy2027_class3_with_agency_text_only"] = int(sum(
        any(i == "1" and uses[(2027, s)] < STOCK for s, i in zip(r.omb_sentences.split("|"), r.omb_in_agency))
        for r in x.itertuples()))
    f["fy2027_top_stock_sentences"] = [f"{r.requests}: {r.text}" for r in st.head(8).itertuples()]
    save_facts("q5", f)
    print(out.to_string(index=False))
    print(f"FY2027 restates: {f['fy2027_restates_n']}, same reply {f['fy2027_restates_same_reply_n']}, "
          f"same explanation {f['fy2027_restates_same_expl_n']}; {f['fy2027_stock_sentences']} stock sentences")
    print(st.head(15).to_string(index=False, max_colwidth=80))


if __name__ == "__main__":
    main()
