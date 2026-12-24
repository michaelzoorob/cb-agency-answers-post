#!/usr/bin/env python3
"""The same explanation under different standard replies.

    python3 q8_inconsistent.py

An explanation is the text after the standard reply (extract.py, expl_id), compared in lowercase letters and digits
only, so case, spaces and punctuation are ignored. The bare contact sentence ("Please contact the agency directly
and promptly for more information.") does not count as an explanation. For FY2027 the script counts:
- explained answers whose explanation the same agency also gave under a different standard reply, and how many
  of those carry a reply other than the one the agency gave most often with that explanation (each group's answers
  minus its largest reply count, so ties count once);
- explanations whose replies differ only between near-synonyms ("cannot" and "does not support", or "can" and
  "completed");
- explanations an agency gave both as "supports and can accommodate" and as "supports but cannot accommodate" or
  "does not support", and the board-agency-explanation cases where one board got both;
- requests made in both years whose whole explanation is the same as the FY2026 one (extract.py, prior_expl_same),
  and how many of those got a different reply.

Writes tables/same_explanation_by_reply.csv and tables/q8_facts.json.
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import TABLES, load, loose, pct, save_facts, short, text_id  # noqa: E402

YES, NO = {"can"}, {"cannot", "oppose"}
SYNONYMS = [{"cannot", "oppose"}, {"can", "completed"}]
EXAMPLES = {"aging": ("Department for the Aging", "NYC Aging will need additional funding for this"),
            "police_try": ("Police Department", "The agency will try to accommodate this issue within existing resources"),
            "parks_capital": ("Department of Parks & Recreation", "There is capital funding for this project")}


def main():
    d = load()
    y = d[(d.fy == 2027) & (d.expl_id != "")].copy()
    g = y.groupby(["agency", "expl_id"]).answer
    y["replies"] = g.transform("nunique")
    y["has_yes"] = g.transform(lambda s: bool(YES & set(s)))
    y["has_no"] = g.transform(lambda s: bool(NO & set(s)))
    mixed = y[y.replies > 1]
    both = y[y.has_yes & y.has_no]
    rows = (mixed.groupby(["agency", "expl_id"]).answer.value_counts().unstack(fill_value=0).reset_index())
    rows.insert(1, "short", rows.agency.map(short))
    rows["answers"] = rows.drop(columns=["agency", "short", "expl_id"]).sum(axis=1)
    rows.sort_values("answers", ascending=False).to_csv(os.path.join(TABLES, "same_explanation_by_reply.csv"), index=False)
    b = y.groupby(["board", "agency", "expl_id"]).answer.agg(lambda s: bool(YES & set(s)) and bool(NO & set(s)))
    minority = lambda x: int(sum(len(s) - s.value_counts().max() for _, s in x.groupby(["agency", "expl_id"]).answer))
    sets = mixed.groupby(["agency", "expl_id"]).answer.agg(lambda s: frozenset(s))

    f = {"fy2027_explained_answers": len(y),
         "fy2027_answers_explanation_under_other_reply": len(mixed),
         "fy2027_answers_explanation_under_other_reply_pct": pct(len(mixed), len(y)),
         "fy2027_explanations_under_two_or_more_replies": int(mixed.groupby(["agency", "expl_id"]).ngroups),
         "fy2027_explanations_can_and_cannot_or_oppose": int(both.groupby(["agency", "expl_id"]).ngroups),
         "fy2027_answers_with_those_explanations": len(both),
         "fy2027_board_cases_with_both": int(b.sum()),
         "fy2027_answers_against_usual_reply": minority(mixed),
         "fy2027_answers_against_usual_reply_pct": pct(minority(mixed), len(y)),
         "fy2027_explanations_synonyms_only": int(sum(any(r <= syn for syn in SYNONYMS) for r in sets)),
         "fy2027_can_and_cannot_answers_against_usual_reply": minority(both)}
    syn = mixed.groupby(["agency", "expl_id"]).answer.transform(lambda s: any(set(s) <= x for x in SYNONYMS))
    f["fy2027_answers_against_usual_reply_in_synonym_groups"] = minority(mixed[syn])
    for name, (agency, text) in EXAMPLES.items():
        x = y[(y.agency == agency) & (y.expl_id == text_id(loose(text)))]
        f[f"example_{name}"] = {"text": text, "agency": short(agency), "answers": len(x), **x.answer.value_counts().to_dict()}
        if name == "parks_capital":
            f["example_parks_capital_by_board"] = {b: ", ".join(f"{k} {v}" for k, v in sorted(g.value_counts().items()))
                                                   for b, g in x.groupby("board").answer}
    z = d[(d.fy == 2027) & (d.expl_id != "") & (d.prior_expl_same == "1")]
    f["both_years_same_explanation"] = len(z)
    f["both_years_same_explanation_different_reply"] = int((z.answer != z.prior_answer).sum())
    f["both_years_same_explanation_different_reply_by_agency"] = z[z.answer != z.prior_answer].agency.map(short).value_counts().head(5).to_dict()
    f["both_years_prior_row_found"] = int(((d.fy == 2027) & (d.prior_fy == "2026") & (d.prior_same_agency != "")).sum())
    f["both_years_requests"] = int(((d.fy == 2027) & (d.prior_fy == "2026")).sum())
    save_facts("q8", f)
    for k, v in f.items():
        print(k, v)


if __name__ == "__main__":
    main()
