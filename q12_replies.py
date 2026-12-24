#!/usr/bin/env python3
"""Question 12 (descriptive). What the standard replies tell a board, and what they leave out.

    python3 q12_replies.py

The numbers in the post that the other scripts do not already hold:
- the Department of Environmental Protection's requests, what the FY2027 ones ask about (extract.py, request_flags), and
  which boards received DEP's explained answers in each year;
- explained and unexplained answers by year and agency. An explained answer has text after its standard reply beyond
  the contact sentence (expl_id). An unexplained answer is "Agency does not support and cannot accommodate." with
  nothing after it but the contact sentence, if that; the stock answer (common.STOCK_TEXT) is the unexplained answer
  with the contact sentence. Shares are of answered requests, those whose answer opens with one of the six standard
  replies; FY2026's 12 blank answers and its three "Pending Agency Response." are left out;
- the Police Department, Fire Department and School Construction Authority, which gave only the unexplained answer in
  FY2026;
- the wording of some answers (extract.py, text_flags): HPD's "continue" (the flag matches words that begin with
  "continue") and its sentence on senior housing, the Police Department's staffing sentence, Youth & Community
  Development's sentence on its afterschool expansion, and the "already completed" answers of Youth & Community
  Development, Human Resources and the Health Department;
- explanations that came with opposite replies in FY2027: "can accommodate" against either reply that says "cannot
  accommodate" ("supports but cannot accommodate" or "does not support and cannot accommodate"), from the same agency.
  Explanations match as in q8_inconsistent.py: the whole explanation, in lowercase letters and digits only;
- the Health Department's "already completed" answers whose explanation repeats, word for word (case and punctuation
  aside), the board's FY2026 explanation for the same request (extract.py, prior_expl_same);
- stock sentences by borough: for each agency with 75 or more FY2027 requests, the sentences of five or more words in
  its FY2027 explanations (extract.py, expl_sentences: names, places and numbers masked, and sentences match only when
  their masked words are the same, unlike the near matches of expl_tailored) that it used in answers to three or more boards, and how many of them appear in only one borough. The chance benchmark shuffles the boroughs of
  the boards that sent the agency requests (N_SHUFFLES times, fixed seed) and counts again. The same count without
  masking (expl_sentences_exact) is kept for comparison;
- Parks' sentences on capital funding by borough, answers that refer the board to a borough office or a borough
  commissioner's office (extract.py, text_flags), Brooklyn CB5's share against its expected share, and the share of the
  variation in "can accommodate" that the agency and the board explain (q6_boards.py);
- answers in both years, the agencies that gave the stock answer in FY2027, the three agencies whose
  FY2027 answers all say "cannot accommodate" (DEP, the MTA and OMB), OMB's one answer, "can accommodate" by borough
  (expected shares from q6_boards.py, weighted by requests), Staten Island's three "can accommodate" answers, how the
  borough tests of q10_boroughs.py shuffle, and DEP's borough test redone on its explained answers (its specific,
  tailored answers all went to one board), adjusted among the 23 tests as q10 does for Transportation without its
  boilerplate.

Writes tables/reply_mix_fy2027.csv (figure 1 of figures_phone.py), tables/explanations_by_agency.csv (figure 2),
tables/borough_panels_fy2027.csv (figure 3), tables/stock_sentences_by_borough.csv and tables/q12_facts.json.
"""
import collections
import json
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import BORO, KEYS, TABLES, TEXTS, board_name, collapse, load, loose, pct, save_facts, short, stock_id, text_id  # noqa: E402

DEP, DOE, MTA = "Department of Environmental Protection", "Department of Education", "MTA / NYC Transit"
POLICE, FIRE, SCA = "Police Department", "Fire Department", "School Construction Authority"
HPD, DOT, DOHMH = "Housing Preservation & Development", "Department of Transportation", "Dept. of Health & Mental Hygiene"
DYCD, HRA, PARKS = "Youth & Community Development", "Human Resources Administration", "Department of Parks & Recreation"
MIN_REQUESTS = 30       # agencies with this many FY2027 requests are the post's agencies
EXPLAINED_SHARE = 90    # the post counts the agencies that explained at least this share of their answers
YES, NO = {"can"}, {"cannot", "oppose"}
BOILER = {"existing_resources", "become_available", "webform"}      # as in q7_reply_wording.py and q10_boroughs.py
PENDING = text_id(collapse("Pending Agency Response."))
TRY = "The agency will try to accommodate this issue within existing resources."
SENIOR = "HPD will continue to fund the construction of senior housing from the development pipeline to maximize available resources."
COMPASS = "DYCD has begun a three-year, 20,000 seat expansion of the COMPASS afterschool program."
REPLY = {"can": "can accommodate", "cannot": "supports but cannot accommodate", "completed": "already completed",
         "alternative": "can meet the need another way", "unclear": "does not understand", "oppose": "does not support"}
BOROUGHS = ["Manhattan", "Bronx", "Brooklyn", "Queens", "Staten Island"]
STOCK_AGENCY_MIN, STOCK_BOARDS, N_SHUFFLES, SEED = 75, 3, 10000, 20270217
NO_CAPITAL = "There is no capital funding allocated for this project."
FUNDING_NEEDED = "Funding is needed for this project."


def masked_id(sentence):
    """The id extract.py gives a sentence in expl_sentences (its masked words, joined by spaces)."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from extract import masked  # noqa: E402
    return text_id(" ".join(masked(sentence)))


def stock_by_borough(g, col, rng):
    """Sentences an agency used in answers to STOCK_BOARDS or more boards, how many appear in only one borough, and
    the same count with the boards' boroughs shuffled (mean, and share of shuffles at least as high)."""
    boards = sorted(g.board.unique())
    pos = {b: i for i, b in enumerate(boards)}
    lab = g.drop_duplicates("board").set_index("board").borough.reindex(boards).to_numpy()
    sets = collections.defaultdict(set)
    for b, ids in zip(g.board, g[col]):
        for s in ids.split("|") if ids else []:
            sets[s].add(b)
    stock = [np.array([pos[b] for b in bs]) for bs in sets.values() if len(bs) >= STOCK_BOARDS]
    obs = sum(len(set(lab[ix])) == 1 for ix in stock)
    codes = pd.factorize(lab)[0]
    perm = rng.permuted(np.tile(codes, (N_SHUFFLES, 1)), axis=1)
    sims = sum((perm[:, ix].min(axis=1) == perm[:, ix].max(axis=1)).astype(int) for ix in stock) if stock else np.zeros(N_SHUFFLES)
    return len(stock), int(obs), round(float(np.mean(sims)), 1), round(float(np.mean(sims >= obs)), 4)


def has(flags, name):
    return flags.str.split("|").map(lambda f: name in f)


def replies(s):
    """The replies of a set of answers, in the order of the six, e.g. "can accommodate 18, does not support 1"."""
    v = s.value_counts()
    return ", ".join(f"{REPLY[k]} {int(v[k])}" for k in KEYS if k in v)


def boards(s):
    return ", ".join(f"{board_name(b)} {n}" for b, n in s.value_counts().sort_index().items())


def main():
    d = load()
    d["borough"] = d.board.str.extract(r"^(BX|BK|SI|M|Q)CB")[0].map(BORO)
    a = d[d.answer.isin(KEYS)].copy()                       # answered requests
    a["explained"] = a.expl_id != ""
    a["unexplained"] = (a.answer == "oppose") & ~a.explained
    a["stock"] = a.reply_loose_id == stock_id()
    assert not (a.stock & ~a.unexplained).any()
    y7 = d[d.fy == 2027]
    assert len(a[a.fy == 2027]) == len(y7), "every FY2027 request has an answer"
    big = y7.agency.value_counts()
    big = big[big >= MIN_REQUESTS].index
    f = {"fy2027_requests": len(y7)}

    # The Department of Environmental Protection.
    for fy in (2027, 2026):
        dep = a[(a.fy == fy) & (a.agency == DEP)]
        ex = dep[dep.explained]
        assert ex.board.str.startswith("SI").all() and not (dep.stock & dep.explained).any()
        f[f"fy{fy}_dep"] = {"requests": len(dep), "stock": int(dep.stock.sum()),
                            "explained": f"{len(ex)}, all to Staten Island ({boards(ex.board)}); {replies(ex.answer)}"}
        si3 = dep[dep.board == "SICB3"]
        f[f"fy{fy}_dep"]["staten_island_cb3"] = f"{len(si3)} requests, {int(si3.stock.sum())} with the stock answer"
    dep = y7[y7.agency == DEP]
    topic = has(dep.request_flags, "sewer_basin_flood")
    wider = topic | has(dep.request_flags, "drainage_stormwater")
    f["fy2027_dep"]["request_topics"] = (f"{int(topic.sum())} of {len(dep)} mention sewers (or combined sewer overflows), catch basins or "
                                         f"flooding ({pct(int(topic.sum()), len(dep))}%); {int(wider.sum())} also counting drainage, "
                                         "stormwater, the Bluebelt or green infrastructure")

    # Agencies that did not reply "can accommodate" to any FY2027 request: all of them, and those with 30 or more requests.
    zero = y7.groupby("agency").answer.agg(lambda s: not (s == "can").any())
    zero = y7[y7.agency.isin(zero[zero].index)].agency.value_counts()
    f["fy2027_agencies_without_can"] = (f"{len(zero)} agencies with {int(zero.sum())} requests in all; {int(zero.index.isin(big).sum())} of the "
                                        f"{len(big)} with {MIN_REQUESTS} or more requests ({int(zero[zero.index.isin(big)].sum())} requests); "
                                        "the others: " + ", ".join(f"{short(ag)} {n}" for ag, n in zero[~zero.index.isin(big)].items()))

    # Unexplained answers.
    for fy in (2026, 2027):
        g, n_all = a[a.fy == fy], int((d.fy == fy).sum())
        u, s = int(g.unexplained.sum()), int(g.stock.sum())
        f[f"fy{fy}_unexplained"] = (f"{u} of {len(g)} answered requests ({pct(u, len(g))}%), {pct(u, n_all)}% of all {n_all} requests; "
                                    f"{s} are the stock answer" + ("" if u == s else f" and {u - s} the reply alone, without the contact sentence"))
    g = a[a.fy == 2026]
    st, rg = g[g.register_format != "1"], g[g.register_format == "1"]
    f["fy2026_unexplained_by_source"] = (f"{pct(int(st.unexplained.sum()), len(st))}% of the {len(st)} answers from the Statements; "
                                         f"{pct(int(rg.unexplained.sum()), len(rg))}% of the {len(rg)} from the Register")
    g = a[(a.fy == 2027) & a.agency.isin([DEP, DOE, MTA])]
    u7 = int(a[a.fy == 2027].unexplained.sum())
    f["fy2027_unexplained_dep_education_mta"] = (f"{int(g.unexplained.sum())} of their {len(g)} requests ({int(g.stock.sum())} the stock answer); "
                                                 f"{int(g.unexplained.sum())} of the {u7} unexplained answers ({pct(int(g.unexplained.sum()), u7)}%)")

    # Explained answers by agency (figure 2), and the agencies that explained most of theirs.
    rows = []
    for ag in big:
        r = dict(agency=ag, short=short(ag))
        for fy in (2026, 2027):
            x = a[(a.fy == fy) & (a.agency == ag)]
            r.update({f"fy{fy}_answered": len(x), f"fy{fy}_explained": int(x.explained.sum()),
                      f"fy{fy}_pct_explained": pct(int(x.explained.sum()), len(x)),
                      f"fy{fy}_unexplained": int(x.unexplained.sum()), f"fy{fy}_stock": int(x.stock.sum())})
        r["change_pct_explained"] = round(r["fy2027_pct_explained"] - r["fy2026_pct_explained"], 1)
        rows.append(r)
    t = pd.DataFrame(rows).sort_values(["fy2027_pct_explained", "fy2026_pct_explained"], ascending=[False, True])
    t.to_csv(os.path.join(TABLES, "explanations_by_agency.csv"), index=False)
    for fy in (2027, 2026):
        hi, lo = t[t[f"fy{fy}_pct_explained"] >= EXPLAINED_SHARE], t[t[f"fy{fy}_pct_explained"] < EXPLAINED_SHARE]
        f[f"fy{fy}_agencies_explaining_90_pct_or_more"] = (
            f"{len(hi)} of the {len(t)} agencies with {MIN_REQUESTS} or more FY2027 requests explained {EXPLAINED_SHARE}% or more of their "
            f"answered requests" + (f"; the others: " + ", ".join(f"{r.short} {r[f'fy{fy}_pct_explained']}%" for _, r in
                                                                     lo.sort_values(f"fy{fy}_pct_explained", ascending=False).iterrows())
                                     if fy == 2027 else ""))
    top = t.sort_values("change_pct_explained", ascending=False).head(4)
    f["fy2026_fy2027_explained_largest_changes"] = "; ".join(f"{r.short} {r.fy2026_pct_explained}% to {r.fy2027_pct_explained}%"
                                                             for r in top.itertuples())

    # The reply mix of FY2027 requests (figure 1), for each agency and for all agencies together.
    rows = []
    for name, x in [("All agencies", a[a.fy == 2027])] + [(ag, a[(a.fy == 2027) & (a.agency == ag)]) for ag in big]:
        r = dict(agency=name, short=short(name), requests=len(x), can=int((x.answer == "can").sum()))
        r.update({f"pct_{k}": pct(int((x.answer == k).sum()), len(x)) for k in KEYS})
        r["pct_oppose_explained"] = pct(int(((x.answer == "oppose") & x.explained).sum()), len(x))
        r["pct_oppose_unexplained"] = pct(int(x.unexplained.sum()), len(x))
        rows.append(r)
    pd.DataFrame(rows).to_csv(os.path.join(TABLES, "reply_mix_fy2027.csv"), index=False)

    # Police, Fire and the School Construction Authority.
    parts = []
    for ag in (POLICE, FIRE, SCA):
        x = d[(d.fy == 2026) & (d.agency == ag)]
        ans = a[(a.fy == 2026) & (a.agency == ag)]
        assert ans.unexplained.all(), ag
        left = [f"{int(n)} {w}" for n, w in (((x.reply_id == PENDING).sum(), "pending"), ((x.answer == "none").sum(), "blank")) if n]
        assert len(x) - len(ans) == sum(int(v.split()[0]) for v in left)
        parts.append(f"{short(ag)} {len(ans)} of {len(ans)} answered" + (f" ({len(x)} requests; {', '.join(left)})" if left else ""))
    f["fy2026_police_fire_sca_unexplained"] = "; ".join(parts)
    x = y7[y7.agency.isin([POLICE, FIRE, SCA])]
    for ag in (POLICE, FIRE, SCA):
        assert x[x.agency == ag].answer.value_counts().idxmax() == "cannot", ag
    f["fy2027_police_fire_sca_cannot"] = (f"{int((x.answer == 'cannot').sum())} of {len(x)} requests ({pct(int((x.answer == 'cannot').sum()), len(x))}%) "
                                          "received 'supports but cannot accommodate', the most common reply at each: "
                                          + "; ".join(f"{short(ag)} {int((g.answer == 'cannot').sum())} of {len(g)}" for ag, g in x.groupby("agency")))
    f["fy2027_police_fire_sca_explained"] = "; ".join(f"{short(ag)} {int((g.expl_id != '').sum())} of {len(g)} ({pct(int((g.expl_id != '').sum()), len(g))}%)"
                                                      for ag, g in x.groupby("agency"))
    p = y7[(y7.agency == POLICE) & has(y7.text_flags, "headcount")]
    f["fy2027_police_headcount"] = (f"{len(p)} answers say that the NYPD 'has a specific budgeted headcount' and is working on filling vacancies; "
                                    f"{replies(p.answer)}")

    # Wording behind some replies.
    h = y7[(y7.agency == HPD) & (y7.answer == "can")]
    f["fy2027_hpd_can_continue"] = f"{int(has(h.text_flags, 'continue').sum())} of {len(h)} 'can accommodate' answers contain the word 'continue'"
    for flag, ag, text, key in (("senior_housing", HPD, SENIOR, "fy2027_hpd_senior_housing"),
                                ("compass_expansion", DYCD, COMPASS, "fy2027_youth_afterschool_expansion")):
        x = y7[has(y7.text_flags, flag)]
        assert (x.agency == ag).all()
        only = x[x.expl_id == text_id(loose(text))]
        f[key] = (f"{len(x)} answers contain the sentence: {replies(x.answer)}; {len(only)} of them say nothing else "
                  f"({replies(only.answer)})")
    for ag, key in ((DYCD, "youth"), (HRA, "human_resources")):
        g = y7[y7.agency == ag]
        c = g[g.answer == "completed"]
        n = int(has(c.text_flags, "program_or_fund").sum())
        f[f"fy2027_{key}_completed"] = (f"{len(c)} of {len(g)} requests ({pct(len(c), len(g))}%) received 'already completed'; "
                                        f"{n} of those {len(c)} answers name a program or funding ({pct(n, len(c))}%)")
    e = y7[y7.expl_id != ""]
    x = e[(e.agency == DOT) & (e.expl_id == text_id(loose(TRY)))]
    boro = x.borough
    f["fy2027_transportation_try"] = {
        "answers": len(x),
        "replies": f"{replies(x.answer)} ({int(x.answer.isin(NO).sum())} say 'cannot accommodate')",
        "boroughs": ", ".join(f"{b} {n} of {len(x)}" for b, n in boro.value_counts().items()),
        **{b.lower(): f"{replies(g)} ({len(g)} answer{'s' if len(g) > 1 else ''})" for b, g in x.groupby("board").answer},
    }
    grp = e.groupby(["agency", "expl_id"]).answer
    both = e[grp.transform(lambda s: bool(YES & set(s))) & grp.transform(lambda s: bool(NO & set(s)))]
    opp = both[both.answer.isin(YES | NO)]
    f["fy2027_opposite_reply_answers"] = (f"{len(opp)} answers whose reply is 'can accommodate' or says 'cannot accommodate' carry an explanation the same "
                                          f"agency also gave with the opposite reply ({len(both)} counting {len(both) - len(opp)} other reply with those "
                                          f"explanations); {both.groupby(['agency', 'expl_id']).ngroups} explanations")

    # The Health Department's "already completed" answers.
    h = y7[y7.agency == DOHMH]
    c = h[h.answer == "completed"]
    f["fy2027_health_completed"] = f"{len(c)} of {len(h)} requests ({pct(len(c), len(h))}%)"
    f["fy2027_health_completed_no_resources"] = (f"{int(has(c.text_flags, 'no_resources').sum())} of the {len(c)} also say there are no available "
                                                 f"resources; {int(has(c.text_flags, 'cites_no_funds').sum())} counting 'if resources allow' and "
                                                 "'funding would be helpful'")
    h6 = d[(d.fy == 2026) & (d.agency == DOHMH)]
    s6 = h6[(h6.register_format != "1") & h6.answer.isin(KEYS)]
    f["fy2026_health_completed"] = (f"{int((h6.answer == 'completed').sum())} of {len(h6)} requests; {int((s6.answer == 'completed').sum())} of the "
                                    f"{len(s6)} answers from the Statements")
    same = c[(c.prior_expl_same == "1") & (c.prior_answer == "cannot")]
    opens = c[(c.expl_as_prior == "1") & (c.prior_answer == "cannot")]
    f["fy2027_health_completed_same_explanation_fy2026_cannot"] = (
        f"{len(same)} of the {len(c)} repeat word for word the board's FY2026 explanation for the same request, which came with "
        f"'supports but cannot accommodate'; {len(opens)} open with the same words as that FY2026 explanation")
    bk = y7[y7.tracking_code == "205202706E"].iloc[0]
    assert (bk.board, bk.agency, bk.answer, bk.prior_fy, bk.prior_answer) == ("BKCB5", DOHMH, "completed", "2026", "cannot")

    # Borough panels (figure 3): DEP's explained share, Parks' tailored share, Transportation's "can accommodate" share.
    rows = []
    for b in BOROUGHS:
        x = y7[y7.borough == b]
        dep, parks, dot = x[x.agency == DEP], x[x.agency == PARKS], x[x.agency == DOT]
        can = dot[dot.answer == "can"]
        boiler = can.text_flags.map(lambda s: bool(set(s.split("|")) & BOILER))
        rows.append(dict(borough=b, dep_requests=len(dep), dep_explained=int((dep.expl_id != "").sum()),
                         parks_requests=len(parks), parks_tailored=int((parks.expl_tailored == "1").sum()),
                         transportation_requests=len(dot), transportation_can=len(can), transportation_can_boilerplate=int(boiler.sum())))
    bp = pd.DataFrame(rows)
    tb = pd.read_csv(os.path.join(TABLES, "transportation_by_borough.csv"))
    tb = tb[(tb.fy == 2027) & (tb.type == "All")].set_index("borough")
    assert (bp.transportation_can_boilerplate.to_numpy() == tb.can_boilerplate.reindex(BOROUGHS).to_numpy()).all(), "differs from q10_boroughs.py"
    bp.to_csv(os.path.join(TABLES, "borough_panels_fy2027.csv"), index=False)

    # Stock sentences by borough.
    rng = np.random.default_rng(SEED)
    rows = []
    agencies = y7.agency.value_counts()
    for ag in agencies[agencies >= STOCK_AGENCY_MIN].index:
        g = y7[y7.agency == ag]
        for col, variant in (("expl_sentences", "masked"), ("expl_sentences_exact", "exact")):
            n, one, chance, p = stock_by_borough(g, col, rng)
            rows.append(dict(agency=ag, short=short(ag), variant=variant, stock_sentences=n, in_one_borough=one,
                             in_one_borough_by_chance=chance, share_of_shuffles_at_least_as_many=p))
    st = pd.DataFrame(rows)
    st.to_csv(os.path.join(TABLES, "stock_sentences_by_borough.csv"), index=False)
    for ag, key in ((DOT, "transportation"), (PARKS, "parks"), (POLICE, "police"), (HPD, "hpd")):
        r = st[(st.agency == ag)].set_index("variant")
        m_, e_ = r.loc["masked"], r.loc["exact"]
        f[f"fy2027_stock_sentences_{key}"] = (
            f"{int(m_.stock_sentences)} sentences (exact matches once names, places and numbers are masked) used at {STOCK_BOARDS} or more "
            f"boards, {int(m_.in_one_borough)} of them in only one "
            f"borough (by chance {m_.in_one_borough_by_chance}; shuffles with at least as many {m_.share_of_shuffles_at_least_as_many}); "
            f"without masking {int(e_.stock_sentences)} and {int(e_.in_one_borough)} (by chance {e_.in_one_borough_by_chance})")

    # Parks' sentences on capital funding, and borough offices.
    pk = y7[y7.agency == PARKS]
    for flag, text, key in (("no_capital_allocated", NO_CAPITAL, "fy2027_parks_no_capital_allocated"),
                            ("funding_needed_project", FUNDING_NEEDED, "fy2027_parks_funding_needed")):
        x = y7[has(y7.text_flags, flag)]
        assert (x.agency == PARKS).all()
        alone = x[x.expl_sentences.str.split("|").map(lambda s: masked_id(text) in s)]
        only = x[x.expl_id == text_id(loose(text))]
        f[key] = (f"{len(x)} answers contain it, {len(alone)} as a separate sentence, {len(only)} with nothing else; boroughs: "
                  + ", ".join(f"{b} {n}" for b, n in x.borough.value_counts().items()) + f"; {x.board.nunique()} boards; {replies(x.answer)}")
    bo = y7[has(y7.text_flags, "borough_office")]
    f["fy2027_borough_office"] = ("answers that mention a borough office, a borough commissioner's office or a borough planner: "
                                  + ", ".join(f"{short(ag)} {n}" for ag, n in bo.agency.value_counts().items())
                                  + f"; Police {int((bo.agency == POLICE).sum())}, Sanitation {int((bo.agency == 'Department of Sanitation').sum())}")
    dep2 = a[(a.agency == DEP) & a.explained]
    f["dep_explained_fy2026_fy2027"] = f"{len(dep2)} ({int((dep2.fy == 2026).sum())} in FY2026, {int((dep2.fy == 2027).sum())} in FY2027), all to {boards(dep2.board)}"

    # Boards and the share of the variation that agencies and boards explain.
    bd = pd.read_csv(os.path.join(TABLES, "boards_can_accommodate.csv"))
    r = bd[(bd.fy == 2027) & (bd.board == "BKCB5")].iloc[0]
    f["fy2027_brooklyn_cb5"] = f"{int(r.can)} of {int(r.requests)} ({r.pct_can}%; expected {r.expected_pct_can}%)"
    with open(os.path.join(TABLES, "q6_facts.json")) as fh:
        q6 = json.load(fh)
    f["fy2027_variation_explained"] = (f"agency {round(100 * q6['fy2027_r2_agency'], 1)}%, board {round(100 * q6['fy2027_r2_board'], 1)}%, and agency "
                                       f"and board together {round(100 * q6['fy2027_r2_agency_plus_board'], 1)}% of the variation in whether a request "
                                       "received 'can accommodate' (R squared, q6_boards.py); the board adds "
                                       f"{round(100 * (q6['fy2027_r2_agency_plus_board'] - q6['fy2027_r2_agency']), 1)} points to the agency")

    # The Register's FY2026 round.
    r = d[(d.fy == 2026) & (d.register_format == "1")]
    f["fy2026_register_answers"] = (f"{len(r)} requests from {r.board.nunique()} boards ("
                                    + ", ".join(sorted({board_name(b) for b in r.board}, key=lambda s: (s.split()[0], int(re.sub(r'\D', '', s)))))
                                    + f"); {replies(r.answer)}")
    g = a[(a.fy == 2026) & a.stock]
    f["fy2026_stock_by_source"] = (f"{len(g)} stock answers: {int((g.register_format != '1').sum())} from the Statements and "
                                   f"{int((g.register_format == '1').sum())} from the Register, whose layout ('<reply>; remove request "
                                   "Explanation: <text>') extract.py turns into the Statements' layout")

    # Answers in both years, the stock answer's agencies, three agencies that replied only
    # "cannot accommodate", the Office of Management and Budget's one answer, and "can accommodate" by borough.
    f["answers_fy2026_fy2027"] = (f"{len(a)} answered requests: {int((a.fy == 2026).sum())} in FY2026 and "
                                  f"{int((a.fy == 2027).sum())} in FY2027")
    s7 = a[(a.fy == 2027) & a.stock]
    ag = s7[s7.agency != "Other"].agency.value_counts()
    assert ag.index[0] == DEP
    f["fy2027_stock_agencies"] = (f"{len(s7)} stock answers: {short(DEP)} {int(ag[DEP])} and {len(ag) - 1} other agencies ("
                                  + ", ".join(f"{short(k)} {v}" for k, v in ag.iloc[1:].items())
                                  + f"), plus {int((s7.agency == 'Other').sum())} to requests whose agency is listed as Other")
    OMB = "Office of Management & Budget"
    g = a[(a.fy == 2027) & a.agency.isin([DEP, MTA, OMB])]
    assert g.answer.isin(NO).all(), "an answer from DEP, the MTA or OMB does not say 'cannot accommodate'"
    f["fy2027_dep_mta_omb"] = (f"{len(g)} requests (" + ", ".join(f"{short(k)} {int((g.agency == k).sum())}" for k in (DEP, MTA, OMB))
                               + f"), all 'cannot accommodate': {replies(g.answer)}")
    o = a[(a.fy == 2027) & (a.agency == OMB)]
    assert o.reply_id.nunique() == 1, "OMB gave more than one answer"
    texts = pd.read_csv(TEXTS, dtype=str, keep_default_na=False).set_index("id").text.reindex(o.reply_id)
    cannabis = o[o.tracking_code == "304202754E"]
    assert len(cannabis) == 1 and cannabis.board.iloc[0] == "MCB4"
    f["fy2027_omb_same_answer"] = (f"{len(o)} of {len(o)} requests, from {o.board.nunique()} boards, got the same answer: '{texts.iloc[0]}' "
                                   "(Manhattan CB4's request for cannabis enforcement funding, 304202754E, among them)")
    bd["borough"] = bd.board.str.extract(r"^(BX|BK|SI|M|Q)CB")[0].map(BORO)
    for fy in (2027, 2026):
        g = a[a.fy == fy].groupby("borough").answer.agg(n="size", can=lambda s: int((s == "can").sum()))
        g = g.assign(p=100 * g.can / g.n).sort_values("p")
        b = bd[bd.fy == fy].assign(e=lambda x: x.expected_pct_can * x.requests).groupby("borough")[["e", "requests"]].sum()
        f[f"fy{fy}_boroughs_can"] = ("; ".join(f"{k} {int(r.can)} of {int(r.n)} ({pct(int(r.can), int(r.n))}%"
                                               + (f"; expected {round(b.e[k] / b.requests[k], 2)}%)" if fy == 2027 else ")")
                                               for k, r in g.iterrows())
                                     + f"; lowest: {g.index[0]}")
    si = a[(a.fy == 2027) & (a.borough == "Staten Island") & (a.answer == "can")]
    assert set(si.board) == {"SICB1"} and has(si.text_flags, "in_part").sum() == 2
    f["fy2027_staten_island_can"] = (f"{len(si)}, all to Staten Island CB1: " + ", ".join(f"{short(k)} {v}" for k, v in si.agency.value_counts().items())
                                     + f"; {int(has(si.text_flags, 'in_part').sum())} of them say 'will accommodate in part' ("
                                     + ", ".join(si[has(si.text_flags, 'in_part')].tracking_code) + ")")

    # The borough tests of q10_boroughs.py: how they shuffle, and DEP's test redone on explained answers. Its specific
    # (tailored) answers all went to one board, Staten Island CB1, while its explained ones went to two. The redone test
    # takes the place of DEP's tailored test among the 23, as q10 does for Transportation without its boilerplate.
    import q10_boroughs as q10
    with open(os.path.join(TABLES, "q10_facts.json")) as fh:
        q10f = json.load(fh)
    f["borough_test_method"] = (f"borough labels shuffled among the boards that sent the agency requests, each board's requests kept "
                                f"together, {q10.N_BOARD_SHUFFLES} times per test (q10_boroughs.py); Holm adjustment over the "
                                f"{q10f['fy2027_tests_not_degenerate']} FY2027 tests that are not degenerate")
    g = q10.with_categories(load())
    g = g[(g.fy == 2027) & (g.agency == DEP)].copy()
    g["explained"] = (g.expl_id != "").astype(int)
    tl = g[g.tailored == 1].board.unique()
    pb = q10.board_test(g, "explained", np.random.default_rng(9))
    t = pd.read_csv(os.path.join(TABLES, "borough_tests.csv"))
    real = t[(t.fy == 2027) & t.p_shuffle.notna()].copy()
    assert len(real) == q10f["fy2027_tests_not_degenerate"]
    k = real.index[(real.short == short(DEP)) & (real.outcome == "tailored")][0]
    old_p, old_holm = t.loc[k, "p_board"], t.loc[k, "p_board_holm"]
    real.loc[k, "p_board"] = pb
    i = list(real.index).index(k)
    f["fy2027_dep_explained_borough_test"] = (
        f"explained answers ({int(g.explained.sum())}, at {g[g.explained == 1].board.nunique()} boards): boards as the unit p={round(pb, 4)}; "
        f"among the {len(real)} tests, in place of DEP's test of specific answers: Holm {q10.holm(real.p_board)[i]:.2f}, "
        f"BH {q10.bh(real.p_board)[i]:.2f}. The test of specific answers ({int(g.tailored.sum())}, all to {', '.join(board_name(b) for b in tl)}) "
        f"gave p={old_p}, Holm {old_holm}")
    save_facts("q12", f)
    for k, v in f.items():
        print(k, v)


if __name__ == "__main__":
    main()
