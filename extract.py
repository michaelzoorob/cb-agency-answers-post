#!/usr/bin/env python3
"""Build the frozen inputs in data/ from the app's request files for FY2026 and FY2027.

    python3 extract.py [DATA_DIR]

DATA_DIR holds "CB FY2026 Requests (all boards, detailed, 2-stage).csv" and the FY2027 file, as built by the
app's pipeline (default ~/Downloads). This is the only script that reads the text of the answers. Some answers
name agency staff or elected officials, or give phone numbers and email addresses, so the repo keeps no free
text per request. It writes:

- data/requests.csv.gz: one row per request with the fields the analysis uses (columns below).
- data/texts.csv: the text of every reply and OMB sentence used for 5 or more requests in a year, for display.
- data/examples.csv: the text of the example requests listed in EXAMPLES.
- data/contact_line_by_year.csv: for FY2020 to FY2027, by agency, how many answers contain the sentence "Please
  contact the agency directly and promptly for more information." and how many consist of it alone.
- data/inputs.json: each input file's size, SHA-256 and row count.
- data/tailored_by_size.csv: for each year and agency with 30 or more requests, the share of requests with a tailored
  explanation (expl_tailored), and the same share when the flag is recomputed within random samples of 30 of the
  agency's requests (40 samples, fixed seed). An agency with more requests has more chances to repeat a sentence, so
  the second share compares agencies at the same size.

The FY2020 to FY2025 files are read only for that table and for expl_in_fy2025 (below).

Texts in texts.csv and examples.csv have email addresses and phone numbers masked.

Columns of requests.csv.gz:
- fy, row (0-based row in the input file), board, type, agency, label_id, tracking_code, history_years
- answer: the standard reply the agency answer opens with (a key of common.SIX), "other" or "none" (blank)
- register_format: 1 if the answer was stored in the Register's layout, "<reply>; remove request Explanation:
  <text>" (the FY2026 Bronx boards and Manhattan CB7, whose answers the app took from the Register). Those
  answers are rewritten in the Statements' layout, "<reply>. <text>", before the ids below are made.
- reply_id: id of the whole answer with whitespace collapsed (the "word for word" text)
- reply_loose_id: id of the same text in lowercase letters and digits only
- expl_chars: characters after the standard reply (0 when the answer is the standard reply alone)
- prior_fy, prior_answer: the year and standard reply of the app's Prior Response (the answer to the same
  request in the most recent earlier year the board made it)
- expl_as_prior: 1 if the explanation opens with the same words as the prior year's explanation (as far as the
  Prior Response's two-sentence excerpt shows it, ignoring case and punctuation), 0 if not, blank if either
  explanation is missing or the prior answer is not from the year before
- omb_form: "blank"; "restates" when OMB's text is the agency's reply and explanation ("OMB supports the
  agency's position as follows: <reply> Explanation: <text>", or "<reply> Explanation: <text>"); else "text"
- omb_position: for "restates", the standard reply OMB's text gives
- omb_expl_same: for "restates", 1 if OMB's explanation is the agency's explanation (ignoring case and
  punctuation), else 0
- omb_sentences: for "text", the ids of OMB's sentences (lowercase letters and digits), "|"-separated
- omb_in_agency: for "text", one 0/1 per sentence: 1 if the agency's answer contains that sentence
- prior_register_format: 1 if the Prior Response is in the Register's layout (the FY2026 Bronx and Manhattan CB7
  answers), so the earlier answer came from the Register's four-reply round rather than a Statement
- prior_is_stock: 1 if the Prior Response is the stock reply, "Agency does not support and cannot accommodate.
  Please contact the agency directly and promptly for more information." (case, spaces and punctuation ignored)
- expl_in_fy2025: FY2027 rows only. 1 if the explanation (30 or more letters and digits) contains, or is contained
  in, an FY2025 answer from the same agency, ignoring case, spaces and punctuation. The bare contact sentence does
  not count as an explanation on either side.
- text_flags: the names in FLAGS whose pattern the whole answer matches (case ignored), "|"-separated
- expl_id: id of the explanation (letters and digits only, lowercase); blank when there is none or when it is
  only the contact sentence
- prior_expl_same: FY2027 rows whose FY2026 answer was found (below). 1 if the whole FY2026 explanation is the
  same as this one (letters and digits only, lowercase), 0 if not, blank if either is missing or the FY2026 row
  was not found. The FY2026 row is the same board's FY2026 answer that begins with the Prior Response excerpt;
  when several do and their answers differ, it is not found.
- prior_same_agency: 1 if that FY2026 row went to the same agency, 0 if not, blank if not found
- omb_flags: the names in OMB_FLAGS whose pattern OMB's text matches (case ignored), "|"-separated
- request_text_id: id of the board's request text (title and explanation, letters and digits only, lowercase),
  the same for identical requests from different boards
- expl_words: words in the explanation once the contact sentence is removed (0 when nothing is left)
- expl_tailored: 1 if the explanation has a sentence of 5 or more words that the agency gave no other request that
  year, 0 if every such sentence was also given to another request, blank when there is no explanation (see
  tailored_flags for how sentences are compared)
- expl_tailored_board: the same, counting a sentence as reused only when the agency gave it to another board
- request_flags: the names in REQUEST_FLAGS whose pattern the board's request (title and explanation) matches (case
  ignored), "|"-separated
- expl_sentences: ids of the explanation's sentences of 5 or more words (the contact sentence removed), each masked as
  for expl_tailored (names, places and numbers set aside), "|"-separated, each id once
- expl_sentences_exact: ids of the same sentences without masking (lowercase letters and digits only)
"""
import collections
import difflib
import hashlib
import json
import os
import re
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (DATA, EXAMPLES, KEYS, PHRASE, REQUESTS, SIX, TEXTS, answer, collapse, loose, text_id)  # noqa: E402

DATA_DIR = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/Downloads")
YEARS = (2026, 2027)
FILE = "CB FY{} Requests (all boards, detailed, 2-stage).csv"
KEEP = 5                    # texts.csv keeps texts used for at least this many requests in a year
REGISTER = re.compile(r"^(.*?)\s*;\s*(?:remove|resubmit) request\s+Explanation:\s*", re.I)
OMB_LEAD = re.compile(r"^OMB supports the agency['’]s position as follows:\s*", re.I)

# Example requests whose text tables/flip_examples.csv quotes: (fiscal year, tracking code). Tracking codes
# are unique within a year (Label IDs are not: a board's one text sent to two agencies shares a Label ID).
EXAMPLES_IDS = [
    (2027, "302202716E"),   # Manhattan CB2, B-HEARD team for the district (Health Department)
    (2027, "305202725E"),   # Manhattan CB5, B-HEARD expansion (Health Department)
    (2027, "406202710E"),   # Queens CB6, mental health crisis response teams (Health Department)
    (2027, "104202716E"),   # Bronx CB4, mental health and transitional support (Health Department)
    (2026, "205202604E"),   # Brooklyn CB5, Shop Healthy program for groceries and bodegas (Health Department), FY2026
    (2027, "205202706E"),   # Brooklyn CB5, the same request in FY2027 (Health Department)
    (2027, "304202706C"),   # Manhattan CB4, DeWitt Clinton Park reconstruction (Parks)
    (2027, "211202711C"),   # Brooklyn CB11, environmental health (Health Department)
    (2027, "405202723E"),   # Queens CB5, hire additional uniformed officers (Police)
    (2027, "217202723C"),   # Brooklyn CB17, rehabilitate or renovate fire houses or EMS stations (Fire)
    (2027, "410202734C"),   # Queens CB10, a new or expanded elementary school (School Construction Authority)
    (2026, "501202632C"),   # Staten Island CB1, flooding; refers the board to the Staten Island office (Environmental Protection)
    (2027, "501202704C"),   # Staten Island CB1, drainage plan and Bluebelt ponds (Environmental Protection)
    (2027, "501202706C"),   # Staten Island CB1, stormwater priority area (Environmental Protection)
    (2027, "502202701CS"),  # Staten Island CB2, moving up a planned capital project (Environmental Protection)
]

EARLY = range(2020, 2026)
CONTACT = loose("Please contact the agency directly and promptly for more information.")
STOCK = loose("Agency does not support and cannot accommodate. Please contact the agency directly and promptly for more information.")
# Text patterns the q*.py scripts count. Each is matched against the whole answer, case ignored.
FLAGS = {
    "contact": r"please contact the agency directly and promptly for more information",
    "will_try": r"will try",
    "seek_to": r"seek to",
    "existing_resources": r"existing resources",
    "webform": r"web ?form|contact[- ]?form",
    "become_available": r"as (?:they|resources) become available",
    "in_part": r"\bin part\b",
    "as_best": r"as best",
    "depend": r"depend",
    "continue": r"\bcontinue",
    "try_this_issue": r"the agency will try to accommodate this issue within existing resources",
    "seek_within_existing": r"will seek to accommodate within existing resources",
    # What an explanation offers instead of the reply's promise (q3 counts these for the Health Department).
    "offers_discussion": r"\bdiscuss|\bpartner|conversation|happy to|would like to|looks? forward|\binvite|\bwelcome|follow-?up",
    "refers_elsewhere": (r"\bdefer|direct this|purview|please remove|sister agenc|mayor's office|recommends? contacting|"
                         r"oversight|ny ?state|new york state|state department|\bnys\b|\bdpr\b|\bdoe\b|nycps|\bhpd\b|\bdep\b|health and hosp"),
    "cites_no_funds": r"additional funding is needed|no available resource|funding would be helpful|if resources allow|needs? (?:additional )?funding",
    "funding_not_available": r"funding is not available",
    # Wording q12_replies.py counts: the Police Department's staffing sentence, and answers that name a program or funding.
    "headcount": r"specific budgeted headcount",
    "program_or_fund": r"\bprogram|\bfund",
    "senior_housing": r"will continue to fund the construction of senior housing",
    "compass_expansion": r"has begun a three-year, 20,000 seat expansion",
    "no_resources": r"no available resource",
    "no_capital_allocated": r"there is no capital funding allocated for this project",
    "funding_needed_project": r"funding is needed for this project",
    # A borough office, a borough commissioner's office or a borough planner ("the Queens Parks Borough office", "the Queens
    # Parks office", "the Bronx Commissioner's Office", City Planning's "the Queens Office").
    "borough_office": (r"borough (?:parks )?office|parks borough office|(?:bronx|brooklyn|manhattan|queens|staten island) (?:parks )?office|"
                       r"borough commissioner|commissioner(?:'|’)?s? office|borough planner"),
}
# Topics of a board's request, matched against its title and explanation, case ignored (q12_replies.py counts these for
# the Department of Environmental Protection).
REQUEST_FLAGS = {
    "sewer_basin_flood": r"sewer|\bcsos?\b|catch ?basin|flood",          # CSO: combined sewer overflow
    "drainage_stormwater": r"drain|storm ?water|bluebelt|ponding|green infrastructure|rain garden",
}

# Funding statuses in OMB's own sentences, and its form sentence left without an ending (q5_omb.py).
OMB_FLAGS = {
    "funded": (r"already been funded|recently added|partially funded|capital funding was provided|will accommodate part of "
               r"this request|baselined|was funded in a prior fiscal year"),
    "not_funded": r"not recommended for funding|cannot be funded|funds are insufficient|not eligible for capital funding",
    "as_follows_empty": r"as follows[:.]?\s*$",
    "capital_provided": r"capital funding was provided",
    "accommodate_part": r"will accommodate part of this request",
}

CONTACT_RX = re.compile(r"please contact the agency directly and promptly for more information\.?", re.I)
MIN_WORDS = 5       # a sentence must be at least this long (after masking) to make an explanation tailored
SIMILAR = 0.75      # sentences whose masked words match at least this closely (difflib ratio) count as the same


def core(a):
    """The explanation with the contact sentence removed."""
    return " ".join(CONTACT_RX.sub(" ", explanation(a)).split())


def masked(sentence):
    """A sentence's words in lowercase, with names, places and numbers masked: a word with a digit, or a capitalized
    word after the first, becomes S, and a run of S becomes one S."""
    out = []
    for i, w in enumerate(re.findall(r"[A-Za-z0-9#'’/-]+", sentence)):
        w = "S" if re.search(r"\d", w) or (i > 0 and w[:1].isupper()) else w.lower()
        if not (w == "S" and out and out[-1] == "S"):
            out.append(w)
    return tuple(out)


def similar(a, b):
    sa, sb = set(a), set(b)
    if len(sa & sb) < 0.3 * len(sa | sb):
        return False
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio() >= SIMILAR


def tailored_flags(items):
    """items: (key, fy, agency, board, request_text_id, explanation without the contact sentence).

    Returns {key: (tailored, tailored_board)} for items with an explanation. Within each year and agency, a sentence
    is reused when the agency gave the same masked sentence, or a similar one (SIMILAR), to another request whose
    text differs (identical requests from two boards may get identical answers). tailored_board counts reuse only
    across boards. An explanation is tailored when it has a sentence of MIN_WORDS or more that is not reused."""
    groups = collections.defaultdict(list)
    for key, fy, agency, board, req, text in items:
        if loose(text):
            groups[(fy, agency)].append((key, board, req, [masked(x) for x in sentences(text)]))
    out = {}
    for rows in groups.values():
        reqs, boards = collections.defaultdict(set), collections.defaultdict(set)
        for key, board, req, ss in rows:
            for s in ss:
                reqs[s].add(req)
                boards[s].add(board)
        uniq = sorted(reqs)
        r_all, b_all = {s: set(reqs[s]) for s in uniq}, {s: set(boards[s]) for s in uniq}
        for i, s in enumerate(uniq):
            for t in uniq[i + 1:]:
                if similar(s, t):
                    r_all[s] |= reqs[t]; r_all[t] |= reqs[s]
                    b_all[s] |= boards[t]; b_all[t] |= boards[s]
        for key, board, req, ss in rows:
            long = [s for s in ss if len(s) >= MIN_WORDS]
            out[key] = (int(any(len(r_all[s]) == 1 for s in long)), int(any(len(b_all[s]) == 1 for s in long)))
    return out


EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
PHONE = re.compile(r"\(\d{3}-\d{3}-\d{4}\)|\(?\b\d{3}\)?[-. ]?\d{3}[-. ]\d{4}\b|\(?\b\d{3}-[A-Z0-9]{3}-[A-Z0-9]{4}\b")


def mask(s):
    return PHONE.sub("[phone]", EMAIL.sub("[email]", s))


def statement_layout(s):
    """The Register's "<reply>; remove request Explanation: <text>" as the Statements print it."""
    m = REGISTER.match(s)
    return (m.group(1).rstrip(" .") + ". " + s[m.end():]) if m else s


def explanation(s):
    """What follows the standard reply ("" when nothing does, or when there is no standard reply)."""
    k = answer(s)
    if k not in KEYS:
        return ""
    m = re.match(re.escape(PHRASE[k].rstrip(".")), s, re.I) or re.match(dict(SIX)[k], s, re.I)
    return s[m.end():].lstrip(" .;:").strip()


def sentences(s):
    return [x for x in re.split(r"(?<=[.!?;])\s+(?=[A-Z(\"'“])", s) if x.strip()]


def omb_fields(o, agency_text):
    o = collapse(o)
    if not o:
        return dict(omb_form="blank")
    head, sep, rest = o.partition("Explanation:")
    if sep or OMB_LEAD.match(o):
        h = OMB_LEAD.sub("", head.strip())
        h = re.sub(r"\s*;\s*(?:remove|resubmit) request\s*$", "", h, flags=re.I)
        pos = answer(h)
        if pos in KEYS:
            return dict(omb_form="restates", omb_position=pos,
                        omb_expl_same=int(loose(rest) == loose(explanation(agency_text))))
    ss = sentences(o)
    la = loose(agency_text)
    return dict(omb_form="text", omb_sentences="|".join(text_id(loose(x)) for x in ss),
                omb_in_agency="".join("1" if len(loose(x)) >= 15 and loose(x) in la else "0" for x in ss))


def opens_as(a, b):
    """Whether one explanation opens with the other (ignoring case and punctuation)."""
    a, b = loose(a), loose(b.rstrip("…"))
    if not a or not b:
        return None
    return a.startswith(b) or b.startswith(a)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def early_years(inputs):
    """The contact sentence in every year's answers, and each agency's FY2025 answers (loose) for expl_in_fy2025."""
    rows, fy2025 = [], {}
    for fy in list(EARLY) + list(YEARS):
        path = os.path.join(DATA_DIR, FILE.format(fy))
        d = pd.read_csv(path, dtype=str).fillna("")
        if fy in EARLY:
            inputs.append(dict(file=FILE.format(fy), bytes=os.path.getsize(path), sha256=sha256(path), rows=len(d)))
        lo = d["Agency Response"].map(lambda t: loose(statement_layout(collapse(t))))
        for a, g in lo.groupby(d.Agency):
            rows.append(dict(fy=fy, agency=a, requests=len(g), contains_contact=int(g.str.contains(CONTACT, regex=False).sum()),
                             contact_only=int((g == CONTACT).sum())))
        if fy == 2025:
            for a, g in lo.groupby(d.Agency):
                fy2025[a] = [t for t in set(g) if len(t) > 30 and t != CONTACT]
    pd.DataFrame(rows).to_csv(os.path.join(DATA, "contact_line_by_year.csv"), index=False)
    return fy2025


SAMPLE, DRAWS = 30, 40


def by_size(items, flags):
    """The tailored share of each agency's requests, in full and within random samples of SAMPLE requests."""
    rng = __import__("random").Random(20270217)
    groups = collections.defaultdict(list)
    for it in items:
        groups[(it[1], it[2])].append(it)
    out = []
    for (fy, agency), its in sorted(groups.items()):
        if len(its) < SAMPLE:
            continue
        shares = []
        for _ in range(DRAWS):
            sample = rng.sample(its, SAMPLE)
            f = tailored_flags(sample)
            shares.append(sum(f.get(it[0], (0, 0))[0] for it in sample) / SAMPLE)
        full = sum(flags.get(it[0], (0, 0))[0] for it in its) / len(its)
        out.append(dict(fy=fy, agency=agency, requests=len(its), pct_tailored=round(100 * full, 1),
                        sample_size=SAMPLE, draws=DRAWS, pct_tailored_in_samples=round(100 * sum(shares) / DRAWS, 1)))
    pd.DataFrame(out).to_csv(os.path.join(DATA, "tailored_by_size.csv"), index=False)


def main():
    rows, texts, omb_texts, inputs, examples, items = [], collections.Counter(), collections.Counter(), [], [], []
    os.makedirs(DATA, exist_ok=True)
    fy2025 = early_years(inputs)
    shown = collections.defaultdict(collections.Counter)
    want = set(EXAMPLES_IDS)
    by_board_2026 = collections.defaultdict(list)       # board -> [(raw answer collapsed, agency)]
    for fy in YEARS:
        path = os.path.join(DATA_DIR, FILE.format(fy))
        d = pd.read_csv(path, dtype=str).fillna("")
        tc = d.loc[d["Tracking Code"] != "", "Tracking Code"]
        assert not tc.duplicated().any(), f"FY{fy}: tracking codes repeat"
        inputs.append(dict(file=FILE.format(fy), bytes=os.path.getsize(path), sha256=sha256(path), rows=len(d)))
        for i, r in enumerate(d.to_dict("records")):
            raw = collapse(r["Agency Response"])
            a = statement_layout(raw)
            prior = r["Prior Response"]
            m = re.match(r"^(\d{4}):\s*(.*)$", prior, re.S)
            prior_fy, prior_text = (int(m.group(1)), statement_layout(collapse(m.group(2)))) if m else ("", "")
            same = opens_as(explanation(a), explanation(prior_text)) if prior_fy == fy - 1 else None
            e = loose(explanation(a))
            seen = (int(len(e) >= 30 and e != CONTACT and any(e in t or t in e for t in fy2025.get(r["Agency"], [])))
                    if fy == 2027 else "")
            if fy == 2026:
                by_board_2026[r["Board"]].append((raw, r["Agency"]))
            prior_same, prior_agency = "", ""
            if fy == 2027 and prior_fy == 2026:
                excerpt = collapse(m.group(2)).rstrip("…").strip()
                found = [(t, ag) for t, ag in by_board_2026[r["Board"]] if excerpt and t.startswith(excerpt)]
                if found and len({t for t, _ in found}) == 1:
                    e_now, e_then = loose(explanation(a)), loose(explanation(statement_layout(found[0][0])))
                    prior_agency = int(r["Agency"] in {ag for _, ag in found})
                    if e_now and e_then:
                        prior_same = int(e_now == e_then)
            row = dict(fy=fy, row=i, board=r["Board"], type=r["Type"], agency=r["Agency"], label_id=r["Label ID"],
                       tracking_code=r["Tracking Code"], history_years=r["History Years"], answer=answer(a),
                       register_format=int(a != raw), reply_id=text_id(a), reply_loose_id=text_id(loose(a)),
                       expl_chars=len(explanation(a)), prior_fy=prior_fy,
                       prior_answer=answer(prior_text) if prior_fy else "",
                       expl_as_prior="" if same is None else int(same),
                       prior_register_format=int(bool(REGISTER.match(collapse(m.group(2))))) if m else "",
                       prior_is_stock=int(loose(prior_text) == STOCK) if m else "", expl_in_fy2025=seen,
                       text_flags="|".join(k for k, rx in FLAGS.items() if re.search(rx, a, re.I)),
                       expl_id=text_id(e) if e and e != CONTACT else "", prior_expl_same=prior_same,
                       prior_same_agency=prior_agency,
                       omb_flags="|".join(k for k, rx in OMB_FLAGS.items()
                                          if re.search(rx, collapse(r["OMB Executive Response"]), re.I)))
            row.update(omb_fields(r["OMB Executive Response"], a))
            row["request_text_id"] = text_id(loose(r["Title"]) + "|" + loose(r["Explanation"]))
            ask = collapse(r["Title"]) + " " + collapse(r["Explanation"])
            row["request_flags"] = "|".join(k for k, rx in REQUEST_FLAGS.items() if re.search(rx, ask, re.I))
            row["expl_words"] = len(core(a).split())
            long = [x for x in sentences(core(a)) if len(masked(x)) >= MIN_WORDS]
            row["expl_sentences"] = "|".join(sorted({text_id(" ".join(masked(x))) for x in long}))
            row["expl_sentences_exact"] = "|".join(sorted({text_id(loose(x)) for x in long}))
            items.append((len(rows), fy, r["Agency"], r["Board"], row["request_text_id"], core(a)))
            rows.append(row)
            texts[(fy, row["reply_id"])] += 1
            for x in sentences(collapse(r["OMB Executive Response"])) if row["omb_form"] == "text" else []:
                omb_texts[(fy, text_id(loose(x)))] += 1
                shown[text_id(loose(x))][x] += 1
            shown[row["reply_id"]][a] += 1
            if (fy, r["Tracking Code"]) in want:
                examples.append(dict(fy=fy, tracking_code=r["Tracking Code"], label_id=r["Label ID"], board=r["Board"], type=r["Type"], agency=r["Agency"],
                                     title=mask(collapse(r["Title"])), answer=mask(a), prior_response=mask(collapse(prior)),
                                     omb=mask(collapse(r["OMB Executive Response"]))))
    flags = tailored_flags(items)
    for k, row in enumerate(rows):
        row["expl_tailored"], row["expl_tailored_board"] = flags.get(k, ("", ""))
    by_size(items, flags)
    out = pd.DataFrame(rows)
    for c in ("prior_fy", "omb_position", "omb_expl_same", "omb_sentences", "omb_in_agency"):
        out[c] = out[c].fillna("") if c in out else ""
    out["omb_expl_same"] = out.omb_expl_same.map(lambda v: "" if v == "" else str(int(v)))
    cols = ["fy", "row", "board", "type", "agency", "label_id", "tracking_code", "history_years", "answer",
            "register_format", "reply_id", "reply_loose_id", "expl_chars", "prior_fy", "prior_answer", "expl_as_prior",
            "omb_form", "omb_position", "omb_expl_same", "omb_sentences", "omb_in_agency", "prior_register_format",
            "prior_is_stock", "expl_in_fy2025", "text_flags", "expl_id", "prior_expl_same", "prior_same_agency", "omb_flags",
            "request_text_id", "expl_words", "expl_tailored", "expl_tailored_board", "request_flags", "expl_sentences",
            "expl_sentences_exact"]
    out[cols].to_csv(REQUESTS, index=False, compression={"method": "gzip", "mtime": 0})
    keep = [dict(id=i, kind="reply", text=mask(shown[i].most_common(1)[0][0]))
            for i in sorted({i for (fy, i), n in texts.items() if n >= KEEP and i})]
    keep += [dict(id=i, kind="omb_sentence", text=mask(shown[i].most_common(1)[0][0]))
             for i in sorted({i for (fy, i), n in omb_texts.items() if n >= KEEP})]
    pd.DataFrame(keep).to_csv(TEXTS, index=False)
    ex = pd.DataFrame(examples)
    missing = want - set(zip(ex.fy, ex.tracking_code)) if len(ex) else want
    assert not missing, f"example requests not found: {sorted(missing)}"
    ex.sort_values(["fy", "tracking_code"]).to_csv(EXAMPLES, index=False)
    with open(os.path.join(DATA, "inputs.json"), "w") as f:
        json.dump(dict(data_dir_default="~/Downloads", built_by="the app's pipeline (nyc-cb-budget-requests)",
                       files=inputs), f, indent=1)
        f.write("\n")
    print(f"{len(out)} requests -> {os.path.relpath(REQUESTS)}; {len(keep)} texts -> {os.path.relpath(TEXTS)}; "
          f"{len(ex)} examples -> {os.path.relpath(EXAMPLES)}")


if __name__ == "__main__":
    main()
