"""Shared definitions: paths, DCP's six standard replies, agency names, and small helpers.

Every other script imports this module. It reads no data by itself.
"""
import hashlib
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
DATA, TABLES, FIGURES = (os.path.join(HERE, d) for d in ("data", "tables", "figures"))
REQUESTS = os.path.join(DATA, "requests.csv.gz")
TEXTS = os.path.join(DATA, "texts.csv")
EXAMPLES = os.path.join(DATA, "examples.csv")
REGISTER_COUNTS = os.path.join(DATA, "register_answer_counts.csv")

# DCP's six standard replies, in the order the figures stack them. From FY2026 every agency answer opens
# with one of them. The regexes follow the app's pipeline/build_summary.py (SIX); "does not support but can
# address" must be tested before "does not support".
SIX = [("can", r"^agency supports and can accommodate"),
       ("cannot", r"^agency supports but cannot accommodate"),
       ("completed", r"^this request has already been completed"),
       ("alternative", r"^agency does not support but can address"),
       ("unclear", r"^the agency does not understand"),
       ("oppose", r"^agency does not support")]
KEYS = [k for k, _ in SIX]
ALL_KEYS = KEYS + ["other", "none"]          # "other": text without a standard reply; "none": blank
PHRASE = {"can": "Agency supports and can accommodate.",
          "cannot": "Agency supports but cannot accommodate.",
          "completed": "This request has already been completed.",
          "alternative": "Agency does not support but can address the need alternatively.",
          "unclear": "The agency does not understand the request as written and requires more clarification.",
          "oppose": "Agency does not support and cannot accommodate."}
LABEL = {"can": "Supports and can accommodate", "cannot": "Supports but cannot accommodate",
         "completed": "Already completed", "alternative": "Does not support but can meet the need another way",
         "unclear": "Does not understand the request", "oppose": "Does not support",
         "other": "Other", "none": "No answer"}


def collapse(s):
    """Whitespace runs (line breaks from the PDFs included) become one space."""
    return " ".join(str(s).split())


def answer(text):
    """The standard reply an answer opens with, as a key of SIX, or "other" or "none"."""
    t = collapse(text).lower()
    if not t:
        return "none"
    for key, rx in SIX:
        if re.match(rx, t):
            return key
    return "other"


def loose(s):
    """Lowercase letters and digits only, for matches that ignore case, spacing and punctuation."""
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def text_id(s):
    """A short stable id for a text (blank for a blank text)."""
    return "" if not s else hashlib.sha256(s.encode("utf-8")).hexdigest()[:12]


# Agency names as the app writes them, shortened for figures and tables.
SHORT = {
    "Department of Parks & Recreation": "Parks", "Department of Transportation": "Transportation",
    "Police Department": "Police", "Department of Sanitation": "Sanitation",
    "Department of Environmental Protection": "Environmental Protection",
    "Dept. of Health & Mental Hygiene": "Health (DOHMH)", "Department of Education": "Education (DOE)",
    "School Construction Authority": "School Construction Authority", "Department for the Aging": "Aging",
    "Housing Preservation & Development": "Housing (HPD)", "MTA / NYC Transit": "MTA / NYC Transit",
    "Youth & Community Development": "Youth (DYCD)", "Fire Department": "Fire",
    "Economic Development Corporation": "Economic Development Corp.", "NYC Housing Authority": "NYCHA",
    "Human Resources Administration": "Social Services (HRA)", "Small Business Services": "Small Business Services",
    "New York Public Library": "New York Public Library", "Department of Cultural Affairs": "Cultural Affairs",
    "Department of City Planning": "City Planning", "Department of Homeless Services": "Homeless Services",
    "Department of Buildings": "Buildings", "Office of Management & Budget": "Management & Budget (OMB)",
    "NYC Health + Hospitals": "Health + Hospitals", "Brooklyn Public Library": "Brooklyn Public Library",
    "Department of Citywide Administrative Services": "Citywide Admin. Services",
    "Queens Public Library": "Queens Public Library", "Administration for Children's Services": "Children's Services (ACS)",
    "Other": "Agency listed as “Other”",
}


# The stock reply: "does not support" with no explanation beyond a contact sentence. Matched ignoring case, spaces
# and punctuation, since FY2027 prints its second sentence in capitals.
STOCK_TEXT = "Agency does not support and cannot accommodate. Please contact the agency directly and promptly for more information."


def stock_id():
    return text_id(loose(STOCK_TEXT))


def short(agency):
    return SHORT.get(agency, agency)


BORO = {"M": "Manhattan", "BX": "Bronx", "BK": "Brooklyn", "Q": "Queens", "SI": "Staten Island"}


def board_name(code):
    """BXCB9 -> Bronx CB9."""
    m = re.match(r"^(BX|BK|SI|M|Q)CB(\d+)$", code)
    return f"{BORO[m.group(1)]} CB{int(m.group(2))}" if m else code


def pct(n, d, nd=1):
    return round(100 * n / d, nd) if d else None


def save_facts(name, facts):
    """Write tables/<name>_facts.json, the numbers one script computes."""
    os.makedirs(TABLES, exist_ok=True)
    with open(os.path.join(TABLES, f"{name}_facts.json"), "w") as f:
        json.dump(facts, f, indent=1, sort_keys=True, default=lambda x: x.item() if hasattr(x, "item") else str(x))
        f.write("\n")


def load():
    """The frozen per-request file from extract.py."""
    import pandas as pd
    d = pd.read_csv(REQUESTS, dtype=str, keep_default_na=False)
    d["fy"] = d.fy.astype(int)
    for c in ("expl_chars", "row"):
        d[c] = d[c].astype(int)
    return d
