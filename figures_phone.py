#!/usr/bin/env python3
"""The post's four figures, sized for reading on a phone, drawn from the tables the q*.py scripts write.

    python3 figures_phone.py

Each figure is 1456 pixels wide and at least as tall, and no text in it is smaller than 36 pixels (13 points at
208 dots per inch), so it stays legible at 360 pixels wide. Titles state the result in words, without digits, and
subtitles run at most two lines. Color encodes DCP's six standard replies, the same in every figure; measures that are
not replies (explained, tailored) are gray. The script checks these rules as it draws.

Writes figures/phone/: 1_reply_mix_by_agency.png, 2_explained_by_agency.png, 3_boroughs_dep_parks_transportation.png and
4_boards_actual_vs_expected.png.
"""
import os
import re
import sys
from decimal import ROUND_HALF_UP, Decimal

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import FIGURES, TABLES  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, PathPatch  # noqa: E402
from matplotlib.path import Path  # noqa: E402
from matplotlib.text import Text  # noqa: E402
from PIL import Image  # noqa: E402

# Arial, inks and grays as in the charts of cb-budget-vs-requests, and one color per standard reply.
INK, INK2, GRID, BASE, SURF = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 10, "text.color": INK,
                     "axes.edgecolor": BASE, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK,
                     "figure.facecolor": SURF, "axes.facecolor": SURF})
COLOR = {"can": "#257de0", "cannot": "#00b894", "completed": "#2e4a9e", "alternative": "#b0569f",
         "unclear": "#f2a600", "oppose": "#e0533d"}


def rnd(x):
    """Round half up, as readers expect (12.5% prints as 13%)."""
    return int(Decimal(str(round(x, 6))).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


OUT = os.path.join(FIGURES, "phone")
DPI, W = 208, 7.0                       # 1456 pixels wide
MIN_PT = 36 * 72 / DPI                  # the smallest text allowed: 36 pixels
FS, FS_SUB, FS_HEAD, FS_TITLE = 13, 13.5, 14, 16.5
X0 = 0.22                               # side margins, inches
GAP_PX, R_PX = 4, 5                     # surface gap between touching blocks, and corner radius, in pixels
plt.rcParams["hatch.linewidth"] = 2.5
HATCH = "//"
NEUTRAL = "#5c5c5c"                     # measures that are not standard replies
SRC_2027 = "Source: Community Board budget requests and agency answers, FY2027 (NYC Department of City Planning)."
SRC_BOTH = ("Sources: NYC Department of City Planning; for 12 boards’ FY2026 answers, the Register of Community Board "
            "Budget Requests.")
# The six standard replies in plain words, for legends that spell them out.
REPLY = {"can": "Supports and can accommodate", "cannot": "Supports but cannot accommodate", "completed": "Already completed",
         "alternative": "Does not support but can meet the need another way", "unclear": "Does not understand the request",
         "oppose_explained": "Does not support and cannot accommodate, with an explanation",
         "oppose_unexplained": "Does not support and cannot accommodate, with no explanation"}
ORDER = ["can", "cannot", "completed", "alternative", "unclear"]
# Agency names as the phone figures print them (the post defines HPD, DEP and the MTA).
PHONE = {"All agencies": "All agencies", "Housing (HPD)": "HPD", "Small Business Services": "Small Business Services",
         "Buildings": "Buildings", "City Planning": "City Planning", "Transportation": "Transportation", "NYCHA": "Housing Authority",
         "Fire": "Fire", "Parks": "Parks", "Economic Development Corp.": "Economic Development",
         "Brooklyn Public Library": "Brooklyn Public Library", "Cultural Affairs": "Cultural Affairs", "Aging": "Aging",
         "Health + Hospitals": "Health + Hospitals", "Sanitation": "Sanitation", "School Construction Authority": "School Construction",
         "Police": "Police", "Homeless Services": "Homeless Services", "New York Public Library": "NY Public Library",
         "Education (DOE)": "Education", "Environmental Protection": "DEP", "Health (DOHMH)": "Health Department",
         "MTA / NYC Transit": "MTA", "Management & Budget (OMB)": "OMB", "Social Services (HRA)": "Human Resources Admin.",
         "Youth (DYCD)": "Youth & Community Dev."}
WORDS = {k: w for k, w in enumerate("zero one two three four five six seven eight nine ten".split())}
BOROUGHS = ["Manhattan", "Bronx", "Brooklyn", "Queens", "Staten Island"]

_M = plt.figure(figsize=(W, 2), dpi=DPI)
_R = _M.canvas.get_renderer()


def size(s, **kw):
    """Width and height of a text in inches, as matplotlib draws it."""
    t = _M.text(0, 0, s, **kw)
    bb = t.get_window_extent(_R)
    t.remove()
    return bb.width / DPI, bb.height / DPI


def wrap(s, width, **kw):
    """Break a text into lines no wider than width inches."""
    lines = []
    for w in s.split():
        if lines and size(lines[-1] + " " + w, **kw)[0] <= width:
            lines[-1] += " " + w
        else:
            lines.append(w)
    return "\n".join(lines)


def tab(name):
    return pd.read_csv(os.path.join(TABLES, name))


class Frame:
    """The title and subtitle at the top and the source at the bottom, measured before the figure is made."""
    TITLE = dict(fontsize=FS_TITLE, fontweight="bold", linespacing=1.2)
    SUB = dict(fontsize=FS_SUB, linespacing=1.25)
    SRC = dict(fontsize=FS, linespacing=1.25)

    def __init__(self, title, sub, source):
        assert not re.search(r"\d", title), f"a title has digits: {title}"
        self.title = wrap(title, W - 2 * X0, **self.TITLE)
        self.sub = wrap(sub, W - 2 * X0, **self.SUB)
        assert self.sub.count("\n") <= 1, f"the subtitle runs past two lines: {sub}"
        self.source = wrap(source, W - 2 * X0, **self.SRC)
        self.th, self.sh = size(self.title, **self.TITLE)[1], size(self.sub, **self.SUB)[1]
        self.top = 0.22 + self.th + 0.12 + self.sh            # inches from the top to the subtitle's bottom
        self.bottom = 0.18 + size(self.source, **self.SRC)[1]  # inches from the bottom to the source's top

    def draw(self, ov, H):
        ov.text(X0, H - 0.22, self.title, color=INK, va="top", **self.TITLE)
        ov.text(X0, H - 0.22 - self.th - 0.12, self.sub, color=INK2, va="top", **self.SUB)
        ov.text(X0, 0.18, self.source, color=INK2, va="bottom", **self.SRC)


def overlay(fig, H):
    """An invisible axes over the whole figure whose units are inches from the bottom left."""
    ov = fig.add_axes([0, 0, 1, 1], zorder=10)
    ov.set_xlim(0, W); ov.set_ylim(0, H); ov.axis("off"); ov.patch.set_alpha(0)
    return ov


SW, LEG_ROW = 0.2, 0.33                 # legend swatch and row height, inches


def legend_rows(items):
    """One (label, swatch drawer, x) per row, or flowed into rows when they fit side by side."""
    rows, x = [[]], X0
    for label, draw in items:
        w = SW + 0.12 + size(label, fontsize=FS)[0]
        assert X0 + w <= W - X0, f"a legend label is wider than the figure: {label}"
        if rows[-1] and x + w > W - X0:
            rows.append([]); x = X0
        rows[-1].append((label, draw, x)); x += w + 0.34
    return rows


def draw_legend(ov, rows, y_top):
    """y_top: inches from the bottom to the first row's center."""
    for i, row in enumerate(rows):
        yc = y_top - i * LEG_ROW
        for label, draw, x in row:
            draw(ov, x, yc)
            ov.text(x + SW + 0.12, yc, label, fontsize=FS, color=INK2, va="center")


def swatch(color, hatch=None):
    def draw(ov, x, yc):
        ov.add_patch(FancyBboxPatch((x, yc - SW / 2), SW, SW, boxstyle="round,pad=0,rounding_size=0.03", facecolor=color,
                                    edgecolor=SURF if hatch else "none", lw=0, hatch=hatch))
    return draw


def block(ax, x0, x1, y, h, color, hatch=None):
    """A block from x0 to x1 (data units) centered on y, all four corners rounded."""
    bb = ax.get_window_extent(); (a, b), (c, d) = ax.get_xlim(), ax.get_ylim()
    rx, ry = R_PX * abs(b - a) / bb.width, R_PX * abs(d - c) / bb.height
    rx = min(rx, abs(x1 - x0) / 2); ry = min(ry, h / 2); k = 0.5523
    y0, y1 = y - h / 2, y + h / 2
    v = [(x0 + rx, y0), (x1 - rx, y0), (x1 - rx + k * rx, y0), (x1, y0 + ry - k * ry), (x1, y0 + ry),
         (x1, y1 - ry), (x1, y1 - ry + k * ry), (x1 - rx + k * rx, y1), (x1 - rx, y1),
         (x0 + rx, y1), (x0 + rx - k * rx, y1), (x0, y1 - ry + k * ry), (x0, y1 - ry),
         (x0, y0 + ry), (x0, y0 + ry - k * ry), (x0 + rx - k * rx, y0), (x0 + rx, y0)]
    codes = [Path.MOVETO] + [Path.LINETO, Path.CURVE4, Path.CURVE4, Path.CURVE4] * 4
    ax.add_patch(PathPatch(Path(v, codes), facecolor=color, edgecolor=SURF if hatch else "none", lw=0, hatch=hatch, zorder=3))


def px_x(ax, px):
    bb = ax.get_window_extent(); (a, b) = ax.get_xlim()
    return px * (b - a) / bb.width


def stack(ax, y, h, parts):
    """One bar of (share, color, hatch) parts, left to right, with surface gaps between blocks. Returns the bar's end."""
    gap = px_x(ax, GAP_PX)
    shown = [p for p in parts if p[0] > 0]
    x = 0.0
    for i, (s, color, hatch) in enumerate(shown):
        x0 = x + (gap / 2 if i else 0); x1 = x + s - (gap / 2 if i < len(shown) - 1 else 0)
        if x1 - x0 > px_x(ax, 1):
            block(ax, x0, x1, y, h, color, hatch)
        x += s
    return x


def pct_axis(ax, rows_in, ticks=(0, 25, 50, 75, 100)):
    ax.set_xlim(0, ticks[-1]); ax.set_ylim(-rows_in, 0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    for v in ticks:
        ax.axvline(v, color=BASE if v == 0 else GRID, lw=1.0, zorder=0)
    ax.set_yticks([]); ax.set_xticks(ticks)
    ax.set_xticklabels([f"{v}%" for v in ticks], fontsize=FS, color=INK2)
    ax.tick_params(length=0, pad=6)
    ax.figure.canvas.draw()


def save(fig, name):
    """Check the text sizes, write the figure, and check its size."""
    for t in fig.findobj(Text):
        if t.get_visible() and t.get_text().strip():
            assert t.get_fontsize() >= MIN_PT - 1e-9, f"{name}: text under 36 pixels: {t.get_text()!r} ({t.get_fontsize()} pt)"
            assert not re.search("['\"]", t.get_text()), f"{name}: use curly quotes and apostrophes: {t.get_text()!r}"
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    w, h = Image.open(path).size
    assert w == round(W * DPI) and h >= w, f"{name} is {w} by {h} pixels: it must be {round(W * DPI)} wide and portrait or square"
    print(f"wrote figures/phone/{name} ({w} by {h} pixels)")


def H_at_least(h_in):
    return max(h_in, W)


# ---- 1. The reply mix by agency, FY2027 -----------------------------------------------------------------------
def fig_mix():
    t = tab("reply_mix_fy2027.csv")
    allrow, t = t.iloc[0], t.iloc[1:].sort_values(["pct_can", "pct_oppose"], ascending=[False, True])
    assert allrow.agency == "All agencies"
    zero = int((t.pct_can == 0).sum())
    assert t.iloc[0].short == "Housing (HPD)" and t.iloc[0].pct_can > 50, "the title says HPD replied “can accommodate” to most"
    title = f"HPD replied “can accommodate” to most of its requests, and {WORDS[zero]} of these agencies didn’t give that reply to any"
    sub = (f"FY2027 requests by standard reply, for all agencies and the {len(t)} with 30 or more. "
           "Numbers give the “can accommodate” share.")
    fr = Frame(title, sub, SRC_2027)
    items = [(REPLY[k], swatch(COLOR[k])) for k in ORDER]
    items += [(REPLY["oppose_explained"], swatch(COLOR["oppose"])), (REPLY["oppose_unexplained"], swatch(COLOR["oppose"], HATCH))]
    rows = [[(label, draw, X0)] for label, draw in items]          # one reply per row, spelled out
    for label, _ in items:
        assert X0 + SW + 0.12 + size(label, fontsize=FS)[0] <= W - X0, label
    names = [PHONE[s] for s in t.short]
    LW = max(size(n, fontsize=FS)[0] for n in names + ["All agencies"]) + 0.16
    RW = size("100%", fontsize=FS, fontweight="bold")[0] + 0.16
    BAR, PITCH, AX_IN, SEP = 0.21, 0.31, 0.42, 0.2
    HEAD = "Can\naccommodate"
    head_in = size(HEAD, fontsize=FS, linespacing=1.1)[1] + 0.1
    leg_in = 0.3 + len(rows) * LEG_ROW
    rows_in = (len(t) + 1) * PITCH + SEP
    H = H_at_least(fr.top + leg_in + 0.12 + head_in + rows_in + AX_IN + fr.bottom + 0.1)
    fig = plt.figure(figsize=(W, H), dpi=DPI)
    y_ax = fr.bottom + 0.1 + AX_IN
    ax = fig.add_axes([(X0 + LW) / W, y_ax / H, (W - 2 * X0 - LW - RW) / W, rows_in / H])
    pct_axis(ax, rows_in)
    ov = overlay(fig, H)
    for i, r in enumerate([allrow] + [r for _, r in t.iterrows()]):
        yc = -(i + 0.5) * PITCH - (SEP if i else 0)
        assert abs(r.pct_oppose_explained + r.pct_oppose_unexplained - r.pct_oppose) < 0.11
        parts = [(float(r[f"pct_{k}"]), COLOR[k], None) for k in ORDER]
        parts += [(float(r.pct_oppose_explained), COLOR["oppose"], None), (float(r.pct_oppose_unexplained), COLOR["oppose"], HATCH)]
        stack(ax, yc, BAR, parts)
        y_in = y_ax + rows_in + yc
        bold = "bold" if i == 0 else "normal"
        ov.text(X0, y_in, PHONE[r.short], fontsize=FS, color=INK, va="center", fontweight=bold)
        ov.text(W - X0, y_in, f"{rnd(100 * r.can / r.requests)}%", fontsize=FS, fontweight="bold", color=INK, va="center", ha="right")
    ov.text(W - X0, y_ax + rows_in + 0.06, HEAD, fontsize=FS, color=INK2, ha="right", va="bottom", linespacing=1.1)
    fr.draw(ov, H)
    draw_legend(ov, rows, H - fr.top - 0.3 - LEG_ROW / 2 + 0.05)
    save(fig, "1_reply_mix_by_agency.png")


# ---- 2. Explained answers, FY2026 and FY2027 -------------------------------------------------------------------
def fig_explained():
    t = tab("explanations_by_agency.csv")
    # Shares from the counts, rounded once, and rows in the order of the shares as printed.
    t["a"], t["b"] = 100 * t.fy2026_explained / t.fy2026_answered, 100 * t.fy2027_explained / t.fy2027_answered
    t["ra"], t["rb"] = t.a.map(rnd), t.b.map(rnd)
    t = t.sort_values(["rb", "ra", "short"], ascending=[False, True, True])
    few = t[t.fy2027_pct_explained < 50].short.tolist()
    assert sorted(few) == sorted(["MTA / NYC Transit", "Environmental Protection", "Education (DOE)"]), few
    assert (t.fy2027_pct_explained >= 90).sum() > len(t) / 2, "the title says most agencies explain almost every answer"
    title = "Most agencies now explain almost every answer, while DEP, Education, and the MTA mostly don’t"
    sub = "Share of each agency’s answered requests that came with an explanation, FY2026 and FY2027"
    fr = Frame(title, sub, SRC_BOTH)
    INKD = "#3f3f3f"
    RING, DOT = 150, 70

    def ring(ov, x, yc):
        ov.scatter([x + SW / 2], [yc], s=RING, facecolors=SURF, edgecolors="#8c8c8c", linewidths=2.4, zorder=5)

    def dot(ov, x, yc):
        ov.scatter([x + SW / 2], [yc], s=DOT, color=INKD, edgecolors=SURF, linewidths=1.2, zorder=5)
    rows = legend_rows([("FY2026", ring), ("FY2027", dot)])
    names = [PHONE[s] for s in t.short]
    LW = max(size(n, fontsize=FS)[0] for n in names) + 0.3
    RW = size("100% → 100%", fontsize=FS)[0] + 0.2
    PITCH, AX_IN = 0.36, 0.42
    leg_in = 0.3 + len(rows) * LEG_ROW
    rows_in = len(t) * PITCH
    H = H_at_least(fr.top + leg_in + 0.1 + rows_in + AX_IN + fr.bottom + 0.1)
    fig = plt.figure(figsize=(W, H), dpi=DPI)
    y_ax = fr.bottom + 0.1 + AX_IN
    ax = fig.add_axes([(X0 + LW) / W, y_ax / H, (W - 2 * X0 - LW - RW) / W, rows_in / H])
    pct_axis(ax, rows_in)
    ax.set_xlim(-2, 102)
    ax.axvline(90, color="#9a9a9a", lw=1.2, ls=(0, (3, 3)), zorder=1)
    ax.text(90, 0.06, "90%", ha="center", va="bottom", fontsize=FS, color=INK2, clip_on=False)
    ov = overlay(fig, H)
    for i, r in enumerate(t.itertuples()):
        yc = -(i + 0.5) * PITCH
        a, b = float(r.a), float(r.b)
        ax.plot([a, b], [yc, yc], color="#cfcfcf", lw=3, solid_capstyle="round", zorder=2)
        ax.scatter([a], [yc], s=RING, facecolors=SURF, edgecolors="#8c8c8c", linewidths=2.4, zorder=4, clip_on=False)
        ax.scatter([b], [yc], s=DOT, color=INKD, edgecolors=SURF, linewidths=1.2, zorder=5, clip_on=False)
        y_in = y_ax + rows_in + yc
        ov.text(X0, y_in, names[i], fontsize=FS, color=INK, va="center")
        ov.text(W - X0, y_in, f"{r.ra}% → {r.rb}%", fontsize=FS, color=INK, va="center", ha="right")
    fr.draw(ov, H)
    draw_legend(ov, rows, H - fr.top - 0.3 - LEG_ROW / 2 + 0.05)
    save(fig, "2_explained_by_agency.png")


# ---- 3. DEP, Parks and Transportation by borough, FY2027 ----------------------------------------------------------
def fig_boroughs():
    t = tab("borough_panels_fy2027.csv").set_index("borough").loc[BOROUGHS]
    dep = 100 * t.dep_explained / t.dep_requests
    parks = 100 * t.parks_tailored / t.parks_requests
    other = 100 * (t.transportation_can - t.transportation_can_boilerplate) / t.transportation_requests
    boiler = 100 * t.transportation_can_boilerplate / t.transportation_requests
    assert (dep.drop("Staten Island") == 0).all() and dep["Staten Island"] > 0
    assert parks["Manhattan"] > parks["Queens"]
    assert t.loc["Queens", "transportation_can_boilerplate"] > t.loc["Queens", "transportation_can"] / 2
    title = "DEP, Parks, and Transportation answered boroughs differently"
    sub = "Share of each borough’s FY2027 requests to the agency, with the borough’s number of requests"
    fr = Frame(title, sub, SRC_2027)
    PHEAD = dict(fontsize=FS_HEAD, fontweight="bold", linespacing=1.2)
    panels = [("DEP explained its answers only to two of Staten Island’s boards", "dep_requests", [(dep, NEUTRAL, None)], []),
              ("More of Parks’ answers to Manhattan’s boards than to Queens’ had a sentence that Parks didn’t use in any other answer",
               "parks_requests",
               [(parks, NEUTRAL, None)], []),
              ("Most of Transportation’s “can accommodate” replies to Queens point to existing resources or a web form",
               "transportation_requests", [(other, COLOR["can"], None), (boiler, COLOR["can"], HATCH)],
               legend_rows([("“Can accommodate” with other explanations", swatch(COLOR["can"])),
                            ("“Can accommodate” citing existing resources or a web form", swatch(COLOR["can"], HATCH))]))]
    LW = max(size(x, fontsize=FS, fontweight="bold")[0] for x in BOROUGHS) + 0.2
    RW = size("100%", fontsize=FS, fontweight="bold")[0] + 0.16
    BAR, PITCH, AX_IN, PGAP = 0.24, 0.5, 0.42, 0.3
    rows_in = len(BOROUGHS) * PITCH
    heads = [wrap(p[0], W - 2 * X0, **PHEAD) for p in panels]
    heights = [size(h, **PHEAD)[1] + (0.16 + len(p[3]) * LEG_ROW if p[3] else 0) + 0.12 + rows_in + AX_IN for h, p in zip(heads, panels)]
    H = H_at_least(fr.top + 0.3 + sum(heights) + PGAP * (len(panels) - 1) + fr.bottom + 0.1)
    fig = plt.figure(figsize=(W, H), dpi=DPI)
    ov = overlay(fig, H)
    top = H - fr.top - 0.3
    for (head, ncol, series, leg), h in zip(panels, heads):
        ov.text(X0, top, h, color=INK, va="top", **PHEAD)
        y = top - size(h, **PHEAD)[1]
        if leg:
            draw_legend(ov, leg, y - 0.16 - LEG_ROW / 2)
            y -= 0.16 + len(leg) * LEG_ROW
        y_ax_top = y - 0.12
        ax = fig.add_axes([(X0 + LW) / W, (y_ax_top - rows_in) / H, (W - 2 * X0 - LW - RW) / W, rows_in / H])
        pct_axis(ax, rows_in)
        for i, bo in enumerate(BOROUGHS):
            yc = -(i + 0.5) * PITCH
            parts = [(float(s[bo]), c, hatch) for s, c, hatch in series]
            total = sum(p[0] for p in parts)
            stack(ax, yc, BAR, parts)
            y_in = y_ax_top + yc
            ov.text(X0, y_in + 0.1, bo, fontsize=FS, fontweight="bold", color=INK, va="center")
            ov.text(X0, y_in - 0.12, f"{int(t.loc[bo, ncol])} requests", fontsize=FS, color=INK2, va="center")
            x_end = X0 + LW + (W - 2 * X0 - LW - RW) * total / 100
            ov.text(x_end + 0.08, y_in, f"{rnd(total)}%", fontsize=FS, fontweight="bold", color=INK, va="center")
        top = y_ax_top - rows_in - AX_IN - PGAP
    fr.draw(ov, H)
    save(fig, "3_boroughs_dep_parks_transportation.png")


# ---- 4. "Can accommodate" by board, against the board's expected share, FY2027 ------------------------------------
def fig_boards():
    t = tab("boards_can_accommodate.csv"); t = t[t.fy == 2027].set_index("board")
    gap = t.pct_can - t.expected_pct_can
    # The boards the post names: the one furthest above the line, and the one furthest below among boards with 20 or more
    # requests (Staten Island CB3 and Bronx CB12, with 9 and 11 requests, sit about as far below).
    LABELS = {"QCB12": ("Queens Community\nBoard 12", (30.5, 55), "left", None),
              "BKCB5": ("Brooklyn Community Board 5", (27, float(t.loc["BKCB5", "pct_can"])), "left", None)}
    assert gap.idxmax() == "QCB12" and gap[t.requests >= 20].idxmin() == "BKCB5", "the labels no longer name those two boards"
    # The three boards at 0%: Staten Island CB2 and CB3, which the post says received no "can accommodate", and Bronx
    # CB12 between them, labeled so that it is not taken for Staten Island's third board. Leaders run straight down
    # from the dots to labels below the axis, the rightmost dot's label on top, so that no leaders cross.
    ZERO = {"SICB3": ("Staten Island Community Board 3", -3.0), "BXCB12": ("Bronx Community Board 12", -5.7),
            "SICB2": ("Staten Island Community Board 2", -8.4)}
    assert set(t.index[t.pct_can == 0]) == set(ZERO), "the boards at 0% have changed"
    xs = [float(t.loc[b, "expected_pct_can"]) for b in ZERO]
    assert xs == sorted(xs, reverse=True), "the leaders would cross"
    title = "A Queens board received “can accommodate” far more often than expected, and a Brooklyn board far less often"
    sub = ("Each dot is a Community Board’s FY2027 requests. The expected share applies each agency’s rate "
           "at the other 58 boards.")
    fr = Frame(title, sub, SRC_2027)
    LO, HI, BOT = -2.5, 60, -10.3
    LEFT, RIGHT = 1.12, 0.34
    S = W - LEFT - RIGHT
    SH = S * (HI - BOT) / (HI - LO)
    H = H_at_least(fr.top + 0.3 + SH + 0.85 + fr.bottom)
    fig = plt.figure(figsize=(W, H), dpi=DPI)
    y_ax = fr.bottom + 0.85
    ax = fig.add_axes([LEFT / W, y_ax / H, S / W, SH / H])
    ax.set_xlim(LO, HI); ax.set_ylim(BOT, HI)
    for sp in ax.spines.values():
        sp.set_visible(False)
    for v in range(0, HI + 1, 10):
        ax.axvline(v, color=BASE if v == 0 else GRID, lw=1.0, zorder=0.2)
        ax.axhline(v, color=BASE if v == 0 else GRID, lw=1.0, zorder=0.2)
    ticks = range(0, HI + 1, 20)
    ax.set_xticks(ticks); ax.set_yticks(ticks)
    ax.set_xticklabels([f"{v}%" for v in ticks], fontsize=FS, color=INK2)
    ax.set_yticklabels([f"{v}%" for v in ticks], fontsize=FS, color=INK2)
    ax.tick_params(length=0, pad=6)
    ax.plot([0, HI], [0, HI], color=INK2, lw=1.4, ls=(0, (4, 3)), zorder=2)
    ax.text(43, 45.2, "Equal shares", rotation=45, rotation_mode="anchor", ha="center", va="bottom", fontsize=FS, color=INK2, zorder=3)
    ax.scatter(t.expected_pct_can, t.pct_can, s=70, color=COLOR["can"], edgecolors=SURF, linewidths=1.2, zorder=4, clip_on=False)
    ax.set_xlabel("Expected share answered “can accommodate”", fontsize=FS, color=INK2, labelpad=8)
    ax.set_ylabel("Actual share answered “can accommodate”", fontsize=FS, color=INK2, labelpad=8)
    for board, (text, xy, ha, style) in LABELS.items():
        r = t.loc[board]
        ax.scatter([r.expected_pct_can], [r.pct_can], s=230, facecolors="none", edgecolors=INK, linewidths=1.5, zorder=5, clip_on=False)
        arrow = dict(arrowstyle="-", color=INK2, lw=1.0, shrinkA=3, shrinkB=9)
        if style:
            arrow["connectionstyle"] = style
        ax.annotate(text, (r.expected_pct_can, r.pct_can), xytext=xy, textcoords="data", ha=ha, va="center", fontsize=FS, color=INK,
                    zorder=6, linespacing=1.15, arrowprops=arrow)
    X_TEXT = 17.6
    for board, (text, y) in ZERO.items():
        x = float(t.loc[board, "expected_pct_can"])
        assert x < X_TEXT - 1
        ax.plot([x, x, X_TEXT - 0.4], [-0.95, y, y], color=INK2, lw=1.0, zorder=3, solid_capstyle="butt", clip_on=False)
        ax.text(X_TEXT, y, text, ha="left", va="center", fontsize=FS, color=INK, zorder=6)
    ov = overlay(fig, H)
    fr.draw(ov, H)
    save(fig, "4_boards_actual_vs_expected.png")


if __name__ == "__main__":
    fig_mix()
    fig_explained()
    fig_boroughs()
    fig_boards()
