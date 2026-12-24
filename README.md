# How City agencies answer Community Board budget requests

This repo holds the code and data behind the Substack post "How Do City Agencies Respond to Community Board Budget Requests?". It compares the answers that City agencies gave to Community Boards' FY2026 and FY2027 budget requests (7,629 in all) by agency, borough, and board. The `*_facts.json` files in `tables/` have the numbers the post cites.

The requests and answers come from my [app on Community Board budget requests](https://nyc-cb-budget-requests.vercel.app), whose code is in a [separate repo](https://github.com/michaelzoorob/nyc-cb-budget-requests). This repo keeps a frozen copy of the fields it uses, so the post's numbers don't change when the app does.

## How to run

`python3 run_all.py` rebuilds every table and figure from the files in `data/`. The scripts need Python 3 and the packages in `requirements.txt`, which lists the versions I used. Every output is committed, and a second run gives the same files.

Two options rebuild `data/` first.

- `python3 run_all.py DATA_DIR` reads the app's request files, one CSV per fiscal year from FY2020 to FY2027 (named like "CB FY2027 Requests (all boards, detailed, 2-stage).csv"), from the folder `DATA_DIR`.
- `python3 run_all.py DATA_DIR --pull` also downloads the Register's replies, the request categories, and district incomes again.

## Sources

| Data | Source | Version used |
|---|---|---|
| Requests and agency answers | The Statements of Community District Needs that the Department of City Planning (DCP) [publishes for each board](https://github.com/NYCPlanning/labs-cd-needs-statements), as compiled for the app | FY2026 and FY2027 (FY2020 to FY2025 only for `contact_line_by_year.csv` and one column of `requests.csv.gz`) |
| Answers for 12 boards in FY2026 (11 in the Bronx, plus Manhattan Community Board 7), and the Office of Management and Budget's (OMB) responses | [Register of Community Board Budget Requests](https://data.cityofnewyork.us/d/vn4m-mk4t) (vn4m-mk4t), as compiled for the app | The agency and Executive Budget rounds for FY2026 and FY2027 |
| Replies used to check the app's, and DCP's category for each request | The same Register | Publications 20250116 and 20270217 (the Register's stamp for the February 2026 round) |
| District median household income | Census Bureau, American Community Survey [table B19013](https://www2.census.gov/programs-surveys/acs/summary_file/2024/table-based-SF/data/5YRData/), for the Public Use Microdata Area that covers each district | 2020-2024 5-year estimates |

## Files in `data/`

- `requests.csv.gz` has one row per request, with its board, agency, type (capital or expense), and standard reply, plus ids and flags for the text of its answer. The top of `extract.py` describes each column. The file does not have the text of any request or answer, because some answers name agency staff or give contact details.
- `texts.csv` has the text of each reply or OMB sentence used for 5 or more requests in a year. `examples.csv` has the text of the 15 example requests that `q3_flips.py` quotes. Emails and phone numbers are masked in both.
- `tailored_by_size.csv` compares agencies' specific answers in samples of 30 requests, and `contact_line_by_year.csv` counts answers with the sentence that tells a board to contact the agency.
- `register_*.csv` and `district_income.csv` come from the Register and the Census Bureau. `inputs.json` lists the size and SHA-256 of each of the app's request files.

## Scripts

| Script | What it does |
|---|---|
| `extract.py` | Builds the request files in `data/` from the app's request files |
| `pull_register.py`, `pull_categories.py`, `pull_income.py` | Download the Register's replies, DCP's request categories, and district incomes |
| `common.py` | The six standard replies, agency names, and helpers that the other scripts share |
| `q1_answer_mix.py` | Standard replies by agency |
| `q2_copy_paste.py` | Answers that agencies gave word for word to many requests, and the stock answer |
| `q3_flips.py` | Agencies whose replies changed the most from FY2026 to FY2027 |
| `q4_follow_through.py` | FY2026 and FY2027 replies to requests made in both years |
| `q5_omb.py` | What OMB's responses add to the agencies' answers |
| `q6_boards.py` | Each board's share of "can accommodate" replies against its expected share |
| `q7_reply_wording.py` | The same sentences under different replies, and Transportation's replies by borough |
| `q8_inconsistent.py` | Explanations that an agency gave under different replies |
| `q9_agencies.py` | Replies and explanations for agencies with 30 or more FY2027 requests |
| `q10_boroughs.py` | Differences between boroughs within each agency |
| `q11_income.py` | Boards' "can accommodate" shares against district income |
| `q12_replies.py` | Other numbers in the post, and the tables behind its first three charts |
| `check_sources.py` | Compares the app's replies with the Register's |
| `figures_phone.py` | The post's four charts, in `figures/phone/` |

Each script writes its tables to `tables/`.

## Definitions

- **Standard reply.** Since FY2026, DCP asks agencies to open each answer with one of six replies, such as "Agency supports and can accommodate." The scripts read the reply from the answer's first words.
- **Stock answer.** "Agency does not support and cannot accommodate. Please contact the agency directly and promptly for more information.", ignoring case, spaces, and punctuation.
- **Explained answer.** An answer with text after its standard reply, besides the sentence that tells the board to contact the agency.
- **Specific answer** (`expl_tailored`). An answer with at least one sentence of five or more words that the agency did not use in any other answer that year. I mask names, places, and numbers first, and I count near matches as repeats.
- **Expected share.** For each of a board's requests, I take the share of "can accommodate" replies that the agency gave to the same type of request (capital or expense) from the other 58 boards. The board's expected share is the average. `q6_boards.py` compares the gaps between actual and expected shares with 2,000 simulations in which boards differ only by chance.
- **Borough tests.** `q10_boroughs.py` compares each borough with the share I'd expect if the agency had answered every request in the same category and of the same type at the same rate. It then shuffles which borough each board belongs to 50,000 times.
- **Requests made in both years.** The app links a board's requests across years by their text. For reworded requests, it uses links judged by an LLM (Claude Sonnet), as its [write-up of the method](https://github.com/michaelzoorob/nyc-cb-budget-requests/tree/cd625f9c70f4bee1c67f5680ce700ebd5cfb8cd1/label_repeats) describes.

## Caveats

- The Register's FY2026 round uses only four of the six standard replies. The 12 boards whose FY2026 answers come from it therefore did not receive any "already been completed" or "does not understand" replies.
- Bronx Community Board 12 does not have any FY2026 answers, so the comparisons between boards leave it out for that year.
