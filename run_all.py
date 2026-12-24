#!/usr/bin/env python3
"""Rebuild every table and figure.

    python3 run_all.py                     # from the frozen inputs in data/
    python3 run_all.py ~/Downloads         # first rebuild data/ from the app's request files in that folder
    python3 run_all.py ~/Downloads --pull  # also re-query the Register and the Census Bureau (district income)

Each step runs in this interpreter, in order: extract.py and pull_register.py when asked, then the question
scripts, the source check and the figures (figures_phone.py).
"""
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
STEPS = ["q1_answer_mix.py", "q2_copy_paste.py", "q3_flips.py", "q4_follow_through.py", "q5_omb.py",
         "q6_boards.py", "q7_reply_wording.py", "q8_inconsistent.py", "q9_agencies.py", "q10_boroughs.py", "q11_income.py",
         "q12_replies.py", "check_sources.py", "figures_phone.py"]


def run(script, *args):
    print(f"== {script} {' '.join(args)}".rstrip(), flush=True)
    sys.argv = [script, *args]
    runpy.run_path(os.path.join(HERE, script), run_name="__main__")


def main():
    args = sys.argv[1:]
    folders = [a for a in args if a != "--pull"]
    if folders:
        run("extract.py", folders[0])
    if "--pull" in args:
        run("pull_register.py")
        run("pull_categories.py")
        run("pull_income.py")
    for step in STEPS:
        run(step)


if __name__ == "__main__":
    main()
