"""Audit strict prefix failures on exactly the matched train_dev panel."""

from pathlib import Path
from farstop_plan import CONTROL
from pipeline import check, sha
from prefix_pairs import extract, compare, ANCHOR


def report(candidate):
    p, a = extract("CW", "anchor", ANCHOR)
    p2, b = extract("HW", "halfstop", CONTROL)
    p3, c = extract("IW", "farstop", candidate)
    check(p == p2 == p3, "different panels")
    return dict(
        script=sha(Path(__file__)),
        control=CONTROL,
        anchor=ANCHOR,
        candidate=candidate,
        halfstop_vs_anchor=compare(a, b),
        farstop_vs_anchor=compare(a, c),
        farstop_vs_halfstop=compare(b, c),
    )
