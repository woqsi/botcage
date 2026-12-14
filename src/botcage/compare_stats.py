# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""The statistics behind compare's labels (0.2 SPEC §5): exact Fisher, Holm, labels and k needed.

Everything is exact: integer hypergeometric weights and Fractions. Floats appear only at output.
"""

from __future__ import annotations

from fractions import Fraction
from math import comb

ALPHA = Fraction(1, 20)
K_MAX = 100

LIKELY_REAL = "likely_real"
CANT_TELL = "cant_tell"
AA_DIFFERS = "cant_tell_aa_differs"
NO_AA = "cant_tell_no_aa"
TOO_FEW = "cant_tell_too_few"
SAME_RATE = "same_rate"

LABEL_TEXT = {
    LIKELY_REAL: "likely real",
    CANT_TELL: "can't tell",
    AA_DIFFERS: "can't tell (A differs from itself)",
    NO_AA: "can't tell (no A/A)",
    TOO_FEW: "can't tell (too few completed runs)",
    SAME_RATE: "same rate",
}


def fisher(a: int, n_a: int, b: int, n_b: int) -> Fraction:
    """Two-sided Fisher exact test on [[a, n_a - a], [b, n_b - b]].

    The sum of the probabilities of every table with the same margins whose probability is
    <= the observed one. Weights are compared as integers, so there's no float tolerance.
    """
    if not (0 <= a <= n_a and 0 <= b <= n_b) or n_a == 0 or n_b == 0:
        raise ValueError("bad table")
    s = a + b
    n = n_a + n_b
    lo, hi = max(0, s - n_b), min(s, n_a)

    def w(x: int) -> int:
        return comb(n_a, x) * comb(n_b, s - x)

    observed = w(a)
    total = sum(w(x) for x in range(lo, hi + 1) if w(x) <= observed)
    return Fraction(total, comb(n, s))


def holm(pvalues: list[Fraction]) -> list[Fraction]:
    """Holm-Bonferroni adjusted p-values, in the input order.

    p_adj(i) = max over j <= i of min(1, (m - j + 1) * p(j)), with p sorted ascending.
    """
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    out: list[Fraction] = [Fraction(0)] * m
    running = Fraction(0)
    for j, i in enumerate(order, start=1):
        running = max(running, min(Fraction(1), (m - j + 1) * pvalues[i]))
        out[i] = running
    return out


def scale(count: int, n: int, k: int) -> int:
    """floor(count/n * k + 1/2), exactly: round half up."""
    x = Fraction(count, n) * k + Fraction(1, 2)
    return x.numerator // x.denominator


def k_needed(a: int, n_a: int, b: int, n_b: int, k: int, family: list[Fraction], index: int) -> int | str:
    """The smallest K' in K+1..100 at which these rates would give a Holm-adjusted p < 0.05.

    `family` holds the raw p(A,B) of the test's differing features; `index` is this feature's place in it.
    Returns an int, or ">100".
    """
    for kk in range(k + 1, K_MAX + 1):
        aa, bb = scale(a, n_a, kk), scale(b, n_b, kk)
        p = fisher(aa, kk, bb, kk)
        trial = list(family)
        trial[index] = p
        if holm(trial)[index] < ALPHA:
            return kk
    return ">100"


def label(n_a: int, n_b: int, n_a2: int | None, a: int, b: int, aa_on: bool,
          p_aa: Fraction | None, p_adj: Fraction | None) -> str:
    """Label precedence, 0.2 SPEC §5: the first rule that applies."""
    if n_a < 2 or n_b < 2 or (aa_on and (n_a2 is None or n_a2 < 2)):
        return TOO_FEW
    if Fraction(a, n_a) == Fraction(b, n_b):
        return SAME_RATE
    if not aa_on:
        return NO_AA
    if p_aa is not None and p_aa < ALPHA:
        return AA_DIFFERS
    if p_adj is not None and p_adj < ALPHA:
        return LIKELY_REAL
    return CANT_TELL
