"""Statistics of Section 3.5.2.

For n = W + L non-tie pairs, p_hat = W / n, z = 1.96:

  Wilson:  (p_hat + z^2/2n +- z sqrt(p_hat(1-p_hat)/n + z^2/4n^2)) / (1 + z^2/n)
  Sign test: two-sided exact binomial test of W ~ Bin(n, 1/2)
  Holm: sort the m p-values; p_(i)^adj = max_{j<=i} min(1, (m-j+1) p_(j))
  Equivalence: the 95% Wilson interval lies inside [0.45, 0.55]
"""
from __future__ import annotations

import math
import random

from scipy.stats import binomtest

from . import config as C


def counts(rows: list[dict], dim: str = "overall") -> tuple[int, int, int]:
    """(W, L, T) for X over Y from judge rows."""
    w = sum(r[dim] == "X" for r in rows)
    l = sum(r[dim] == "Y" for r in rows)
    return w, l, len(rows) - w - l


def wilson(w: int, n: int, z: float = C.WILSON_Z) -> tuple[float, float]:
    if n == 0:
        return math.nan, math.nan
    p = w / n
    den = 1 + z * z / n
    mid = p + z * z / (2 * n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (mid - half) / den, (mid + half) / den


def sign_test(w: int, l: int) -> float:
    n = w + l
    return binomtest(w, n, 0.5, alternative="two-sided").pvalue if n else math.nan


def holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        adj[i] = running
    return adj


def equivalent(ci: tuple[float, float], band=C.EQUIV_BAND) -> bool:
    return band[0] <= ci[0] and ci[1] <= band[1]


def summarize_comparison(rows: list[dict], dim: str = "overall") -> dict:
    w, l, t = counts(rows, dim)
    n = w + l
    ci = wilson(w, n)
    return {"W": w, "L": l, "T": t, "n": n,
            "pref": w / n if n else math.nan, "ci": ci,
            "tie_rate": t / len(rows) if rows else math.nan,
            "p": sign_test(w, l), "equivalent": equivalent(ci)}


def table_3_2(results: dict[tuple[str, str], list[dict]]) -> dict:
    """Primary comparisons get Holm-adjusted p within the summarizer; the
    secondary DOC-PLAN comparison is reported unadjusted."""
    out = {k: summarize_comparison(v) for k, v in results.items()}
    prim = [k for k in C.PRIMARY if k in out]
    for k, padj in zip(prim, holm([out[k]["p"] for k in prim])):
        out[k]["p_holm"] = padj
        out[k]["significant"] = padj < C.ALPHA
    return out


def paired_bootstrap(x: list[float], y: list[float], resamples: int = C.BOOTSTRAP_RESAMPLES,
                     seed: int = C.BOOTSTRAP_SEED) -> dict:
    """Mean difference x - y with a 95% percentile interval and a two-sided
    p-value (share of resampled differences on the other side of zero,
    doubled). x and y are per-article scores, here the three-run mean."""
    n = len(x)
    d = [a - b for a, b in zip(x, y)]
    obs = sum(d) / n
    rng = random.Random(seed)
    boots = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples))
    lo, hi = boots[int(0.025 * resamples)], boots[int(0.975 * resamples) - 1]
    if obs >= 0:
        p = 2 * sum(b <= 0 for b in boots) / resamples
    else:
        p = 2 * sum(b >= 0 for b in boots) / resamples
    return {"diff": obs, "ci": (lo, hi), "p": min(1.0, p)}


def cohen_kappa(a: list[str], b: list[str]) -> float:
    labels = sorted(set(a) | set(b))
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(k) / n) * (b.count(k) / n) for k in labels)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0
