"""E7: distribution-free runtime bounds from Random-Forest moments (Chebyshev / Cantelli).

For each request with predicted conditional mean m(x) and variance v(x), Cantelli's one-sided
Chebyshev inequality gives, for any distribution with that mean and variance,
    P(S >= m + t) <= v / (v + t^2)   =>   P(S >= m + sqrt(v (1 - d) / d)) <= d.
We check on held-out jobs how often runtimes exceed each upper bound (should be <= d), compared with
the usual parametric bounds, overall and within each job type, and how tight each bound is.
We also bound the irreducible SLA floor P(S > T) per request and compare with the observed floor.

    python experiments/runtime_bounds.py [path/to/batch_task.csv] [--cache trace_cache.npz]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from uagk.oracle import ServiceOracle, training_jobs  # noqa: E402
from uagk.workload import make_jobs, MIX_DEFAULT  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "base_results" / "q2"
DELTAS = (0.10, 0.05, 0.01)


def bounds(p, d):
    """Upper (1-d) runtime bounds for every request."""
    sd_e = np.sqrt(np.maximum(p.var_e, 0.0))
    sd_l = np.sqrt(np.maximum(p.var, 0.0))
    k = np.sqrt((1 - d) / d)
    z = norm.ppf(1 - d)
    return {
        "Cantelli, C1 moments (ours)": p.mean_e + k * sd_e,
        "Cantelli, log-normal moments": p.mean + k * sd_l,
        "Gaussian, C1 moments": p.mean_e + z * sd_e,
        "Log-normal quantile": np.exp(p.mu + z * np.sqrt(p.s2)),
        "Empirical ratio quantile (C1)": p.mean_e * np.quantile(p.z_pool, 1 - d),
    }


def floor_bound(p, T):
    """Cantelli bound on P(S > T), per request, averaged (upper bound on the SLA floor)."""
    gap = T - p.mean_e
    v = np.maximum(p.var_e, 0.0)
    b = np.where(gap > 0, v / (v + gap ** 2), 1.0)
    return float(b.mean())


def evaluate(name, S, p, groups, T, rows, frows):
    for d in DELTAS:
        for meth, b in bounds(p, d).items():
            exc = S > b
            g = pd.Series(exc).groupby(groups).mean()
            rows.append(dict(data=name, delta=d, method=meth, exceed=float(exc.mean()),
                             worst_group=float(g.max()), n_groups=int(len(g)),
                             tightness=float(np.median(b) / np.median(S)),
                             mean_bound_over_mean_S=float(np.mean(b) / np.mean(S))))
    frows.append(dict(data=name, T=T, observed=float(np.mean(S > T)), cantelli_bound=floor_bound(p, T)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="?")
    ap.add_argument("--cache", default=None)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows, frows = [], []
    for lv, nm in [(0, "Synthetic (all features)"), (3, "Synthetic (job type only)"), (4, "Synthetic (no features)")]:
        for seed in range(5):
            o = ServiceOracle(level=lv, seed=seed).fit(training_jobs(seed))
            t = make_jobs(np.random.default_rng(100 + seed), np.zeros(20000), MIX_DEFAULT)
            evaluate(f"{nm}|{seed}", t.s_true, o.predict(t), t.jtype, 4.0, rows, frows)
    if a.csv:
        from uagk.trace import load_trace, train_jobs, test_jobs, TraceOracle
        df = load_trace(a.csv, a.cache)
        o = TraceOracle(seed=0).fit(train_jobs(df, 2.0))
        for day in range(2, 8):
            j = test_jobs(df, day, 0.2, 0)
            grp = (j.X[:, :4].argmax(1) * 10 + j.X[:, 4:10].argmax(1))
            evaluate(f"Alibaba (held-out days)|{day}", j.s_true, o.predict(j), grp, 720.0, rows, frows)
    r = pd.DataFrame(rows)
    r["dataset"] = r.data.str.split("|").str[0]
    f = pd.DataFrame(frows)
    f["dataset"] = f.data.str.split("|").str[0]
    r.to_csv(OUT / "runtime_bounds.csv", index=False)
    f.to_csv(OUT / "floor_bounds.csv", index=False)
    pd.set_option("display.width", 220)
    print(r.groupby(["dataset", "delta", "method"])[["exceed", "worst_group", "tightness"]].agg(["mean", "max"]).round(4).to_string())
    print(f.groupby("dataset")[["T", "observed", "cantelli_bound"]].mean().round(4).to_string())


if __name__ == "__main__":
    main()
