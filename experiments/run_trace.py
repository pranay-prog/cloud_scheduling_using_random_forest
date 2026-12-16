"""E6: trace-driven evaluation on Alibaba cluster-trace-v2018 batch_task.

  python experiments/run_trace.py path/to/batch_task.csv [--days 2 3 ...] [--seeds 3] [--procs 8]
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from uagk.trace import load_trace, train_jobs, test_jobs, TraceOracle, DAY  # noqa: E402
from uagk.oracle import evaluate  # noqa: E402
from uagk.policies import make_policy  # noqa: E402
from uagk.simulator import Cluster, SimConfig, summarize  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results"
POLICIES = ["static", "hpa", "bacc", "proto_rf", "proposed", "v2", "v2_noC1", "v2_noC2", "v2_noC3",
            "v3", "v3_noC1", "v3_noC2", "v3_noC3"]
REGIMES = {
    # interactive: trace compressed 175x (mean runtime ~0.5 s); same controller settings as the
    # synthetic study (4 s loop, 10 s boot, 4 s SLA); 2,400 s runs = 4.9 trace days
    "interactive": dict(compress=175.0, p=0.013, starts=[2.0, 4.5],
                        cfg=dict(horizon=2400.0, warmup=300.0, k_max=250, b_max=200000)),
    # batch: real time, 60 s boot, 30 s loop, 720 s SLA, one trace day per run
    "batch": dict(compress=1.0, p=0.02, starts=[2, 3, 4, 5, 6, 7],
                  cfg=dict(horizon=DAY, warmup=3600.0, t_ctrl=30.0, t_scale=60.0, t_sla=720.0,
                           window=600.0, k_max=250, q_max=2000, b_max=200000)),
}
_G = {}


def _init(csv, cache, regime, train_days):
    df = load_trace(csv, cache)
    R = REGIMES[regime]
    _G.update(df=df, R=R, oracle=TraceOracle(seed=0).fit(train_jobs(df, train_days, compress=R["compress"])))
    tr = df[(df.t >= DAY) & (df.t < train_days * DAY)]
    _G["static_k"] = math.ceil(len(tr) / ((train_days - 1) * DAY) * R["p"] * tr.dur.mean() / 0.7)


def _run(job):
    policy, day, seed, kw = job if len(job) == 4 else (*job, {})
    t0 = time.time()
    R = _G["R"]
    cfg = SimConfig(**R["cfg"])
    jobs = test_jobs(_G["df"], day, R["p"], seed, horizon=cfg.horizon, compress=R["compress"])
    pred = _G["oracle"].predict(jobs)
    cfg.k0 = _G["static_k"]
    pol = make_policy(policy, seed=seed, static_k=_G["static_k"], **kw)
    res = Cluster(jobs, pred, pol, cfg).run()
    out = summarize(res, cfg.t_sla)
    out.update(policy=policy, day=day, seed=seed, n_test=len(jobs), runtime_s=round(time.time() - t0, 1), **kw)
    if hasattr(pol, "diag") and pol.diag:
        d = np.array(pol.diag)
        out["mean_cs2_est"] = float(d[:, 3].mean())
        if d.shape[1] > 5 and getattr(pol, 's', None) is not None and pol.s.aci_gamma > 0:
            out["frac_eps_at_lo"] = float(np.mean(d[:, 5] <= pol.s.aci_lo * 1.0001))
    out["cs2_true"] = float(jobs.s_true.var() / jobs.s_true.mean() ** 2)
    out["floor"] = float(np.mean(jobs.s_true[jobs.t_arr >= cfg.warmup] > cfg.t_sla))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--cache", default=None)
    ap.add_argument("--regime", default="interactive", choices=list(REGIMES))
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--sweep", action="store_true", help="cost-weight / utilisation sweep")
    ap.add_argument("--sweep-policies", default="proposed,v2")
    ap.add_argument("--no-sweep-baselines", dest="sweep_baselines", action="store_false")
    ap.add_argument("--train-days", type=float, default=2.0)
    ap.add_argument("--policies", default=",".join(POLICIES))
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--out", default=str(OUT / "trace.csv"))
    a = ap.parse_args()
    R = REGIMES[a.regime]
    if not a.sweep:
        df = load_trace(a.csv, a.cache)
        o = TraceOracle(seed=0).fit(train_jobs(df, a.train_days, compress=R["compress"]))
        q = {d: evaluate(o, test_jobs(df, d, 0.2, 0, horizon=DAY / R["compress"], compress=R["compress"]))
             for d in range(2, 8)}
        pd.DataFrame(q).T.to_csv(Path(a.out).with_name(f"trace_oracle_{a.regime}.csv"))
        print("oracle (held-out days):", {d: {k: round(float(v), 3) for k, v in r.items()} for d, r in q.items()}, flush=True)
        jobs = [(p, d, s) for s in range(a.seeds) for d in R["starts"] for p in a.policies.split(",")]
    else:
        jobs = [(p, d, s, {"wait_cost": c}) for s in range(a.seeds) for d in R["starts"]
                for p in a.sweep_policies.split(",") for c in [0.03, 0.1, 0.3, 1.0, 3.0]]
        if not a.sweep_baselines:
            jobs = [j for j in jobs if j[0] not in ("hpa", "bacc")]
        jobs += [("hpa", d, s, {"target_util": u}) for s in range(a.seeds) for d in R["starts"]
                 for u in [0.5, 0.6, 0.7, 0.8, 0.9]]
        jobs += [("bacc", d, s, {"target_util": u}) for s in range(a.seeds) for d in R["starts"]
                 for u in [0.5, 0.6, 0.7, 0.8, 0.9]]
    t0 = time.time()
    with Pool(a.procs, initializer=_init, initargs=(a.csv, a.cache, a.regime, a.train_days)) as pool:
        rows = pool.map(_run, jobs, chunksize=1)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print(f"trace: {len(rows)} runs in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
