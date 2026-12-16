"""Watch the autoscalers on one workload.

    python show_run.py                      # bursty traffic, opens a chart window
    python show_run.py --scenario mixshift  # steady | diurnal | bursty | mixshift
    python show_run.py --seed 7 --save run.png

Runs HPA, FC-ACI, Base and the final UA-GGk model on the same 35-minute workload, prints
SLA violations / total waiting / VM-hours for each, and plots arrivals, VMs and SLA misses over time.
"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--scenario", default="bursty", choices=["steady", "diurnal", "bursty", "mixshift"])
ap.add_argument("--seed", type=int, default=3)
ap.add_argument("--save", default="")
A = ap.parse_args()
import numpy as np, matplotlib
if A.save: matplotlib.use("Agg")
import matplotlib.pyplot as plt
from uagk.oracle import ServiceOracle, training_jobs
from uagk.policies import make_policy
from uagk.simulator import Cluster, SimConfig, summarize
from uagk.workload import make_scenario, scenario_mean_load
cfg = SimConfig(); seed = A.seed
print(f"Running 4 autoscalers on {A.scenario} traffic (seed {seed}) ...")
jobs = make_scenario(A.scenario, np.random.default_rng(seed), cfg.horizon)
pred = ServiceOracle(seed=0).fit(training_jobs(0)).predict(jobs)
k0 = int(np.ceil(scenario_mean_load(A.scenario) / 0.7)); cfg.k0 = k0
runs = {}
for p, lab, col in [("hpa", "HPA (Kubernetes-style)", "#7f7f7f"), ("bacc", "FC-ACI (forecast + conformal)", "#9467bd"),
                    ("proposed", "Base (earlier model)", "#e07b39"), ("v3", "UA-GGk (final model)", "#1f5fa8")]:
    pol = make_policy(p, seed=seed, static_k=k0)
    r = Cluster(jobs, pred, pol, cfg).run(); s = summarize(r, cfg.t_sla)
    runs[p] = (lab, col, r, s)
    print(f"{lab:32s} SLA violations {100*s['sla_violation']:5.2f}%   total waiting {s['total_wait_hours']:6.2f} h   VM-hours {s['vm_hours']:5.2f}")
t = jobs.t_arr; lo = cfg.warmup
fig, ax = plt.subplots(3, 1, figsize=(12, 8.5), sharex=True)
b = np.arange(lo, cfg.horizon + 1, 10)
ax[0].bar(b[:-1], np.histogram(t, b)[0] / 10, width=10, color="#c9c9c9", align="edge")
ax[0].set_ylabel("Arrivals / s"); ax[0].set_title(f"{A.scenario.capitalize()} traffic: what each autoscaler does (one 35-minute run)")
for p, (lab, col, r, s) in runs.items():
    kt = r.k_trace; m = kt[:, 0] >= lo
    ax[1].step(kt[m, 0], kt[m, 1], where="post", color=col, lw=1.4, label=lab)
    sl = slice(np.searchsorted(t, lo), np.searchsorted(t, cfg.horizon))
    ta, resp = t[sl], np.where(r.dropped, np.inf, r.resp)
    viol = [np.mean(resp[(ta >= x) & (ta < x + 20)] > cfg.t_sla) * 100 if np.any((ta >= x) & (ta < x + 20)) else np.nan for x in b[:-1]]
    ax[2].plot(b[:-1] + 5, viol, color=col, lw=1.3, label=f"{lab}: {100*s['sla_violation']:.1f}% overall")
ax[1].set_ylabel("VMs serving"); ax[1].legend(fontsize=8, ncol=2, loc="upper left")
ax[2].axhline(5, ls="--", c="k", lw=1); ax[2].set_ylabel("% requests > 4 s\n(20 s windows)")
ax[2].set_xlabel("Time (s)"); ax[2].legend(fontsize=8, ncol=2, loc="upper left"); ax[2].set_ylim(0, 100)
for a in ax: a.grid(alpha=.3)
plt.tight_layout()
if A.save:
    plt.savefig(A.save, dpi=150); print("saved", A.save)
else:
    plt.show()
