"""UA-GGk interactive demo.

    streamlit run app.py

Pick a workload and the autoscalers to compare; the cluster simulator runs them on the same
requests and shows what each one does over time, plus what the final UA-GGk model "sees".
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from uagk.oracle import ServiceOracle, training_jobs, evaluate
from uagk.policies import make_policy
from uagk.simulator import Cluster, SimConfig, summarize
from uagk.workload import make_scenario, scenario_mean_load, make_jobs, MIX_DEFAULT

HERE = Path(__file__).resolve().parent
RES = HERE / "base_results" / "q2"

POLICIES = {
    "UA-GGk (final model)": ("v3", "#1f5fa8"),
    "Base (earlier model)": ("proposed", "#e07b39"),
    "FC-ACI (forecast + conformal)": ("bacc", "#9467bd"),
    "HPA (Kubernetes-style)": ("hpa", "#7f7f7f"),
    "Prototype v1": ("proto_rf", "#e8a0b4"),
    "Erlang-C (M/M/k)": ("erlang_c", "#2ca02c"),
    "Static": ("static", "#bcbd22"),
}
SCEN = {
    "Bursty (2.2x bursts, 45 s each)": "bursty",
    "Mix shift (job mix changes every 400 s)": "mixshift",
    "Diurnal (+/-50% sine wave)": "diurnal",
    "Steady (Poisson, 20 req/s)": "steady",
}

st.set_page_config(page_title="UA-GGk autoscaling demo", layout="wide")


# ------------------------------------------------------------------ simulation (cached)
@st.cache_resource(show_spinner=False)
def oracle(level: int):
    return ServiceOracle(level=level, seed=0).fit(training_jobs(0))


@st.cache_data(show_spinner=False, max_entries=64)
def simulate(scenario, policy, seed, cost, t_boot, horizon, level):
    cfg = SimConfig(horizon=float(horizon), t_scale=float(t_boot))
    jobs = make_scenario(scenario, np.random.default_rng(seed), cfg.horizon)
    pred = oracle(level).predict(jobs)
    k0 = math.ceil(scenario_mean_load(scenario) / 0.7)
    cfg.k0 = k0
    kw = {"wait_cost": cost} if policy in ("v3", "proposed") else {}
    pol = make_policy(policy, seed=seed, static_k=k0, **kw)
    log = []
    if policy == "v3":  # record what the model sees at every decision
        occ = pol._occupancy_load
        box = {}

        def occ_rec(obs, p, lam):
            v = occ(obs, p, lam)
            box["a_eff"] = v
            return v
        pol._occupancy_load = occ_rec
        dec = pol.decide

        def dec_rec(obs, p):
            box.clear()
            k = dec(obs, p)
            if pol.diag and pol.diag[-1][0] == obs.t:
                t, lam, ca2, cs2, kstar, eps = pol.diag[-1]
                log.append(dict(t=t, lam=lam, ca2=ca2, cs2=cs2, k_star=kstar, eps_q=eps,
                                regime_start=pol.seg_start, a_eff=box.get("a_eff"),
                                busy=obs.busy, queue=obs.queue_len, active=obs.active))
            return k
        pol.decide = dec_rec
    t0 = time.time()
    res = Cluster(jobs, pred, pol, cfg).run()
    s = summarize(res, cfg.t_sla)
    lo, hi = np.searchsorted(jobs.t_arr, cfg.warmup), np.searchsorted(jobs.t_arr, cfg.horizon)
    ta = jobs.t_arr[lo:hi]
    resp = np.where(res.dropped, np.inf, res.resp)
    b = np.arange(cfg.warmup, cfg.horizon, 20.0)
    idx = np.digitize(ta, b) - 1
    viol = pd.DataFrame({"w": idx, "v": resp > cfg.t_sla}).groupby("w").v.mean()
    win = pd.DataFrame({"t": b[viol.index.values] + 10, "pct": 100 * viol.values})
    kt = pd.DataFrame(res.k_trace, columns=["t", "active", "booting"])
    kt = kt[kt.t >= cfg.warmup]
    return dict(summary=s, k=kt, win=win, log=pd.DataFrame(log), secs=time.time() - t0,
                arrivals=jobs.t_arr, cs2_true=float(jobs.s_true.var() / jobs.s_true.mean() ** 2),
                warmup=cfg.warmup, horizon=cfg.horizon)


# ------------------------------------------------------------------ sidebar
st.sidebar.title("UA-GGk demo")
st.sidebar.caption("Uncertainty-aware G/G/k autoscaling with Random-Forest-predicted runtimes")
scen_label = st.sidebar.selectbox("Traffic", list(SCEN))
picked = st.sidebar.multiselect("Autoscalers to compare", list(POLICIES),
                                default=["UA-GGk (final model)", "Base (earlier model)",
                                         "FC-ACI (forecast + conformal)", "HPA (Kubernetes-style)"])
seed = st.sidebar.number_input("Random seed (a different workload sample)", 0, 999, 3)
with st.sidebar.expander("Advanced settings"):
    cost = st.select_slider("Cost weight c (UA-GGk, Base): higher = cheaper, more waiting",
                            [0.03, 0.1, 0.3, 1.0, 3.0], value=0.1)
    t_boot = st.select_slider("VM boot delay (s)", [0, 5, 10, 20, 30, 60], value=10)
    horizon = st.select_slider("Run length (simulated seconds)", [1200, 2400], value=2400)
    level = st.selectbox("Random-Forest features", [0, 3, 4],
                         format_func=lambda v: {0: "all features", 3: "job type only", 4: "none (worst case)"}[v])
go = st.sidebar.button("Run simulation", type="primary", use_container_width=True)
st.sidebar.markdown("---")
st.sidebar.caption("SLA: 95% of requests within 4 s. Control loop every 4 s. "
                   "Anshuman Jaiswal, Pranay Jain · mentor Dr. G. Lavanya · SRM IST")

params = (SCEN[scen_label], int(seed), float(cost), int(t_boot), int(horizon), int(level))
if go:
    st.session_state["params"], st.session_state["picked"] = params, picked
if "params" not in st.session_state:
    st.session_state["params"], st.session_state["picked"] = params, picked
P, picked_run = st.session_state["params"], st.session_state["picked"]

tab1, tab2, tab3, tab4 = st.tabs(["Live comparison", "Inside UA-GGk", "Real data (Alibaba trace)", "How it works"])

# ------------------------------------------------------------------ run
runs = {}
if picked_run:
    bar = st.progress(0.0, text="Simulating...")
    for i, lab in enumerate(picked_run):
        code, _ = POLICIES[lab]
        bar.progress(i / len(picked_run), text=f"Simulating {lab} ...")
        runs[lab] = simulate(P[0], code, *P[1:])
    bar.empty()

with tab1:
    st.subheader(f"{[k for k, v in SCEN.items() if v == P[0]][0]} — seed {P[1]}")
    if not runs:
        st.info("Pick at least one autoscaler in the sidebar and press **Run simulation**.")
    else:
        rows = []
        for lab, r in runs.items():
            s = r["summary"]
            rows.append(dict(Autoscaler=lab, **{"SLA violations (%)": 100 * s["sla_violation"],
                             "Total waiting (h)": s["total_wait_hours"], "VM-hours": s["vm_hours"],
                             "p95 latency (s)": s["p95"], "Meets SLA": "yes" if s["sla_violation"] <= 0.05 else "no"}))
        tbl = pd.DataFrame(rows)
        cols = st.columns(len(runs))
        best_wait = tbl["Total waiting (h)"].min()
        for c, row in zip(cols, rows):
            with c:
                st.markdown(f"**{row['Autoscaler']}**")
                ok = row["SLA violations (%)"] <= 5
                st.metric("SLA violations", f"{row['SLA violations (%)']:.2f}%",
                          "meets 5% target" if ok else "misses 5% target",
                          delta_color="normal" if ok else "inverse")
                st.metric("Total waiting", f"{row['Total waiting (h)']:.2f} h",
                          "lowest" if row["Total waiting (h)"] == best_wait else None, delta_color="off")
                st.metric("VM-hours (cost)", f"{row['VM-hours']:.2f}")
        r0 = next(iter(runs.values()))
        lo, hi = r0["warmup"], r0["horizon"]
        a = r0["arrivals"]
        bins = np.arange(lo, hi + 1, 10)
        arr = pd.DataFrame({"t": bins[:-1], "rate": np.histogram(a, bins)[0] / 10})
        dom = alt.Scale(domain=[float(lo), float(hi)])
        colors = alt.Scale(domain=list(runs), range=[POLICIES[l][1] for l in runs])
        ch_arr = alt.Chart(arr).mark_area(color="#bbbbbb", interpolate="step-after").encode(
            x=alt.X("t:Q", title=None, scale=dom), y=alt.Y("rate:Q", title="Arrivals / s")).properties(height=150)
        kk = pd.concat([r["k"].assign(policy=l) for l, r in runs.items()])
        ch_k = alt.Chart(kk).mark_line(interpolate="step-after", strokeWidth=1.6).encode(
            x=alt.X("t:Q", title=None, scale=dom), y=alt.Y("active:Q", title="VMs serving"),
            color=alt.Color("policy:N", scale=colors, legend=alt.Legend(orient="top", title=None)),
            tooltip=["policy", "t", "active", "booting"]).properties(height=230)
        ww = pd.concat([r["win"].assign(policy=l) for l, r in runs.items()])
        ch_v = alt.Chart(ww).mark_line(strokeWidth=1.6).encode(
            x=alt.X("t:Q", title="Time (s)", scale=dom), y=alt.Y("pct:Q", title="% requests > 4 s (20 s windows)", scale=alt.Scale(domain=[0, 100])),
            color=alt.Color("policy:N", scale=colors, legend=None), tooltip=["policy", "t", alt.Tooltip("pct:Q", format=".1f")]).properties(height=200)
        rule = alt.Chart(pd.DataFrame({"y": [5]})).mark_rule(strokeDash=[4, 4], color="black").encode(y="y:Q")
        st.altair_chart(ch_arr, use_container_width=True)
        st.altair_chart(ch_k.interactive(bind_y=False), use_container_width=True)
        st.altair_chart((ch_v + rule).interactive(bind_y=False), use_container_width=True)
        st.caption("Top: incoming requests. Middle: VMs serving (new VMs only serve after the boot delay). "
                   "Bottom: share of requests missing the 4 s SLA; dashed line = 5% target. Hover for values; scroll to zoom.")
        st.dataframe(tbl.style.format({"SLA violations (%)": "{:.2f}", "Total waiting (h)": "{:.3f}",
                                       "VM-hours": "{:.2f}", "p95 latency (s)": "{:.2f}"}), hide_index=True, use_container_width=True)
        st.caption(f"One workload sample (seed {P[1]}); the paper reports averages over 20 seeds. "
                   "Lower waiting can come from more VMs, so compare waiting and VM-hours together.")

with tab2:
    lab = "UA-GGk (final model)"
    if lab not in runs:
        st.info("Include **UA-GGk (final model)** in the comparison to see inside it.")
    else:
        r = runs[lab]
        lg = r["log"]
        lo, hi = r["warmup"], r["horizon"]
        lg = lg[lg.t >= lo]
        st.markdown("Every 4 s UA-GGk reads the system and decides how many VMs to run. These charts show its view at each decision.")
        a = r["arrivals"]
        bins = np.arange(lo, hi + 1, 4)
        true_rate = pd.DataFrame({"t": bins[:-1], "value": np.histogram(a, bins)[0] / 4, "series": "actual arrivals / s"})
        est = lg[["t", "lam"]].rename(columns={"lam": "value"}).assign(series="C2 estimate of rate (with safety margin)")
        dom = alt.Scale(domain=[float(lo), float(hi)])
        c1 = alt.Chart(pd.concat([true_rate, est])).mark_line(strokeWidth=1.3).encode(
            x=alt.X("t:Q", title=None, scale=dom), y=alt.Y("value:Q", title="requests / s"),
            color=alt.Color("series:N", legend=alt.Legend(orient="top", title=None),
                            scale=alt.Scale(domain=["actual arrivals / s", "C2 estimate of rate (with safety margin)"],
                                            range=["#bbbbbb", "#1f5fa8"]))).properties(height=200)
        # a change was detected when the regime starts after the window start (t - 30 s)
        win_s = SimConfig().window
        det = lg[lg.regime_start.notna() & (lg.regime_start > lg.t - win_s + 0.5) & (lg.regime_start > lo)]
        marks = det.assign(rs=det.regime_start.round(0))[["rs"]].drop_duplicates().rename(columns={"rs": "regime_start"})
        c1 = c1 + alt.Chart(marks).mark_rule(color="#d62728", opacity=0.6).encode(x=alt.X("regime_start:Q", scale=dom))
        st.markdown(f"**C2: change detection.** Red lines mark the {len(marks)} detected changes in traffic. After each one the rate is estimated only on the new regime, so bursts are seen within seconds. Some marks are false alarms caused by clumpy arrivals inside a traffic state; a false alarm only shortens the estimation window.")
        st.altair_chart(c1, use_container_width=True)
        k = lg[["t", "k_star"]].rename(columns={"k_star": "value"}).assign(series="VMs ordered (k*)")
        occ = lg[["t", "a_eff"]].dropna().rename(columns={"a_eff": "value"}).assign(series="C4: predicted busy VMs when new ones are ready")
        busy = lg[["t", "busy"]].rename(columns={"busy": "value"}).assign(series="actually busy VMs")
        c2 = alt.Chart(pd.concat([busy, occ, k])).mark_line(strokeWidth=1.3, interpolate="step-after").encode(
            x=alt.X("t:Q", title=None, scale=dom), y=alt.Y("value:Q", title="VMs"),
            color=alt.Color("series:N", legend=alt.Legend(orient="top", title=None),
                            scale=alt.Scale(domain=["actually busy VMs", "C4: predicted busy VMs when new ones are ready", "VMs ordered (k*)"],
                                            range=["#bbbbbb", "#2ca02c", "#1f5fa8"]))).properties(height=220)
        st.markdown("**C4: occupancy-aware load.** The planner sizes for the servers that will be busy when new VMs finish booting, not just the long-run average.")
        st.altair_chart(c2, use_container_width=True)
        cc1, cc2 = st.columns(2)
        with cc1:
            st.markdown("**C1: service variability $C_s^2$** used by the planner vs the true value of this workload")
            cs = lg[["t", "cs2"]].rename(columns={"cs2": "value"}).assign(series="UA-GGk estimate")
            tr = pd.DataFrame({"t": [lo, hi], "value": [r["cs2_true"]] * 2, "series": "true value"})
            st.altair_chart(alt.Chart(pd.concat([cs, tr])).mark_line().encode(
                x=alt.X("t:Q", title="Time (s)", scale=dom), y=alt.Y("value:Q", title="Cs²"),
                color=alt.Color("series:N", legend=alt.Legend(orient="top", title=None),
                                scale=alt.Scale(domain=["true value", "UA-GGk estimate"], range=["#d62728", "#1f5fa8"]))).properties(height=200), use_container_width=True)
        with cc2:
            st.markdown("**C3: adaptive SLA budget** $\\varepsilon_q$: shrinks after observed violations, relaxes when the SLA is comfortably met")
            st.altair_chart(alt.Chart(lg).mark_line(color="#9467bd").encode(
                x=alt.X("t:Q", title="Time (s)", scale=dom), y=alt.Y("eps_q:Q", title="queueing budget ε_q", scale=alt.Scale(type="log"))
            ).properties(height=200), use_container_width=True)
        st.markdown("**Prediction quality.** How well each way of estimating $C_s^2$ recovers the truth on held-out jobs (synthetic workload, current feature setting):")
        o = evaluate(oracle(P[5]), make_jobs(np.random.default_rng(5), np.zeros(15000), MIX_DEFAULT))
        st.dataframe(pd.DataFrame([{"True Cs²": o["cs2_true"], "Naive (point predictions)": o["cs2_naive"],
                                    "Log-normal correction": o["cs2_corrected"], "C1 (ours)": o["cs2_empirical"],
                                    "R² (log runtime)": o["r2_log"]}]).round(3), hide_index=True)

with tab3:
    st.markdown("Results of the real-data study on the public **Alibaba cluster-trace-v2018** "
                "(13.3 million tasks over 8 days). The Random Forest was trained on days 0–1 and tested on days 2–7.")
    if not RES.exists():
        st.warning("Result files not found (base_results/q2).")
    else:
        names = {"static": "Static", "hpa": "HPA", "bacc": "FC-ACI", "proto_rf": "Prototype v1", "proposed": "Base",
                 "v3": "UA-GGk (final)", "v3_noC1": "UA-GGk − C1", "v3_noC2": "UA-GGk − C2", "v3_noC3": "UA-GGk − C3", "v2": "UA-GGk − C4"}
        to = pd.read_csv(RES / "trace_oracle_interactive.csv", index_col=0).mean()
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("True service Cs²", f"{to.cs2_true:.0f}")
        m2.metric("Naive estimate", f"{to.cs2_naive:.1f}", f"{to.cs2_true / to.cs2_naive:.0f}× too small", delta_color="inverse")
        m3.metric("Log-normal correction", f"{to.cs2_corrected:.0f}", f"{to.cs2_corrected / to.cs2_true:.0f}× too large", delta_color="inverse")
        m4.metric("C1 (ours)", f"{to.cs2_empirical:.0f}", f"within {100 * abs(to.cs2_empirical / to.cs2_true - 1):.0f}%", delta_color="off")
        for reg, f1, f2, sw1, sw2, note in [
            ("Batch regime: real time, 60 s VM boot", "trace_batch.csv", "trace_batch_v3.csv", "trace_batch_sweep.csv", "trace_batch_sweep_v3.csv",
             "UA-GGk waits 39–52% less than HPA at equal cost, and beats the earlier model on both waiting and cost."),
            ("Interactive regime: time-compressed 175×, 10 s boot, 4 s SLA", "trace_interactive.csv", "trace_interactive_v3.csv",
             "trace_interactive_sweep.csv", "trace_interactive_sweep_v3.csv",
             "Honest limitation: with extremely heavy-tailed runtimes, HPA and FC-ACI are more cost-efficient here.")]:
            st.markdown(f"#### {reg}")
            d = pd.concat([pd.read_csv(RES / f1), pd.read_csv(RES / f2)])
            d = d[d.policy.isin(names)]
            g = d.groupby("policy")[["sla_violation", "total_wait_hours", "vm_hours"]].mean().reset_index()
            g["Autoscaler"] = g.policy.map(names)
            g["SLA violations (%)"] = 100 * g.sla_violation
            order = ["v3", "proposed", "bacc", "hpa", "proto_rf", "static", "v3_noC1", "v3_noC2", "v3_noC3", "v2"]
            g = g.set_index("policy").loc[[p for p in order if p in set(g.policy)]].reset_index()
            s = pd.concat([pd.read_csv(RES / sw1), pd.read_csv(RES / sw2)])
            s["knob"] = s.wait_cost.fillna(s.target_util)
            s = s[s.policy.isin(["hpa", "bacc", "proposed", "v3"])].groupby(["policy", "knob"])[["vm_hours", "total_wait_hours"]].mean().reset_index()
            s["Autoscaler"] = s.policy.map(names)
            cA, cB = st.columns([1, 1])
            with cA:
                st.dataframe(g[["Autoscaler", "SLA violations (%)", "total_wait_hours", "vm_hours"]].rename(
                    columns={"total_wait_hours": "Total waiting (h)", "vm_hours": "VM-hours"}).round(2), hide_index=True, use_container_width=True)
            with cB:
                st.altair_chart(alt.Chart(s).mark_line(point=True).encode(
                    x=alt.X("vm_hours:Q", title="VM-hours (cost)", scale=alt.Scale(zero=False)),
                    y=alt.Y("total_wait_hours:Q", title="Total waiting (h, log)", scale=alt.Scale(type="log")),
                    color=alt.Color("Autoscaler:N", legend=alt.Legend(orient="top", title=None),
                                    scale=alt.Scale(domain=["UA-GGk (final)", "Base", "FC-ACI", "HPA"],
                                                    range=["#1f5fa8", "#e07b39", "#9467bd", "#9a9a9a"])),
                    tooltip=["Autoscaler", "knob", "vm_hours", "total_wait_hours"]).properties(height=330,
                    title="Cost vs waiting as each policy's knob varies (lower-left is better)"), use_container_width=True)
            st.caption(note)

with tab4:
    st.markdown("### The problem")
    st.markdown("Every 4 s, choose the number of VMs $k(t)$ that minimises total waiting time plus VM cost, "
                "while at least 95% of requests finish within 4 s. Requests arrive in bursts, their runtimes are unknown in advance "
                "(a Random Forest predicts them), and new VMs need 10 s before they can serve.")
    st.latex(r"\min_{k(\cdot)} \int \big(\lambda\,\mathbb{E}[W_B+W_q] + c\,k(t)\big)\,dt \quad\text{s.t.}\quad \Pr(W_{\mathrm{total}}>4\,\mathrm{s})\le 5\%")
    st.markdown("### The four components of UA-GGk")
    st.markdown("**C1 — prediction uncertainty in service variability.** Planners that use only predicted runtimes miss the predictor's error. "
                "By the law of total variance:")
    st.latex(r"C_s^2=\frac{\mathrm{Var}(\hat S(x))+\mathbb{E}[\hat\sigma^2(x)]}{\mathbb{E}[\hat S(x)]^2}")
    st.markdown("Both terms are estimated by Random Forests directly in seconds, with no log-normal assumption.")
    st.markdown("**C2 — change-aware traffic estimation.** A likelihood-ratio test finds the latest change in arrival rate or predicted work; "
                "λ, $C_a^2$ and $C_s^2$ are estimated only since then, with a safety margin on λ.")
    st.latex(r"\Lambda(s)=n_1\log\tfrac{n_1}{T_1}+n_2\log\tfrac{n_2}{T_2}-n\log\tfrac{n}{w}")
    st.markdown("**C3 — adaptive conformal SLA control.** The SLA budget is corrected from observed violations, so a wrong queueing formula cannot silently break the SLA:")
    st.latex(r"\varepsilon_q\leftarrow \varepsilon_q+\gamma\,(\varepsilon^\star n_t - v_t)")
    st.markdown("**C4 — occupancy-aware load.** Size for the servers that will be busy when new VMs are ready (exact $M/G/\\infty$ transient mean):")
    st.latex(r"a_{\mathrm{eff}}=\sum_{i\ \mathrm{in\ service}}\Pr(S_i>\alpha_i+H\mid S_i>\alpha_i)+\lambda\,\mathbb{E}[\min(S,H)]")
    st.markdown("These feed the G/G/k queueing model (Erlang-C with the Allen–Cunneen correction), and the planner picks the $k$ "
                "with the least waiting-plus-cost among those that meet the SLA.")
    st.markdown("The full method, proofs and results are in `paper/paper.pdf`.")
