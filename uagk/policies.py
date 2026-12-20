"""Scaling policies: the proposed planner, its ablations and baselines.

All model-based policies share the same actuation (step 10): scale up straight
to k*, scale down only after `down_patience` consecutive intervals with a lower
target, to the largest target seen in that period. This keeps the comparison
about the capacity model, not the actuator.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from .queueing import erlang_c_all
from .simulator import Obs


class Hysteresis:
    def __init__(self, down_patience: int = 3):
        self.p = down_patience
        self.pending = []

    def apply(self, target, current):
        if target >= current:
            self.pending = []
            return target
        self.pending.append(target)
        if len(self.pending) >= self.p:
            t = max(self.pending)
            self.pending = []
            return t
        return current


class StaticPolicy:
    name = "static"

    def __init__(self, k):
        self.k = k

    def decide(self, obs: Obs, pred):
        return self.k


class HPAPolicy:
    """Kubernetes-HPA-style utilisation targeting: k = ceil(k * util / target)."""
    name = "hpa"

    def __init__(self, target_util=0.7, down_patience=3):
        self.target = target_util
        self.h = Hysteresis(down_patience)

    def decide(self, obs: Obs, pred):
        current = obs.active + obs.booting - obs.retiring
        util = obs.util
        if obs.queue_len > 0:
            util = max(util, 1.0)
        desired = math.ceil(max(obs.active, 1) * util / self.target)
        desired = max(desired, obs.active if obs.queue_len > 0 else 0)
        return self.h.apply(desired, current)


class ForecastACIPolicy:
    """Baseline in the style of BACC (Liu et al., arXiv 2606.20575): a workload forecaster whose
    upper bound is calibrated online with adaptive conformal inference, then utilisation sizing.

    Holt's linear forecast of the per-interval arrival rate; ACI on the relative forecast error gives
    an upper bound lam_up with target coverage 1 - alpha; k = ceil(lam_up * E[S] / u_target), with
    E[S] the RF mean of recent arrivals (same predictor as the model policies). BACC's PI
    violation-budget controller is not reproduced.
    """
    name = "bacc"

    def __init__(self, target_util=0.7, alpha=0.1, gamma=0.01, a_lvl=0.4, a_trend=0.1, down_patience=3):
        self.u, self.alpha, self.gamma = target_util, alpha, gamma
        self.a_lvl, self.a_tr = a_lvl, a_trend
        self.h = Hysteresis(down_patience)
        self.level = self.trend = None
        self.alpha_t = alpha
        self.resid = []
        self.last_up = None
        self.last_t = None
        self.es = None

    def decide(self, obs: Obs, pred):
        cfg = obs.cfg
        current = obs.active + obs.booting - obs.retiring
        # observed rate over the last control interval
        a = obs.arr_times
        lam_obs = float(np.sum(a > obs.t - cfg.t_ctrl)) / cfg.t_ctrl
        if pred is not None and obs.pred_idx.stop > obs.pred_idx.start:
            m = pred.mean_e if pred.mean_e is not None else pred.mean
            self.es = float(m[obs.pred_idx].mean())
        elif len(obs.done_s):
            self.es = float(np.mean(obs.done_s))
        if self.es is None:
            return current
        if self.level is None:
            self.level, self.trend = lam_obs, 0.0
        else:
            fc = max(self.level + self.trend, 1e-6)
            # ACI on coverage of last step's upper bound
            if self.last_up is not None:
                err = 1.0 if lam_obs > self.last_up else 0.0
                self.alpha_t = float(np.clip(self.alpha_t + self.gamma * (self.alpha - err), 1e-3, 0.999))
            self.resid.append((lam_obs - fc) / fc)
            self.resid = self.resid[-500:]
            lvl = self.a_lvl * lam_obs + (1 - self.a_lvl) * (self.level + self.trend)
            self.trend = self.a_tr * (lvl - self.level) + (1 - self.a_tr) * self.trend
            self.level = lvl
        fc = max(self.level + self.trend, 1e-6)
        q = float(np.quantile(self.resid, 1 - self.alpha_t)) if len(self.resid) >= 10 else 0.5
        lam_up = fc * (1.0 + max(q, 0.0))
        self.last_up = lam_up
        k = int(math.ceil(lam_up * self.es / self.u))
        if obs.queue_len > 0:
            k = max(k, obs.active + 1)
        return self.h.apply(k, current)


@dataclass
class ModelSpec:
    service: str = "rf_corrected"   # "empirical" | "rf_naive" | "rf_corrected"
    criterion: str = "tail"         # "tail" (N2) | "mean_alpha" (original prototype) | "erlang_sl"
    variability: bool = True        # Allen-Cunneen V; False => M/M/k (V = 1)
    backlog: str = "projected"      # "none" | "current" | "projected" (N3)
    eps: float = 0.05               # allowed P(T_resp > T_SLA)
    eps_queue: float = 0.02         # queueing budget on top of the irreducible part
    objective: str = "min_wait"     # "min_wait": argmin lam*E[W_B+W_q] + c*k  s.t. SLA
                                    # "min_cost": smallest k that meets the SLA
    wait_cost: float = 0.10         # c: VM cost expressed in requests-waiting per VM
    samples_per_job: int = 3
    max_pool: int = 1500
    # ---- v2 additions (defaults = off, so every earlier policy is unchanged)
    residual: str = "lognormal"     # C1: "lognormal" | "empirical" (distribution-free residual shape)
    arrivals: str = "window"        # C2: "window" (30 s) | "changepoint" (GLR change detector)
    lam_ucb_z: float = 0.0          # C2: plan on lam + z*sqrt(lam/T_seg)
    cp_threshold: float = 6.0       # C2: GLR log-likelihood threshold for a change
    aci_gamma: float = 0.0          # C3: ACI step per observed request (0 = off)
    aci_target: float = 0.045       # C3: long-run violation rate the loop steers to
    aci_lo: float = 1e-4            # C3: clip range of the adaptive queueing budget
    aci_hi: float = 0.5
    occupancy: bool = False         # C4: transient (M/G/inf) offered load from in-service ages


def poisson_glr_split(times, t_end, window, min_seg=3.0, weights=None):
    """Most recent rate change in a window of event times (generalised likelihood ratio).

    Tests every split point s: rate r1 on [t_end-window, s) vs r2 on [s, t_end] against a
    single rate. Returns (split_time, llr) of the best split, or (None, 0) if no candidate.
    With `weights` (e.g. predicted runtimes) the events are work units; counts are rescaled
    to mean 1 and the LLR is divided by the dispersion 1 + CV^2 (compound-Poisson correction).
    """
    t0 = t_end - window
    times = np.asarray(times, float)
    n = len(times)
    if n < 20:
        return None, 0.0
    if weights is None:
        w = np.ones(n)
        disp = 1.0
    else:
        w = np.asarray(weights, float) / max(float(np.mean(weights)), 1e-12)
        disp = 1.0 + float(np.var(w))
    cum = np.concatenate([[0.0], np.cumsum(w)])
    total = cum[-1]
    cand = np.linspace(t0 + min_seg, t_end - min_seg, 50)
    idx = np.searchsorted(times, cand)
    n1 = cum[idx]
    n2 = total - n1
    T1, T2 = cand - t0, t_end - cand
    with np.errstate(divide="ignore", invalid="ignore"):
        ll = (np.where(n1 > 0, n1 * np.log(n1 / T1), 0.0) + np.where(n2 > 0, n2 * np.log(n2 / T2), 0.0)
              - total * np.log(total / window))
    ll = np.nan_to_num(ll, nan=0.0) / disp
    b = int(np.argmax(ll))
    return float(cand[b]), float(ll[b])


class ModelPolicy:
    """Steps 2-9 of the pipeline: characterise, model the delay, solve for k*."""

    def __init__(self, name: str, spec: ModelSpec, seed: int = 0, down_patience: int = 3):
        self.name = name
        self.s = spec
        self.rng = np.random.default_rng(seed)
        self.h = Hysteresis(down_patience)
        self.last_mu = None
        self.last_cs2 = 1.0
        self.diag = []   # (t, lam, ca2, cs2, k*) for analysis
        self.eps_q = spec.eps_queue      # C3: adaptive queueing budget (ACI state)
        self.seg_start = None            # C2: start of the current arrival regime
        self.last_ca2 = 1.0

    # ---------------- step 2: arrivals
    @staticmethod
    def _arrival_stats(obs: Obs):
        a = obs.arr_times
        if len(a) < 10:
            return max(len(a), 1) / obs.cfg.window, 1.0
        ia = np.diff(a)
        lam = len(a) / obs.cfg.window
        ca2 = float(ia.var() / ia.mean() ** 2) if ia.mean() > 0 else 1.0
        return lam, float(np.clip(ca2, 0.2, 20.0))

    def _arrival_stats_cp(self, obs: Obs, pred):
        """C2: estimate lam and Ca^2 on the current regime only (since the last change).

        A change is declared when the GLR on arrival counts, or on predicted work (counts
        weighted by RF mean runtime, which catches job-mix shifts), exceeds the threshold.
        Returns lam (optionally an upper confidence bound), ca2 and the regime start time.
        """
        s, cfg = self.s, obs.cfg
        a = obs.arr_times
        t0 = obs.t - cfg.window
        start = t0
        if len(a) >= 20:
            mseg = max(3.0, cfg.window / 10.0)
            sp, llr = poisson_glr_split(a, obs.t, cfg.window, min_seg=mseg)
            cands = [sp] if (sp is not None and llr > s.cp_threshold) else []
            if pred is not None:
                wts = pred.mean[obs.pred_idx]
                if len(wts) == len(a):
                    sp2, llr2 = poisson_glr_split(a, obs.t, cfg.window, min_seg=mseg, weights=wts)
                    if sp2 is not None and llr2 > s.cp_threshold:
                        cands.append(sp2)
            if cands:
                start = max(cands)
        self.seg_start = start
        seg = a[a >= start]
        T = obs.t - start
        lam = max(len(seg), 1) / T
        if len(seg) >= 10:
            ia = np.diff(seg)
            ca2 = float(np.clip(ia.var() / ia.mean() ** 2, 0.2, 20.0)) if ia.mean() > 0 else 1.0
            self.last_ca2 = ca2
        else:
            ca2 = self.last_ca2
        if s.lam_ucb_z > 0:
            lam = lam + s.lam_ucb_z * np.sqrt(lam * max(ca2, 1.0) / T)
        return lam, ca2, start

    def _occupancy_load(self, obs: Obs, pred, lam):
        """C4: expected busy servers when capacity ordered now is ready (t + H), M/G/inf transient:
             E[N(t+H)] = sum_{i in service} P(S_i > a_i + H | S_i > a_i, x_i) + lam * E[min(S, H)],
        with S_i ~ S_hat(x_i) * rho (C1 predictive distribution) and a_i the age of job i. For ages
        beyond all predictive samples a heavy-tail fallback a_i / (a_i + H) is used."""
        cfg = obs.cfg
        H = cfg.t_scale + cfg.t_ctrl
        rho = pred.z_pool
        if len(rho) > 256:
            rho = rho[np.linspace(0, len(rho) - 1, 256).astype(int)]
        m = pred.mean_e if pred.mean_e is not None else pred.mean
        inflight = 0.0
        if len(obs.busy_idx):
            sb = m[obs.busy_idx][:, None] * rho[None, :]
            age = obs.busy_age[:, None]
            alive = (sb > age).sum(axis=1)
            beyond = (sb > age + H).sum(axis=1)
            ag = obs.busy_age
            p = np.where(alive > 0, beyond / np.maximum(alive, 1), ag / (ag + H))
            inflight = float(p.sum())
        sl = obs.pred_idx
        if self.seg_start is not None and self.s.arrivals == "changepoint":
            n_seg = int(np.sum(obs.arr_times >= self.seg_start))
            if n_seg >= 20:
                sl = slice(sl.stop - n_seg, sl.stop)
        if sl.stop - sl.start < 5:
            return None
        sn = m[sl][:, None] * rho[None, :]
        new = lam * float(np.minimum(sn, H).mean()) * 1.0
        # new arrivals in (t, t+H] still in service at t+H: lam * int_0^H P(S>u) du = lam * E[min(S,H)]
        return inflight + new

    def _aci_update(self, obs: Obs):
        """C3: adaptive conformal inference on the queueing SLA budget.

        eps_q <- eps_q + gamma * sum_i (target - 1{R_i > T_SLA}) over requests observed
        since the last step (drops count as violations). If the planner's tail model is
        optimistic, violations push eps_q down and the SLA constraint tightens; if it is
        pessimistic, eps_q drifts up and the objective takes over.
        """
        s, cfg = self.s, obs.cfg
        if s.aci_gamma <= 0:
            return
        r = obs.new_resp if obs.new_resp is not None else np.empty(0)
        n = len(r) + obs.new_drops
        if n == 0:
            return
        viol = float(np.sum(r > cfg.t_sla)) + obs.new_drops
        self.eps_q = float(np.clip(self.eps_q + s.aci_gamma * (s.aci_target * n - viol),
                                   s.aci_lo, s.aci_hi))

    # ---------------- steps 3-4: service moments
    def _service_stats(self, obs: Obs, pred):
        """Returns mu, Cs^2 and a sample pool of post-queue time S + T_storage."""
        s = self.s
        st_mean = float(obs.t_store.mean()) if len(obs.t_store) else 0.0
        if s.service == "empirical":
            d = obs.done_s
            if len(d) < 10:
                return self.last_mu, self.last_cs2, (d + st_mean) if len(d) else None
            es = d.mean()
            cs2 = d.var() / es ** 2
            return 1.0 / es, cs2, d + st_mean
        sl = obs.pred_idx
        if s.arrivals == "changepoint" and self.seg_start is not None:
            # C2: characterise service on the current regime (catches job-mix shifts)
            n_seg = int(np.sum(obs.arr_times >= self.seg_start))
            if n_seg >= 20:
                sl = slice(sl.stop - n_seg, sl.stop)
        st = obs.t_store[sl.start - obs.pred_idx.start: sl.stop - obs.pred_idx.start]
        emp = s.residual == "empirical" and pred.mean_e is not None
        pmean = pred.mean_e if emp else pred.mean
        pvar = pred.var_e if emp else pred.var
        mean = pmean[sl]
        if len(mean) < 5:
            return self.last_mu, self.last_cs2, None
        es = mean.mean()
        if s.service == "rf_naive":
            var = mean.var()                       # point predictions only
            pool = mean + st
        else:                                      # N1: law of total variance
            var = mean.var() + pvar[sl].mean()
            mu_l, s2_l = pred.mu[sl], pred.s2[sl]
            n = len(mu_l)
            reps = max(1, min(s.samples_per_job, s.max_pool // max(n, 1)))
            idx = np.repeat(np.arange(n), reps)
            if len(idx) > s.max_pool:
                idx = self.rng.choice(idx, s.max_pool, replace=False)
            if emp:   # C1: S_hat(x) times an empirical out-of-bag ratio S / S_hat
                pool = pmean[sl][idx] * self.rng.choice(pred.z_pool, len(idx))
            else:
                pool = np.exp(mu_l[idx] + np.sqrt(s2_l[idx]) * self.rng.standard_normal(len(idx)))
            pool = pool + st[idx]
        return 1.0 / es, var / es ** 2, pool

    # ---------------- steps 5-9
    def decide(self, obs: Obs, pred):
        s, cfg = self.s, obs.cfg
        current = obs.active + obs.booting - obs.retiring
        self._aci_update(obs)
        if s.arrivals == "changepoint":
            lam, ca2, _ = self._arrival_stats_cp(obs, pred)
        else:
            lam, ca2 = self._arrival_stats(obs)
        mu, cs2, pool = self._service_stats(obs, pred)
        if mu is None:
            return current
        self.last_mu, self.last_cs2 = mu, cs2
        v = 0.5 * (ca2 + cs2) if s.variability else 1.0
        a = lam / mu
        if s.occupancy and pred is not None and pred.z_pool is not None and obs.busy_idx is not None:
            a_eff = self._occupancy_load(obs, pred, lam)
            if a_eff is not None:
                a = a_eff
                lam = a * mu          # effective arrival rate consistent with the transient load

        # step 5: backlog (N3 = projected to the moment new capacity is ready)
        k_eff = obs.active + obs.booting - obs.retiring
        if s.backlog == "none":
            backlog = 0.0
        elif s.backlog == "current":
            backlog = float(obs.queue_len)
        else:
            # booting VMs do not serve yet: backlog grows at lam - active*mu until they are ready
            backlog = obs.queue_len + max(0.0, lam - obs.active * mu) * cfg.t_scale

        k_lo = max(cfg.k_min, int(math.floor(a)) + 1)
        ks = np.arange(k_lo, cfg.k_max + 1)
        if len(ks) == 0:
            return cfg.k_max
        pw = erlang_c_all(a, cfg.k_max)[ks - 1]          # step 6
        drain = backlog / (ks * mu)
        st_mean = float(obs.t_store.mean()) if len(obs.t_store) else 0.0
        es = 1.0 / mu + st_mean                           # mean post-queue time S + T_storage
        wq = v * pw / (ks * mu - lam)                     # step 7: Allen-Cunneen mean wait

        if s.criterion == "mean_alpha":                   # original prototype: mean W_total check
            alpha = 0.8 if ca2 > 1.5 else 1.0
            ok = wq + drain + es <= alpha * cfg.t_sla
        elif s.criterion == "erlang_sl":                  # classic Erlang-C service level
            tau = cfg.t_sla - es - drain
            p = np.where(tau < 0, 1.0, pw * np.exp(-(ks * mu - lam) * np.maximum(tau, 0) / v))
            ok = p <= s.eps
        else:                                   # N2: P(W_B + W_q + S + T_storage > T_SLA) <= eps
            if pool is None:
                pool = np.array([es])
            theta = (ks * mu - lam) / v
            tau = cfg.t_sla - pool[None, :] - drain[:, None]
            p = np.where(tau < 0, 1.0, pw[:, None] * np.exp(-theta[:, None] * np.maximum(tau, 0)))
            # SLA budget = irreducible part P(S + T_st > T_SLA) (no k can fix it) + queueing budget
            p_floor = float(np.mean(pool > cfg.t_sla))
            if s.aci_gamma > 0:
                # C3: the queueing budget is learnt online; no fixed max(eps, .) floor
                ok = p.mean(axis=1) <= p_floor + self.eps_q
            else:
                ok = p.mean(axis=1) <= max(s.eps, p_floor + s.eps_queue)
        hit = np.flatnonzero(ok)
        if len(hit) == 0:
            k_star = cfg.k_max
        elif s.objective == "min_wait":
            # step 9: minimise total waiting time per second plus VM cost.
            #   steady-state part (Little's law):        lam * Wq_GGk(k)
            #   transient backlog part (fluid drain):     Q~^2 / (2 (k mu - lam)) spread over the
            #   shortest billed lifetime of a new VM      L = T_scale + patience * T_ctrl
            horizon = cfg.t_scale + self.h.p * cfg.t_ctrl
            j = lam * wq + backlog ** 2 / (2.0 * (ks * mu - lam) * horizon) + s.wait_cost * ks
            j = np.where(ok, j, np.inf)
            k_star = int(ks[int(np.argmin(j))])
        else:
            k_star = int(ks[hit[0]])
        self.diag.append((obs.t, lam, ca2, cs2, k_star, self.eps_q))
        return self.h.apply(k_star, current)                # step 10


POLICY_SPECS = {
    # external baselines
    "erlang_c":   ModelSpec(service="empirical", criterion="erlang_sl", variability=False,
                            backlog="none", objective="min_cost"),
    # the two variants of the original prototype (report v1)
    "proto_emp":  ModelSpec(service="empirical", criterion="mean_alpha", backlog="none", objective="min_cost"),
    "proto_rf":   ModelSpec(service="rf_naive", criterion="mean_alpha", backlog="none", objective="min_cost"),
    # proposed constraint handling but cheapest feasible k (previous version of the model)
    "proposed_mc": ModelSpec(service="rf_corrected", criterion="tail", backlog="projected", objective="min_cost"),
    # proposed and ablations
    "proposed":   ModelSpec(service="rf_corrected", criterion="tail", backlog="projected"),
    "no_N1":      ModelSpec(service="rf_naive", criterion="tail", backlog="projected"),
    "no_N2":      ModelSpec(service="rf_corrected", criterion="mean_alpha", backlog="projected"),
    "no_N3":      ModelSpec(service="rf_corrected", criterion="tail", backlog="current"),
    # ---- final model v2 = proposed + C1 + C2 + C3, and its one-at-a-time ablations
    "v2":         ModelSpec(service="rf_corrected", criterion="tail", backlog="projected",
                            residual="empirical", arrivals="changepoint", lam_ucb_z=1.645,
                            aci_gamma=5e-4),
    "v2_noC1":    ModelSpec(service="rf_corrected", criterion="tail", backlog="projected",
                            residual="lognormal", arrivals="changepoint", lam_ucb_z=1.645,
                            aci_gamma=5e-4),
    "v2_noC2":    ModelSpec(service="rf_corrected", criterion="tail", backlog="projected",
                            residual="empirical", aci_gamma=5e-4),
    "v2_noC3":    ModelSpec(service="rf_corrected", criterion="tail", backlog="projected",
                            residual="empirical", arrivals="changepoint", lam_ucb_z=1.645),
    # ---- conference scope (NCMMSCIA 2027): C1 + C2 only, and clean one-at-a-time ablations
    "c12":        ModelSpec(service="rf_corrected", criterion="tail", backlog="projected",
                            residual="empirical", arrivals="changepoint", lam_ucb_z=1.645),
    "c12_noC1":   ModelSpec(service="rf_corrected", criterion="tail", backlog="projected",
                            residual="lognormal", arrivals="changepoint", lam_ucb_z=1.645),
    "c12_noC2":   ModelSpec(service="rf_corrected", criterion="tail", backlog="projected",
                            residual="empirical"),
    "v3":         ModelSpec(service="rf_corrected", criterion="tail", backlog="projected",
                            residual="empirical", arrivals="changepoint", lam_ucb_z=1.645,
                            aci_gamma=5e-4, occupancy=True),
    "v3_noC1":    ModelSpec(service="rf_corrected", criterion="tail", backlog="projected",
                            residual="lognormal", arrivals="changepoint", lam_ucb_z=1.645,
                            aci_gamma=5e-4, occupancy=True),
    "v3_noC2":    ModelSpec(service="rf_corrected", criterion="tail", backlog="projected",
                            residual="empirical", aci_gamma=5e-4, occupancy=True),
    "v3_noC3":    ModelSpec(service="rf_corrected", criterion="tail", backlog="projected",
                            residual="empirical", arrivals="changepoint", lam_ucb_z=1.645,
                            occupancy=True),
}

LABELS = {
    "static": "Static", "hpa": "HPA (util 70%)", "erlang_c": "Erlang-C (M/M/k)",
    "proto_emp": "Prototype v1 (empirical)", "proto_rf": "Prototype v1 (RF)",
    "proposed": "Proposed", "proposed_mc": "Proposed (min-cost)", "no_N1": "Proposed − N1", "no_N2": "Proposed − N2",
    "no_N3": "Proposed − N3",
    "bacc": "Forecast + ACI (BACC-style)", "v2": "Final model (v2)", "v2_noC1": "v2 − C1", "v2_noC2": "v2 − C2", "v2_noC3": "v2 − C3", "v3": "UA-GGk (C1-C4)", "v3_noC1": "v3 - C1", "v3_noC2": "v3 - C2", "v3_noC3": "v3 - C3",
}


def make_policy(name, seed=0, static_k=20, **overrides):
    """overrides: eps / eps_queue for model policies, target_util for HPA."""
    if name == "static":
        return StaticPolicy(static_k)
    if name == "hpa":
        return HPAPolicy(target_util=overrides.get("target_util", 0.7))
    if name == "bacc":
        return ForecastACIPolicy(**{k: v for k, v in overrides.items() if k in ("target_util", "alpha", "gamma")})
    spec = replace(POLICY_SPECS[name], **{k: v for k, v in overrides.items()
                                          if k in ("eps", "eps_queue", "wait_cost", "aci_gamma", "aci_target",
                                                   "lam_ucb_z", "cp_threshold")})
    return ModelPolicy(name, spec, seed=seed)
