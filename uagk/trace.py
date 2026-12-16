"""Alibaba cluster-trace-v2018 (batch_task) as a real workload for the simulator.

Each terminated task is one request: arrival = start_time, service = end_time - start_time (s).
The trace has no submission times, so start times stand in for arrivals (stated as a limitation).
Features known at admission: task_type, operator (M/R/J/task/MergeTask from task_name), number of
DAG dependencies (from task_name), log instance count, planned CPU and planned memory.

Protocol: train the oracle on trace days [0, train_days); test one later day per run, with
arrivals independently thinned with probability `p` (seeded) so the cluster stays near 30-60 VMs;
thinning keeps the real time pattern (bursts, diurnal cycle) at lower intensity.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from .oracle import ServiceOracle
from .workload import Jobs

COLS = ["task_name", "instance_num", "job_name", "task_type", "status",
        "start_time", "end_time", "plan_cpu", "plan_mem"]
OPS = ["M", "R", "J", "task", "MergeTask"]
DAY = 86400.0


def load_trace(csv_path: str, cache: str | None = None) -> pd.DataFrame:
    if cache and os.path.exists(cache):
        z = np.load(cache)
        df = pd.DataFrame({k: z[k].astype(np.float64 if k == "t" else np.float32) for k in z.files})
        return df[df.t < 8 * DAY].reset_index(drop=True)
    df = pd.read_csv(csv_path, names=COLS)
    df = df[(df.status == "Terminated") & (df.end_time > df.start_time) & (df.start_time > 0)]
    tn = df.task_name.astype(str)
    op = tn.str.extract(r"^([A-Za-z]+)")[0].fillna("X")
    out = pd.DataFrame({
        "t": (df.start_time - df.start_time.min()).astype(float).values,
        "dur": (df.end_time - df.start_time).astype(float).values,
        "ttype": df.task_type.astype(float).values,
        "op": np.array([OPS.index(o) if o in OPS else len(OPS) for o in op], float),
        "ndep": tn.str.count("_").astype(float).values,
        "lninst": np.log1p(df.instance_num.fillna(1).astype(float)).values,
        "cpu": df.plan_cpu.fillna(100).astype(float).values,
        "mem": df.plan_mem.fillna(0.3).astype(float).values,
    }).sort_values("t", kind="mergesort").reset_index(drop=True)
    if cache:
        np.savez(cache, **{c: out[c].values for c in out.columns})
    return out


def features(df: pd.DataFrame) -> np.ndarray:
    cols = [(df.ttype.values == v).astype(float) for v in (1, 5, 6, 10)]
    cols += [(df.op.values == v).astype(float) for v in range(len(OPS) + 1)]
    cols += [df.ndep.values, df.lninst.values, df.cpu.values, df.mem.values]
    return np.column_stack(cols)


def to_jobs(df: pd.DataFrame, t0: float, compress: float = 1.0) -> Jobs:
    """compress > 1 divides every time (arrivals and runtimes) by the same factor: queueing
    dynamics are unchanged except relative to the fixed boot delay, control period and SLA."""
    n = len(df)
    z = np.zeros(n)
    j = Jobs((df.t.values - t0) / compress, z.astype(int), z + 1, z, z + 1, df.dur.values / compress,
             z * np.nan, z * np.nan, z)
    j.X = features(df)
    return j


def train_jobs(df, train_days=2.0, n=200_000, seed=0, compress=1.0) -> Jobs:
    tr = df[df.t < train_days * DAY]
    tr = tr.sample(min(n, len(tr)), random_state=seed).sort_values("t")
    return to_jobs(tr, 0.0, compress)


def test_jobs(df, day: float, p: float, seed: int, horizon=DAY, compress=1.0) -> Jobs:
    """`horizon` is in simulator seconds (after compression)."""
    t0 = day * DAY
    w = df[(df.t >= t0) & (df.t < t0 + horizon * compress)]
    keep = np.random.default_rng(int(1000 * day) + seed).random(len(w)) < p
    return to_jobs(w[keep], t0, compress)


class TraceOracle(ServiceOracle):
    def _features(self, jobs) -> np.ndarray:
        return jobs.X
