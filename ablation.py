"""Ablation on the normal scenario (the tightly constrained one):
for each algorithm, three variants - base (taught algorithm only),
+repair, +repair+seeds - 30 independent runs each.

Usage:
    python3 ablation.py ACO base   # one variant (30 runs), appends rows
    python3 ablation.py            # summary of results/ablation.csv
"""

import sys
import numpy as np
import pandas as pd
import os

from road_network import RoadNetwork, path_time, path_risk
from baseline import build_ready_scenario
from aco_algorithm import run_aco
from ga_algorithm import run_ga
from pso_algorithm import run_pso

N_RUNS = 30
ALGORITHMS = {"ACO": run_aco, "GA": run_ga, "PSO": run_pso}
VARIANTS = {
    "base":          dict(use_repair=False, seed_init=False),
    "repair":        dict(use_repair=True,  seed_init=False),
    "repair_seeds":  dict(use_repair=True,  seed_init=True),
}


def run_variant(alg, variant):
    a_idx = list(ALGORITHMS).index(alg)
    net = RoadNetwork()
    sc = build_ready_scenario("normal", net)
    if os.path.exists("results/ablation.csv"):
        done = pd.read_csv("results/ablation.csv")
        if len(done[(done.algorithm == alg) & (done.variant == variant)]) >= N_RUNS:
            print(f"{alg} {variant}: already complete, skipping")
            return
    fn = ALGORITHMS[alg]
    kw = {k: v for k, v in VARIANTS[variant].items()
          if k in ("use_repair", "seed_init")}
    rows = []
    for run in range(N_RUNS):
        seed = 9000 + 100 * a_idx + run   # paired: same seeds for every variant
        try:
            r = fn(sc, seed=seed, **kw)
        except TypeError:      # ACO has no seed_init
            r = fn(sc, seed=seed, use_repair=kw.get("use_repair", True))
        t = path_time(r["best_path"], sc)
        risk = path_risk(r["best_path"], sc)
        rows.append(dict(algorithm=alg, variant=variant, run=run, seed=seed,
                         cost=r["best_cost"], time_min=t, risk=risk,
                         feasible=bool(risk <= sc.risk_limit + 1e-9)))
    df = pd.DataFrame(rows)
    df.to_csv("results/ablation.csv", mode="a", index=False,
              header=not os.path.exists("results/ablation.csv"))
    feas = df[df.feasible]["time_min"]
    print(f"{alg} {variant}: feasible {df.feasible.sum()}/{N_RUNS}, "
          f"mean cost {df.cost.mean():.3f} std {df.cost.std(ddof=1):.3f}, "
          f"mean feasible time {feas.mean() if len(feas) else float('nan'):.3f}")


def summary():
    df = pd.read_csv("results/ablation.csv")
    for (a, v), g in df.groupby(["algorithm", "variant"], sort=False):
        feas = g[g.feasible]["time_min"]
        print(f"{a:4s} {v:13s} feasible {g.feasible.sum():2d}/{len(g)}  "
              f"mean cost {g.cost.mean():8.3f}  std {g.cost.std(ddof=1):7.3f}  "
              f"mean feas time {feas.mean() if len(feas) else float('nan'):.3f}")


if __name__ == "__main__":
    if len(sys.argv) == 3:
        run_variant(sys.argv[1], sys.argv[2])
    else:
        summary()
