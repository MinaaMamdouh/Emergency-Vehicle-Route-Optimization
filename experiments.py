"""Repeated-experiment runner.

Runs each IA algorithm 30 times per scenario with fixed, stored seeds
(requirement: repeated experiments with recorded random seeds), plus the
deterministic Dijkstra baseline once per scenario.

Seed rule (fully reproducible):
    seed = 1000 * scenario_index + 100 * algorithm_index + run_index
Seeds are written to results/seeds.csv (derived from results.csv).

Usage:
    python3 experiments.py                    # rebuild seeds.csv + convergence.npz
    python3 experiments.py rush_hour ACO      # run one config (30 runs), append rows
"""

import json
import sys
import time
import os
import numpy as np
import pandas as pd

from road_network import RoadNetwork, path_time, path_risk
from baseline import build_ready_scenario
from baseline import dijkstra
from aco_algorithm import run_aco
from ga_algorithm import run_ga
from pso_algorithm import run_pso

N_RUNS = 30
SCENARIOS = ["normal", "rush_hour", "closures"]
ALGORITHMS = {"ACO": run_aco, "GA": run_ga, "PSO": run_pso}


def run_config(s_name, a_name, start=0, stop=N_RUNS):
    if start == 0 and os.path.exists("results/results.csv"):
        done = pd.read_csv("results/results.csv")
        if len(done[(done.scenario == s_name) & (done.algorithm == a_name)]) >= N_RUNS:
            print(f"{s_name}/{a_name}: already complete, skipping")
            return
    s_idx = SCENARIOS.index(s_name)
    a_idx = list(ALGORITHMS).index(a_name)
    net = RoadNetwork()
    sc = build_ready_scenario(s_name, net)
    fn = ALGORITHMS[a_name]
    rows = []
    hists = []
    for run in range(start, stop):
        seed = 1000 * s_idx + 100 * a_idx + run
        t0 = time.time()
        r = fn(sc, seed=seed)
        rows.append(dict(scenario=s_name, algorithm=a_name, run=run, seed=seed,
                         best_cost=r["best_cost"], time_min=path_time(r["best_path"], sc),
                         risk=path_risk(r["best_path"], sc),
                         feasible=bool(path_risk(r["best_path"], sc) <= sc.risk_limit + 1e-9),
                         seconds=time.time() - t0,
                         iterations=r["iterations"],
                         iters_to_best=r.get("iters_to_best")))
        hists.append(r["history"])
    m = max(len(h) for h in hists)
    padded = [h + [h[-1]] * (m - len(h)) for h in hists]
    np.savez(f"results/hist_{s_name}_{a_name}_{start}.npz",
             runs=np.array(padded, dtype=object))
    df = pd.DataFrame(rows)
    df.to_csv("results/results.csv", mode="a", index=False,
              header=not os.path.exists("results/results.csv"))
    costs = df["best_cost"]
    feas = df["feasible"].sum()
    print(f"{s_name}/{a_name}: feasible {feas}/{len(df)}  "
          f"time mean={df.time_min.mean():.3f} std={df.time_min.std(ddof=1):.3f}  "
          f"iters_to_best mean={df.iters_to_best.mean():.1f} "
          f"std={df.iters_to_best.std(ddof=1):.1f} "
          f"range={df.iters_to_best.min()}-{df.iters_to_best.max()}")


def finalize():
    """Rebuild seeds.csv, baseline.json and convergence.npz from results.csv."""
    df = pd.read_csv("results/results.csv")
    df[["scenario", "algorithm", "run", "seed"]].to_csv("results/seeds.csv",
                                                        index=False)
    net = RoadNetwork()
    base = {}
    for s in SCENARIOS:
        sc = build_ready_scenario(s, net)
        base[s] = dict(unconstrained_time=float(sc.unconstrained_time),
                       baseline_risk=float(sc.baseline_risk),
                       baseline_feasible=bool(sc.baseline_feasible),
                       risk_limit=float(sc.risk_limit),
                       priority=int(sc.priority),
                       closed_roads=len(sc.closed))
    with open("results/baseline.json", "w") as f:
        json.dump(base, f, indent=2)
    histories = {}
    for s in SCENARIOS:
        for a_name in ALGORITHMS:
            parts = []
            for f in sorted(os.listdir("results")):
                if f.startswith(f"hist_{s}_{a_name}"):
                    parts.append(np.load(f"results/{f}", allow_pickle=True)["runs"])
            hists = [list(h) for arr in parts for h in arr]
            m = max(len(h) for h in hists)
            padded = [h + [h[-1]] * (m - len(h)) for h in hists]
            histories[f"{s}/{a_name}"] = np.mean(padded, axis=0)
    np.savez("results/convergence.npz", **histories)
    print("finalized: seeds.csv, baseline.json, convergence.npz rebuilt")


if __name__ == "__main__":
    if len(sys.argv) >= 3:
        start = int(sys.argv[3]) if len(sys.argv) > 3 else 0
        stop = min(start + 15, N_RUNS) if len(sys.argv) > 3 else N_RUNS
        run_config(sys.argv[1], sys.argv[2], start, stop)
    else:
        finalize()
