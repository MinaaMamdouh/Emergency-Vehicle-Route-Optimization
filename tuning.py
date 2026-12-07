"""Parameter tuning study (requirement: algorithm settings / tuning).

For each algorithm one key parameter is varied over three values
(ACO n_best elitist deposits, GA mutation pm, PSO social constant c2) and each
value is run 30 independent times on the rush_hour scenario (fixed seed rule,
same as experiments.py). The default shipped in each algorithm module is the
value that won this study.

Usage:
    python3 tuning.py                  # print summary of results/tuning.csv
    python3 tuning.py ACO 0.5          # run one config (30 runs), append rows
"""

import sys
import numpy as np
import pandas as pd

from road_network import RoadNetwork, path_time, path_risk
from baseline import build_ready_scenario
from aco_algorithm import run_aco
from ga_algorithm import run_ga
from pso_algorithm import run_pso

N_RUNS = 30
STUDY = {
    "ACO": (run_aco, "n_best", [2, 4, 8]),
    "GA": (run_ga, "pm", [0.05, 0.15, 0.30]),
    "PSO": (run_pso, "c2", [1.0, 1.5, 2.0]),
}


def run_config(alg, value, start=0, stop=N_RUNS):
    fn, param, _ = STUDY[alg]
    a_idx = list(STUDY).index(alg)
    v_idx = STUDY[alg][2].index(value)
    net = RoadNetwork()
    sc = build_ready_scenario("rush_hour", net)
    rows = []
    for run in range(start, stop):
        seed = 5000 + 100 * a_idx + 10 * v_idx + run
        r = fn(sc, seed=seed, **{param: value})
        rows.append(dict(algorithm=alg, parameter=param, value=value,
                         run=run, seed=seed, best_cost=r["best_cost"]))
    df = pd.DataFrame(rows)
    df.to_csv("results/tuning.csv", mode="a", index=False,
              header=not pd.io.common.file_exists("results/tuning.csv"))
    costs = df["best_cost"]
    print(f"{alg} {param}={value}: mean={costs.mean():.3f} "
          f"std={costs.std(ddof=1):.3f} min={costs.min():.3f}")


def summary():
    df = pd.read_csv("results/tuning.csv")
    out = (df.groupby(["algorithm", "parameter", "value"])["best_cost"]
             .agg(["count", "mean", "std", "min"]).round(3))
    print(out.to_string())


if __name__ == "__main__":
    if len(sys.argv) >= 3:
        start = int(sys.argv[3]) if len(sys.argv) > 3 else 0
        stop = min(start + 15, N_RUNS) if len(sys.argv) > 3 else N_RUNS
        run_config(sys.argv[1], float(sys.argv[2]), start, stop)
    else:
        summary()
