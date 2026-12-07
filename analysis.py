"""Statistical analysis of the 30-run experiments (requirement 8).

Produces, from results/results.csv:
  - a summary table per scenario x algorithm (mean, std, median, min, max,
    95% confidence interval, mean runtime)  -> results/summary.csv
  - pairwise Wilcoxon signed-rank tests between algorithms per scenario
    -> results/wilcoxon.csv
  - charts (matplotlib) in results/:
      boxplot_<scenario>.png, convergence_<scenario>.png, vs_baseline.png
"""

import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

SCENARIOS = ["normal", "rush_hour", "closures"]
ALGORITHMS = ["ACO", "GA", "PSO"]


def summary_table(df):
    rows = []
    for s in SCENARIOS:
        for a in ALGORITHMS:
            x = df[(df.scenario == s) & (df.algorithm == a)]
            costs = x["best_cost"].to_numpy()
            n = len(costs)
            ci = stats.t.interval(0.95, n - 1, loc=costs.mean(),
                                  scale=stats.sem(costs))
            feas = x[x["feasible"]]
            ft = feas["time_min"].to_numpy()
            rows.append(dict(
                scenario=s, algorithm=a, runs=n,
                mean=round(costs.mean(), 3), std=round(costs.std(ddof=1), 3),
                median=round(np.median(costs), 3), min=round(costs.min(), 3),
                max=round(costs.max(), 3),
                ci95_half_width=round((ci[1] - ci[0]) / 2, 3),
                feasible_runs=int(feas.shape[0]),
                pct_feasible=round(100 * feas.shape[0] / n, 1),
                mean_feasible_time=(round(ft.mean(), 3) if len(ft) else None),
                mean_seconds=round(x["seconds"].mean(), 2),
            ))
    return pd.DataFrame(rows)


def wilcoxon_table(df):
    rows = []
    for s in SCENARIOS:
        for i in range(len(ALGORITHMS)):
            for j in range(i + 1, len(ALGORITHMS)):
                a, b = ALGORITHMS[i], ALGORITHMS[j]
                xa = df[(df.scenario == s) & (df.algorithm == a)].sort_values("run")["best_cost"]
                xb = df[(df.scenario == s) & (df.algorithm == b)].sort_values("run")["best_cost"]
                if np.allclose(xa, xb):
                    stat, pval = 0.0, 1.0
                else:
                    stat, pval = stats.wilcoxon(xa, xb)
                rows.append(dict(scenario=s, alg_a=a, alg_b=b,
                                 statistic=float(stat), p_value=float(pval)))
    return pd.DataFrame(rows)


def charts(df):
    conv = np.load("results/convergence.npz")
    with open("results/baseline.json") as f:
        base = json.load(f)

    for s in SCENARIOS:
        fig, ax = plt.subplots(figsize=(6, 4))
        data = [df[(df.scenario == s) & (df.algorithm == a)]["best_cost"]
                for a in ALGORITHMS]
        ax.axhline(base[s]["unconstrained_time"], color="red",
                   linestyle="--", linewidth=1,
                   label="Dijkstra (unconstrained)")
        ax.boxplot(data, tick_labels=ALGORITHMS)
        ax.set_title(f"Best cost over 30 runs - {s}")
        ax.set_ylabel("travel time (min)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(f"results/boxplot_{s}.png", dpi=150)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(6, 4))
        for a in ALGORITHMS:
            h = conv[f"{s}/{a}"]
            ax.plot(np.arange(len(h)), h, label=a)
        ax.axhline(base[s]["unconstrained_time"], color="red",
                   linestyle="--", linewidth=1, label="Dijkstra")
        ax.set_title(f"Mean best-so-far convergence - {s}")
        ax.set_xlabel("iteration")
        ax.set_ylabel("best penalized cost (min)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(f"results/convergence_{s}.png", dpi=150)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    width = 0.2
    xs = np.arange(len(SCENARIOS))
    for k, a in enumerate(ALGORITHMS):
        means = []
        for s in SCENARIOS:
            x = df[(df.scenario == s) & (df.algorithm == a)]
            feas = x[x["feasible"]]["time_min"]
            means.append(feas.mean() if len(feas) else np.nan)
        bars = ax.bar(xs + (k - 1) * width, means, width, label=a)
        for xi, m, s in zip(xs + (k - 1) * width, means, SCENARIOS):
            x = df[(df.scenario == s) & (df.algorithm == a)]
            pct = 100 * x["feasible"].mean()
            ax.text(xi, (m if m == m else 0) + 0.4, f"{pct:.0f}%",
                    ha="center", fontsize=8)
    ax.plot(xs, [base[s]["unconstrained_time"] for s in SCENARIOS], "D--",
            color="red", label="Dijkstra (unconstrained optimum)")
    ax.set_xticks(xs)
    ax.set_xticklabels(SCENARIOS)
    ax.set_ylabel("mean travel time (min)")
    ax.set_title("Mean feasible travel time vs unconstrained Dijkstra\n"
                 "(label = % of 30 runs that found a feasible route)")
    ax.legend()
    fig.tight_layout()
    fig.savefig("results/vs_baseline.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    df = pd.read_csv("results/results.csv")
    st = summary_table(df)
    st.to_csv("results/summary.csv", index=False)
    print(st.to_string(index=False))
    wt = wilcoxon_table(df)
    wt.to_csv("results/wilcoxon.csv", index=False)
    print()
    print(wt.round(4).to_string(index=False))
    charts(df)
    print("\nCharts saved under results/")
