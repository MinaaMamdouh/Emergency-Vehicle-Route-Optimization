"""Streamlit UI for the Emergency Vehicle Route Optimization project.

Run with:  streamlit run ui.py
"""

import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from road_network import RoadNetwork, path_time, path_risk
from baseline import dijkstra, build_ready_scenario
from aco_algorithm import run_aco, DEFAULTS as ACO_DEFAULTS
from ga_algorithm import run_ga, DEFAULTS as GA_DEFAULTS
from pso_algorithm import run_pso, DEFAULTS as PSO_DEFAULTS
from visualize import draw_network

RUNNERS = {"ACO": run_aco, "GA": run_ga, "PSO": run_pso}

st.set_page_config(page_title="Emergency Vehicle Route Optimization",
                   layout="wide")
st.title("Emergency Vehicle Route Optimization")
st.caption("AI401 Intelligent Algorithms - ACO / GA / PSO vs Dijkstra baseline")


@st.cache_resource
def get_network():
    return RoadNetwork()


net = get_network()

with st.sidebar:
    st.header("Scenario")
    scenario_name = st.selectbox(
        "Traffic scenario",
        ["normal", "rush_hour", "closures"],
        format_func=lambda s: {"normal": "Normal traffic",
                               "rush_hour": "Rush hour",
                               "closures": "Rush hour + closed roads"}[s])
    seed = st.number_input("Random seed", min_value=0, max_value=99999, value=0)

    st.header("Algorithm")
    alg = st.selectbox("IA algorithm", ["ACO", "GA", "PSO"])
    params = {}
    if alg == "ACO":
        params["n_ants"] = st.slider("Number of ants", 10, 100,
                                     ACO_DEFAULTS["n_ants"])
        params["n_best"] = st.slider("n_best (elite ants depositing)", 1, 12,
                                     ACO_DEFAULTS["n_best"])
        params["n_iterations"] = st.slider("Iterations", 50, 300,
                                           ACO_DEFAULTS["n_iterations"])
        params["beta_start"] = st.slider("beta start (heuristic)", 1.0, 6.0,
                                         float(ACO_DEFAULTS["beta_start"]), 0.1)
        params["beta_end"] = st.slider("beta end", 1.0, 6.0,
                                       float(ACO_DEFAULTS["beta_end"]), 0.1)
        params["decay_start"] = st.slider("decay start (evaporation)", 0.01,
                                          0.20,
                                          float(ACO_DEFAULTS["decay_start"]),
                                          0.01)
    elif alg == "GA":
        params["pop_size"] = st.slider("Population size", 20, 150,
                                       GA_DEFAULTS["pop_size"])
        params["n_gen"] = st.slider("Generations", 50, 400,
                                    GA_DEFAULTS["n_gen"])
        params["pm"] = st.slider("Mutation probability", 0.01, 0.5,
                                 float(GA_DEFAULTS["pm"]), 0.01)
    else:
        params["n_particles"] = st.slider("Particles", 10, 100,
                                          PSO_DEFAULTS["n_particles"])
        params["n_iterations"] = st.slider("Iterations", 50, 300,
                                           PSO_DEFAULTS["n_iterations"])
        params["c1"] = st.slider("c1 (cognitive)", 0.5, 3.0,
                                 float(PSO_DEFAULTS["c1"]), 0.1)
        params["c2"] = st.slider("c2 (social)", 0.5, 3.0,
                                 float(PSO_DEFAULTS["c2"]), 0.1)
    n_runs = st.slider("Independent runs", 1, 30, 10)
    go = st.button("Run", type="primary")

scenario = build_ready_scenario(scenario_name, net)
base_path = scenario.baseline_path
base_cost = scenario.unconstrained_time

col_map, col_info = st.columns([3, 2])
with col_info:
    st.subheader("Scenario details")
    priority_label = {1: "1 - routine", 2: "2 - urgent", 3: "3 - critical"}
    st.write(f"Call priority: **{priority_label[scenario.priority]}**")
    st.write(f"Risk policy cap: **{scenario.risk_limit}** "
             f"(standing operations policy)")
    st.write(f"Closed roads: **{len(scenario.closed)}**")
    feas = "respects" if scenario.baseline_feasible else "VIOLATES"
    st.write(f"Dijkstra baseline: **{base_cost:.2f} min**, risk "
             f"**{scenario.baseline_risk:.2f}** - {feas} the policy cap")

if go:
    runs = []
    best_run = None
    progress = st.progress(0)
    for run in range(n_runs):
        t0 = time.time()
        r = RUNNERS[alg](scenario, seed=int(seed) + run, **params)
        secs = time.time() - t0
        t_min = path_time(r["best_path"], scenario)
        risk = path_risk(r["best_path"], scenario)
        runs.append(dict(run=run, seed=int(seed) + run,
                         best_cost=r["best_cost"], time_min=t_min, risk=risk,
                         feasible=bool(risk <= scenario.risk_limit + 1e-9),
                         seconds=secs))
        if best_run is None or r["best_cost"] < best_run["best_cost"]:
            best_run = r
        progress.progress((run + 1) / n_runs)

    df = pd.DataFrame(runs)
    feas_paths = [r for r in runs if r["feasible"]]
    gap = None
    if feas_paths:
        import statistics
        gap = 100 * (statistics.mean(r["time_min"] for r in feas_paths)
                     - base_cost) / base_cost

    with col_map:
        fig, ax = plt.subplots(figsize=(6, 6))
        draw_network(scenario, ax, route=best_run["best_path"],
                     second_route=base_path,
                     title=f"{alg} best route vs Dijkstra - {scenario_name}")
        ax.legend(loc="upper right")
        st.pyplot(fig)

    with col_info:
        st.subheader(f"{alg} results over {n_runs} runs")
        m1, m2, m3 = st.columns(3)
        m1.metric("Feasible runs", f"{int(df['feasible'].sum())}/{n_runs}")
        feas_df = df[df["feasible"]]
        m2.metric("Best feasible", 
                  f"{feas_df['time_min'].min():.2f} min" if len(feas_df) else "-")
        m3.metric("Mean feasible",
                  f"{feas_df['time_min'].mean():.2f} min" if len(feas_df) else "-")
        if gap is not None:
            st.write(f"Mean time penalty vs the infeasible unconstrained "
                     f"optimum: **{gap:+.2f}%**")
        st.dataframe(df.round(3), use_container_width=True)

        fig2, ax2 = plt.subplots(figsize=(5, 3))
        ax2.plot(best_run["history"])
        ax2.axhline(base_cost, color="red", linestyle="--", linewidth=1,
                    label="Dijkstra")
        ax2.set_xlabel("iteration")
        ax2.set_ylabel("best travel time (min)")
        ax2.set_title("Convergence of the best run")
        ax2.legend()
        fig2.tight_layout()
        st.pyplot(fig2)
else:
    with col_map:
        fig, ax = plt.subplots(figsize=(6, 6))
        draw_network(scenario, ax, route=base_path,
                     title=f"Network and Dijkstra baseline - {scenario_name}")
        st.pyplot(fig)
        st.info("Choose an algorithm in the sidebar and press Run.")
