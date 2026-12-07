"""Quick smoke demo: builds the network, runs Dijkstra plus one run of each
IA algorithm on each scenario, and prints the travel times.

Usage:  python3 demo.py
"""

from road_network import RoadNetwork, path_time, path_risk
from baseline import dijkstra, build_ready_scenario
from aco_algorithm import run_aco
from ga_algorithm import run_ga
from pso_algorithm import run_pso

if __name__ == "__main__":
    net = RoadNetwork()
    for s in ["normal", "rush_hour", "closures"]:
        sc = build_ready_scenario(s, net)
        print(f"\nScenario: {s}  (closed roads: {len(sc.closed)}, "
              f"priority: {sc.priority}, risk limit: {sc.risk_limit:.2f})")
        print(f"  Dijkstra time-optimal: {sc.unconstrained_time:7.3f} min, "
              f"risk {sc.baseline_risk:.2f} -> "
              f"{'FEASIBLE' if sc.baseline_feasible else 'INFEASIBLE (risk over limit)'}")
        for name, fn in [("ACO", run_aco), ("GA", run_ga), ("PSO", run_pso)]:
            r = fn(sc, seed=0)
            t, risk = path_time(r["best_path"], sc), path_risk(r["best_path"], sc)
            ok = "feasible" if risk <= sc.risk_limit + 1e-9 else "INFEASIBLE"
            print(f"  {name:<18}: {t:7.3f} min, risk {risk:5.2f} ({ok}, "
                  f"{r['iterations']} iterations)")
