"""PART 2 - Ant Colony Optimization (course Lab6 formulation, adapted).

Solves the risk-constrained emergency-routing problem from Part 1 with the
AntColony structure taught in Lab6: pheromone initialised to ones/len,
pick_move with pheromone^alpha * heuristic^beta (heuristic = 1/time), the
best n_best ants depositing 1/cost, evaporation after the deposit, and
dynamic alpha/beta/decay ramping across the run. Adapted from TSP tours to
s-t paths: ants walk the usable road graph from start to goal (closed roads
are never offered) and deposits use 1/penalized_cost, so routes respecting
the risk limit are reinforced.

Run with:  python3 part2_aco.py [scenario] [seed]   (needs only numpy)
"""

import sys
from road_network import RoadNetwork, path_time, path_risk
from baseline import build_ready_scenario
from aco_algorithm import AntColony, DEFAULTS


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "rush_hour"
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    net = RoadNetwork()
    sc = build_ready_scenario(name, net)
    print(f"Scenario: {name} | call {sc.start} -> {sc.goal}, "
          f"priority {sc.priority}, risk limit {sc.risk_limit:.3f}")
    print(f"Dijkstra (unconstrained): {sc.unconstrained_time:.3f} min, "
          f"risk {sc.baseline_risk:.3f} "
          f"({'feasible' if sc.baseline_feasible else 'INFEASIBLE'})")
    print(f"ACO settings: {DEFAULTS}\n")

    colony = AntColony(sc, seed=seed)
    best = float("inf")
    best_path = None
    for iteration in range(colony.p["n_iterations"]):
        t = iteration / colony.p["n_iterations"]
        alpha = colony.p["alpha_start"] + (colony.p["alpha_end"] - colony.p["alpha_start"]) * t
        beta = colony.p["beta_start"] - (colony.p["beta_start"] - colony.p["beta_end"]) * t
        decay = colony.p["decay_start"] + (colony.p["decay_end"] - colony.p["decay_start"]) * t
        all_paths = [colony.construct_solution(alpha, beta)
                     for _ in range(colony.p["n_ants"])]
        all_paths = [(p_, c_) for (p_, c_) in all_paths if p_ is not None]
        if all_paths:
            colony.spread_pheromone(all_paths, colony.p["n_best"])
            it_path, it_cost = min(all_paths, key=lambda x: x[1])
            if it_cost < best:
                best, best_path = it_cost, it_path
        colony.pheromone = (1 - decay) * colony.pheromone
        if iteration % 20 == 0 or iteration == colony.p["n_iterations"] - 1:
            print(f"iter {iteration:3d} | alpha {alpha:.2f} beta {beta:.2f} "
                  f"decay {decay:.3f} | max pheromone "
                  f"{colony.pheromone.max():.4f} | best penalized cost "
                  f"{best:.3f}")

    path = best_path
    t_min, risk = path_time(path, sc), path_risk(path, sc)
    print(f"\nACO route ({len(path) - 1} segments): {path}")
    print(f"travel time : {t_min:.3f} min "
          f"(unconstrained optimum {sc.unconstrained_time:.3f})")
    print(f"route risk  : {risk:.3f} (limit {sc.risk_limit:.3f})")
    print("-> " + ("FEASIBLE" if risk <= sc.risk_limit + 1e-9
                     else "INFEASIBLE"))


if __name__ == "__main__":
    main()
