"""PART 3 - Genetic Algorithm (course section-5 formulation, adapted).

Solves the risk-constrained emergency-routing problem from Part 1 with the
GA taught in section 5: permutation chromosomes, fitness = 1/cost, pairwise
tournament selection, Order Crossover, swap mutation and elitism. Adapted
from TSP tours to s-t paths through the waypoint encoding described in
ga_algorithm.py, with the repair layer on and no seeded population, which is
the configuration the report uses.

Run with:  python3 part3_ga.py [scenario] [seed]   (needs only numpy)
"""

import sys
from road_network import RoadNetwork, path_time, path_risk
from baseline import build_ready_scenario
from ga_algorithm import run_ga, DEFAULTS


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "normal"
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    net = RoadNetwork()
    sc = build_ready_scenario(name, net)
    print(f"Scenario: {name} | call {sc.start} -> {sc.goal}, "
          f"priority {sc.priority}, risk limit {sc.risk_limit:.3f}")
    print(f"Dijkstra (unconstrained): {sc.unconstrained_time:.3f} min, "
          f"risk {sc.baseline_risk:.3f} "
          f"({'feasible' if sc.baseline_feasible else 'INFEASIBLE'})")
    print(f"GA settings: {DEFAULTS}\n")

    r = run_ga(sc, seed=seed)
    for gen, cost in enumerate(r["history"]):
        if gen % 20 == 0 or gen == len(r["history"]) - 1:
            print(f"generation {gen:3d} | best penalized cost {cost:.3f}")

    path = r["best_path"]
    t_min, risk = path_time(path, sc), path_risk(path, sc)
    print(f"\nGA route ({len(path) - 1} segments): {path}")
    print(f"travel time : {t_min:.3f} min "
          f"(unconstrained optimum {sc.unconstrained_time:.3f})")
    print(f"route risk  : {risk:.3f} (limit {sc.risk_limit:.3f}) -> "
          f"{'FEASIBLE' if risk <= sc.risk_limit + 1e-9 else 'INFEASIBLE'}")
    print(f"best route found at generation {r['iters_to_best']} of "
          f"{r['iterations']}")


if __name__ == "__main__":
    main()
