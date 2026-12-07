"""PART 4 - Particle Swarm Optimization (course formulation, adapted).

Solves the risk-constrained emergency-routing problem from Part 1 with the
PSO taught in the course: linearly decreasing inertia w 0.9 -> 0.4, cognitive
and social constants, v = w*v + c1*r1*(pbest-x) + c2*r2*(gbest-x), and the
LRV ranking decode. Adapted from TSP tours to s-t paths through the waypoint
encoding described in pso_algorithm.py, with the repair layer on and no
seeded swarm, which is the configuration the report uses.

Run with:  python3 part4_pso.py [scenario] [seed]   (needs only numpy)
"""

import sys
from road_network import RoadNetwork, path_time, path_risk
from baseline import build_ready_scenario
from pso_algorithm import run_pso, DEFAULTS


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
    print(f"PSO settings: {DEFAULTS}\n")

    r = run_pso(sc, seed=seed)
    for it, cost in enumerate(r["history"]):
        if it % 20 == 0 or it == len(r["history"]) - 1:
            print(f"iteration {it:3d} | best penalized cost {cost:.3f}")

    path = r["best_path"]
    t_min, risk = path_time(path, sc), path_risk(path, sc)
    print(f"\nPSO route ({len(path) - 1} segments): {path}")
    print(f"travel time : {t_min:.3f} min "
          f"(unconstrained optimum {sc.unconstrained_time:.3f})")
    print(f"route risk  : {risk:.3f} (limit {sc.risk_limit:.3f}) -> "
          f"{'FEASIBLE' if risk <= sc.risk_limit + 1e-9 else 'INFEASIBLE'}")
    print(f"best route found at iteration {r['iters_to_best']} of "
          f"{r['iterations']}")


if __name__ == "__main__":
    main()
