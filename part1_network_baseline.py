"""PART 1 - Road network model, risk policy and Dijkstra baseline.

Builds the 20x20 grid road network (size is an argument of RoadNetwork) (intersections = nodes, roads = edges).
Every edge has:
  - distance (km) and free-flow speed (km/h)
  - a risk/exposure attribute 0..1 (narrow local streets and roads near
    school zones are riskier; generated deterministically from the seed)

The risk limit is a STANDING OPERATIONS POLICY per call priority: an exposure
allowance per km of the call's direct distance, chosen independently of any
route or algorithm (road_network.py):
    priority 1 (routine)  : 0.42 risk units per km
    priority 2 (urgent)   : 0.50
    priority 3 (critical) : 0.60
On the named 20x20 scenarios this gives caps of 9.58 / 9.00 / 13.68.

The script then:
  1. prints the three named demo scenarios with the Dijkstra shortest-time
     baseline and whether its route respects the policy limit;
 2. runs a randomised check of 100 emergency calls per scenario (random
     origin/destination/priority, fixed seed) and reports how often the
     time-optimal Dijkstra route violates the policy - the empirical
     motivation for the intelligent algorithms in Parts 2-4, since Dijkstra
     cannot handle the side constraint.

Run with:  python3 part1_network_baseline.py     (needs only numpy)
"""

import numpy as np
from road_network import RoadNetwork, path_risk, POLICY_RISK_PER_KM
from baseline import dijkstra, build_ready_scenario

N_CALLS = 100


def main():
    net = RoadNetwork(rows=20, cols=20, seed=42)
    print(f"Grid: {net.rows} x {net.cols} = {net.n_nodes} intersections, "
          f"{len(net.edges)} road segments")
    print(f"Risk policy (exposure allowance per km of direct distance): "
          f"{POLICY_RISK_PER_KM}")

    print("\n--- Named demo scenarios ---")
    for name in ["normal", "rush_hour", "closures"]:
        sc = build_ready_scenario(name, net)
        print(f"\n[{name}] call {sc.start} -> {sc.goal}, "
              f"priority {sc.priority}, closed roads {len(sc.closed)}, "
              f"policy cap {sc.risk_limit}")
        print(f"  Dijkstra: {sc.unconstrained_time:.3f} min, "
              f"risk {sc.baseline_risk:.3f} "
              f"({'respects' if sc.baseline_feasible else 'VIOLATES'} "
              f"the cap)")

    print("\n--- Randomised feasibility check "
          f"({N_CALLS} calls per scenario, seed 99) ---")
    rng = np.random.default_rng(99)
    for name in ["normal", "rush_hour", "closures"]:
        violations, unsatisfiable, times = 0, 0, []
        for _ in range(N_CALLS):
            start, goal = rng.integers(0, net.n_nodes, 2)
            if start == goal:
                continue
            priority = int(rng.integers(1, 4))
            sc = build_ready_scenario(name, net, start=start, goal=goal,
                                      priority=priority)
            if sc.min_risk > sc.risk_limit + 1e-9:
                unsatisfiable += 1   # no route can satisfy the policy here
            if not sc.baseline_feasible:
                violations += 1
            times.append(sc.unconstrained_time)
        print(f"[{name}] Dijkstra route violates the policy in "
              f"{violations}/{N_CALLS} calls "
              f"({unsatisfiable} of them have no feasible route at all); "
              f"mean time-optimal trip {np.mean(times):.2f} min")


if __name__ == "__main__":
    main()
