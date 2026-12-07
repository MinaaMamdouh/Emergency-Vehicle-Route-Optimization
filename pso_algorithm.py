"""Particle Swarm Optimization (PSO) - course formulation, adapted.

Standard PSO exactly as taught: linearly decreasing inertia w_max -> w_min,
cognitive/social constants c1, c2, velocity update
  v = w*v + c1*r1*(pbest - x) + c2*r2*(gbest - x).

Route decoding uses the course's LRV/SRV idea (taught for TSP): a
real-valued vector is converted into a node ordering by ranking it
(LRV = argsort of -x, i.e. largest value first). Adaptation: the course
ranks a complete TSP tour; here the ranking is used as node priorities
while walking the road graph from start to goal - at each step the usable,
unvisited neighbour with the best rank is taken. Closed roads are never
offered; a stuck walk pays the penalty; the risk limit enters through the
penalized fitness, exactly as in the other two algorithms.

Diversity (brief requirement 5; not part of the course version): when the
swarm's positional diversity falls below diversity_threshold, the worst
half is re-initialised (partial restart).
Constraint handling adds a repair function (brief requirement 2): decoded
routes that break the risk cap are repaired (repair.repair_route) before
scoring, which gives the rank-based decoder a way into narrow feasible
corridors.
Termination: n_iterations, or early stop after stagnation_limit iterations
without improvement (added; the course version runs a fixed count).
"""

import numpy as np
from road_network import path_cost, path_risk, PENALTY
from baseline import dijkstra, chain_path, constrained_chain, iters_to_best
from repair import repair_route

DEFAULTS = dict(
    n_particles=40,
    n_iterations=200,
    w_max=0.9,                 # taught inertia ramp
    w_min=0.4,
    c1=2.0,                    # taught constants
    c2=1.0,                    # taught value 2.0; tuned on this objective: 1.0/1.5/2.0 -> 1.0
    v_max=0.5,
    use_repair=True,         # repair infeasible decoded routes before scoring
    seed_init=False,         # OPTIONAL: seed near-feasible particles (ablation
                           # only - see ga_algorithm for why it is not default)
    diversity_threshold=0.05,
    stagnation_limit=80,
)


N_WAYPOINTS = 3        # ordered via nodes taken from the LRV ranking 


def decode(position, scenario):
    """LRV ranking decode, read as a waypoint order.

    argsort(-x) ranks the nodes exactly as taught; the highest-ranked
    N_WAYPOINTS nodes (start and goal excluded) are taken in rank order as
    via points, and the route is the shortest-time chain
    start -> w1 -> ... -> wk -> goal, so every decode is a connected route."""
    rank = np.argsort(-position)                 # LRV, as taught
    waypoints = []
    for node in rank:
        node = int(node)
        if node in (scenario.start, scenario.goal):
            continue
        waypoints.append(node)
        if len(waypoints) == N_WAYPOINTS:
            break
    return waypoints


def run_pso(scenario, seed=0, **params):
    p = {**DEFAULTS, **params}
    rng = np.random.default_rng(seed)
    n = scenario.network.n_nodes

    x = rng.random((p["n_particles"], n))
    v = np.zeros_like(x)

    if p["seed_init"]:
        # optional: seed a few particles with near-feasible routes
        # (risk-weighted Dijkstra) encoded for the LRV decoder
        for k, lam in enumerate((2.0, 5.0, 10.0, 20.0)):
            if k >= p["n_particles"]:
                break
            seed_path, _ = dijkstra(scenario, weights=scenario.weights
                                    + lam * scenario.risks)
            if seed_path:
                xs = np.full(n, 0.05)
                for i, node in enumerate(seed_path):
                    xs[node] = 1.0 - i / n
                x[k] = xs

    def evaluate(xi):
        wps = decode(xi, scenario)
        if p["use_repair"]:
            path, _ = constrained_chain(scenario, wps)   # repair to the cap
        else:
            path = chain_path(scenario, wps)             # base variant: no repair
        return (path_cost(path, scenario) if path else PENALTY), path

    pbest_x = x.copy()
    pbest_cost = np.full(p["n_particles"], PENALTY)
    pbest_path = [None] * p["n_particles"]
    for i in range(p["n_particles"]):
        pbest_cost[i], pbest_path[i] = evaluate(x[i])

    g = int(np.argmin(pbest_cost))
    gbest_x = pbest_x[g].copy()
    gbest_cost = float(pbest_cost[g])
    gbest_path = pbest_path[g]

    history = []
    last_improve = 0
    for iteration in range(p["n_iterations"]):
        # taught linear inertia decrease
        w = p["w_max"] - ((p["w_max"] - p["w_min"]) * iteration
                          / p["n_iterations"])
        r1 = rng.random(x.shape)
        r2 = rng.random(x.shape)
        v = (w * v
             + p["c1"] * r1 * (pbest_x - x)
             + p["c2"] * r2 * (gbest_x - x))
        np.clip(v, -p["v_max"], p["v_max"], out=v)
        np.clip(x + v, 0.0, 1.0, out=x)

        for i in range(p["n_particles"]):
            cost, path = evaluate(x[i])
            if cost < pbest_cost[i]:
                pbest_cost[i], pbest_x[i], pbest_path[i] = cost, x[i].copy(), path
                if cost < gbest_cost:
                    gbest_cost = float(cost)
                    gbest_x = x[i].copy()
                    gbest_path = path
                    last_improve = iteration

        # diversity preservation: partial restart of the worst half
        diversity = float(np.mean(np.std(x, axis=0)))
        if diversity < p["diversity_threshold"]:
            worst = np.argsort(pbest_cost)[p["n_particles"] // 2:]
            x[worst] = rng.random((len(worst), n))
            v[worst] = 0.0
            pbest_x[worst] = x[worst]
            pbest_cost[worst] = PENALTY

        history.append(gbest_cost)
        if iteration - last_improve >= p["stagnation_limit"]:
            break

    return {"best_path": gbest_path, "best_cost": float(gbest_cost),
            "history": history, "iterations": len(history),
            "iters_to_best": iters_to_best(history, gbest_cost)}
