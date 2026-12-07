"""Conventional baseline: Dijkstra shortest-time path (deterministic).

Dijkstra solves the UNCONSTRAINED shortest-time problem. Under the risk
constraint its route is often infeasible, which is exactly why the
metaheuristics are needed for the constrained problem.
"""

import heapq

from road_network import build_scenario, path_risk


def build_ready_scenario(name, network, seed=7, start=None, goal=None,
                         priority=None):
    """Build a scenario (risk limit = absolute policy cap per priority) and
    attach the Dijkstra baseline facts used for reporting."""
    sc = build_scenario(name, network, seed=seed, start=start, goal=goal,
                        priority=priority)
    path, cost = dijkstra(sc)
    _, min_risk = dijkstra(sc, weights=sc.risks)
    sc.min_risk = min_risk                       # best achievable route risk
    sc.unconstrained_time = cost                 # time-optimal, ignores risk
    sc.baseline_risk = path_risk(path, sc)
    sc.baseline_feasible = sc.baseline_risk <= sc.risk_limit + 1e-9
    sc.baseline_path = path
    return sc


def dijkstra(scenario, weights=None):
    """Shortest path from start to goal under the given per-edge weights
    (default: travel time), ignoring closed roads.

    Returns (path, cost). Deterministic, so one run per scenario.
    """
    w = scenario.weights if weights is None else weights
    dist = {scenario.start: 0.0}
    prev = {}
    pq = [(0.0, scenario.start)]
    seen = set()
    while pq:
        d, u = heapq.heappop(pq)
        if u in seen:
            continue
        seen.add(u)
        if u == scenario.goal:
            break
        for (v, e) in scenario.usable_adj(u):
            nd = d + w[e]
            if nd < dist.get(v, float("inf")):
                dist[v] = nd
                prev[v] = (u, e)
                heapq.heappush(pq, (nd, v))
    if scenario.goal not in dist:
        return None, float("inf")
    path = [scenario.goal]
    while path[-1] != scenario.start:
        path.append(prev[path[-1]][0])
    path.reverse()
    return path, dist[scenario.goal]


def shortest_path(scenario, source, target, weights=None):
    """Shortest path between two arbitrary nodes (same rule as dijkstra:
    per-edge weights, closed roads never offered). Returns (path, cost);
    path is None when the pair is disconnected."""
    if source == target:
        return [source], 0.0
    w = scenario.weights if weights is None else weights
    dist = {source: 0.0}
    prev = {}
    pq = [(0.0, source)]
    seen = set()
    while pq:
        d, x = heapq.heappop(pq)
        if x in seen:
            continue
        seen.add(x)
        if x == target:
            break
        for (y, e) in scenario.usable_adj(x):
            nd = d + w[e]
            if nd < dist.get(y, float("inf")):
                dist[y] = nd
                prev[y] = x
                heapq.heappush(pq, (nd, y))
    if target not in dist:
        return None, float("inf")
    seg = [target]
    while seg[-1] != source:
        seg.append(prev[seg[-1]])
    seg.reverse()
    return seg, dist[target]


def chain_path(scenario, waypoints, lam=0.0):
    """Build a connected route start -> w1 -> ... -> wk -> goal by chaining
    shortest segments under the weight time + lam*risk. lam=0 gives the
    fastest chain; larger lam trades time for a lower-risk chain.
    Returns None if any leg is disconnected."""
    cache = scenario.__dict__.setdefault("_sp_cache", {})
    w = None if lam == 0.0 else scenario.weights + lam * scenario.risks

    def leg(a, b):
        key = (a, b, lam)
        if key not in cache:
            cache[key] = shortest_path(scenario, a, b, weights=w)
        return cache[key]

    path = [scenario.start]
    for wp in list(waypoints) + [scenario.goal]:
        seg, _ = leg(path[-1], wp)
        if seg is None:
            return None
        path.extend(seg[1:])
    return path


RISK_LAMBDAS = (2.0, 5.0, 10.0, 20.0, 40.0, 80.0)


def constrained_chain(scenario, waypoints):
    """Waypoint route under the risk cap (the repair step for the decoders).

    First the fastest chain through the waypoints is built. If it breaks
    the cap, the same waypoints are re-chained with an escalating risk
    weight lam (time + lam*risk) until the route is feasible, so the
    chromosome still decides the route and only the risk balance inside
    each leg is repaired. Returns (path, feasible)."""
    path = chain_path(scenario, waypoints)
    if path is None:
        return None, False
    if path_risk(path, scenario) <= scenario.risk_limit + 1e-9:
        return path, True
    for lam in RISK_LAMBDAS:
        alt = chain_path(scenario, waypoints, lam)
        if alt is not None and path_risk(alt, scenario) <= scenario.risk_limit + 1e-9:
            return alt, True
    return path, False


def iters_to_best(history, best_cost):
    """First iteration/generation at which the run's final best cost was
    reached (0 = already in the initial population)."""
    for i, c in enumerate(history):
        if c <= best_cost + 1e-9:
            return i
    return len(history)
