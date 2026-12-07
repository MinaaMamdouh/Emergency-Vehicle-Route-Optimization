"""Repair functions (brief requirement 2: constraint handling may use repair).

repair_route(path, scenario): while the route breaks the risk cap, take the
highest-risk edge on the route and replace that one step with an alternative
sub-path (found by a weighted Dijkstra that avoids the edge and the route's
other nodes), trading a little travel time for lower risk. Iterates until
the route is feasible or no edge can be improved.
"""

import heapq
from road_network import path_edges, path_risk


def _alt_segment(scenario, u, v, banned_edge, avoid_nodes, lam):
    """Shortest (time + lam*risk) sub-path from u to v avoiding banned_edge
    and the nodes in avoid_nodes. Returns the node list [u, ..., v] or None.
    Results are memoised on the scenario object: repair is called on every
    individual of every generation, and the same (u, v, avoided set) requests
    repeat constantly, so the cache turns the search into a dict lookup."""
    cache = scenario.__dict__.setdefault("_repair_cache", {})
    key = (u, v, banned_edge, frozenset(avoid_nodes), lam)
    if key in cache:
        return cache[key]
    seg = _alt_segment_uncached(scenario, u, v, banned_edge, avoid_nodes, lam)
    if len(cache) < 500000:
        cache[key] = seg
    return seg


def _alt_segment_uncached(scenario, u, v, banned_edge, avoid_nodes, lam):
    dist = {u: 0.0}
    prev = {}
    pq = [(0.0, u)]
    seen = set()
    while pq:
        d, x = heapq.heappop(pq)
        if x in seen:
            continue
        seen.add(x)
        if x == v:
            break
        for (w, e) in scenario.usable_adj(x):
            if e == banned_edge or (w in avoid_nodes and w != v):
                continue
            nd = d + scenario.weights[e] + lam * scenario.risks[e]
            if nd < dist.get(w, float("inf")):
                dist[w] = nd
                prev[w] = x
                heapq.heappush(pq, (nd, w))
    if v not in dist:
        return None
    seg = [v]
    while seg[-1] != u:
        seg.append(prev[seg[-1]])
    seg.reverse()
    return seg


def repair_route(path, scenario, max_rounds=25, lam=5.0):
    """Iteratively replace the riskiest edge until the route respects the
    cap or no improvement is possible. Returns the (possibly still
    infeasible) repaired path."""
    for _ in range(max_rounds):
        if path is None:
            return path
        if path_risk(path, scenario) <= scenario.risk_limit + 1e-9:
            return path
        edges = path_edges(path, scenario)
        if edges is None:
            return path
        order = sorted(range(len(edges)),
                       key=lambda i: -scenario.risks[edges[i]])
        improved = False
        for i in order:
            u, v = path[i], path[i + 1]
            avoid = set(path) - {u, v}
            seg = _alt_segment(scenario, u, v, edges[i], avoid, lam)
            if seg is None:
                continue
            candidate = path[:i] + seg + path[i + 2:]
            if path_risk(candidate, scenario) < path_risk(path, scenario):
                path = candidate
                improved = True
                break
        if not improved:
            return path
    return path
