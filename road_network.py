"""Road-network model for the Emergency Vehicle Route Optimization project.

The city is modelled as an undirected grid graph:
  - nodes  = intersections
  - edges  = road segments with a distance, a free-flow speed and a road type

Travel time (minutes) of an edge:
    time = distance_km / (free_flow_speed_kmh / congestion_level) * 60
congestion_level >= 1 (1.0 = free flow, higher = more traffic).

Closed roads are removed from the usable network (hard constraint).
"""

import numpy as np


class Edge:
    def __init__(self, index, u, v, distance_km, speed_kmh, arterial, risk):
        self.index = index
        self.u = u
        self.v = v
        self.distance_km = distance_km
        self.speed_kmh = speed_kmh
        self.arterial = arterial
        self.risk = risk                # exposure 0..1 (schools, narrow streets)


class RoadNetwork:
    """A rows x cols grid road network.

    The size is a constructor argument. Everything that has to stay in
    proportion is derived from it: the number of school zones and, in the
    closures scenario, the number of closed roads (both scale with the size
    of the network), and the policy risk caps (see policy_risk_limit).
    """

    def __init__(self, rows=20, cols=20, seed=42):
        self.rows = rows
        self.cols = cols
        self.n_nodes = rows * cols
        rng = np.random.default_rng(seed)
        self.edges = []
        self.adj = {i: [] for i in range(self.n_nodes)}

        # deterministic "school zones": edges near these nodes carry extra risk.
        # Four zones on the 100-node grid, scaled with the number of nodes so
        # the density of sensitive areas stays the same at any size.
        n_schools = max(4, round(4 * self.n_nodes / 100))
        schools = set(rng.choice(self.n_nodes, size=n_schools, replace=False).tolist())
        near_school = set(schools)
        for s in schools:
            r, c = divmod(s, cols)
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                if 0 <= r + dr < rows and 0 <= c + dc < cols:
                    near_school.add((r + dr) * cols + (c + dc))
        self.school_zones = sorted(near_school)

        def edge_risk(u, v, arterial, rng):
            # narrow local streets are riskier than arterials
            risk = float(rng.uniform(0.10, 0.35) if arterial
                         else rng.uniform(0.30, 0.60))
            if u in near_school or v in near_school:
                risk += 0.35
            return round(min(risk, 1.0), 3)

        def node_id(r, c):
            return r * cols + c

        idx = 0
        for r in range(rows):
            for c in range(cols):
                u = node_id(r, c)
                if c + 1 < cols:
                    v = node_id(r, c + 1)
                    arterial = (r % 3 == 0)          # every 3rd row is an arterial
                    dist = float(0.5 + rng.uniform(0.0, 0.2))
                    speed = 50.0 if arterial else 30.0
                    self.edges.append(Edge(idx, u, v, dist, speed, arterial,
                                           edge_risk(u, v, arterial, rng)))
                    self.adj[u].append((v, idx))
                    self.adj[v].append((u, idx))
                    idx += 1
                if r + 1 < rows:
                    v = node_id(r + 1, c)
                    arterial = (c % 3 == 0)          # every 3rd column is an arterial
                    dist = float(0.5 + rng.uniform(0.0, 0.2))
                    speed = 50.0 if arterial else 30.0
                    self.edges.append(Edge(idx, u, v, dist, speed, arterial,
                                           edge_risk(u, v, arterial, rng)))
                    self.adj[u].append((v, idx))
                    self.adj[v].append((u, idx))
                    idx += 1

    def coord(self, node):
        """(x, y) coordinates used for plotting."""
        return (node % self.cols, self.rows - 1 - node // self.cols)


# Standing-operations policy: the maximum total route risk allowed per call.
# The per-road risk is an exposure value per road segment (0..1: schools,
# narrow streets, junctions), so a route's total risk grows with the length
# of the call. The policy is therefore stated as an allowance per kilometre
# of the call's direct distance, which is a property of the call, not of any
# route, baseline or algorithm result:
#   priority 1 (routine)  : 0.42 exposure units per km - routine calls must
#                           favour safe roads
#   priority 2 (urgent)   : 0.50
#   priority 3 (critical) : 0.60 - critical calls may accept more risk
# The cap for a call is the allowance times the call's direct distance, so
# the same policy keeps the same meaning on any network size. The allowance
# is the constant; the cap follows the call.
POLICY_RISK_PER_KM = {1: 0.42, 2: 0.50, 3: 0.60}

# Mean length of one road segment in the generated grid (segments are drawn
# from 0.5-0.7 km), used to turn a segment count into kilometres.
MEAN_EDGE_KM = 0.6


def policy_risk_limit(network, start, goal, priority):
    """Risk cap for one call: the priority's per-km allowance times the
    call's direct (Manhattan) distance across the grid."""
    r0, c0 = divmod(int(start), network.cols)
    r1, c1 = divmod(int(goal), network.cols)
    hops = abs(r1 - r0) + abs(c1 - c0)
    return round(POLICY_RISK_PER_KM[priority] * hops * MEAN_EDGE_KM, 2)


class Scenario:
    """A traffic state of the network: per-edge congestion, closed roads,
    plus the emergency call (start, destination, priority).

    The objective is CONSTRAINED: minimize travel time subject to
    total route risk <= risk_limit (a resource-constrained shortest path).
    risk_limit is an absolute operations-policy cap per call priority."""

    def __init__(self, name, network, congestion, closed, start, goal, priority):
        self.name = name
        self.network = network
        self.congestion = congestion          # np.array, one level per edge
        self.closed = set(closed)             # set of edge indices
        self.start = start
        self.goal = goal
        self.priority = priority              # 1 (routine) .. 3 (critical)
        self.weights = self._travel_times()   # np.array of minutes per edge
        self.risks = np.array([e.risk for e in network.edges])
        # policy cap for this call (see POLICY_RISK_PER_KM / policy_risk_limit)
        self.risk_limit = policy_risk_limit(network, start, goal, priority)

    def _travel_times(self):
        t = np.zeros(len(self.network.edges))
        for e in self.network.edges:
            effective_speed = e.speed_kmh / self.congestion[e.index]
            t[e.index] = e.distance_km / effective_speed * 60.0
        return t

    def usable_adj(self, node):
        """Neighbours reachable from `node` without using a closed road."""
        return [(v, e) for (v, e) in self.network.adj[node] if e not in self.closed]


def build_scenario(name, network, seed=7, start=None, goal=None,
                   priority=None):
    """Build one of the three traffic scenarios defined for the project.

    start/goal/priority override the scenario's default emergency call
    (used by the randomised feasibility study)."""
    req_start, req_goal, req_priority = start, goal, priority
    rng = np.random.default_rng(seed)
    n_edges = len(network.edges)
    congestion = np.ones(n_edges)
    closed = set()

    if name == "normal":
        # light traffic everywhere, no closures
        congestion = 1.0 + rng.uniform(0.0, 0.3, n_edges)
        start, goal, priority = 0, network.n_nodes - 1, 1
        # (defaults; may be overridden below)

    elif name == "rush_hour":
        # heavy congestion on arterials, moderate on local roads
        for e in network.edges:
            if e.arterial:
                congestion[e.index] = 2.0 + rng.uniform(0.0, 1.0)
            else:
                congestion[e.index] = 1.2 + rng.uniform(0.0, 0.6)
        start, goal, priority = 4, network.n_nodes - 5, 2

    elif name == "closures":
        # rush-hour congestion PLUS several closed roads
        for e in network.edges:
            if e.arterial:
                congestion[e.index] = 2.0 + rng.uniform(0.0, 1.0)
            else:
                congestion[e.index] = 1.2 + rng.uniform(0.0, 0.6)
        # eight closures on the 180-road grid, scaled with the number of roads
        # so the closure density stays the same at any size
        candidates = [e.index for e in network.edges]
        n_closed = max(8, round(8 * n_edges / 180))
        for e in rng.choice(candidates, size=n_closed, replace=False):
            closed.add(int(e))
        start, goal, priority = 0, network.n_nodes - 1, 3

    else:
        raise ValueError("unknown scenario: %s" % name)

    if req_start is not None:
        start = int(req_start)
    if req_goal is not None:
        goal = int(req_goal)
    if req_priority is not None:
        priority = int(req_priority)
    return Scenario(name, network, congestion, closed, start, goal, priority)


def path_edges(path, scenario):
    """Edge indices used by a path, or None if the path is broken/closed."""
    edges = []
    for u, v in zip(path[:-1], path[1:]):
        edge = None
        for (w, e) in scenario.network.adj[u]:
            if w == v:
                edge = e
                break
        if edge is None or edge in scenario.closed:
            return None
        edges.append(edge)
    return edges


def path_time(path, scenario):
    """Travel time (minutes), or PENALTY if the path is broken."""
    edges = path_edges(path, scenario)
    if edges is None:
        return PENALTY
    return float(sum(scenario.weights[e] for e in edges))


def path_risk(path, scenario):
    """Total route risk, or PENALTY if the path is broken."""
    edges = path_edges(path, scenario)
    if edges is None:
        return PENALTY
    return float(sum(scenario.risks[e] for e in edges))


def path_cost(path, scenario):
    """Penalized objective: travel time + penalty on excess risk.

    Constraint handling (requirement 2): closed roads are a hard feasible-
    region restriction (they are never offered to the search); the risk
    limit is handled with a penalty function - every unit of risk above the
    budget costs RISK_PENALTY minutes. Broken or looping paths pay PENALTY.
    """
    if not path or path[0] != scenario.start or path[-1] != scenario.goal:
        return PENALTY
    if len(set(path)) != len(path):
        return PENALTY
    t = path_time(path, scenario)
    if t >= PENALTY:
        return PENALTY
    excess = path_risk(path, scenario) - (scenario.risk_limit or float("inf"))
    return t + RISK_PENALTY * max(0.0, excess)


# Minutes charged per unit of risk above the budget.
RISK_PENALTY = 200.0


# Penalty cost for infeasible routes (penalty-function constraint handling).
PENALTY = 1e4


def random_walk_path(scenario, rng, max_steps=400):
    """Random simple path from start to goal (loop-erased walk).

    Used to initialise GA chromosomes. Returns None if no path found.
    """
    start, goal = scenario.start, scenario.goal
    path = [start]
    while path[-1] != goal and len(path) < max_steps:
        nbrs = [v for (v, e) in scenario.usable_adj(path[-1])]
        if not nbrs:
            return None
        nxt = int(rng.choice(nbrs))
        if nxt in path:                      # erase the loop
            path = path[:path.index(nxt) + 1]
        else:
            path.append(nxt)
    return path if path[-1] == goal else None
