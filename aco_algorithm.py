"""Ant Colony Optimization (ACO) - course Lab6 formulation, adapted.

Follows the taught AntColony structure: a pheromone matrix initialised to
ones/len, ants that construct solutions node by node with
pick_move = pheromone^alpha * heuristic^beta, heuristic = 1/cost, the best
n_best ants depositing 1/cost, evaporation applied after the deposit, and
dynamic parameter ramping: alpha, beta and decay are linearly interpolated
from their start to end values across the run (that ramping is the course's
exploration/diversity mechanism: weak pheromone influence early, strong late).

Adaptation to the constrained s-t path problem (the course version solves
TSP tours over a complete distance matrix, which cannot express our
constraints):
  - ants build a path from start to goal over the road graph's usable edges
    only (closed roads are never offered), stopping at the goal instead of
    completing a tour; a stuck ant is infeasible and pays the penalty;
  - deposits are proportional to 1/penalized_cost, so routes that respect
    the risk limit are reinforced;
  - the heuristic is goal-directed: eta_e = 1 / (time_e * (1 + Manhattan
    distance in hops from the target node to the goal)). The taught
    heuristic 1/distance is direction-blind, which is correct for a tour
    but lets an s-t search reinforce detours; this is the same inverse-cost
    idea with the destination factored in.
Termination: n_iterations, or early stop after stagnation_limit iterations
without improvement (added; the course version runs a fixed count).
"""

import numpy as np
from road_network import path_cost, path_risk, PENALTY
from baseline import iters_to_best
from repair import repair_route

DEFAULTS = dict(
    n_ants=40,
    n_best=2,                # tuned on this objective: 2/4/8 -> 2 (mean 21.09 vs 21.33 vs 22.26)
    n_iterations=200,
    alpha_start=1.0, alpha_end=3.0,      # taught ramping (Lab6)
    beta_start=4.0, beta_end=1.0,
    decay_start=0.05, decay_end=0.02,
    use_repair=False,        # measured on the normal scenario: the repair layer
                             # reduced ACO feasibility (24/30 against 27/30) and
                             # lengthened the failing routes, so it ships OFF for
                             # ACO. results/ablation.csv holds both rows.
    risk_weight=10.0,        # adaptation: heuristic = 1/((time + 10*risk) * (1+hops-to-goal)); 0 = time-only (measured 2/6 normal, 0/6 rush_hour, 3/6 closures feasible)
    stagnation_limit=80,
)


class AntColony:
    def __init__(self, scenario, seed=0, **params):
        p = {**DEFAULTS, **params}
        p["n_ants"] = int(p["n_ants"])
        p["n_best"] = int(p["n_best"])
        p["n_iterations"] = int(p["n_iterations"])
        self.p = p
        self.sc = scenario
        self.rng = np.random.default_rng(seed)
        n_edges = len(scenario.network.edges)
        # pheromone initialised as ones/len, as taught
        self.pheromone = np.ones(n_edges) / n_edges
        self.heuristic = self._goal_directed_heuristic()

    def _goal_directed_heuristic(self):
        """eta_e = 1 / (time_e * (1 + hops-to-go estimate))."""
        sc = self.sc
        cols = sc.network.cols

        def hops(u, v):
            ur, uc = divmod(u, cols)
            vr, vc = divmod(v, cols)
            return abs(ur - vr) + abs(uc - vc)

        eta = np.zeros(len(sc.network.edges))
        for e in sc.network.edges:
            d = min(hops(e.u, sc.goal), hops(e.v, sc.goal))
            eta[e.index] = 1.0 / ((sc.weights[e.index] + self.p["risk_weight"] * sc.risks[e.index] + 1e-10) * (1 + d))
        return eta

    def pick_move(self, current, visited, alpha, beta):
        options = [(v, e) for (v, e) in self.sc.usable_adj(current)
                   if v not in visited]
        if not options:
            return None
        ph = np.array([self.pheromone[e] for (_, e) in options])
        he = np.array([self.heuristic[e] for (_, e) in options])
        probs_num = (ph ** alpha) * (he ** beta)
        if probs_num.sum() == 0:
            return options[int(self.rng.integers(0, len(options)))]
        probs = probs_num / probs_num.sum()
        return options[int(self.rng.choice(len(options), p=probs))]

    def construct_solution(self, alpha, beta):
        path = [self.sc.start]
        visited = {self.sc.start}
        while path[-1] != self.sc.goal:
            move = self.pick_move(path[-1], visited, alpha, beta)
            if move is None:                     # dead end: ant fails
                return None, PENALTY
            v, e = move
            path.append(v)
            visited.add(v)
        if (self.p["use_repair"]
                and path_risk(path, self.sc) > self.sc.risk_limit + 1e-9):
            path = repair_route(path, self.sc)
        return path, path_cost(path, self.sc)

    def spread_pheromone(self, all_paths, n_best):
        sorted_paths = sorted(all_paths, key=lambda x: x[1])
        for path, cost in sorted_paths[:n_best]:
            for u, v in zip(path[:-1], path[1:]):
                for (w, e) in self.sc.network.adj[u]:
                    if w == v:
                        self.pheromone[e] += 1.0 / (cost + 1e-10)

    def run(self):
        p = self.p
        best_path, best_cost = None, PENALTY
        history = []
        last_improve = 0
        for iteration in range(p["n_iterations"]):
            # dynamic parameter ramping, exactly as taught
            t = iteration / p["n_iterations"]
            alpha = p["alpha_start"] + (p["alpha_end"] - p["alpha_start"]) * t
            beta = p["beta_start"] - (p["beta_start"] - p["beta_end"]) * t
            decay = p["decay_start"] + (p["decay_end"] - p["decay_start"]) * t

            all_paths = [self.construct_solution(alpha, beta)
                         for _ in range(p["n_ants"])]
            all_paths = [(path, cost) for (path, cost) in all_paths
                         if path is not None]
            if all_paths:
                self.spread_pheromone(all_paths, p["n_best"])
                it_path, it_cost = min(all_paths, key=lambda x: x[1])
                if it_cost < best_cost:
                    best_path, best_cost = it_path, it_cost
                    last_improve = iteration
            self.pheromone = (1 - decay) * self.pheromone   # evaporation
            history.append(best_cost)
            if iteration - last_improve >= p["stagnation_limit"]:
                break
        return {"best_path": best_path, "best_cost": float(best_cost),
                "history": history, "iterations": len(history),
            "iters_to_best": iters_to_best(history, best_cost)}


def run_aco(scenario, seed=0, **params):
    return AntColony(scenario, seed=seed, **params).run()
