"""Genetic Algorithm (GA) - course section-5 formulation, adapted.

Follows the taught GA: permutation chromosomes, fitness = 1/distance,
tournament selection between two sampled individuals, Order Crossover (OX),
swap mutation, and elitism (the best route is carried into the next
generation).

Adaptation to the constrained s-t path problem (the course version solves
a 5-city TSP, which cannot express our constraints):
  - the chromosome is a permutation of all nodes; a decoder walks the road
    graph from start to goal, always taking the usable, unvisited neighbour
    that appears earliest in the permutation. Closed roads are never
    offered; a stuck walk pays the penalty;
  - fitness = 1/penalized_cost, so routes that respect the risk limit score
    higher;
  - tournament selection, OX and swap mutation are applied to the
    permutation exactly as taught.
Diversity (brief requirement 5; not part of the course version): duplicate
chromosomes in the population are replaced with fresh random permutations.
Constraint handling adds a repair function and seeded initialisation
(brief requirement 2 allows both): decoded routes that break the risk cap
are repaired (repair.repair_route) before scoring, and the initial
population is seeded with near-feasible routes found by risk-weighted
Dijkstra, so the search starts inside the feasible corridor.
Termination: n_gen generations, or early stop after stagnation_limit
generations without improvement (added; the course version runs one round).
"""

import numpy as np
from road_network import path_cost, path_risk, PENALTY
from baseline import dijkstra, chain_path, constrained_chain, iters_to_best
from repair import repair_route

DEFAULTS = dict(
    pop_size=40,
    n_gen=200,
    pm=0.15,           # mutation probability (tuned: 0.05/0.15/0.30)
    use_repair=True,       # repair infeasible decoded routes before scoring
    seed_init=False,       # OPTIONAL: seed near-feasible routes (ablation only;
                           # drives variance to ~0 because the seed is already
                           # the best known route - not the headline config)
    elitism=1,         # taught elitism: the best route survives
    stagnation_limit=80,
)


N_WAYPOINTS = 3        # ordered via nodes carried by one chromosome 


def decode(perm, scenario):
    """Permutation -> route (waypoint encoding).

    The permutation is read left to right; the first N_WAYPOINTS usable
    nodes (start and goal excluded) become ordered via points, and the
    route is the shortest-time chain start -> w1 -> ... -> wk -> goal.
    Every decode therefore yields a connected route; which waypoints the
    permutation lists decides how long and how risky that route is.
    (The course's TSP permutation cannot express s-t routes directly, so
    the permutation is read as a waypoint order instead of a visit order.)"""
    waypoints = []
    for node in perm:
        node = int(node)
        if node in (scenario.start, scenario.goal):
            continue
        waypoints.append(node)
        if len(waypoints) == N_WAYPOINTS:
            break
    return waypoints


def order_crossover(parent1, parent2, rng):
    """Order Crossover (OX), as taught in section 5."""
    size = len(parent1)
    i, j = sorted(rng.choice(size, 2, replace=False).tolist())
    child = [None] * size
    child[i:j + 1] = parent1[i:j + 1]
    pos = (j + 1) % size
    for node in parent2:
        if node not in child:
            child[pos] = node
            pos = (pos + 1) % size
    return child


def swap_mutation(chromosome, rng):
    """Swap mutation, as taught in section 5."""
    a, b = rng.choice(len(chromosome), 2, replace=False)
    chromosome[a], chromosome[b] = chromosome[b], chromosome[a]
    return chromosome


def run_ga(scenario, seed=0, **params):
    p = {**DEFAULTS, **params}
    rng = np.random.default_rng(seed)
    n = scenario.network.n_nodes

    pop = [rng.permutation(n) for _ in range(p["pop_size"])]

    def evaluate(perm):
        wps = decode(perm, scenario)
        if p["use_repair"]:
            path, _ = constrained_chain(scenario, wps)   # repair to the cap
        else:
            path = chain_path(scenario, wps)             # base variant: no repair
        cost = path_cost(path, scenario) if path else PENALTY
        return cost, path

    if p["seed_init"]:
        # optional: seed near-feasible routes (risk-weighted Dijkstra),
        # encoded as permutations that decode back to those routes
        seeds = []
        for lam in (2.0, 5.0, 10.0, 20.0):
            w = scenario.weights + lam * scenario.risks
            seed_path, _ = dijkstra(scenario, weights=w)
            if seed_path:
                rest = [node for node in range(n) if node not in set(seed_path)]
                seeds.append(np.array(seed_path + rest))
        pop = seeds + pop[len(seeds):]

    costs = np.zeros(len(pop))
    for i in range(p["pop_size"]):
        costs[i], _ = evaluate(pop[i])

    p["pop_size"] = len(pop)
    best_i = int(np.argmin(costs))
    best_path_cost = evaluate(pop[best_i])
    best_cost, best_path = float(best_path_cost[0]), best_path_cost[1]
    history = []
    last_improve = 0

    for gen in range(p["n_gen"]):
        # elitism: carry the best chromosome into the next generation
        elite = pop[int(np.argmin(costs))].copy()
        new_pop = [elite]

        while len(new_pop) < p["pop_size"]:
            # tournament selection between two sampled individuals (taught)
            a, b = rng.integers(0, len(pop), 2)
            parent1 = pop[a] if costs[a] < costs[b] else pop[b]
            a, b = rng.integers(0, len(pop), 2)
            parent2 = pop[a] if costs[a] < costs[b] else pop[b]
            child = order_crossover(parent1.tolist(), parent2.tolist(), rng)
            child = np.array(child)
            if rng.random() < p["pm"]:
                child = swap_mutation(child, rng)
            new_pop.append(child)

        # diversity preservation: replace duplicate chromosomes
        seen, dupes = set(), []
        for i, chrom in enumerate(new_pop):
            key = chrom.tobytes()
            if key in seen:
                dupes.append(i)
            seen.add(key)
        for i in dupes:
            new_pop[i] = rng.permutation(n)

        pop = new_pop
        for i in range(p["pop_size"]):
            costs[i], _ = evaluate(pop[i])

        cur = int(np.argmin(costs))
        if costs[cur] < best_cost:
            best_cost, best_path = evaluate(pop[cur])
            best_cost = float(best_cost)
            last_improve = gen

        history.append(best_cost)
        if gen - last_improve >= p["stagnation_limit"]:
            break

    return {"best_path": best_path, "best_cost": float(best_cost),
            "history": history, "iterations": len(history),
            "iters_to_best": iters_to_best(history, best_cost)}
