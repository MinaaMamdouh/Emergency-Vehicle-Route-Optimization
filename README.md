# Emergency Vehicle Route Optimization (AI401 - Idea 3)

Route an emergency vehicle through a city road network as fast as possible
while respecting a **risk policy**. Implemented from scratch in Python
(numpy only as an array/random helper; scipy only for the statistics in
`analysis.py`); matplotlib for charts, Streamlit for the UI.

This folder contains no results. Every number is produced by running the
commands in section 7. `results/` ships empty on purpose.

## 1. Problem formulation

The city is an undirected grid graph G = (V, E). The shipped network is
**20 x 20 = 400 intersections and 760 road segments** (`RoadNetwork(rows=20,
cols=20)`; the size is a constructor argument). Each edge e carries:

- distance d_e (0.5 - 0.7 km) and free-flow speed s_e (50 km/h arterial,
  30 km/h local; every 3rd row/column is an arterial)
- a congestion level c_e >= 1 (scenario-dependent)
- a risk/exposure r_e in [0, 1] (local streets 0.30-0.60, arterials
  0.10-0.35, +0.35 near school zones; deterministic from the seed). Mean
  edge risk is about 0.46.

Travel time: t_e = 60 * d_e * c_e / s_e minutes.

For an emergency call (start s, destination g, priority p) find a simple
path P from s to g minimizing

    T(P) = sum of t_e over P          subject to    R(P) = sum of r_e over P <= L(s, g, p)

### The risk policy (per-km caps)

Route risk is a sum over segments, so it grows with the length of the call.
A fixed cap such as 4.0, which fitted the old 10x10 grid, makes no sense on a
grid whose routes are 38 segments long (the safest corner-to-corner route
already has risk 8.5). The policy is therefore an **allowance per km of the
call's direct (Manhattan) distance**:

    priority 1 (routine) : 0.42 per km     priority 2 (urgent) : 0.50 per km
    priority 3 (critical): 0.60 per km

    cap = allowance x Manhattan hops x 0.6 km per hop

The allowance depends only on the call. It is never fitted to a route, to the
Dijkstra baseline or to an algorithm result. On the three named scenarios the
caps are:

| Scenario | Call | Priority | Cap |
|----------|------|----------|-----|
| normal    | 0 -> 399 | 1 | 9.58  |
| rush_hour | 4 -> 395 | 2 | 9.00  |
| closures  | 0 -> 399 | 3 | 13.68 |

Network features that scale with size: school sites (4 per 100 nodes, 16 on
the 20x20 grid, 69 intersections inside their zones) and closures in the `closures` scenario (8 per 180 roads, 34
on 20x20). Closed roads are a hard constraint (never offered to the search).

Verified facts of the 20x20 instance (printed by `part1_network_baseline.py`):

| Scenario | Cap | Dijkstra time | Dijkstra risk | Respects cap? | Safest route risk |
|----------|-----|---------------|---------------|---------------|-------------------|
| normal    | 9.58  | 29.755 min | 13.116 | NO | 8.48 |
| rush_hour | 9.00  | 47.295 min | 16.252 | NO | 7.30 |
| closures  | 13.68 | 58.741 min | 16.008 | NO | 8.48 |

So every scenario has a feasible route (the safest route is under the cap)
and the time-optimal Dijkstra route is infeasible in all three.

A randomised check of 100 calls per scenario (random start, goal, priority;
seed 99) is also printed by Part 1. Dijkstra violates the policy in 57, 90 and
86 of 100 calls. Many of those calls (41, 45 and 50) have no feasible route at
all, because a short call has little room under a per-km allowance. That check
is a motivation for the side constraint only; the experiments use the three
named scenarios, which are all satisfiable.

### Why this is not plain shortest path

The risk constraint couples all edges of a route through a second, independent
weight. This is the **resource-constrained shortest path problem** (RCSPP),
NP-hard in general: the fastest prefix can force a slow suffix to stay under
the risk budget. Dijkstra solves only the unconstrained relaxation min T(P).
Its route is the baseline, and it is infeasible whenever it breaks the policy.

### Constraint handling

- Closed roads: feasible-region restriction.
- Risk cap: penalty function, `cost(P) = T(P) + 200 * max(0, R(P) - L)`.
- Broken or looping routes: fixed penalty 1e4.
- Repair layer (`baseline.constrained_chain`, used by GA and PSO, default on):
  the decoded waypoint route is rebuilt leg by leg under an escalating risk
  weight (time + lam*risk, lam = 2/5/10/20/40/80) until it meets the cap.
- ACO repair (`repair.repair_route`, riskiest-edge substitution) is
  implemented and **off by default**. At 20x20 it changed nothing: on normal,
  seeds 0-5, ACO produced route-for-route identical results with and without
  it (2/6 feasible in both). The cause was upstream, in the ants' heuristic
  (section 2), so the heuristic was fixed and repair stays off.
- Seeded initialisation (GA and PSO, `seed_init=True`) is implemented but off.
  A seeded run starts from a good known route, so it hides the search. It
  exists only as an ablation row.

## 2. The three IA algorithms

All three follow the course notebooks, adapted from TSP tours to constrained
s-t routes. Each adaptation is marked in the module docstring.

### ACO (`aco_algorithm.py`) - course Lab6 AntColony
- Path built node by node over usable edges, no revisits.
- Pheromone initialised to ones/len; probability proportional to
  pheromone^alpha * heuristic^beta; the best `n_best` ants deposit 1/cost;
  evaporation after deposit; alpha 1->3, beta 4->1, decay 0.05->0.02 (taught).
- Heuristic (adapted, two changes to the taught 1/distance):
  1. goal direction: divide by (1 + Manhattan hops to the goal). The taught
     heuristic is direction-blind, which suits a tour but lets an s-t search
     reinforce detours (measured earlier: 34.0 vs 20.7 min on the old grid).
  2. **risk weight (`risk_weight`, default 10)**:
     `eta = 1 / ((time + 10*risk) * (1 + hops_to_goal))`. With the time-only
     heuristic, ants walk fast but risky roads, and the penalty alone cannot
     pull the pheromone back. Measured on 20x20 over seeds 0-5 with
     `risk_weight = 0`: 2/6 feasible on normal, 0/6 on rush_hour, 3/6 on
     closures. With `risk_weight = 10`: 6/6 feasible on all three. A weight of
     2 and 5 gave 5/6 on normal, so the value matters. `risk_weight = 0`
     restores the taught time-only heuristic. Pheromone update, ramping and
     deposits are unchanged.
- Termination: `n_iterations` or `stagnation_limit` without improvement.

### GA (`ga_algorithm.py`) - course section-5 GA
- Chromosome: permutation of all nodes (taught).
- Decoder (adaptation, waypoint encoding): the permutation is read left to
  right and its first **3** usable nodes (s and g excluded) become ordered via
  points; the route is the shortest-time chain s -> w1 -> w2 -> w3 -> g, then
  repaired to the cap. A tour permutation cannot express an s-t route, and a
  walk-the-permutation decoder produced wandering routes that never met the
  cap. **Why 3 waypoints:** on 20x20 with 2 waypoints GA and PSO returned the
  identical route on every seed tested (30.223 min on normal, 3 of 3 seeds
  each), i.e. one optimum again. 3 waypoints give real run-to-run variation
  (normal, 3 seeds: GA 30.47-30.87 min, PSO 30.22-30.91 min).
- Fitness 1/cost; pairwise tournament selection; Order Crossover; swap
  mutation; elitism (taught). Duplicates are replaced by random permutations
  (diversity). Stops at `n_gen` or after `stagnation_limit` generations.

### PSO (`pso_algorithm.py`) - course PSO with LRV decode
- Real vector x in [0,1]^|V|; velocity v = w*v + c1*r1*(pbest-x) +
  c2*r2*(gbest-x), w from 0.9 to 0.4 (taught).
- Decoder: LRV ranking `argsort(-x)` as taught; the 3 highest-ranked nodes
  (s and g excluded) are the via points of the shortest-time chain, then
  repaired. Same waypoint adaptation and reason as the GA.
- Diversity: restart of the worst half when diversity collapses.

## 3. Verification run on the 20x20 instance (a check, not the study)

A handful of seeds per algorithm, run before the study. Cost in minutes of
travel time, feasible unless marked.

| Scenario | ACO (risk_weight 10) | GA | PSO |
|----------|----------------------|----|-----|
| normal    | 6/6 feasible, 31.3-34.1 (mostly 32.2-32.3) | 3/3, 30.47-30.87 | 4/4, 30.22-30.91 |
| rush_hour | 6/6 feasible, 51.7-60.0 | 3/3, 51.07-52.3 | 3/3, 50.52 (identical) |
| closures  | 6/6 feasible, 65.3-67.4 | 2/2, 61.23-61.27 | 3/3, 61.27-61.97 |

Small samples. They show that nothing collapses to infeasible, and that GA
and PSO lead ACO by a modest margin. PSO gave the same route on all three
rush_hour seeds, so its spread there may be near zero in the study. A first full 30-run ACO
configuration on normal (the check that experiments.py executes) gave 28/30
feasible, time 32.56 +- 1.00 min, so ACO is not perfectly reliable even with
the risk weight. The 30-run study and Wilcoxon tests decide what is real.

## 4. Parameter tuning and ablation

`tuning.py` varies one key parameter per algorithm (ACO `n_best` 2/4/8, GA
`pm` 0.05/0.15/0.30, PSO `c2` 1.0/1.5/2.0), 30 runs per value on rush_hour.
`ablation.py` runs the normal scenario with base / +repair / +repair+seeds
(30 runs, seeds paired across variants, 9000+). The shipped defaults
(`n_best` 2, `pm` 0.15, `c2` 1.0) were chosen on the old 10x10 instance and
have **not** been re-tuned for 20x20: re-run both scripts (section 7) and use
the winners if they differ. Nothing in this README states a tuning or ablation
result for 20x20.

## 5. Experiments

30 independent runs per algorithm per scenario (9 configurations, 270 runs).
Fixed stored seeds, rule `seed = 1000*scenario_index + 100*algorithm_index +
run_index`, written to `results/seeds.csv`. Each run records cost, travel
time, risk, feasibility, wall-clock seconds, iterations and iterations to the
best route. Dijkstra is deterministic and runs once per scenario.
`analysis.py` produces `summary.csv`, Wilcoxon signed-rank tests
(`wilcoxon.csv`, paired by run index) and charts: boxplots, convergence
curves, and a comparison against the Dijkstra time.

## 6. What this project does and does not claim

On a 400-node grid an exact label-setting solver for the resource-constrained
shortest path would also find the optimum, and the repair layer is itself
built on Dijkstra. This project does not claim that metaheuristics beat exact
methods. It implements and compares the three methods the brief requires
(ACO, GA, PSO) from scratch, in the course's formulations, against the
Dijkstra relaxation as the baseline, and reports how often each respects the
cap, how close each gets in travel time, how fast each converges, and where
each one struggles.

## 7. How to run

Install, once:

    pip install -r requirements.txt

Run from inside this folder, in this order:

    python part1_network_baseline.py          # network, caps, Dijkstra baseline
    python part2_aco.py normal 0              # ACO, one run with progress
    python part3_ga.py  normal 0              # GA, one run
    python part4_pso.py normal 0              # PSO, one run

    # study 1: 9 configurations x 30 runs. Run each line, one at a time.
    python experiments.py normal ACO
    python experiments.py normal PSO
    python experiments.py normal GA 0         # GA: split in halves
    python experiments.py normal GA 15
    python experiments.py rush_hour ACO
    python experiments.py rush_hour PSO
    python experiments.py rush_hour GA 0
    python experiments.py rush_hour GA 15
    python experiments.py closures ACO
    python experiments.py closures PSO
    python experiments.py closures GA 0
    python experiments.py closures GA 15
    python experiments.py                     # finalize: seeds, baseline, convergence
    python analysis.py                        # summary.csv, wilcoxon.csv, charts

    # tuning and ablation (optional but part of the brief)
    python tuning.py ACO 2 0                  # then 15; repeat for ACO 4 / 8
    python tuning.py GA 0.05 0                # then 15; GA 0.15, GA 0.3
    python tuning.py PSO 1.0 0                # then 15; PSO 1.5, PSO 2.0
    python tuning.py                          # tuning summary
    python ablation.py ACO base               # also repair; GA and PSO also repair_seeds
    python ablation.py                        # ablation summary

    streamlit run ui.py                       # Part 6: interactive UI

`experiments.py` skips a configuration that already has 30 rows in
`results/results.csv`; that is why `results/` ships empty. To redo a run,
delete `results/results.csv` first.

Expected runtime per run on an ordinary laptop (measured on 20x20): ACO about
3 s, PSO about 10-18 s, GA about 22-30 s on rush_hour and closures (about 16 s
on normal). So one 30-run configuration takes about 1.5 min (ACO), 5-9 min
(PSO) and 8-15 min (GA), and the 9 configurations about 1.5 hours in total.
Tuning and ablation take about as long again. Scenarios: `normal`,
`rush_hour`, `closures`.

## 8. Files

- `road_network.py` network, scenarios, policy caps, cost functions
- `baseline.py` Dijkstra, waypoint chaining, repair-by-rechaining
- `repair.py` riskiest-edge repair (optional, used by ACO if enabled)
- `aco_algorithm.py`, `ga_algorithm.py`, `pso_algorithm.py` the algorithms
- `part1_network_baseline.py` ... `part4_pso.py` per-part runners
- `experiments.py`, `tuning.py`, `ablation.py`, `analysis.py` studies
- `visualize.py`, `ui.py` charts and the Streamlit app
- `demo.py` one run of each algorithm on each scenario
- `results/` empty, filled by the commands above
