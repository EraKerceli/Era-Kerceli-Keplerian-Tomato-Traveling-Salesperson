# Keplerian Tomato Traveling Salesperson (SpOC 4)

Solutions for the **Keplerian Tomato Traveling Salesperson Problem (KTTSP)** of the
*Space Optimisation Challenge 4* (ESA Advanced Concepts Team, GECCO 2026).

A spacecraft has to visit every "tomato" orbiting the Moon exactly once as fast as possible.
Each transfer is a Lambert arc whose total ΔV must stay below `ΔV_max` (100 m/s), except for at most
`E = 5` special transfers that may use up to `ΔV_max^exception` (600 m/s).
The objective is the total mission time (days). Everything is validated with the checker in
`greedy.py` (`check()`): permutation, `t_i + tof_i <= t_{i+1}`, `tof >= tof_min`, ΔV limits,
number of exceptions and `t_max`.

## Results (best local solutions, all pass `check()`)

| Instance (file) | Name on the website | Tomatoes | Total time |
|---|---|---|---|
| `easy.kttsp`   | small  | 49   | **116.1 d** |
| `medium.kttsp` | medium | 181  | **191.1 d** |
| `hard.kttsp`   | large  | 1051 | **284.7 d** |

Solution vectors (`x = [t_1..t_{N-1}, tof_1..tof_{N-1}, pi_1..pi_N]`) are stored as `.npy` files
(`x_opt_new6.npy` for easy, `x_opt_win3.npy` for medium, `x_hard_revtsp4.npy` for hard).
These are the best results I obtained, not proven optima.

Progress along the way (total time in days): easy 140 → 136 → 128 → 122 → 118 → 116;
medium 267 → 231 → 217 → 212 → 199 → 191; hard 463 → 451 → 346 → 302 → 285.

## What the instances look like

Analysing the orbital elements shows a strong structure that all solvers exploit:

* **Two orbit families.** A "ring" at `a ≈ 1.5e7 m` (period ≈ 1.9 d) and a "low" family at
  `a ≈ 3.75e6 m` (period ≈ 0.24 d). Going between them costs ≈ 513 m/s (Hohmann), i.e. one
  *exception* transfer.
* **Inclination structure.** All orbits share a common node line (`Ω ≈ 0`) and differ mostly in
  inclination. The low family forms three clusters (`i ≈ 0, π/2, π`). The ring consists of a
  *ladder* of single tomatoes with regular inclination spacing (0.104 rad in easy, 0.052 in
  medium, 0.021 in hard) plus three dense clusters at the same inclinations.
  A plane change of `Δi` costs about `v·Δi` (≈ 572 m/s · Δi in the ring), so only a few
  neighbouring rungs of the ladder can be reached within 100 m/s.
* **Consequence.** A route needs at least 4 exceptions (enter/leave the three low clusters),
  leaving **one spare exception** for the slowest leg.
  Inside clusters the transfer time is set by phase differences (dense phases ⇒ short legs); on
  the ladder it is set by the best phase match among the few reachable neighbours.
* **Costs depend on time.** Pair costs drift slowly with time (relative phase changes by
  ≈ 0.01–0.02 rad/day), so orders optimised at one time are worse at another. This is why the
  later scripts use the real schedule times as references.

## Method overview

1. **Route skeleton.** Low cluster → ring cluster → ladder → polar ring cluster with an
   *excursion* to the polar low cluster → ladder → ring cluster → low cluster (or the reverse).
2. **Leg search (`route.search`).** For a leg `a → b` starting at `t`, scan waiting time and time of
   flight on a grid, evaluate the Lambert ΔV with pykep, refine the most promising cells with a
   local pattern search and keep the earliest arrival with `ΔV ≤ limit - margin`.
   A *polish* step then slides (wait, tof) to the earliest arrival that still satisfies the limit.
3. **Scheduling and beam search (`optimize.py`).** Given a visiting order, a beam search keeps
   several alternative arrival times per leg and decides where to spend the spare exception.
4. **Order improvements.** Cluster/window permutations simulated with real timings
   (`order_opt.py`, `window_opt.py`), moving the polar excursion to the slowest ladder edge
   (`move_block.py`), TSP on pair costs for clusters (`medium_plan.py`).
5. **Hard instance (`hard_plan.py`).** With 150-tomato clusters a cost matrix is too expensive, so
   each step evaluates only the nearest candidates in space (in parallel), picks the earliest
   arrival, and optionally uses a 2-step lookahead on the ladder. The ladder is then ordered
   globally with a TSP on pair costs (`ladder_tsp.py`) and fed back to `hard_plan.py`.
   Repeating this with the reference times of the new schedule (three cycles, the ladder costs being evaluated at the time the sweep is expected to be at each tomato) reduced the hard instance from 451 d to 285 d. On medium the same ladder TSP finds almost no improvement (only ~6 reachable neighbours per tomato).

## Files

| File | Purpose |
|---|---|
| `utils_users.py` | ESA utility class `TomatoProblem` (Lambert ΔV, plotting). **Patched** to read the 8-field `p kttsp ...` header line of the instance files. |
| `greedy.py` | `check()` validator and a simple greedy baseline. |
| `route.py` | Leg search, route builder for easy, sequential scheduler. |
| `optimize.py` | Beam search over legs (arrival options, spare exception). |
| `order_opt.py` | Permutes clusters and start/end trios with simulated costs. |
| `move_block.py` | Moves the polar excursion to the best ring edge. |
| `window_opt.py` | Re-orders windows of consecutive tomatoes with real timings (`all` or `ladder` mode). |
| `improve.py` | Unattended loop that runs the above and keeps the best solution. |
| `medium_plan.py` | Medium/hard-like structure: cluster TSP (parallel cost matrices) + schedule. |
| `hard_plan.py` | Candidate-pruned greedy with lookahead for the hard instance. |
| `ladder_tsp.py` | TSP ordering of the ladder singles. |
| `breakdown.py` | Where does the time go (ladder / clusters / low / crossings)? |
| `make_submission.py`, `submission_helper.py` | Build the `.json` submission file (ESA helper). |
| `easy.kttsp`, `medium.kttsp`, `hard.kttsp` | Instances from the SpOC4 repository. |

## Requirements

* Python 3.9, `numpy`, `matplotlib`, **pykep 2.x** (not 3.x)

```
conda create -n tomato python=3.9
conda activate tomato
conda install -c conda-forge pykep=2 numpy matplotlib
```

## Usage

```bash
# Validate / submit a solution (names on the website: small, medium, large)
python make_submission.py easy.kttsp   x_opt_new6.npy      small  sub_small.json
python make_submission.py medium.kttsp x_opt_win3.npy      medium sub_medium.json
python make_submission.py hard.kttsp   x_hard_revtsp4.npy  large  sub_large.json

# Where does the time go?
python breakdown.py medium.kttsp x_opt_win3.npy 0.04 20

# Medium: first pass, then iterate with the previous solution as time reference
python medium_plan.py medium.kttsp rev 11 none ""
python medium_plan.py medium.kttsp rev 11 x_medium_rev.npy p2
python optimize.py medium.kttsp 1 med1 route_mediump2.txt 4 0.2      # beam search on a route file
python window_opt.py medium.kttsp x_opt_med1.npy 5 11 route_win.txt

# Hard
python hard_plan.py hard.kttsp rev 11 p 8 1 5 3 0                    # instance direction nproc suffix K lookahead W skip spare_thr [ladder_file]
python ladder_tsp.py hard.kttsp x_hard_revp.npy 11 ladder_order.json 7 30 0.01 6 rev pos      # instance solution nproc out dmax ils ring_gap edge dir time_mode
python hard_plan.py hard.kttsp rev 11 tsp1 8 0 5 3 3.0 ladder_order.json
```

Most scripts print a progress line per leg or window and finish with
`check: ok=True, total time=... d`. Long runs (beam search on medium, ladder TSP on hard) take
tens of minutes; the numbers of processes (`11` above) should match your CPU.
On Windows the multiprocessing scripts must be started from a normal terminal (they use the
`if __name__ == "__main__"` guard).

## Limitations and notes

* Everything is heuristic. The structure-based assumptions (clusters, ladder, exceptions only for
  crossing) were derived from the three given instances and may not hold for other inputs.
* Estimated gains printed by `window_opt.py` are only used to select candidates; the final
  verdict is always the real schedule (`check:` line), because pair costs change with time.
* Margins of 0.3–0.5 m/s below the ΔV limit are used so that rounding in the submitted JSON
  cannot make a leg infeasible.

## Credits

* Problem and utilities: ESA Advanced Concepts Team, *SpOC 4*, GECCO 2026
  (<https://github.com/esa/SpOC4>).
* Orbital mechanics: [pykep](https://esa.github.io/pykep/) 2.x.
* Parts of the code were developed with the assistance of an AI assistant (Claude, Anthropic).
