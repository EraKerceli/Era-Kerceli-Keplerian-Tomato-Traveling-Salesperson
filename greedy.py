import sys
import time
import numpy as np
from utils_users import TomatoProblem


TOF_GRID = np.linspace(0.05, 4.0, 40)   # time-of-flight candidates [days]
WAIT_STEP = 0.25                        # waiting step [days]
MAX_WAIT = 12.0                         # max waiting before we use an exception inside a group
MAX_WAIT_CROSS = 30.0                   # max waiting for the group-crossing transfer


def check(util, x, verbose=True):
    """Verify every constraint of a solution x. Returns (ok, total_time)."""
    N = util.n_tomatoes
    t = np.array(x[:N - 1], dtype=float)
    tof = np.array(x[N - 1:2 * (N - 1)], dtype=float)
    pi = [int(v) for v in x[2 * (N - 1):]]
    ok = True
    if sorted(pi) != list(range(N)):
        print("ERROR: pi is not a permutation"); ok = False
    n_exc = 0
    for i in range(N - 1):
        if tof[i] < util.min_tof - 1e-12:
            print(f"ERROR leg {i}: tof too small"); ok = False
        if i + 1 < N - 1 and t[i] + tof[i] > t[i + 1] + 1e-12:
            print(f"ERROR leg {i}: departs before arriving"); ok = False
        dv = util.compute_transfer(pi[i], pi[i + 1], float(t[i]), float(tof[i]))
        if dv > util.dv_exception:
            print(f"ERROR leg {i}: dv={dv:.1f} > exception limit"); ok = False
        elif dv > util.dv_max:
            n_exc += 1
    if n_exc > util.n_exceptions:
        print(f"ERROR: {n_exc} exceptions used, only {util.n_exceptions} allowed"); ok = False
    total = float(t[-1] + tof[-1])
    if total > util.max_time:
        print(f"ERROR: total time {total:.2f} > {util.max_time}"); ok = False
    if verbose:
        print(f"check: ok={ok}, total time={total:.3f} d, exceptions used={n_exc}")
    return ok, total


def best_leg(util, cur, cands, t_ready, limit, max_wait):
    """Search (wait, target, tof) with dv<=limit minimising arrival time."""
    best = None
    w = 0.0
    while w <= max_wait:
        t_dep = t_ready + w
        for j in cands:
            for tof in TOF_GRID:
                if best is not None and t_dep + tof >= best[0]:
                    break
                dv = util.compute_transfer(cur, j, t_dep, float(tof))
                if dv <= limit:
                    best = (t_dep + tof, j, t_dep, float(tof), dv)
                    break
        if best is not None:
            return best
        w += WAIT_STEP
    return None


def greedy(util, start=0):
    N = util.n_tomatoes
    cur = start
    t_ready = util.t0.mjd2000
    unvisited = set(range(N)) - {start}
    order, deps, tofs = [start], [], []
    exc_left = util.n_exceptions
    t_begin = time.time()
    group = (util.tomato_orbital_parameters[:, 0] < 1e7)   # True = low orbit group
    while unvisited:
        same = {j for j in unvisited if group[j] == group[cur]}
        if same:
            # stay inside the current group; keep 1 exception for crossing if other group remains
            res = best_leg(util, cur, same, t_ready, util.dv_max, MAX_WAIT)
            other_left = len(unvisited) > len(same)
            reserve = 1 if other_left else 0
            if res is None and exc_left > reserve:
                res = best_leg(util, cur, same, t_ready, util.dv_exception, MAX_WAIT)
                if res is not None:
                    exc_left -= 1
                    print("  (exception used inside group)")
        else:
            # current group finished: cross to the other group with an exception
            res = best_leg(util, cur, unvisited, t_ready, util.dv_max, 3.0)
            if res is None and exc_left > 0:
                res = best_leg(util, cur, unvisited, t_ready, util.dv_exception, MAX_WAIT_CROSS)
                if res is not None:
                    exc_left -= 1
                    print("  (exception used to CROSS groups)")
        if res is None:
            print("Greedy got stuck: no feasible transfer found.")
            return None
        arrive, j, t_dep, tof, dv = res
        deps.append(t_dep); tofs.append(tof); order.append(j)
        unvisited.remove(j)
        cur, t_ready = j, arrive
        print(f"{len(order):3d}/{N}  -> tomato {j:3d}  depart {t_dep:8.3f}  tof {tof:5.2f}  dv {dv:6.1f}  "
              f"arrive {arrive:8.3f}  [{time.time()-t_begin:.0f}s]")
    return deps + tofs + order


if __name__ == "__main__":
    INSTANCE = sys.argv[1] if len(sys.argv) > 1 else "easy.kttsp"
    START = int(sys.argv[2]) if len(sys.argv) > 2 else 0   # tomato to start from
    util = TomatoProblem(INSTANCE)
    x = greedy(util, START)
    if x is not None:
        check(util, x)
        np.save("x_greedy.npy", np.array(x))
        print("Saved to x_greedy.npy")
