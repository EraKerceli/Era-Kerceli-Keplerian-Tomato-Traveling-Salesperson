import sys
import os
import itertools
import time
import numpy as np
from multiprocessing import Pool
from utils_users import TomatoProblem
from route import search, A_SPLIT

INSTANCE = sys.argv[1] if len(sys.argv) > 1 else "medium.kttsp"
NPY = sys.argv[2] if len(sys.argv) > 2 else "x_opt_med2.npy"
W = int(sys.argv[3]) if len(sys.argv) > 3 else 5                 # window size (permutations of W consecutive tomatoes)
NPROC = int(sys.argv[4]) if len(sys.argv) > 4 else max(1, (os.cpu_count() or 2) - 1)
OUT = sys.argv[5] if len(sys.argv) > 5 else "route_win.txt"
MIN_GAIN = 0.3        # accept a window change only if it saves more than this [d]

_util = None


def _init(instance):
    global _util
    _util = TomatoProblem(instance)


def _eval_window(task):
    pos, prev, members, nxt, t_ref = task
    cache = {}

    low = _util.tomato_orbital_parameters[members[0], 0] < A_SPLIT

    def srch(a, b, t, big=False):
        if low:
            if not big:
                return search(_util, a, b, t, _util.dv_max, 0.5, 0.025, 0.02, 3.0, 0.025, max_refine=10)
            return search(_util, a, b, t, _util.dv_max, 1.2, 0.03, 0.02, 6.0, 0.03, max_refine=40)
        if not big:
            return search(_util, a, b, t, _util.dv_max, 1.2, 0.05, 0.05, 9.0, 0.05, max_refine=40)
        return search(_util, a, b, t, _util.dv_max, 2.0, 0.04, 0.05, 16.0, 0.06, max_refine=60)

    def c(a, b):
        if (a, b) not in cache:
            res = srch(a, b, t_ref)
            cache[(a, b)] = (res[0] - t_ref) if res is not None else 99.0
        return cache[(a, b)]

    def approx(seq):
        return c(prev, seq[0]) + sum(c(seq[i], seq[i + 1]) for i in range(len(seq) - 1)) + c(seq[-1], nxt)

    def simulate(seq):
        """Real duration: each leg starts when the previous one arrives (like the real schedule)."""
        t = t_ref
        for a, b in zip([prev] + list(seq), list(seq) + [nxt]):
            res = srch(a, b, t)
            if res is None:
                res = srch(a, b, t, big=True)
            if res is None:
                return 1e3
            t = res[0]
        return t - t_ref

    ranked = sorted(itertools.permutations(members), key=lambda p: approx(list(p)))
    cands = [list(members)] + [list(p) for p in ranked[:5] if list(p) != list(members)]
    sims = [(simulate(cd), cd) for cd in cands]
    cur_sim = sims[0][0]
    best = min(sims, key=lambda z: z[0])
    return pos, best[1], cur_sim, best[0]


if __name__ == "__main__":
    util = TomatoProblem(INSTANCE)
    N = util.n_tomatoes
    x = np.load(NPY)
    route = [int(round(v)) for v in x[2 * (N - 1):]]
    t_arr = [util.t0.mjd2000] + [x[k] + x[N - 1 + k] for k in range(N - 1)]
    arr = {k: t_arr[i] for i, k in enumerate(route)}
    A = util.tomato_orbital_parameters[:, 0]
    is_ring = lambda k: A[k] >= A_SPLIT
    total_gain = 0.0
    t0 = time.time()
    with Pool(NPROC, initializer=_init, initargs=(INSTANCE,)) as pool:
        for pass_no, offset in enumerate([0, W // 2, 1], 1):
            tasks = []
            i = max(1, offset)
            while i + W < N:
                win = route[i:i + W]
                same = len({is_ring(k) for k in win + [route[i - 1], route[i + W]]}) == 1
                if same:
                    tasks.append((i, route[i - 1], tuple(win), route[i + W], float(arr[route[i - 1]])))
                    i += W
                else:
                    i += 1
            print(f"pass {pass_no}: {len(tasks)} windows ...", flush=True)
            changes = 0
            for pos, seq, cur, best in pool.imap_unordered(_eval_window, tasks):
                if cur - best > MIN_GAIN and cur < 900:   # ignore windows whose current order the model cannot even evaluate
                    route[pos:pos + W] = seq
                    total_gain += cur - best
                    changes += 1
                    print(f"  window @{pos}: {cur:.2f} -> {best:.2f} d  (gain {cur-best:.2f})", flush=True)
            print(f"  pass {pass_no} done: {changes} windows improved  [{time.time()-t0:.0f}s]", flush=True)
    assert sorted(route) == list(range(N))
    with open(OUT, "w") as f:
        f.write(",".join(str(k) for k in route))
    print(f"\nEstimated total gain: {total_gain:.1f} d")
    print("Saved to", OUT)
