"""Order the ladder singles of 'hard' with a TSP on pair costs. Writes ladder_order.json (used by hard_plan.py)."""
import sys
import os
import json
import time
import random
import numpy as np
from multiprocessing import Pool
from utils_users import TomatoProblem
from route import search, A_SPLIT

INSTANCE = sys.argv[1] if len(sys.argv) > 1 else "hard.kttsp"
NPY = sys.argv[2] if len(sys.argv) > 2 else "x_hard_revla1.npy"
NPROC = int(sys.argv[3]) if len(sys.argv) > 3 else max(1, (os.cpu_count() or 2) - 1)
OUT = sys.argv[4] if len(sys.argv) > 4 else "ladder_order.json"
DMAX = int(sys.argv[5]) if len(sys.argv) > 5 else 7        # max index distance (ladder steps) between consecutive tomatoes
ILS = int(sys.argv[6]) if len(sys.argv) > 6 else 40        # iterated-local-search rounds
RING_GAP = float(sys.argv[7]) if len(sys.argv) > 7 else 0.01   # ring cluster gap (hard: 0.01, medium: 0.04)
EDGE_M = int(sys.argv[8]) if len(sys.argv) > 8 else 6          # first/last node of a ladder must be among the first/last EDGE_M (hard: 6, medium: 3)
DIRECTION = sys.argv[9] if len(sys.argv) > 9 else "rev"
TIME_MODE = sys.argv[10] if len(sys.argv) > 10 else "pos"      # "pos": cost of a hop at the time the sweep is expected to be there; "mean": one reference time

_u = None


def _init(instance):
    global _u
    _u = TomatoProblem(instance)


def _pair(task):
    a, b, t = task
    r = search(_u, a, b, t, _u.dv_max, 1.0, 0.04, 0.02, 6.0, 0.04, max_refine=10)
    if r is None:
        r = search(_u, a, b, t, _u.dv_max, 2.0, 0.04, 0.05, 12.0, 0.06, max_refine=40)
    return a, b, (r[0] - t) if r is not None else 99.0


def tsp_path(path0, M, pos, n):
    """Local search (or-opt + 2-opt) with random restarts on an asymmetric cost matrix M."""
    def cost(p):
        c = M[p[:-1], p[1:]].sum()
        if pos[p[0]] >= EDGE_M: c += 40.0
        if pos[p[-1]] < n - EDGE_M: c += 40.0
        return c

    def local(p):
        p = list(p); best = cost(p); improved = True
        while improved:
            improved = False
            for L in (1, 2, 3):
                for i in range(len(p) - L + 1):
                    seg, rest = p[i:i + L], p[:i] + p[i + L:]
                    for j in range(len(rest) + 1):
                        if j == i:
                            continue
                        for s in (seg, seg[::-1]):
                            cand = rest[:j] + s + rest[j:]
                            c = cost(cand)
                            if c < best - 1e-9:
                                p, best, improved = cand, c, True
                                break
                        if improved: break
                    if improved: break
                if improved: break
            if improved: continue
            for i in range(len(p) - 1):
                for j in range(i + 1, len(p)):
                    cand = p[:i] + p[i:j + 1][::-1] + p[j + 1:]
                    c = cost(cand)
                    if c < best - 1e-9:
                        p, best, improved = cand, c, True
                        break
                if improved: break
        return p, best

    rng = random.Random(1)
    cur, cur_c = local(path0)
    best, best_c = cur, cur_c
    for it in range(ILS):
        p = list(cur)
        for _ in range(3):                      # perturbation: a few random segment moves
            i = rng.randrange(len(p) - 4); L = rng.randint(1, 3)
            seg = p[i:i + L]; rest = p[:i] + p[i + L:]
            j = rng.randrange(len(rest) + 1)
            p = rest[:j] + seg + rest[j:]
        p, c = local(p)
        if c < cur_c - 1e-9 or rng.random() < 0.05:
            cur, cur_c = p, c
        if c < best_c - 1e-9:
            best, best_c = p, c
    return best, best_c, cost(path0)


if __name__ == "__main__":
    util = TomatoProblem(INSTANCE)
    N = util.n_tomatoes
    P = util.tomato_orbital_parameters
    A, inc = P[:, 0], P[:, 2]
    x = np.load(NPY)
    route = [int(round(v)) for v in x[2 * (N - 1):]]
    t_arr = [util.t0.mjd2000] + [x[k] + x[N - 1 + k] for k in range(N - 1)]
    ring = sorted([k for k in range(N) if A[k] >= A_SPLIT], key=lambda k: inc[k])
    groups = [[ring[0]]]
    for k in ring[1:]:
        if inc[k] - inc[groups[-1][-1]] < RING_GAP:
            groups[-1].append(k)
        else:
            groups.append([k])
    # ladders = the singles between consecutive big clusters (ascending inclination)
    ladders, cur_l = [], []
    for g in groups:
        if len(g) >= 20:
            if cur_l:
                ladders.append(cur_l); cur_l = []
        else:
            cur_l += g
    if cur_l:
        ladders.append(cur_l)
    if DIRECTION == "rev":
        ladders = ladders[::-1]
    print(f"ladders: {[len(l) for l in ladders]}", flush=True)
    arr_of = {k: t_arr[i] for i, k in enumerate(route)}

    orders = []
    t0 = time.time()
    with Pool(NPROC, initializer=_init, initargs=(INSTANCE,)) as pool:
        for lad in ladders:
            members = list(lad)
            n = len(members)
            t_ref = float(np.mean([arr_of[k] for k in members]))
            t_lo = float(min(arr_of[k] for k in members)); t_hi = float(max(arr_of[k] for k in members))
            srt = sorted(members, key=lambda k: inc[k])
            rank = {k: i for i, k in enumerate(srt)}
            pos = {k: (n - 1 - rank[k]) if DIRECTION == "rev" else rank[k] for k in members}
            def t_of(a):
                if TIME_MODE == "mean":
                    return t_ref
                return t_lo + (t_hi - t_lo) * pos[a] / max(1, n - 1)
            tasks = [(a, b, t_of(a)) for a in members for b in members
                     if a != b and abs(rank[a] - rank[b]) <= DMAX]
            print(f"  ladder of {n}: {len(tasks)} pair costs, times {t_lo:.0f}..{t_hi:.0f} d ({TIME_MODE}) ...", flush=True)
            res = pool.map(_pair, tasks, chunksize=4)
            idx = {k: i for i, k in enumerate(members)}
            M = np.full((n, n), 99.0)
            for a, b, c in res:
                M[idx[a], idx[b]] = c
            posi = {idx[k]: pos[k] for k in members}
            # initial path: the order in the current solution if it is usable, else the monotone sweep
            cur_order = [idx[k] for k in route if k in idx]
            mono = sorted(range(n), key=lambda i: posi[i])
            def pc(p):
                return M[p[:-1], p[1:]].sum()
            path0 = cur_order if pc(cur_order) < pc(mono) else mono
            best, best_c, cur_c = tsp_path(path0, M, posi, n)
            print(f"  estimated path cost: start order {cur_c:.1f} d -> TSP {best_c:.1f} d  [{time.time()-t0:.0f}s]", flush=True)
            orders.append([members[i] for i in best])
    json.dump({"orders": orders}, open(OUT, "w"))
    print("Saved to", OUT)
