import sys
import os
import time
import pickle
import numpy as np
from multiprocessing import Pool
from utils_users import TomatoProblem
from route import search, A_SPLIT
from greedy import check

INSTANCE = sys.argv[1] if len(sys.argv) > 1 else "hard.kttsp"
DIRECTION = sys.argv[2] if len(sys.argv) > 2 else "rev"
NPROC = int(sys.argv[3]) if len(sys.argv) > 3 else max(1, (os.cpu_count() or 2) - 1)
SUFFIX = sys.argv[4] if len(sys.argv) > 4 else ""
K_CLUSTER = int(sys.argv[5]) if len(sys.argv) > 5 else 8   # candidates (nearest in space) per step inside a cluster
LOOKAHEAD = int(sys.argv[6]) if len(sys.argv) > 6 else 0   # 1 = on the ladder pick the candidate whose NEXT step arrives earliest (2-step lookahead)
W_LADDER = int(sys.argv[7]) if len(sys.argv) > 7 else 5      # ladder: the next W unvisited singles (by inclination) are candidates
MAX_SKIP = int(sys.argv[8]) if len(sys.argv) > 8 else 3      # a ladder tomato skipped this many times is visited next
SPARE_THR = float(sys.argv[9]) if len(sys.argv) > 9 else 0.0  # >0: use the spare exception on a ladder leg longer than this [d]
LADDER_FILE = sys.argv[10] if len(sys.argv) > 10 and sys.argv[10].lower() != "none" else None   # fixed ladder orders (from ladder_tsp.py)
RING_GAP = 0.01        # ring tomatoes closer than this (rad) belong to a cluster
LOW_GAP = 0.5
CKPT = f"hard_ckpt_{DIRECTION}{SUFFIX}.pkl"

_util = None


def _init(instance):
    global _util
    _util = TomatoProblem(instance)


def polish(util, a, b, t_ready, w, tof, lim):
    """Slide (wait, tof) to the earliest arrival while keeping dv <= lim."""
    f = lambda w_, t_: util.compute_transfer(a, b, t_ready + w_, t_)
    dv = f(w, tof)
    if dv > lim:
        return w, tof, dv
    moves = ((-1, 0), (0, -1), (-1, -1), (-1, 0.5), (0.5, -1), (-1, 0.25), (0.25, -1))
    step = 0.03
    while step > 0.0004:
        improved = False
        for dw, dt in moves:
            w2, t2 = w + dw * step, tof + dt * step
            if w2 < 0 or t2 < util.min_tof or (w2 + t2) >= (w + tof) - 1e-9:
                continue
            v = f(w2, t2)
            if v <= lim:
                w, tof, dv, improved = w2, t2, v, True
        if not improved:
            step /= 2
    return w, tof, dv


def _leg(task):
    res = _leg_raw(task)
    if res is None:
        return None
    a, b, t, kind, level = task
    limit = _util.dv_exception if kind in ("cross", "exc") else _util.dv_max
    arr, t_dep, tof, dv = res
    w, tof2, dv2 = polish(_util, a, b, t, t_dep - t, tof, limit - 0.3)
    return (t + w + tof2, t + w, tof2, dv2)


def _leg_raw(task):
    """Earliest-arrival transfer a->b starting at t. kind selects the search grid; level 0 = fast grid, 1 = wide grid."""
    a, b, t, kind, level = task
    u = _util
    if kind == "exc":     # spare exception on a normal leg
        return search(u, a, b, t, u.dv_exception, 1.0, 0.04, 0.02, 6.0, 0.04, max_refine=20)
    if level == 2 and kind != "cross":   # last resort for stragglers: very long waits/flights
        return search(u, a, b, t, u.dv_max, 4.0, 0.1, 0.02, 40.0, 0.1, max_refine=60)
    if kind == "cross":
        if level == 0:
            return search(u, a, b, t, u.dv_exception, 0.8, 0.02, 0.1, 1.5, 0.02, max_refine=10)
        return search(u, a, b, t, u.dv_exception, 4.0, 0.02, 0.1, 2.5, 0.02)
    if kind == "low":
        if level == 0:
            return search(u, a, b, t, u.dv_max, 0.5, 0.025, 0.005, 2.0, 0.025, max_refine=8)
        return search(u, a, b, t, u.dv_max, 1.2, 0.03, 0.005, 6.0, 0.03, max_refine=30)
    if kind == "cluster":
        if level == 0:
            return search(u, a, b, t, u.dv_max, 0.8, 0.02, 0.005, 1.5, 0.02, max_refine=8)
        return search(u, a, b, t, u.dv_max, 1.2, 0.04, 0.02, 8.0, 0.04, max_refine=30)
    # ladder
    if level == 0:
        return search(u, a, b, t, u.dv_max, 1.0, 0.04, 0.02, 6.0, 0.04, max_refine=10)
    return search(u, a, b, t, u.dv_max, 2.0, 0.04, 0.05, 12.0, 0.06, max_refine=40)


def build_segments(util):
    P = util.tomato_orbital_parameters
    a, inc = P[:, 0], P[:, 2]
    N = util.n_tomatoes
    ring = sorted([k for k in range(N) if a[k] >= A_SPLIT], key=lambda k: inc[k])
    low = sorted([k for k in range(N) if a[k] < A_SPLIT], key=lambda k: inc[k])
    rg = [[ring[0]]]
    for k in ring[1:]:
        if inc[k] - inc[rg[-1][-1]] < RING_GAP:
            rg[-1].append(k)
        else:
            rg.append([k])
    lc = [[low[0]]]
    for k in low[1:]:
        if inc[k] - inc[lc[-1][-1]] < LOW_GAP:
            lc[-1].append(k)
        else:
            lc.append([k])
    return rg, lc, inc


def main():
    util = TomatoProblem(INSTANCE)
    N = util.n_tomatoes
    A = util.tomato_orbital_parameters[:, 0]
    is_low = lambda k: A[k] < A_SPLIT
    rg, lc, inc = build_segments(util)
    big = [g for g in rg if len(g) >= 20]
    print(f"N={N}: ring groups {len(rg)} (big clusters {[len(g) for g in big]}), low clusters {[len(c) for c in lc]}")
    if len(lc) != 3 or len(big) != 3:
        sys.exit("Unexpected structure (need 3 low clusters and 3 big ring clusters).")
    if DIRECTION == "rev":
        rg = rg[::-1]; lc = lc[::-1]
    polar = min((i for i, g in enumerate(rg) if len(g) >= 20),
                key=lambda i: abs(np.mean([inc[k] for k in rg[i]]) - np.mean([inc[k] for k in lc[1]])))
    # ordered segments: (kind, members)
    segs = [("low", lc[0])]
    ladder = []
    for i, g in enumerate(rg):
        if len(g) >= 20:
            if ladder:
                segs.append(("ladder", ladder)); ladder = []
            segs.append(("cluster", g))
            if i == polar:
                segs.append(("low", lc[1]))
        else:
            ladder += g
    if ladder:
        segs.append(("ladder", ladder))
    segs.append(("low", lc[2]))
    if LADDER_FILE:
        import json
        orders = json.load(open(LADDER_FILE))["orders"]
        li = 0
        for si, (kd, mem) in enumerate(segs):
            if kd == "ladder":
                if li >= len(orders) or set(orders[li]) != set(mem):
                    sys.exit(f"ladder file does not match ladder segment {li} (wrong direction or instance?)")
                segs[si] = ("ladder_fixed", orders[li]); li += 1
        print(f"using fixed ladder orders from {LADDER_FILE}")
    print("segments:", [(k, len(m)) for k, m in segs])

    route, deps, tofs = [], [], []
    t_ready = util.t0.mjd2000
    if os.path.exists(CKPT):
        route, deps, tofs, t_ready = pickle.load(open(CKPT, "rb"))
        print(f"resuming from checkpoint: {len(route)} tomatoes already visited, t={t_ready:.2f}")
    visited = set(route)
    skips = {}
    spare_left = max(0, util.n_exceptions - 4)
    t_begin = time.time()

    def nearest(cur, cand, t, K, guess):
        rc = np.array(util.tomatoes[cur].eph(t + guess)[0])
        d = [(np.linalg.norm(np.array(util.tomatoes[k].eph(t + guess)[0]) - rc), k) for k in cand]
        d.sort()
        return [k for _, k in d[:K]]

    def evaluate(pool, cur, cands, t, kinds, levels=(0, 1)):
        """Try the grids in `levels` for all candidates in parallel. Returns best (arr, t_dep, tof, dv, k) or None."""
        for level in levels:
            tasks = [(cur, k, t, kinds, level) for k in cands]
            res = pool.map(_leg, tasks)
            ok = [(r[0], r[1], r[2], r[3], k) for r, k in zip(res, cands) if r is not None]
            if ok:
                return min(ok)
        return None

    with Pool(NPROC, initializer=_init, initargs=(INSTANCE,)) as pool:
        for kind, members in segs:
            remaining = [k for k in members if k not in visited]
            order_pos = {k: i for i, k in enumerate(members)}
            while remaining:
                cur = route[-1] if route else None
                if cur is None:
                    # very first tomato: start from the first member (no transfer)
                    route.append(remaining[0]); visited.add(remaining[0]); remaining = remaining[1:]
                    continue
                crossing = is_low(cur) != is_low(remaining[0])
                if crossing:
                    cands = remaining if len(remaining) <= 80 else remaining[::max(1, len(remaining) // 80)]
                    best = evaluate(pool, cur, cands, t_ready, "cross")
                    tag = "  <-- CROSSING (exception)"
                else:
                    tag = ""
                    if kind == "ladder":
                        front = remaining[0]
                        cands = [front] if skips.get(front, 0) >= MAX_SKIP else remaining[:W_LADDER]
                        best = None
                        if LOOKAHEAD and len(cands) > 1:
                            r1 = pool.map(_leg, [(cur, k, t_ready, "ladder", 0) for k in cands])
                            ok1 = [(r[0], r[1], r[2], r[3], k) for r, k in zip(r1, cands) if r is not None]
                            if ok1:
                                tasks2, owner = [], []
                                for (arr1, _, _, _, k1) in ok1:
                                    rem2 = [q for q in remaining if q != k1][:W_LADDER]
                                    for k2 in rem2:
                                        tasks2.append((k1, k2, arr1, "ladder", 0)); owner.append(k1)
                                r2 = pool.map(_leg, tasks2)
                                score = {}
                                for r, k1 in zip(r2, owner):
                                    if r is not None:
                                        score[k1] = min(score.get(k1, 1e18), r[0])
                                pick = min(ok1, key=lambda z: (score.get(z[4], z[0] + 10.0), z[0]))
                                best = pick
                        if best is None:
                            best = evaluate(pool, cur, cands, t_ready, "ladder")
                        if best is None and len(cands) == 1:
                            best = evaluate(pool, cur, remaining[:W_LADDER], t_ready, "ladder")
                        if SPARE_THR > 0 and spare_left > 0 and best is not None and (best[0] - t_ready) > SPARE_THR:
                            ex = evaluate(pool, cur, remaining[:W_LADDER], t_ready, "exc", levels=(0,))
                            if ex is not None and (ex[0] - t_ready) < (best[0] - t_ready) - 2.0:
                                best = ex
                                spare_left -= 1
                                tag = "  <-- SPARE EXCEPTION"
                        if best is not None:
                            for kk in remaining[:W_LADDER]:
                                if kk != best[4]:
                                    skips[kk] = skips.get(kk, 0) + 1
                    elif kind == "ladder_fixed":
                        best = evaluate(pool, cur, [remaining[0]], t_ready, "ladder")
                        if SPARE_THR > 0 and spare_left > 0 and best is not None and (best[0] - t_ready) > SPARE_THR:
                            ex = evaluate(pool, cur, [remaining[0]], t_ready, "exc", levels=(0,))
                            if ex is not None and (ex[0] - t_ready) < (best[0] - t_ready) - 2.0:
                                best = ex
                                spare_left -= 1
                                tag = "  <-- SPARE EXCEPTION"
                    else:
                        guess = 0.06 if kind == "low" else 0.15
                        cands = nearest(cur, remaining, t_ready, K_CLUSTER, guess)
                        best = evaluate(pool, cur, cands, t_ready, kind)
                        if best is None:       # widen: try every remaining member
                            best = evaluate(pool, cur, remaining[:60], t_ready, kind)
                if best is None and not crossing:
                    pool_c = remaining[:60] if kind not in ("ladder", "ladder_fixed") else remaining[:W_LADDER]
                    best = evaluate(pool, cur, pool_c, t_ready, kind, levels=(2,))
                    if best is not None:
                        tag = "  (very long transfer)"
                if best is None and not crossing and spare_left > 0:
                    pool_c = remaining[:60] if kind not in ("ladder", "ladder_fixed") else remaining[:W_LADDER]
                    best = evaluate(pool, cur, pool_c, t_ready, "exc", levels=(0,))
                    if best is not None:
                        spare_left -= 1
                        tag = "  <-- SPARE EXCEPTION"
                if best is None:
                    print(f"STUCK at tomato {cur} (segment {kind}, {len(remaining)} remaining) - saving checkpoint")
                    pickle.dump((route, deps, tofs, t_ready), open(CKPT, "wb"))
                    return
                arr, t_dep, tof, dv, k = best
                deps.append(t_dep); tofs.append(tof); route.append(k); visited.add(k)
                remaining.remove(k)
                t_ready = arr
                if len(route) % 10 == 0 or crossing or tag:
                    print(f"{len(route):4d}/{N}  {cur:4d} -> {k:4d}  depart {t_dep:8.3f}  tof {tof:6.3f}  dv {dv:6.1f}  "
                          f"arrive {arr:8.3f}  [{time.time()-t_begin:.0f}s]{tag}", flush=True)
                if len(route) % 25 == 0:
                    pickle.dump((route, deps, tofs, t_ready), open(CKPT, "wb"))
    assert sorted(route) == list(range(N)), "route is not a permutation"
    x = deps + tofs + route
    with open(f"route_hard_{DIRECTION}{SUFFIX}.txt", "w") as f:
        f.write(",".join(str(k) for k in route))
    ok, total = check(util, x)
    name = f"x_hard_{DIRECTION}{SUFFIX}.npy"
    np.save(name, np.array(x))
    if os.path.exists(CKPT):
        os.remove(CKPT)
    print("Saved to", name)


if __name__ == "__main__":
    main()
