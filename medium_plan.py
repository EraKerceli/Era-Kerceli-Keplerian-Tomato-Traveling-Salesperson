import sys
import os
import time
import pickle
import numpy as np
from multiprocessing import Pool
from utils_users import TomatoProblem
from route import search, schedule, A_SPLIT
from greedy import check

INSTANCE = sys.argv[1] if len(sys.argv) > 1 else "medium.kttsp"
DIRECTION = sys.argv[2] if len(sys.argv) > 2 else "rev"       # rev: start from the high-inclination low cluster
NPROC = int(sys.argv[3]) if len(sys.argv) > 3 else max(1, (os.cpu_count() or 2) - 1)
PREV = sys.argv[4] if len(sys.argv) > 4 and sys.argv[4].lower() != "none" else None   # previous solution (.npy) to take real block times from
SUFFIX = sys.argv[5] if len(sys.argv) > 5 else ("p2" if PREV else "")
RING_GAP = 0.04      # ring tomatoes closer than this (rad) form a cluster
LOW_GAP = 0.5        # low-orbit clusters are separated by more than this
CACHE = "cost_cache_" + os.path.basename(INSTANCE) + ".pkl"

_util = None


def _init(instance):
    global _util
    _util = TomatoProblem(instance)


def _cost_task(task):
    a, b, t_ref, mode = task
    if mode == "low":
        res = search(_util, a, b, t_ref, _util.dv_max, 0.5, 0.025, 0.02, 3.0, 0.025, max_refine=6)
    else:
        res = search(_util, a, b, t_ref, _util.dv_max, 1.0, 0.1, 0.1, 8.0, 0.1, max_refine=6)
    return (a, b, mode, (res[0] - t_ref) if res is not None else 99.0)


def build_groups(util):
    P = util.tomato_orbital_parameters
    a, inc = P[:, 0], P[:, 2]
    N = util.n_tomatoes
    ring = sorted([k for k in range(N) if a[k] >= A_SPLIT], key=lambda k: inc[k])
    low = sorted([k for k in range(N) if a[k] < A_SPLIT], key=lambda k: inc[k])
    rgroups = [[ring[0]]]
    for k in ring[1:]:
        if inc[k] - inc[rgroups[-1][-1]] < RING_GAP:
            rgroups[-1].append(k)
        else:
            rgroups.append([k])
    lclusters = [[low[0]]]
    for k in low[1:]:
        if inc[k] - inc[lclusters[-1][-1]] < LOW_GAP:
            lclusters[-1].append(k)
        else:
            lclusters.append([k])
    return rgroups, lclusters, inc


def improve(order, pc):
    cur = pc(order)
    improved = True
    while improved:
        improved = False
        n = len(order)
        for i in range(n - 1):
            for j in range(i + 1, n):
                cand = order[:i] + order[i:j + 1][::-1] + order[j + 1:]
                c = pc(cand)
                if c < cur - 1e-9:
                    order, cur, improved = cand, c, True
        for i in range(n):
            node, rest = order[i], order[:i] + order[i + 1:]
            for j in range(len(rest) + 1):
                cand = rest[:j] + [node] + rest[j:]
                if cand == order:
                    continue
                c = pc(cand)
                if c < cur - 1e-9:
                    order, cur, improved = cand, c, True
                    break
            if improved:
                break
    return order


def best_path(nodes, C):
    if len(nodes) == 1:
        return 0.0, list(nodes)
    pc = lambda o: sum(C[(o[i], o[i + 1])] for i in range(len(o) - 1))
    best = None
    for s in nodes:
        order, rem = [s], set(nodes) - {s}
        while rem:
            nxt = min(rem, key=lambda k: C[(order[-1], k)])
            order.append(nxt); rem.remove(nxt)
        order = improve(order, pc)
        c = pc(order)
        if best is None or c < best[0]:
            best = (c, order)
    return best


if __name__ == "__main__":
    util = TomatoProblem(INSTANCE)
    N = util.n_tomatoes
    rgroups, lclusters, inc = build_groups(util)
    print(f"N={N}, ring groups={len(rgroups)} (clusters: {[len(g) for g in rgroups if len(g) > 1]}), "
          f"low clusters: {[len(c) for c in lclusters]}")
    if len(lclusters) != 3:
        sys.exit("Expected exactly 3 low-orbit clusters.")
    if DIRECTION == "rev":
        rgroups = rgroups[::-1]; lclusters = lclusters[::-1]
    polar = min(range(len(rgroups)), key=lambda i: abs(np.mean([inc[k] for k in rgroups[i]]) -
                                                       np.mean([inc[k] for k in lclusters[1]])))

    # order of blocks in the route, each with an estimated reference time
    blocks = [("low", lclusters[0])]
    for i, g in enumerate(rgroups):
        blocks.append(("ring", g))
        if i == polar:
            blocks.append(("low", lclusters[1]))
    blocks.append(("low", lclusters[2]))

    # reference time of every block: from a previous solution if given, else a rough guess
    arr_prev = None
    if PREV:
        xp = np.load(PREV)
        rp = [int(round(v)) for v in xp[2 * (N - 1):]]
        arr_prev = {}
        t_arr = [util.t0.mjd2000] + [xp[k] + xp[N - 1 + k] for k in range(N - 1)]
        for i, k in enumerate(rp):
            arr_prev[k] = t_arr[i]
    cache = pickle.load(open(CACHE, "rb")) if os.path.exists(CACHE) else {}
    tasks, before, block_tref, t_ref_of = [], 0, [], {}
    for mode, g in blocks:
        if arr_prev is not None:
            t_ref = float(min(arr_prev[k] for k in g))
        else:
            t_ref = 2.5 * before
        tag = int(round(t_ref / 5.0) * 5)
        block_tref.append(tag)
        if len(g) > 1:
            for a in g:
                for b in g:
                    if a != b and (a, b, mode, tag) not in cache:
                        tasks.append((a, b, float(tag), mode))
                        t_ref_of[(a, b, mode)] = float(tag)
        before += len(g)
    print(f"{len(tasks)} cost evaluations to run on {NPROC} process(es) ...", flush=True)
    t0 = time.time()
    if tasks:
        with Pool(NPROC, initializer=_init, initargs=(INSTANCE,)) as pool:
            for n_done, (a, b, mode, c) in enumerate(pool.imap_unordered(_cost_task, tasks, chunksize=4), 1):
                cache[(a, b, mode, int(round(t_ref_of[(a, b, mode)] / 5.0) * 5))] = c
                if n_done % 200 == 0:
                    print(f"  {n_done}/{len(tasks)}  [{time.time()-t0:.0f}s]", flush=True)
                    pickle.dump(cache, open(CACHE, "wb"))
        pickle.dump(cache, open(CACHE, "wb"))

    route = []
    for (mode, g), tag in zip(blocks, block_tref):
        C = {(a, b): cache.get((a, b, mode, tag), 99.0) for a in g for b in g if a != b}
        c, order = best_path(g, C)
        if len(g) > 1:
            print(f"{mode:4s} block of {len(g):2d}: est. path cost {c:6.1f} d   order {order}")
        route += order
    assert sorted(route) == list(range(N)), "route is not a permutation"
    with open(f"route_medium{SUFFIX}.txt", "w") as f:
        f.write(",".join(str(k) for k in route))
    print(f"\nRoute saved to route_medium{SUFFIX}.txt\n", flush=True)

    x = schedule(util, route)
    if x is not None:
        ok, total = check(util, x)
        name = f"x_medium_{DIRECTION}{SUFFIX}.npy"
        np.save(name, np.array(x))
        print("Saved to", name)
