import sys
import time
import numpy as np
from utils_users import TomatoProblem
from greedy import check

INSTANCE = sys.argv[1] if len(sys.argv) > 1 else "easy.kttsp"
A_SPLIT = 1e7   # semi-major axis separating the low-orbit group from the ring


def build_route(util):
    """Ring sorted by inclination; low-orbit clusters inserted where inclinations match."""
    P = util.tomato_orbital_parameters
    a, inc = P[:, 0], P[:, 2]
    N = util.n_tomatoes
    ring = sorted([k for k in range(N) if a[k] >= A_SPLIT], key=lambda k: inc[k])
    low = sorted([k for k in range(N) if a[k] < A_SPLIT], key=lambda k: inc[k])
    clusters = []
    for k in low:
        if clusters and inc[k] - inc[clusters[-1][-1]] <= 0.5:
            clusters[-1].append(k)
        else:
            clusters.append([k])
    mean = lambda c: float(np.mean([inc[k] for k in c]))
    if not clusters:
        return ring

    # first cluster: orient so that its last tomato is closest in inclination to ring start
    first = list(clusters[0])
    if abs(inc[first[0]] - inc[ring[0]]) < abs(inc[first[-1]] - inc[ring[0]]):
        first.reverse()
    route = list(first)
    remaining = list(ring)

    for c in clusters[1:-1]:
        e = min(remaining, key=lambda k: abs(inc[k] - mean(c)))
        upto = [k for k in remaining if inc[k] <= inc[e]]
        route += upto
        remaining = [k for k in remaining if k not in upto]
        cc = list(c)
        if abs(inc[cc[0]] - inc[e]) > abs(inc[cc[-1]] - inc[e]):
            cc.reverse()
        route += cc

    route += remaining
    if len(clusters) > 1:
        last = list(clusters[-1])
        if abs(inc[last[0]] - inc[route[-1]]) > abs(inc[last[-1]] - inc[route[-1]]):
            last.reverse()
        route += last
    return route


def refine(util, a, b, t_ready, w, tof, limit):
    """Local pattern search on (wait, tof) to push dv below the limit."""
    f = lambda w_, t_: util.compute_transfer(a, b, t_ready + w_, t_)
    best = f(w, tof)
    step = 0.04
    for _ in range(150):
        if best <= limit:
            break
        improved = False
        for dw, dt in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            w2, t2 = w + dw * step, tof + dt * step
            if w2 < 0 or t2 < util.min_tof:
                continue
            v = f(w2, t2)
            if v < best:
                best, w, tof, improved = v, w2, t2, True
        if not improved:
            step /= 2
            if step < 2e-4:
                break
    return best, w, tof


def search(util, a, b, t_ready, limit, w_max, w_step, tof_lo, tof_hi, tof_step, max_refine=60):
    """Earliest arrival with dv <= limit.
    1) coarse grid over (wait, tof)  2) refine the lowest-dv cells locally  3) keep the earliest success."""
    lim = limit - 0.5          # small safety margin
    ws = np.arange(0.0, w_max + 1e-9, w_step)
    tofs = np.arange(max(tof_lo, util.min_tof), tof_hi + 1e-9, tof_step)
    cells = []
    best = None                # (w + tof, w, tof, dv)
    for w in ws:
        for tof in tofs:
            dv = util.compute_transfer(a, b, t_ready + float(w), float(tof))
            if not np.isfinite(dv):
                continue
            if dv <= lim:
                if best is None or w + tof < best[0]:
                    best = (float(w + tof), float(w), float(tof), dv)
            else:
                cells.append((dv, float(w), float(tof)))
    cells.sort()
    tried = []
    n_ref = 0
    for dv, w, tof in cells:
        if dv > 2.5 * limit or n_ref >= max_refine:
            break
        if best is not None and w + tof >= best[0] + 1.0:
            continue
        if any(abs(w - tw) < 0.1 and abs(tof - tt) < 0.1 for tw, tt in tried):
            continue
        tried.append((w, tof))
        n_ref += 1
        dv2, w2, t2 = refine(util, a, b, t_ready, w, tof, lim)
        if dv2 <= lim and (best is None or w2 + t2 < best[0]):
            best = (w2 + t2, w2, t2, dv2)
    if best is None:
        return None
    rel, w, tof, dv = best
    return (t_ready + w + tof, t_ready + w, tof, dv)


def min_dv_scan(util, a, b, t_ready):
    best = (float("inf"), None, None)
    for w in np.arange(0, 6, 0.05):
        for tof in np.arange(0.05, 3.0, 0.05):
            dv = util.compute_transfer(a, b, t_ready + w, float(tof))
            if dv < best[0]:
                best = (dv, w, tof)
    return best


def schedule(util, route):
    P = util.tomato_orbital_parameters[:, 0]
    t_ready = util.t0.mjd2000
    deps, tofs = [], []
    exc_left = util.n_exceptions
    n_legs = len(route) - 1
    is_cross = [(P[route[k]] < A_SPLIT) != (P[route[k + 1]] < A_SPLIT) for k in range(n_legs)]
    t_begin = time.time()
    for k in range(n_legs):
        a, b = route[k], route[k + 1]
        crossing = is_cross[k]
        tag = ""
        if crossing:
            res = search(util, a, b, t_ready, util.dv_exception, 4.0, 0.02, 0.1, 1.5, 0.02)
            if res is None:
                res = search(util, a, b, t_ready, util.dv_exception, 15.0, 0.02, 0.05, 4.0, 0.02)
            if res is not None:
                exc_left -= 1
                tag = "  <-- CROSSING (exception)"
        else:
            # waiting beyond ~2 d adds nothing (geometry repeats every ~0.95 d); long tof makes phasing cheaper
            res = search(util, a, b, t_ready, util.dv_max, 2.0, 0.04, 0.05, 12.0, 0.05, max_refine=60)
            if res is None:
                res = search(util, a, b, t_ready, util.dv_max, 2.0, 0.03, 0.05, 20.0, 0.05, max_refine=150)
            spare = exc_left - sum(is_cross[k + 1:])
            if res is None and spare > 0:
                res = search(util, a, b, t_ready, util.dv_exception, 2.0, 0.03, 0.03, 5.0, 0.03)
                if res is not None:
                    exc_left -= 1
                    tag = "  <-- EXCEPTION on a normal leg"
        if res is None:
            print(f"FAILED leg {k+1}: {a} -> {b} ({'crossing' if crossing else 'normal'})")
            m = min_dv_scan(util, a, b, t_ready)
            print(f"  smallest dv found by scan: {m[0]:.1f} m/s (wait {m[1]}, tof {m[2]})")
            return None
        arrive, t_dep, tof, dv = res
        deps.append(t_dep); tofs.append(tof)
        print(f"{k+2:3d}/{len(route)}  {a:3d} -> {b:3d}  depart {t_dep:8.3f}  tof {tof:5.2f}  "
              f"dv {dv:6.1f}  arrive {arrive:8.3f}  [{time.time()-t_begin:.0f}s]{tag}")
        t_ready = arrive
    return deps + tofs + list(route)


if __name__ == "__main__":
    util = TomatoProblem(INSTANCE)
    route = build_route(util)
    print("Route:", route)
    x = schedule(util, route)
    if x is not None:
        check(util, x)
        np.save("x_route.npy", np.array(x))
        print("Saved to x_route.npy")
