import sys
import time
import numpy as np
from utils_users import TomatoProblem
from greedy import check
from route import build_route, refine, A_SPLIT

INSTANCE = sys.argv[1] if len(sys.argv) > 1 else "easy.kttsp"
BEAM = int(sys.argv[2]) if len(sys.argv) > 2 else 4          # beam width (bigger = better but slower)
VARIANT = sys.argv[3] if len(sys.argv) > 3 else "fwd"        # fwd, rev (reverse order) or any name if a route file is given
ROUTE_FILE = sys.argv[4] if len(sys.argv) > 4 else None     # optional: file with comma-separated route
OPT_K = int(sys.argv[5]) if len(sys.argv) > 5 else 4          # options kept per leg
OPT_SPACING = float(sys.argv[6]) if len(sys.argv) > 6 else 0.2  # min arrival gap between options [d]


def polish(util, a, b, t_ready, w, tof, lim):
    """Slide (wait, tof) to make the arrival as early as possible while keeping dv <= lim."""
    f = lambda w_, t_: util.compute_transfer(a, b, t_ready + w_, t_)
    dv = f(w, tof)
    if dv > lim:
        return w, tof, dv
    moves = ((-1, 0), (0, -1), (-1, -1), (-1, 0.5), (0.5, -1), (-1, 0.25), (0.25, -1))
    step = 0.04
    while step > 0.0008:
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


def options(util, a, b, t_ready, limit, w_max, w_step, tof_lo, tof_hi, tof_step, k_keep, max_refine=25):
    """Several different feasible (arrival, depart, tof, dv) options for one leg, sorted by arrival."""
    lim = limit - 0.3
    ws = np.arange(0.0, w_max + 1e-9, w_step)
    tofs = np.arange(max(tof_lo, util.min_tof), tof_hi + 1e-9, tof_step)
    feas, cells = [], []
    for w in ws:
        for tof in tofs:
            dv = util.compute_transfer(a, b, t_ready + float(w), float(tof))
            if not np.isfinite(dv):
                continue
            if dv <= lim:
                feas.append((float(w + tof), float(w), float(tof), dv))
            elif dv <= 2.5 * limit:
                cells.append((dv, float(w), float(tof)))
    cells.sort()
    tried, n = [], 0
    for dv, w, tof in cells:
        if n >= max_refine:
            break
        if any(abs(w - tw) < 0.1 and abs(tof - tt) < 0.1 for tw, tt in tried):
            continue
        tried.append((w, tof)); n += 1
        dv2, w2, t2 = refine(util, a, b, t_ready, w, tof, lim)
        if dv2 <= lim:
            feas.append((w2 + t2, w2, t2, dv2))
    feas.sort()
    chosen = []
    for rel, w, tof, dv in feas:
        if all(rel - c[0] >= OPT_SPACING for c in chosen):
            chosen.append((rel, w, tof, dv))
            if len(chosen) >= k_keep:
                break
    out = []
    for rel, w, tof, dv in chosen:
        w, tof, dv = polish(util, a, b, t_ready, w, tof, lim)
        out.append((t_ready + w + tof, t_ready + w, tof, dv))
    out.sort()
    return out


def beam_search(util, route, B):
    P = util.tomato_orbital_parameters[:, 0]
    n_legs = len(route) - 1
    is_cross = [(P[route[k]] < A_SPLIT) != (P[route[k + 1]] < A_SPLIT) for k in range(n_legs)]
    spare0 = util.n_exceptions - sum(is_cross)
    print(f"crossings needed: {sum(is_cross)}, spare exceptions: {spare0}")
    beams = {0: [(util.t0.mjd2000, [], [])]}     # key = spare exceptions used
    t_begin = time.time()
    for k in range(n_legs):
        a, b = route[k], route[k + 1]
        new = {}
        for used, states in beams.items():
            for (t_ready, deps, tofs) in states:
                cand = []
                if is_cross[k]:
                    opts = options(util, a, b, t_ready, util.dv_exception, 4.0, 0.02, 0.1, 1.5, 0.02, 3)
                    if not opts:
                        opts = options(util, a, b, t_ready, util.dv_exception, 15.0, 0.03, 0.05, 4.0, 0.03, 3)
                    cand = [(o, used) for o in opts]
                else:
                    opts = options(util, a, b, t_ready, util.dv_max, 1.2, 0.05, 0.05, 9.0, 0.05, OPT_K)
                    if not opts:
                        opts = options(util, a, b, t_ready, util.dv_max, 2.0, 0.04, 0.05, 16.0, 0.06, OPT_K, max_refine=60)
                    cand = [(o, used) for o in opts]
                    best_rel = (opts[0][0] - t_ready) if opts else 1e9
                    if used < spare0 and best_rel > 2.5:
                        eo = options(util, a, b, t_ready, util.dv_exception, 1.2, 0.05, 0.05, 3.0, 0.05, 2)
                        cand += [(o, used + 1) for o in eo]
                for (arr, t_dep, tof, dv), u in cand:
                    new.setdefault(u, []).append((arr, deps + [t_dep], tofs + [tof]))
        beams = {}
        for u, lst in new.items():
            lst.sort(key=lambda s: s[0])
            kept = []
            for s in lst:
                if all(s[0] - c[0] >= 0.1 for c in kept):
                    kept.append(s)
                if len(kept) >= B:
                    break
            if kept:
                beams[u] = kept
        if not beams:
            print(f"Beam died at leg {k+1}: {a} -> {b}")
            return None
        summary = ", ".join(f"spare_used={u}: best {v[0][0]:.2f}" for u, v in sorted(beams.items()))
        print(f"leg {k+1:2d}/{n_legs}  {a:3d}->{b:3d}   {summary}   [{time.time()-t_begin:.0f}s]", flush=True)
    finals = [s for v in beams.values() for s in v]
    best = min(finals, key=lambda s: s[0])
    return best[1] + best[2] + list(route)


if __name__ == "__main__":
    util = TomatoProblem(INSTANCE)
    if ROUTE_FILE:
        route = [int(v) for v in open(ROUTE_FILE).read().replace("\n", "").split(",") if v.strip()]
    else:
        route = build_route(util)
        if VARIANT == "rev":
            route = route[::-1]
    print("Route:", route)
    x = beam_search(util, route, BEAM)
    if x is not None:
        ok, total = check(util, x)
        if ok:
            name = f"x_opt_{VARIANT}.npy"
            np.save(name, np.array(x))
            print("Saved to", name)
