import sys
import itertools
import numpy as np
from utils_users import TomatoProblem
from route import search, A_SPLIT

INSTANCE = sys.argv[1] if len(sys.argv) > 1 else "easy.kttsp"
NPY = sys.argv[2] if len(sys.argv) > 2 else "x_opt_new3.npy"
MAX_DINC = float(sys.argv[3]) if len(sys.argv) > 3 else 0.40   # max inclination mismatch for a crossing
OUT = sys.argv[4] if len(sys.argv) > 4 else "route_new.txt"   # where to write the new route

util = TomatoProblem(INSTANCE)
N = util.n_tomatoes
x = np.load(NPY)
route = [int(round(v)) for v in x[2 * (N - 1):]]
deps = list(x[:N - 1]); tofs = list(x[N - 1:2 * (N - 1)])
arrival = [util.t0.mjd2000] + [deps[k] + tofs[k] for k in range(N - 1)]
A = util.tomato_orbital_parameters[:, 0]
INC = util.tomato_orbital_parameters[:, 2]
is_low = lambda k: A[k] < A_SPLIT
cache = {}


def cost(a, b, t_ref):
    key = (a, b)
    if key in cache:
        return cache[key]
    if is_low(a) != is_low(b):
        res = search(util, a, b, t_ref, util.dv_exception, 0.8, 0.02, 0.1, 1.5, 0.02, max_refine=10)
        if res is None:
            res = search(util, a, b, t_ref, util.dv_exception, 4.0, 0.02, 0.1, 2.5, 0.02)
        if res is None:
            res = search(util, a, b, t_ref, util.dv_exception, 8.0, 0.03, 0.1, 4.0, 0.03)
    else:
        res = search(util, a, b, t_ref, util.dv_max, 1.2, 0.05, 0.05, 9.0, 0.05, max_refine=40)
    c = (res[0] - t_ref) if res is not None else 99.0
    cache[key] = c
    return c


# --- find the middle block of low-orbit tomatoes (not at the route ends) ---
low_idx = [i for i, k in enumerate(route) if is_low(k)]
mid = [i for i in low_idx if 0 < i < N - 1 and not (is_low(route[i - 1]) is False and False)]
runs, cur = [], []
for i in low_idx:
    if cur and i == cur[-1] + 1:
        cur.append(i)
    else:
        if cur: runs.append(cur)
        cur = [i]
runs.append(cur)
mid_runs = [r for r in runs if r[0] > 0 and r[-1] < N - 1]
if len(mid_runs) != 1:
    sys.exit(f"Expected exactly one middle block, found {len(mid_runs)}")
bi = mid_runs[0]
block = [route[i] for i in bi]
e, n = route[bi[0] - 1], route[bi[-1] + 1]
ring_path = route[:bi[0]] + route[bi[-1] + 1:]
bmean = float(np.mean([INC[k] for k in block]))
print("block:", block, " mean inc %.3f" % bmean, " currently between", e, "and", n)

dur_excursion = arrival[bi[-1] + 1] - arrival[bi[0] - 1]


def t_ref_of(u):
    i = route.index(u)
    return arrival[i] if i < bi[0] else arrival[i] - dur_excursion + 3.0


rows = []
for p in range(len(ring_path) - 1):
    u, v = ring_path[p], ring_path[p + 1]
    if is_low(u) or is_low(v):
        continue
    if abs(INC[u] - bmean) > MAX_DINC or abs(INC[v] - bmean) > MAX_DINC:
        continue
    t = t_ref_of(u)
    base = cost(u, v, t)
    best = None
    perms = itertools.permutations(block) if len(block) <= 3 else [tuple(block)]
    for perm in perms:
        c = cost(u, perm[0], t) + cost(perm[-1], v, t)
        c += sum(cost(perm[i], perm[i + 1], t) for i in range(len(perm) - 1)) if len(block) <= 3 else 0.0
        if best is None or c < best[0]:
            best = (c, list(perm))
    delta = best[0] - base      # extra time of the excursion at this edge
    rows.append((delta, p, u, v, base, best[1], best[0]))
    print(f"  edge {u:3d}->{v:3d}: ring edge {base:5.2f} d, excursion {best[0]:5.2f} d, net {delta:+5.2f} d   order {best[1]}", flush=True)

rows.sort()
cur_row = [r for r in rows if r[2] == e and r[3] == n]
print("\nBest positions:")
for r in rows[:5]:
    print(f"  {r[2]}->{r[3]}  net {r[0]:+.2f} d  order {r[5]}")
if cur_row:
    print(f"Current position {e}->{n}: net {cur_row[0][0]:+.2f} d")
best = rows[0]
new_route = ring_path[:best[1] + 1] + best[5] + ring_path[best[1] + 1:]
with open(OUT, "w") as f:
    f.write(",".join(str(k) for k in new_route))
print("\nNew route:", new_route)
print("Saved to", OUT, " (estimated gain %.2f d)" % ((cur_row[0][0] - best[0]) if cur_row else 0.0))
