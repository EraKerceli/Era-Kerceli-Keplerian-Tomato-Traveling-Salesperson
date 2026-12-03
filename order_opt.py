import sys
import itertools
import numpy as np
from utils_users import TomatoProblem
from route import search, A_SPLIT

INSTANCE = sys.argv[1] if len(sys.argv) > 1 else "easy.kttsp"
NPY = sys.argv[2] if len(sys.argv) > 2 else "x_opt_rev.npy"
CLUSTER_GAP = float(sys.argv[3]) if len(sys.argv) > 3 else 0.05   # ring tomatoes closer than this (rad) form a cluster

util = TomatoProblem(INSTANCE)
N = util.n_tomatoes
x = np.load(NPY)
route = [int(round(v)) for v in x[2 * (N - 1):]]
deps = list(x[:N - 1]); tofs = list(x[N - 1:2 * (N - 1)])
arrival = [util.t0.mjd2000] + [deps[k] + tofs[k] for k in range(N - 1)]   # arrival time at route[p]
A = util.tomato_orbital_parameters[:, 0]
INC = util.tomato_orbital_parameters[:, 2]
is_low = lambda k: A[k] < A_SPLIT
cache = {}


def cost(a, b, t_ref):
    """Approx. leg duration a->b when starting around t_ref."""
    key = (a, b)
    if key in cache:
        return cache[key]
    if is_low(a) != is_low(b):
        res = search(util, a, b, t_ref, util.dv_exception, 4.0, 0.02, 0.1, 1.5, 0.02)
    else:
        res = search(util, a, b, t_ref, util.dv_max, 1.2, 0.05, 0.05, 9.0, 0.05, max_refine=40)
    c = (res[0] - t_ref) if res is not None else 99.0
    cache[key] = c
    return c


def seq_cost(seq, t_ref):
    return sum(cost(seq[i], seq[i + 1], t_ref) for i in range(len(seq) - 1))


# --- find ring clusters ---
ring_sorted = sorted([k for k in range(N) if not is_low(k)], key=lambda k: INC[k])
clusters = [[ring_sorted[0]]]
for k in ring_sorted[1:]:
    if INC[k] - INC[clusters[-1][-1]] < CLUSTER_GAP:
        clusters[-1].append(k)
    else:
        clusters.append([k])
clusters = [c for c in clusters if len(c) >= 2]
print("clusters:", clusters)

new_route = list(route)
for members in clusters:
    pos = sorted(route.index(k) for k in members)
    i0, i1 = pos[0], pos[-1]
    interior = route[i0:i1 + 1]
    block = [k for k in interior if is_low(k)]
    if len(interior) != len(members) + len(block):
        print("skip cluster (unexpected structure):", members); continue
    prev = route[i0 - 1] if i0 > 0 else None
    nxt = route[i1 + 1] if i1 + 1 < N else None
    t_ref = arrival[i0 - 1] if i0 > 0 else arrival[0]
    print(f"\ncluster {members}  block {block}  prev={prev} next={nxt}  t_ref={t_ref:.1f}")

    def build_candidates():
        for perm in itertools.permutations(members):
            if not block:
                yield list(perm)
            else:
                for j in range(1, len(perm)):
                    for bp in itertools.permutations(block):
                        yield list(perm[:j]) + list(bp) + list(perm[j:])

    best = None
    cur_seq = ([prev] if prev is not None else []) + interior + ([nxt] if nxt is not None else [])
    cur_cost = seq_cost(cur_seq, t_ref)
    for cand in build_candidates():
        seq = ([prev] if prev is not None else []) + cand + ([nxt] if nxt is not None else [])
        c = seq_cost(seq, t_ref)
        if best is None or c < best[0]:
            best = (c, cand)
    print(f"  current order {interior}: est {cur_cost:.2f} d")
    print(f"  best order    {best[1]}: est {best[0]:.2f} d   (gain {cur_cost - best[0]:.2f} d)")
    if best[0] < cur_cost - 0.05:
        new_route[i0:i1 + 1] = best[1]

# --- low-orbit trios at the very start / end of the route: try all internal orders ---
r0 = 0
while r0 < N and is_low(route[r0]):
    r0 += 1
if 0 < r0 < N:
    trio = route[:r0]
    nxt = route[r0]
    best = None
    for perm in itertools.permutations(trio):
        c = seq_cost(list(perm) + [nxt], arrival[0])
        if best is None or c < best[0]:
            best = (c, list(perm))
    cur = seq_cost(trio + [nxt], arrival[0])
    print(f"\nstart trio {trio}: current est {cur:.2f} d, best {best[1]} est {best[0]:.2f} d (gain {cur - best[0]:.2f} d)")
    if best[0] < cur - 0.05:
        new_route[:r0] = best[1]
r1 = N
while r1 > 0 and is_low(route[r1 - 1]):
    r1 -= 1
if 0 < r1 < N:
    trio = route[r1:]
    prv = route[r1 - 1]
    best = None
    for perm in itertools.permutations(trio):
        c = seq_cost([prv] + list(perm), arrival[r1 - 1])
        if best is None or c < best[0]:
            best = (c, list(perm))
    cur = seq_cost([prv] + trio, arrival[r1 - 1])
    print(f"\nend trio {trio}: current est {cur:.2f} d, best {best[1]} est {best[0]:.2f} d (gain {cur - best[0]:.2f} d)")
    if best[0] < cur - 0.05:
        new_route[r1:] = best[1]

with open("route_new.txt", "w") as f:
    f.write(",".join(str(k) for k in new_route))
print("\nNew route:", new_route)
print("Saved to route_new.txt")
