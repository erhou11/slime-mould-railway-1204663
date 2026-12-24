"""Design a railway from population data.

Method: a lattice candidate graph over populated ground plus the peaks.
1. Grow a core joining every peak, each time routing the cheapest path to
   the existing network where track through crowded cells is discounted.
2. Add shortcut/cycle edges greedily until peak-to-peak detour and the
   bridge (cut-off) share are comfortably low.
3. Grow coverage branches greedily by newly covered people per km until
   the marginal gain falls below a threshold.
4. Prune edges whose unique coverage is worth less than their length,
   guarding detour and cut-off.
Deterministic; reads only the input city file.
"""
import json, sys, heapq
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

# parameters
P = dict(
    spacing=1.0,
    node_pop=150.0,     # pop within 1.6km to keep a lattice node
    route_discount=2500.0,  # people/km that halves routing cost
    detour_target=1.32,
    cutoff_target=0.015,
    cov_gain_abs=6000.0,  # newly covered people per km to keep growing
    cov_max=0.88,
    chord_weight=1.0,
)


def build(people, peaks, par=None):
    par = dict(P, **(par or {}))
    _pop = sum(p[2] for p in people)
    par["cov_gain_min"] = par["cov_gain_abs"] / max(1.0, _pop)
    if par.get("adaptive", True):
        import math as _m
        t = (_m.log10(max(_pop, 1e6)) - _m.log10(3e6)) / (_m.log10(13e6) - _m.log10(3e6))
        t = min(1.15, max(-0.15, t))
        par["cov_target"] = par.get("cov_target", 0.74 + 0.06 * t)
        par["detour_target"] = par.get("detour_target_override", 1.40 - 0.07 * t)
        par["cutoff_target"] = par.get("cutoff_target_override", 0.035 - 0.020 * t)
        par["cov_max"] = par["cov_target"] + 0.025
        par["cov_gain_min"] = (par["cov_gain_abs"] * (_pop / 5e6) ** 0.35) / _pop
    X = np.asarray(people, float)
    PK = np.asarray(peaks, float)
    npk = len(PK)
    total_pop = X[:, 2].sum()
    s = par["spacing"]

    # ---- candidate nodes: lattice over populated ground + peaks ----
    tree = cKDTree(X[:, :2])
    axis = np.arange(-30.0, 30.0 + 1e-9, s)
    gx, gy = np.meshgrid(axis, axis)
    grid = np.column_stack([gx.ravel(), gy.ravel()])
    near = tree.query_ball_point(grid, 1.6)
    keep = np.array([X[idx, 2].sum() if idx else 0.0 for idx in near]) >= par["node_pop"]
    # always keep lattice nodes near a peak so peaks can plug in
    pk_near = cKDTree(PK).query(grid)[0] <= 2.2
    keep |= pk_near
    lat = grid[keep]
    nlat = len(lat)
    nodes = np.vstack([PK, lat])          # peaks are nodes 0..npk-1
    n = len(nodes)
    lat_index = {}
    # map rounded lattice coords to node id
    for i, (x, y) in enumerate(lat):
        lat_index[(round(x / s), round(y / s))] = npk + i

    edges = []  # (u, v)
    for i, (x, y) in enumerate(lat):
        cx, cy = round(x / s), round(y / s)
        for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
            j = lat_index.get((cx + dx, cy + dy))
            if j is not None:
                edges.append((npk + i, j))
    # peak plug-ins: nearest lattice nodes
    ltree = cKDTree(lat)
    d_pk, i_pk = ltree.query(PK, k=min(8, nlat))
    for a in range(npk):
        for d, j in zip(np.atleast_1d(d_pk[a]), np.atleast_1d(i_pk[a])):
            if d <= 2.6:
                edges.append((a, npk + int(j)))
    # peak-peak candidate chords (k nearest)
    ptree = cKDTree(PK)
    d_pp, i_pp = ptree.query(PK, k=min(9, npk))
    for a in range(npk):
        for d, b in zip(np.atleast_1d(d_pp[a])[1:], np.atleast_1d(i_pp[a])[1:]):
            if a < b:
                edges.append((a, int(b)))
    edges = sorted(set((min(u, v), max(u, v)) for u, v in edges if u != v))
    U = np.array([e[0] for e in edges]); V = np.array([e[1] for e in edges])
    EL = np.hypot(*(nodes[U] - nodes[V]).T)
    m = len(edges)
    edge_id = {e: i for i, e in enumerate(edges)}
    adj = [[] for _ in range(n)]
    for i, (u, v) in enumerate(edges):
        adj[u].append(i); adj[v].append(i)

    # ---- coverage incidence: cells within 1 km of each edge ----
    # sample each segment, union cells near samples (slightly conservative)
    inc_e, inc_c = [], []
    for i, (u, v) in enumerate(edges):
        p, q = nodes[u], nodes[v]
        k = max(2, int(EL[i] / 0.25) + 1)
        pts = p + (q - p) * np.linspace(0, 1, k)[:, None]
        cells = set()
        for lst in tree.query_ball_point(pts, 1.0):
            cells.update(lst)
        for c in cells:
            inc_e.append(i); inc_c.append(c)
    inc_e = np.array(inc_e); inc_c = np.array(inc_c)
    cell_pop = X[:, 2]
    cover_count = np.zeros(len(X), dtype=np.int32)
    in_net = np.zeros(m, dtype=bool)
    net_nodes = np.zeros(n, dtype=bool)

    def edge_new_pop():
        w = cell_pop[inc_c] * (cover_count[inc_c] == 0)
        return np.bincount(inc_e, weights=w, minlength=m)

    def add_edge(i):
        if in_net[i]:
            return
        in_net[i] = True
        net_nodes[U[i]] = net_nodes[V[i]] = True
        sel = inc_e == i
        np.add.at(cover_count, inc_c[sel], 1)

    # incidence slices per edge for fast add: sort by edge
    order = np.argsort(inc_e, kind="stable")
    inc_e_s, inc_c_s = inc_e[order], inc_c[order]
    inc_start = np.searchsorted(inc_e_s, np.arange(m + 1))
    def add_edge_fast(i):
        if in_net[i]:
            return
        in_net[i] = True
        net_nodes[U[i]] = net_nodes[V[i]] = True
        np.add.at(cover_count, inc_c_s[inc_start[i]:inc_start[i + 1]], 1)
    add_edge = add_edge_fast

    def coverage():
        return float(cell_pop[cover_count > 0].sum() / total_pop)

    def net_length():
        return float(EL[in_net].sum())

    # ---- phase 1: grow core joining all peaks (Steiner greedy) ----
    # seed: peak closest to population centroid
    cent = (X[:, :2] * X[:, 2:3]).sum(0) / total_pop
    seed = int(np.argmin(np.hypot(*(PK - cent).T)))
    net_nodes[seed] = True
    connected_peaks = {seed}
    while len(connected_peaks) < npk:
        newpop = edge_new_pop()
        # routing cost: length discounted by newly covered people per km
        cost = EL / (1.0 + (newpop / np.maximum(EL, 1e-9)) / par["route_discount"])
        cost = np.where(in_net, 1e-6, cost)
        g = csr_matrix((np.r_[cost, cost], (np.r_[U, V], np.r_[V, U])), shape=(n, n))
        src = np.where(net_nodes)[0]
        dist, pred = dijkstra(g, indices=src, return_predecessors=True)
        # dist shape (len(src), n); best source per node
        best = np.argmin(dist, axis=0)
        dmin = dist[best, np.arange(n)]
        # cheapest unconnected peak
        cand = [a for a in range(npk) if a not in connected_peaks]
        target = min(cand, key=lambda a: dmin[a])
        # walk predecessors back to network
        node, si = target, best[target]
        path_nodes = [node]
        while pred[si, node] != -9999:
            node = pred[si, node]
            path_nodes.append(node)
            if net_nodes[node]:
                break
        for a, b in zip(path_nodes, path_nodes[1:]):
            ei = edge_id.get((min(a, b), max(a, b)))
            if ei is not None:
                add_edge(ei)
        net_nodes[target] = True
        # any other peaks now in network count as connected
        for a in range(npk):
            if net_nodes[a]:
                connected_peaks.add(a)

    # ---- helpers for detour / cutoff on current network ----
    straight = np.hypot(PK[:, None, 0] - PK[None, :, 0], PK[:, None, 1] - PK[None, :, 1])
    iu = np.triu_indices(npk, 1)

    def peak_distances():
        idx = np.where(in_net)[0]
        g = csr_matrix((np.r_[EL[idx], EL[idx]], (np.r_[U[idx], V[idx]], np.r_[V[idx], U[idx]])), shape=(n, n))
        D = dijkstra(g, indices=list(range(npk)))  # npk x n
        return D

    def detour_of(D):
        pd = D[:, :npk]
        return float(np.mean(pd[iu] / straight[iu]))

    def bridges_and_cutoff():
        # iterative DFS bridge finding on network subgraph
        idx = np.where(in_net)[0]
        nadj = {}
        for i in idx:
            nadj.setdefault(int(U[i]), []).append((int(V[i]), int(i)))
            nadj.setdefault(int(V[i]), []).append((int(U[i]), int(i)))
        disc, low, parent_edge = {}, {}, {}
        bridges = []
        timer = [0]
        sys.setrecursionlimit(100000)
        def dfs(u, pe):
            timer[0] += 1
            disc[u] = low[u] = timer[0]
            for w, ei in nadj.get(u, []):
                if ei == pe:
                    continue
                if w in disc:
                    low[u] = min(low[u], disc[w])
                else:
                    dfs(w, ei)
                    low[u] = min(low[u], low[w])
                    if low[w] > disc[u]:
                        bridges.append(ei)
        for u in list(nadj):
            if u not in disc:
                dfs(u, -1)
        # peak-separating bridge length: remove bridges, count peaks per part
        bset = set(bridges)
        comp = {}
        cid = 0
        for u in nadj:
            if u in comp:
                continue
            stack = [u]; comp[u] = cid
            while stack:
                cur = stack.pop()
                for w, ei in nadj[cur]:
                    if ei in bset or w in comp:
                        continue
                    comp[w] = cid; stack.append(w)
            cid += 1
        # bridge-block tree
        tree_adj = {}
        for ei in bridges:
            a, b = comp[int(U[ei])], comp[int(V[ei])]
            tree_adj.setdefault(a, []).append((b, ei))
            tree_adj.setdefault(b, []).append((a, ei))
        held = np.zeros(cid, dtype=int)
        for a in range(npk):
            if a in comp:
                held[comp[a]] += 1
        total_pk = held.sum()
        cutoff_km = 0.0
        sep_bridges = set()
        # root each tree, subtree peak counts
        seen = set()
        parent = {}
        for root in range(cid):
            if root in seen:
                continue
            order = [root]; seen.add(root); parent[root] = (-1, -1)
            for cur in order:
                for nb, ei in tree_adj.get(cur, []):
                    if nb not in seen:
                        seen.add(nb); parent[nb] = (cur, ei); order.append(nb)
            sub = held.copy()
            for cur in reversed(order):
                p, ei = parent[cur]
                if p >= 0:
                    if 0 < sub[cur] < total_pk:
                        cutoff_km += EL[ei]; sep_bridges.add(ei)
                    sub[p] += sub[cur]
        return bridges, sep_bridges, comp, tree_adj, cutoff_km

    # ---- phase 2: add chords until detour/cutoff targets ----
    for _ in range(400):
        D = peak_distances()
        det = detour_of(D)
        bridges, sep, comp, tree_adj, cutoff_km = bridges_and_cutoff()
        length = net_length()
        cut_share = cutoff_km / max(length, 1e-9)
        if det <= par["detour_target"] and cut_share <= par["cutoff_target"]:
            break
        # candidate edges: not in net, both ends in net
        cand = np.where(~in_net & net_nodes[U] & net_nodes[V])[0]
        if len(cand) == 0:
            break
        # detour gain per candidate (batched)
        pd = D[:, :npk]
        base = pd[iu] / straight[iu]
        gains = np.zeros(len(cand))
        A = D.T  # n x npk, distance node->peak
        B = 64
        for s0 in range(0, len(cand), B):
            cc = cand[s0:s0 + B]
            au, av = A[U[cc]], A[V[cc]]            # (b, npk)
            via1 = au[:, :, None] + EL[cc][:, None, None] + av[:, None, :]
            via2 = av[:, :, None] + EL[cc][:, None, None] + au[:, None, :]
            newd = np.minimum(pd[None], np.minimum(via1, via2))
            gains[s0:s0 + B] = np.maximum(0.0, (pd[None] - newd)[:, iu[0], iu[1]] / straight[iu][None]).sum(1)
        # cutoff gain: peak-separating bridge km eliminated by cycle.
        # approximate via bridge-block tree path; precompute parent/depth/prefix
        # (only when cutoff above target)
        cut_gain = np.zeros(len(cand))
        if cut_share > par["cutoff_target"] and sep:
            # LCA on block tree with prefix sums of separating bridge km
            ncomp = (max(comp.values()) + 1) if comp else 0
            par_node = -np.ones(ncomp, dtype=int); depth = np.zeros(ncomp, dtype=int)
            pref = np.zeros(ncomp)
            seen = np.zeros(ncomp, bool)
            for root in range(ncomp):
                if seen[root]:
                    continue
                seen[root] = True; stack = [root]
                while stack:
                    cur = stack.pop()
                    for nb, ei in tree_adj.get(cur, []):
                        if not seen[nb]:
                            seen[nb] = True; par_node[nb] = cur; depth[nb] = depth[cur] + 1
                            pref[nb] = pref[cur] + (EL[ei] if ei in sep else 0.0)
                            stack.append(nb)
            def lca(a, b):
                while depth[a] > depth[b]:
                    a = par_node[a]
                while depth[b] > depth[a]:
                    b = par_node[b]
                while a != b:
                    a = par_node[a]; b = par_node[b]
                return a
            for k, ei in enumerate(cand):
                a, b = comp.get(int(U[ei])), comp.get(int(V[ei]))
                if a is None or b is None or a == b:
                    continue
                w = lca(a, b)
                cut_gain[k] = pref[a] + pref[b] - 2 * pref[w]
        newpop = edge_new_pop()
        cov_gain = newpop[cand] / total_pop
        # score: detour gain (sum over pairs) scaled + cutoff km + coverage
        # weights: 1.0 detour-sum unit ~ ? ; tune via chord_weight
        need_det = max(0.0, det - par["detour_target"])
        need_cut = max(0.0, cut_share - par["cutoff_target"])
        score = (par["chord_weight"] * gains * (1.0 if need_det > 0 else 0.15)
                 + cut_gain * (2.0 if need_cut > 0 else 0.2)
                 + cov_gain * 40.0) / EL[cand]
        best = int(np.argmax(score))
        if score[best] <= 1e-9:
            break
        add_edge(int(cand[best]))

    # ---- phase 3: coverage branches (frontier greedy) ----
    heap = []
    def push_frontier():
        cand = np.where(~in_net & (net_nodes[U] ^ net_nodes[V]))[0]
        newpop = edge_new_pop()
        for ei in cand:
            g = (newpop[ei] / total_pop) / EL[ei]
            heapq.heappush(heap, (-g, int(ei)))
    push_frontier()
    while heap and coverage() < par["cov_max"]:
        negg, ei = heapq.heappop(heap)
        if in_net[ei]:
            continue
        if not (net_nodes[U[ei]] ^ net_nodes[V[ei]]):
            continue
        # recompute true gain
        cells = inc_c_s[inc_start[ei]:inc_start[ei + 1]]
        gain = float(cell_pop[cells[cover_count[cells] == 0]].sum() / total_pop) / EL[ei]
        thr = par["cov_gain_min"] if coverage() >= par.get("cov_target", 0) else par["cov_gain_min"] * 0.30
        if gain < thr:
            if -negg < thr * 1.5:
                break
            continue
        add_edge(ei)
        # push new frontier edges from the newly added node
        newnode = int(V[ei] if net_nodes[U[ei]] else U[ei])
        # (net_nodes already updated by add_edge; find the far end:)
        for ej in adj[newnode]:
            if not in_net[ej] and (net_nodes[U[ej]] ^ net_nodes[V[ej]]):
                cells_j = inc_c_s[inc_start[ej]:inc_start[ej + 1]]
                gj = float(cell_pop[cells_j[cover_count[cells_j] == 0]].sum() / total_pop) / EL[ej]
                heapq.heappush(heap, (-gj, int(ej)))

    # ---- phase 4: prune ----
    # repeatedly remove low-value edges: unique coverage share per km below
    # threshold, not a peak-separating bridge; batch then verify detour.
    for _round in range(6):
        D = peak_distances(); det = detour_of(D)
        bridges, sep, comp, tree_adj, cutoff_km = bridges_and_cutoff()
        length = net_length(); cut_share = cutoff_km / max(length, 1e-9)
        idx = np.where(in_net)[0]
        # unique coverage per edge
        uniq = np.zeros(m)
        w = cell_pop[inc_c] * (cover_count[inc_c] == 1)
        uniq = np.bincount(inc_e, weights=w, minlength=m)
        order_e = idx[np.argsort((uniq[idx] / total_pop) / EL[idx])]
        removed = []
        for ei in order_e:
            if ei in sep:
                continue
            gain_share_per_km = (uniq[ei] / total_pop) / EL[ei]
            if gain_share_per_km >= par["cov_gain_min"] * par.get("prune_factor",1.0):
                break
            # don't disconnect a peak leaf / any peak
            # (sep check covers peak separation; leaf non-peak is fine)
            removed.append(int(ei))
            if len(removed) >= 15:
                break
        if not removed:
            break
        # apply removals, then verify; revert batch if detour/cutoff blow up
        saved = []
        for ei in removed:
            in_net[ei] = False
            cells = inc_c_s[inc_start[ei]:inc_start[ei + 1]]
            np.add.at(cover_count, cells, -1)
            saved.append(ei)
        D2 = peak_distances()
        pd2 = D2[:, :npk]
        ok = np.isfinite(pd2).all() and detour_of(D2) <= max(par["detour_target"] + 0.02, det + 0.01)
        if ok:
            _, _, _, _, ck2 = bridges_and_cutoff()
            ok = ck2 / max(net_length(), 1e-9) <= max(par["cutoff_target"] + 0.01, cut_share + 0.005)
        if not ok:
            for ei in saved:
                in_net[ei] = True
                cells = inc_c_s[inc_start[ei]:inc_start[ei + 1]]
                np.add.at(cover_count, cells, 1)
            break


    # ---- phase 5: bypass degree-2 zigzags ----
    for _pass in range(8):
        # degree and neighbours in current network
        nbrs = {}
        for i in np.where(in_net)[0]:
            nbrs.setdefault(int(U[i]), []).append(int(i))
            nbrs.setdefault(int(V[i]), []).append(int(i))
        improved = False
        for b, eis in list(nbrs.items()):
            if b < npk or len(eis) != 2:
                continue
            e1, e2 = eis
            a = int(V[e1]) if int(U[e1]) == b else int(U[e1])
            c = int(V[e2]) if int(U[e2]) == b else int(U[e2])
            if a == c:
                continue
            eac = edge_id.get((min(a, c), max(a, c)))
            if eac is None or in_net[eac]:
                continue
            save = EL[e1] + EL[e2] - EL[eac]
            if save < 0.05:
                continue
            # coverage loss if e1,e2 removed and eac added
            cells1 = inc_c_s[inc_start[e1]:inc_start[e1+1]]
            cells2 = inc_c_s[inc_start[e2]:inc_start[e2+1]]
            cellsac = set(inc_c_s[inc_start[eac]:inc_start[eac+1]].tolist())
            loss = 0.0
            seen = set()
            for cells in (cells1, cells2):
                for cell in cells:
                    if cell in seen:
                        continue
                    seen.add(cell)
                    cnt = cover_count[cell] - (1 if cell in cells1 else 0) - (1 if cell in cells2 else 0)
                    if cnt <= 0 and cell not in cellsac:
                        loss += cell_pop[cell]
            if loss / total_pop > save * par["cov_gain_min"] * par.get("bypass_factor", 1.2):
                continue
            if coverage() - loss / total_pop < par.get("cov_target", 0) - 0.02:
                continue
            for ei in (e1, e2):
                in_net[ei] = False
                np.add.at(cover_count, inc_c_s[inc_start[ei]:inc_start[ei+1]], -1)
            add_edge(eac)
            improved = True
        if not improved:
            break

    # ---- output: keep only component containing peaks, renumber ----
    idx = np.where(in_net)[0]
    used = np.zeros(n, bool)
    used[U[idx]] = True; used[V[idx]] = True
    used[:npk] = True
    remap = -np.ones(n, dtype=int)
    remap[used] = np.arange(used.sum())
    out_nodes = nodes[used]
    out_links = [[int(remap[U[i]]), int(remap[V[i]])] for i in idx]
    out_peaks = [int(remap[a]) for a in range(npk)]
    return {"nodes": [[float(x), float(y)] for x, y in out_nodes],
            "links": out_links, "peaks": out_peaks}


if __name__ == "__main__":
    city = json.load(open(sys.argv[1]))
    net = build(city["people"], city["peaks"])
    json.dump(net, open(sys.argv[2], "w"))
