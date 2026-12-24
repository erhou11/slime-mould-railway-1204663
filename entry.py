"""Candidate A: lattice-graph greedy growth, deterministic multi-start.

Reads city.json {"people": [[x,y,pop],...], "peaks": [[x,y],...]} and
writes network.json {"nodes", "links", "peaks"}.  No city-specific data,
no randomness, no network access; only numpy/scipy + stdlib.

Per start (6 fixed parameter sets: lattice spacing 0.6-1.0 km, lattice
offset, greedy temperaments), the pipeline is:
 1. Candidate graph: peaks (exact nodes) + lattice nodes near population
    (plus a guaranteed lattice chain from each peak to the peak medoid),
    edges = 8 lattice offsets (king + knight moves), peak-lattice
    <=2.5 km, peak-peak <=6 km.  Each candidate edge knows the people
    cells within 0.99 km of its segment.
 2. Peak core tree: Steiner-style greedy insertion.  Repeatedly run
    multi-source Dijkstra from the current tree over the candidate graph
    with edge weight = length discounted by corridor population, and add
    the path to the nearest unconnected peak.
 3. Core augmentation: add straight chords (active-active <=5 km,
    peak-active <=8 km, peak-peak <=12 km) chosen by shadow-priced
    (detour reduction + counted-bridge km removed + coverage gain) per
    km, until all-peak detour <=1.34 and cut-off <=0.014.  Only bridges
    separating peaks are priced: coverage branches are leaves with no
    peak beyond them and do not add cut-off.
 4. Coverage growth: lazy-heap frontier greedy adding the edge with the
    highest marginal newly-covered population per km, with a spacing
    discount (cells already within 1.9 km of track count less, pushing
    lines ~2 km apart), until coverage >=0.79.
 5. Augment again if needed, then prune: try deleting edges (lowest
    unique-coverage loss per km first, detached branches deleted with
    them); keep a deletion only if coverage >=0.775, all-peak detour
    <=1.37 and cut-off <=0.020.
The shortest start meeting cov>=0.772 / detour<=1.38 / cut-off<=0.021
(all peaks counted, i.e. conservative) wins.
"""
import heapq
import json
import math
import sys

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra as sp_dijkstra
from scipy.spatial import cKDTree

PARAMS = dict(
    spacing=0.75,          # lattice spacing km
    node_pop_frac=0.00004,  # keep lattice node if pop within 1.6km > frac*total
    path_discount=0.45,   # max discount for corridor population in core paths
    cov_target=0.79,
    det_target=1.34,
    cut_target=0.014,
    cov_floor=0.775,       # pruning floors / caps
    det_cap=1.37,
    cut_cap=0.020,
    chord_km=5.0,
    w_det=520.0,          # km-equivalent per unit mean-detour reduction
    w_cov=950.0,          # km-equivalent per unit coverage fraction
    w_cut=1.25,           # km-equivalent per counted-bridge km removed
    aug_min_ratio=0.55,   # stop augmentation below this benefit/length
    cov_min_gain=0.00025,  # min marginal coverage frac per km
    cov_max_len=1.8,      # coverage growth only uses short lattice edges
    aug_batch=1,          # chords added per augmentation recomputation
    soft_r=1.9,           # spacing discount radius for coverage greedy
    soft_discount=0.45,   # gain weight for cells already within soft_r of track
    augment_first=1,      # 1: mesh before coverage; 0: coverage first
    w_save=0.0,           # value per km of path length a chord shortcuts
    lat_offset=(0.0, 0.0),  # lattice shift
)


class Builder:
    def __init__(self, people, peaks, params=None):
        self.p = dict(PARAMS)
        if params:
            self.p.update(params)
        self.people = np.asarray(people, float)
        self.peaks = np.asarray(peaks, float)
        self.P = len(self.peaks)
        self.pop = self.people[:, 2]
        self.total_pop = float(self.pop.sum())
        self.cell_tree = cKDTree(self.people[:, :2])
        self._xs = self.people[:, 0].tolist()
        self._ys = self.people[:, 1].tolist()
        self._bins = {}
        for i, (x, y) in enumerate(zip(self._xs, self._ys)):
            self._bins.setdefault((math.floor(x), math.floor(y)), []).append(i)
        self._build_nodes()
        self._build_candidates()
        # dynamic state
        self.edges = []          # list of [u, v, length, cells(array), alive]
        self.edge_key = {}       # (min,max) -> edge index in self.edges
        self.covered = np.zeros(len(self.people), dtype=np.int32)
        self.soft = np.zeros(len(self.people), dtype=np.int32)
        self.covered_pop = 0.0
        self.active = np.zeros(len(self.nodes), dtype=bool)
        self.total_len = 0.0

    # ---------- candidate graph ----------
    def _build_nodes(self):
        p = self.p
        s = p["spacing"]
        ox, oy = p["lat_offset"]
        coords_x = np.arange(-30.0 + ox, 30.0 + 1e-9, s)
        coords_y = np.arange(-30.0 + oy, 30.0 + 1e-9, s)
        gx, gy = np.meshgrid(coords_x, coords_y)
        lat = np.column_stack([gx.ravel(), gy.ravel()])
        # population within 1.6 km of each lattice point
        idx = self.cell_tree.query_ball_point(lat, 1.6)
        near_pop = np.array([self.pop[i].sum() if i else 0.0 for i in idx])
        keep = near_pop > p["node_pop_frac"] * self.total_pop
        # also keep lattice points near peaks so core paths can pass
        dpeak, _ = cKDTree(self.peaks).query(lat)
        keep |= dpeak <= 2.0
        # guarantee a lattice chain from every peak towards the peak
        # medoid, so an isolated satellite peak can always be connected
        straight = np.hypot(*(self.peaks[:, None, :] - self.peaks[None, :, :]).transpose(2, 0, 1))
        medoid = self.peaks[int(np.argmin(straight.sum(axis=1)))]
        nx, ny = len(coords_x), len(coords_y)
        for pk in self.peaks:
            steps = max(1, int(math.dist(pk, medoid) / (0.9 * s)) + 1)
            for t in np.linspace(0.0, 1.0, steps + 1):
                x, y = pk + t * (medoid - pk)
                ix = min(nx - 1, max(0, round((x + 30.0 - ox) / s)))
                iy = min(ny - 1, max(0, round((y + 30.0 - oy) / s)))
                keep[iy * nx + ix] = True
        lat = lat[keep]
        self.lat_start = self.P
        self.nodes = np.vstack([self.peaks, lat])
        self.node_tree = cKDTree(self.nodes)
        # lattice index lookup by rounded coords
        self.lat_index = {}
        for i, (x, y) in enumerate(lat):
            self.lat_index[(round((x - ox) / s), round((y - oy) / s))] = self.lat_start + i

    def corridor_cells(self, u, v, radius=0.99):
        """People-cell indices within `radius` km of segment u-v (exact)."""
        ax, ay = float(self.nodes[u][0]), float(self.nodes[u][1])
        bx, by = float(self.nodes[v][0]), float(self.nodes[v][1])
        abx, aby = bx - ax, by - ay
        den = abx * abx + aby * aby or 1e-12
        r2 = radius * radius
        xs, ys, bins = self._xs, self._ys, self._bins
        out = []
        for ix in range(math.floor(min(ax, bx) - radius),
                        math.floor(max(ax, bx) + radius) + 1):
            for iy in range(math.floor(min(ay, by) - radius),
                            math.floor(max(ay, by) + radius) + 1):
                for i in bins.get((ix, iy), ()):
                    px, py = xs[i] - ax, ys[i] - ay
                    t = (px * abx + py * aby) / den
                    t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
                    dx, dy = px - t * abx, py - t * aby
                    if dx * dx + dy * dy <= r2:
                        out.append(i)
        return np.array(out, dtype=np.int64)

    def _build_candidates(self):
        p, s = self.p, self.p["spacing"]
        pairs = set()
        offsets = [(1, 0), (0, 1), (1, 1), (1, -1),
                   (2, 1), (2, -1), (1, 2), (1, -2)]
        for (ix, iy), i in self.lat_index.items():
            for dx, dy in offsets:
                j = self.lat_index.get((ix + dx, iy + dy))
                if j is not None:
                    pairs.add((min(i, j), max(i, j)))
        # peak-lattice and peak-peak
        for i in range(self.P):
            for j in self.node_tree.query_ball_point(self.nodes[i], 6.0):
                if j == i:
                    continue
                d = math.dist(self.nodes[i], self.nodes[j])
                if (j < self.P and d <= 6.0) or (j >= self.P and d <= 2.5):
                    pairs.add((min(i, j), max(i, j)))
        pairs = sorted(pairs)
        self.cand_u = np.array([a for a, _ in pairs])
        self.cand_v = np.array([b for _, b in pairs])
        self.cand_len = np.hypot(*(self.nodes[self.cand_u] - self.nodes[self.cand_v]).T)
        self.cand_cells = [self.corridor_cells(u, v) for u, v in pairs]
        self.cand_pop = np.array([self.pop[c].sum() if len(c) else 0.0
                                  for c in self.cand_cells])
        self.cand_soft = [None] * len(pairs)
        self.adj = [[] for _ in range(len(self.nodes))]
        for eid, (u, v) in enumerate(pairs):
            self.adj[u].append((v, eid))
            self.adj[v].append((u, eid))
        self.cand_selected = np.zeros(len(pairs), dtype=bool)

    # ---------- edge state ----------
    def add_edge(self, u, v, cells=None, soft_cells=None):
        key = (min(u, v), max(u, v))
        if key in self.edge_key:
            return self.edge_key[key]
        length = math.dist(self.nodes[u], self.nodes[v])
        if cells is None:
            cells = self.corridor_cells(u, v)
        if soft_cells is None:
            soft_cells = self.corridor_cells(u, v, self.p["soft_r"])
        idx = len(self.edges)
        self.edges.append([u, v, length, cells, True, -1, soft_cells])
        self.edge_key[key] = idx
        self.active[u] = self.active[v] = True
        self.total_len += length
        if len(cells):
            new = cells[self.covered[cells] == 0]
            self.covered_pop += float(self.pop[new].sum())
            self.covered[cells] += 1
        if len(soft_cells):
            self.soft[soft_cells] += 1
        return idx

    def remove_edge(self, idx):
        u, v, length, cells, alive = self.edges[idx][:5]
        assert alive
        self.edges[idx][4] = False
        del self.edge_key[(min(u, v), max(u, v))]
        self.total_len -= length
        if len(cells):
            self.covered[cells] -= 1
            lost = cells[self.covered[cells] == 0]
            self.covered_pop -= float(self.pop[lost].sum())
        soft_cells = self.edges[idx][6]
        if len(soft_cells):
            self.soft[soft_cells] -= 1

    @property
    def cov(self):
        return self.covered_pop / self.total_pop

    def alive_edges(self):
        return [e for e in self.edges if e[4]]

    # ---------- metrics on current network (all peaks counted) ----------
    def metrics(self, want_dist=False):
        es = self.alive_edges()
        if not es:
            return dict(detour=9.9, cutoff=1.0, length=0.0)
        u = np.array([e[0] for e in es]); v = np.array([e[1] for e in es])
        w = np.array([e[2] for e in es])
        act = np.unique(np.r_[u, v, np.arange(self.P)])
        remap = np.full(len(self.nodes), -1, dtype=np.int64)
        remap[act] = np.arange(len(act))
        g = csr_matrix((np.r_[w, w], (np.r_[remap[u], remap[v]],
                                       np.r_[remap[v], remap[u]])),
                       shape=(len(act), len(act)))
        Dc = sp_dijkstra(g, indices=[int(remap[i]) for i in range(self.P)])
        D = np.full((self.P, len(self.nodes)), np.inf)
        D[:, act] = Dc
        Dpp = D[:, :self.P]
        if not np.isfinite(Dpp).all():
            return dict(detour=9.9, cutoff=1.0, length=self.total_len,
                        dist=D if want_dist else None)
        straight = np.hypot(*(self.peaks[:, None, :] - self.peaks[None, :, :]).transpose(2, 0, 1))
        iu = np.triu_indices(self.P, 1)
        detour = float(np.mean(Dpp[iu] / straight[iu]))
        # bridges via iterative DFS lowlink on alive graph
        adj = {}
        for ei, e in enumerate(es):
            adj.setdefault(e[0], []).append((e[1], ei))
            adj.setdefault(e[1], []).append((e[0], ei))
        disc, low, parent_edge, subtree_peaks = {}, {}, {}, {}
        bridges = []  # (edge_pos_in_es, subtree_peak_count)
        timer = 0
        for root in list(adj):
            if root in disc:
                continue
            stack = [(root, iter(adj[root]))]
            disc[root] = low[root] = timer; timer += 1
            parent_edge[root] = -1
            subtree_peaks[root] = 1 if root < self.P else 0
            order = [root]
            while stack:
                node, it = stack[-1]
                advanced = False
                for nb, ei in it:
                    if ei == parent_edge[node]:
                        continue
                    if nb in disc:
                        low[node] = min(low[node], disc[nb])
                    else:
                        disc[nb] = low[nb] = timer; timer += 1
                        parent_edge[nb] = ei
                        subtree_peaks[nb] = 1 if nb < self.P else 0
                        stack.append((nb, iter(adj[nb])))
                        order.append(nb)
                        advanced = True
                        break
                if not advanced:
                    stack.pop()
                    if stack:
                        par = stack[-1][0]
                        subtree_peaks[par] += subtree_peaks[node]
                        low[par] = min(low[par], low[node])
                        if low[node] > disc[par]:
                            bridges.append((parent_edge[node], subtree_peaks[node]))
        cut_km = sum(es[ei][2] for ei, sp in bridges if 0 < sp < self.P)
        out = dict(detour=detour, cutoff=cut_km / max(self.total_len, 1e-9),
                   cut_km=cut_km, length=self.total_len, bridges=bridges, es=es)
        if want_dist:
            out["dist"] = D
            out["Dpp"] = Dpp
            out["straight"] = straight
        return out

    # ---------- phase 2: core tree ----------
    def core_tree(self):
        p = self.p
        # discounted candidate weights
        frac = np.minimum(1.0, self.cand_pop / (0.010 * self.total_pop))
        weight = self.cand_len * (1.0 - p["path_discount"] * frac)
        # seed: peak medoid
        straight = np.hypot(*(self.peaks[:, None, :] - self.peaks[None, :, :]).transpose(2, 0, 1))
        seed = int(np.argmin(straight.sum(axis=1)))
        in_tree = np.zeros(len(self.nodes), dtype=bool)
        in_tree[seed] = True
        self.active[seed] = True
        peaks_done = {seed}
        while len(peaks_done) < self.P:
            # multi-source Dijkstra from tree nodes
            dist = np.full(len(self.nodes), np.inf)
            srcs = np.nonzero(in_tree)[0]
            dist[srcs] = 0.0
            prev = {}
            heap = [(0.0, int(i)) for i in srcs]
            heapq.heapify(heap)
            target = None
            adj, wt = self.adj, weight
            while heap:
                d, node = heapq.heappop(heap)
                if d > dist[node] + 1e-12:
                    continue
                if node < self.P and node not in peaks_done:
                    target = node
                    break
                for nb, eid in adj[node]:
                    nd = d + wt[eid]
                    if nd < dist[nb] - 1e-12:
                        dist[nb] = nd
                        prev[nb] = (node, eid)
                        heapq.heappush(heap, (nd, nb))
            if target is None:
                break  # disconnected candidate graph (should not happen)
            # walk path back to tree
            node = target
            while node in prev:
                par, eid = prev[node]
                u, v = int(self.cand_u[eid]), int(self.cand_v[eid])
                if not self.cand_selected[eid]:
                    self.cand_selected[eid] = True
                    self.edges[self.add_edge(u, v, self.cand_cells[eid], self.cand_soft[eid])][5] = eid
                in_tree[u] = in_tree[v] = True
                if u < self.P:
                    peaks_done.add(u)
                if v < self.P:
                    peaks_done.add(v)
                node = par
            peaks_done.add(target)

    # ---------- phase 3: coverage growth ----------
    def coverage_growth(self, target=None):
        p = self.p
        target = p["cov_target"] if target is None else target
        heap = []

        def gain(eid):
            cells = self.cand_cells[eid]
            if not len(cells):
                return 0.0
            unc = cells[self.covered[cells] == 0]
            if not len(unc):
                return 0.0
            w = np.where(self.soft[unc] == 0, 1.0, p["soft_discount"])
            return float((self.pop[unc] * w).sum()) / self.total_pop / self.cand_len[eid]

        def push_incident(node):
            for nb, eid in self.adj[node]:
                if not self.cand_selected[eid] and self.cand_len[eid] <= p["cov_max_len"]:
                    heapq.heappush(heap, (-gain(eid), eid))

        for node in np.nonzero(self.active)[0]:
            push_incident(int(node))
        while heap and self.cov < target:
            negg, eid = heapq.heappop(heap)
            if self.cand_selected[eid]:
                continue
            u, v = int(self.cand_u[eid]), int(self.cand_v[eid])
            if not (self.active[u] or self.active[v]):
                continue
            g = gain(eid)
            if heap and g < -heap[0][0] - 1e-12:
                heapq.heappush(heap, (-g, eid))
                continue
            if g < p["cov_min_gain"]:
                break
            self.cand_selected[eid] = True
            was_u, was_v = self.active[u], self.active[v]
            self.edges[self.add_edge(u, v, self.cand_cells[eid], self.cand_soft[eid])][5] = eid
            if not was_u:
                push_incident(u)
            if not was_v:
                push_incident(v)


    # ---------- phase 4: augmentation chords ----------
    def augment(self, det_target=None, cut_target=None, w_det=None,
                w_cut=None, w_cov_frac=None, min_ratio=None, max_iter=200):
        p = self.p
        det_target = p["det_target"] if det_target is None else det_target
        cut_target = p["cut_target"] if cut_target is None else cut_target
        min_ratio = p["aug_min_ratio"] if min_ratio is None else min_ratio
        for _ in range(max_iter):
            m = self.metrics(want_dist=True)
            if m["detour"] <= det_target and m["cutoff"] <= cut_target:
                break
            D, Dpp, straight = m["dist"], m["Dpp"], m["straight"]
            es, bridges = m["es"], m["bridges"]
            bridge_pos = {ei for ei, _ in bridges}
            comp, adj = {}, {}
            for ei, e in enumerate(es):
                if ei in bridge_pos:
                    continue
                adj.setdefault(e[0], []).append(e[1])
                adj.setdefault(e[1], []).append(e[0])
            cid = 0
            for node in np.nonzero(self.active)[0]:
                node = int(node)
                if node in comp:
                    continue
                stack = [node]; comp[node] = cid
                while stack:
                    x = stack.pop()
                    for y in adj.get(x, []):
                        if y not in comp:
                            comp[y] = cid; stack.append(y)
                cid += 1
            rows, cols, ws = [], [], []
            for ei, sp in bridges:
                e = es[ei]
                wgt = e[2] if 0 < sp < self.P else 0.0
                a, b = comp[e[0]], comp[e[1]]
                rows += [a, b]; cols += [b, a]; ws += [wgt, wgt]
            if cid > 1 and rows:
                tg = csr_matrix((ws, (rows, cols)), shape=(cid, cid))
                comp_dist = sp_dijkstra(tg)
                comp_dist[~np.isfinite(comp_dist)] = 0.0
            else:
                comp_dist = np.zeros((max(cid, 1), max(cid, 1)))
            # candidate chords: active-active <=chord_km, peak-active <=8,
            # peak-peak <=12 (straight peak chords are the cheapest detour)
            act = np.nonzero(self.active)[0]
            pair_sets = []
            pr = cKDTree(self.nodes[act]).query_pairs(p["chord_km"], output_type="ndarray")
            if len(pr):
                pair_sets.append(np.column_stack([act[pr[:, 0]], act[pr[:, 1]]]))
            pk = cKDTree(self.nodes[act]).query_ball_point(self.peaks, 8.0)
            extra = [(i, int(act[j])) for i, js in enumerate(pk) for j in js if act[j] != i]
            if extra:
                pair_sets.append(np.array(extra))
            pp = cKDTree(self.peaks).query_pairs(12.0, output_type="ndarray")
            if len(pp):
                pair_sets.append(pp)
            if not pair_sets:
                break
            pairs = np.vstack(pair_sets)
            pairs = np.sort(pairs, axis=1)
            pairs = pairs[pairs[:, 0] != pairs[:, 1]]
            key = pairs[:, 0].astype(np.int64) * len(self.nodes) + pairs[:, 1]
            pairs = pairs[np.unique(key, return_index=True)[1]]
            U, V = pairs[:, 0], pairs[:, 1]
            L = np.hypot(*(self.nodes[U] - self.nodes[V]).T)
            existing = np.array([(int(u), int(v)) in self.edge_key
                                 for u, v in zip(U.tolist(), V.tolist())])
            keep = (L >= 0.45) & ~existing
            U, V, L = U[keep], V[keep], L[keep]
            if len(U) == 0:
                break
            cu = np.array([comp[int(u)] for u in U]); cv = np.array([comp[int(v)] for v in V])
            bridge_elim = comp_dist[cu, cv]
            # prefilter: chord must shortcut the current u-v route appreciably
            # (route via peaks is an upper bound proxy) or kill counted bridges
            # current u-v distance <= min_i D[i,u]+D[i,v]; also >= |D[i,u]-D[i,v]| max
            lower = np.abs(D[:, U] - D[:, V]).max(axis=0)
            keep = (L < 0.95 * np.maximum(lower, L)) | (bridge_elim > 0.25 * L) | (L < 2.0)
            # the lower-bound test is weak; use it only to drop hopeless long chords
            keep = (bridge_elim > 0.2 * L) | (L <= 6.0) | (lower > 1.15 * L)
            U, V, L, bridge_elim = U[keep], V[keep], L[keep], bridge_elim[keep]
            if len(U) == 0:
                break
            iu = np.triu_indices(self.P, 1)
            W = np.zeros_like(straight)
            W[iu] = 1.0 / straight[iu] / len(iu[0])
            W = W + W.T
            red = np.empty(len(U))
            for s0 in range(0, len(U), 256):
                uu, vv, ll = U[s0:s0 + 256], V[s0:s0 + 256], L[s0:s0 + 256]
                du = D[:, uu].T; dv = D[:, vv].T
                alt = np.minimum(du[:, :, None] + ll[:, None, None] + dv[:, None, :],
                                 dv[:, :, None] + ll[:, None, None] + du[:, None, :])
                red[s0:s0 + 256] = np.maximum(0.0, Dpp[None] - alt).reshape(len(uu), -1) @ W.ravel() / 2.0
            wd = (p["w_det"] if w_det is None else w_det) if m["detour"] > det_target else 0.0
            wc = (p["w_cut"] if w_cut is None else w_cut) if m["cutoff"] > cut_target else 0.0
            w_cov = (0.35 if w_cov_frac is None else w_cov_frac) * p["w_cov"] \
                if self.cov < p["cov_target"] + 0.01 else 0.0
            if p["w_save"] > 0:
                es_u = np.array([e[0] for e in es]); es_v = np.array([e[1] for e in es])
                es_w = np.array([e[2] for e in es])
                remap = np.full(len(self.nodes), -1, dtype=np.int64)
                remap[act] = np.arange(len(act))
                gg = csr_matrix((np.r_[es_w, es_w],
                                 (np.r_[remap[es_u], remap[es_v]],
                                  np.r_[remap[es_v], remap[es_u]])),
                                shape=(len(act), len(act)))
                dall = sp_dijkstra(gg)
                save = np.maximum(0.0, dall[remap[U], remap[V]] - L)
            else:
                save = np.zeros(len(U))
            score0 = (wd * red + wc * bridge_elim + p["w_save"] * save) / L
            top = np.argsort(-score0, kind='stable')[:240]
            cand = []
            for t in top:
                u, v = int(U[t]), int(V[t])
                cells = self.corridor_cells(u, v)
                new_pop = float(self.pop[cells[self.covered[cells] == 0]].sum()) if len(cells) else 0.0
                benefit = (wd * red[t] + wc * bridge_elim[t]
                           + p["w_save"] * save[t]
                           + w_cov * new_pop / self.total_pop)
                cand.append((benefit / L[t], u, v, cells))
            cand.sort(key=lambda x: -x[0])
            added = 0
            used_nodes = set()
            for ratio, u, v, cells in cand:
                if added >= p["aug_batch"] or ratio < min_ratio:
                    break
                if added and (u in used_nodes or v in used_nodes):
                    continue
                self.add_edge(u, v, cells)
                used_nodes.add(u); used_nodes.add(v)
                added += 1
            if added == 0:
                break

    # ---------- phase 5: pruning ----------
    def _connected_to_peak0(self):
        adj = {}
        for idx, e in enumerate(self.edges):
            if e[4]:
                adj.setdefault(e[0], []).append(e[1])
                adj.setdefault(e[1], []).append(e[0])
        seen = {0}
        stack = [0]
        while stack:
            x = stack.pop()
            for y in adj.get(x, []):
                if y not in seen:
                    seen.add(y); stack.append(y)
        return seen

    def prune(self):
        p = self.p
        for _pass in range(2):
            order = []
            for idx, e in enumerate(self.edges):
                if not e[4]:
                    continue
                cells = e[3]
                uniq = float(self.pop[cells[self.covered[cells] == 1]].sum()) if len(cells) else 0.0
                order.append((uniq / self.total_pop / e[2], -e[2], idx))
            order.sort()
            removed = 0
            for _loss, _neglen, idx in order:
                if not self.edges[idx][4]:
                    continue
                cells0 = self.edges[idx][3]
                uniq0 = float(self.pop[cells0[self.covered[cells0] == 1]].sum()) if len(cells0) else 0.0
                if self.cov - uniq0 / self.total_pop < p["cov_floor"]:
                    continue
                saved = self.edges[idx][:]
                self.remove_edge(idx)
                # any coverage branch cut off from the peaks is worthless:
                # it must go too, and its coverage is really lost
                conn = self._connected_to_peak0()
                detached = [j for j, e in enumerate(self.edges)
                            if e[4] and (e[0] not in conn or e[1] not in conn)]
                saved_detached = [(j, self.edges[j][:]) for j in detached]
                for j in detached:
                    self.remove_edge(j)
                m = self.metrics()
                if (self.cov >= p["cov_floor"] and m["detour"] <= p["det_cap"]
                        and m["cutoff"] <= p["cut_cap"]):
                    removed += 1 + len(detached)
                    for j, sv in saved_detached:
                        if sv[5] >= 0:
                            self.cand_selected[sv[5]] = False
                    if saved[5] >= 0:
                        self.cand_selected[saved[5]] = False
                    # refresh active flags
                    self.active[:] = False
                    for e in self.edges:
                        if e[4]:
                            self.active[e[0]] = self.active[e[1]] = True
                    self.active[:self.P] = True
                else:
                    for j, sv in [(idx, saved)] + saved_detached:
                        self.edges[j] = sv
                        u, v, length, cells2 = sv[:4]
                        self.edge_key[(min(u, v), max(u, v))] = j
                        self.total_len += length
                        if len(cells2):
                            gained = cells2[self.covered[cells2] == 0]
                            self.covered_pop += float(self.pop[gained].sum())
                            self.covered[cells2] += 1
                        if len(sv[6]):
                            self.soft[sv[6]] += 1
            if removed == 0:
                break

    def build(self):
        self.core_tree()
        if self.p["augment_first"]:
            self.augment()
        self.coverage_growth()
        self.augment()
        self.prune()
        if self.cov < self.p["cov_floor"]:
            self.coverage_growth(target=self.p["cov_target"])
            self.prune()
        return self.to_network()

    def to_network(self):
        es = self.alive_edges()
        used = sorted({e[0] for e in es} | {e[1] for e in es} | set(range(self.P)))
        remap = {old: i for i, old in enumerate(used)}
        return {
            "nodes": [[float(self.nodes[i][0]), float(self.nodes[i][1])] for i in used],
            "links": [[remap[e[0]], remap[e[1]]] for e in es],
            "peaks": [remap[i] for i in range(self.P)],
        }


STARTS = [
    dict(spacing=0.75),
    dict(spacing=0.6, soft_discount=0.30),
    dict(spacing=1.0, cov_max_len=1.5, path_discount=0.30),
    dict(spacing=0.75, lat_offset=(0.375, 0.375), soft_discount=0.60,
         w_det=380.0, w_cut=2.0),
    dict(spacing=0.75, lat_offset=(0.375, 0.375), soft_discount=0.75,
         w_det=380.0, w_cut=2.0, path_discount=0.60),
    dict(spacing=0.9, lat_offset=(0.45, 0.0), soft_discount=0.60,
         w_det=450.0, cov_max_len=2.0),
]


def build_best(people, peaks, params=None):
    """Deterministic multi-start: a few lattice spacings / greedy
    temperaments, keep the shortest network meeting the internal
    safety targets (all peaks counted).  Targets adapt to city size:
    bigger cities tend to have more extensive real railways, so the
    coverage bar rises and detour/cut-off bars tighten with population."""
    pop = float(sum(p[2] for p in people))
    t = (math.log10(max(pop, 1e6)) - math.log10(3e6)) / (math.log10(13e6) - math.log10(3e6))
    t = min(1.15, max(-0.15, t))
    adapt = dict(
        cov_target=0.755 + 0.040 * t,
        det_target=1.40 - 0.06 * t,
        cut_target=0.028 - 0.014 * t,
    )
    adapt["cov_floor"] = adapt["cov_target"] - 0.015
    adapt["det_cap"] = adapt["det_target"] + 0.03
    adapt["cut_cap"] = adapt["cut_target"] + 0.008
    sel_cov = adapt["cov_target"] - 0.018
    sel_det = adapt["det_target"] + 0.04
    sel_cut = adapt["cut_target"] + 0.009
    params = dict(adapt, **(params or {}))
    best = None
    for si, over in enumerate(STARTS):
        p = dict(over)
        if params:
            p.update(params)
        b = Builder(people, peaks, p)
        net = b.build()
        m = b.metrics()
        feasible = (b.cov >= sel_cov and m["detour"] <= sel_det
                    and m["cutoff"] <= sel_cut)
        penalty = (max(0.0, sel_cov - b.cov) * 4000.0
                   + max(0.0, m["detour"] - sel_det) * 1500.0
                   + max(0.0, m["cutoff"] - sel_cut) * 6000.0)
        key = (0 if feasible else 1, b.total_len + penalty, si)
        if best is None or key < best[0]:
            best = (key, net, b, dict(start=si, feasible=feasible,
                                      length=b.total_len, cov=b.cov,
                                      detour=m["detour"], cutoff=m["cutoff"]))
    return best[1], best[2], best[3]


def build_network(people, peaks, params=None):
    return build_best(people, peaks, params)[0]


if __name__ == "__main__":
    city = json.load(open(sys.argv[1]))
    net = build_network(city["people"], city["peaks"])
    json.dump(net, open(sys.argv[2], "w"))
