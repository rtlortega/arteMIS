"""Compare the old cosine-delta component filter with the new greedy
union-find filter on the same candidate graph.

Both algorithms are inlined in this script so the comparison runs regardless
of which branch ArteMIS is currently on (i.e., whether the greedy swap has
been applied or not). Useful for:

  - Reproducing the numbers behind the filter swap on branch
    ``change/max_comp_size``.
  - Deciding whether to revert the swap if a downstream result shifts.
  - Benchmarking both filters on new datasets.

The script has two modes:

  * ``synthetic`` — several randomly generated similarity matrices of
    growing size/density. Fast, self-contained, no data dependency.
  * ``real``     — runs on the precomputed NP cosine scores at
    ``experiments/new_runs/Data_Scripts/NP_dataset/Results/...
    NP-cosine-scores.npz``, at the parameter configs that were used in
    the published run. Skipped automatically when the file is missing.

Run as::

    python tests/networking/compare_filter_approaches.py
    python tests/networking/compare_filter_approaches.py --synthetic-only
    python tests/networking/compare_filter_approaches.py --real-only

This file is intentionally NOT a pytest test (it is a stand-alone script):
it relies on a large external data file that is not part of the repo, and
its output is a report, not an assertion.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import networkx as nx
import numpy as np

# Make the repo importable when the script is run directly from anywhere.
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from matchms import Scores  # noqa: E402

from artemis.networking.SimilarityNetworkMod import SimilarityNetworkMod  # noqa: E402

REAL_SCORES_FILE = (
    REPO_ROOT
    / "experiments/new_runs/Data_Scripts/NP_dataset/Results"
    / "NP_new_run_100626_cosine_based/NP-cosine-scores.npz"
)


# ---------------------------------------------------------------------------
# Inlined filter implementations (so the comparison does not depend on which
# branch of ArteMIS is checked out).
# ---------------------------------------------------------------------------


def filter_cosine_delta(
    graph: nx.Graph, max_component_size: int, cosine_delta: float = 0.05
) -> nx.Graph:
    """Legacy ArteMIS filter: iteratively drop edges below ``min_w + delta``
    inside any oversized component until all components are ≤ cap.

    Returns a new graph; the input is not modified.
    """
    g = graph.copy()
    if max_component_size == 0:
        return g

    def edges_of(component):
        seen = set()
        out = []
        for node in component:
            for neighbor, data in g[node].items():
                if neighbor in component:
                    key = tuple(sorted((node, neighbor)))
                    if key not in seen:
                        seen.add(key)
                        out.append((node, neighbor, data))
        return out

    while True:
        big = [c for c in nx.connected_components(g) if len(c) > max_component_size]
        if not big:
            break
        for component in big:
            edges = edges_of(component)
            if not edges:
                continue
            min_w = min(d["weight"] for _, _, d in edges)
            thr = min_w + cosine_delta
            for u, v, d in edges:
                if d["weight"] < thr:
                    g.remove_edge(u, v)
    return g


def filter_greedy(graph: nx.Graph, max_component_size: int) -> nx.Graph:
    """New filter: sort edges strongest-first and accept with union-find;
    retire groups whose merge would overflow. Within-cluster edges are kept.

    This is the behaviour vendored from SpecReBoot into ArteMIS.
    Returns a new graph; the input is not modified.
    """
    g = graph.copy()
    if max_component_size == 0:
        return g

    edges = list(g.edges(data=True))
    if not edges:
        return g

    nodes = list(g.nodes())
    node_to_idx = {n: i for i, n in enumerate(nodes)}
    n_nodes = len(nodes)

    u = np.fromiter(
        (node_to_idx[a] for a, _, _ in edges), dtype=np.int64, count=len(edges)
    )
    v = np.fromiter(
        (node_to_idx[b] for _, b, _ in edges), dtype=np.int64, count=len(edges)
    )
    w = np.fromiter(
        (d.get("weight", 0.0) for _, _, d in edges), dtype=np.float64, count=len(edges)
    )

    u, v = np.minimum(u, v), np.maximum(u, v)
    order = np.lexsort((v, u, -w))

    node_group = np.arange(n_nodes)
    group_size = np.ones(n_nodes, dtype=np.int64)
    retired: set[int] = set()
    kept = np.zeros(len(edges), dtype=bool)

    for i in order:
        ui, vi = int(u[i]), int(v[i])
        gu, gv = int(node_group[ui]), int(node_group[vi])
        if gu in retired or gv in retired:
            retired.add(gu)
            retired.add(gv)
            continue
        if gu == gv:
            kept[i] = True
            continue
        if group_size[gu] + group_size[gv] > max_component_size:
            retired.add(gu)
            retired.add(gv)
            continue
        kept[i] = True
        dom, pur = (gu, gv) if gu < gv else (gv, gu)
        node_group[node_group == pur] = dom
        group_size[dom] += group_size[pur]
        group_size[pur] = 0

    for keep, (a, b, _) in zip(kept, edges):
        if not keep:
            g.remove_edge(a, b)
    return g


# ---------------------------------------------------------------------------
# Reporting helpers
# ---------------------------------------------------------------------------


def edge_set(g):
    return {frozenset((u, v)) for u, v in g.edges()}


def max_component(g):
    comps = list(nx.connected_components(g))
    return max((len(c) for c in comps), default=0), len(comps)


def ari(g1, g2, nodes):
    try:
        from sklearn.metrics import adjusted_rand_score
    except Exception:
        return float("nan")

    def labels(g):
        d = {}
        for i, comp in enumerate(nx.connected_components(g)):
            for n in comp:
                d[n] = i
        return [d.get(n, -1) for n in nodes]

    return adjusted_rand_score(labels(g1), labels(g2))


def report(name, base, g_cd, g_sr, t_cd, t_sr, cap):
    e_cd, e_sr = edge_set(g_cd), edge_set(g_sr)
    both = e_cd & e_sr
    only_cd = e_cd - e_sr
    only_sr = e_sr - e_cd
    union = e_cd | e_sr
    jacc = len(both) / len(union) if union else 1.0
    max_cd, nc_cd = max_component(g_cd)
    max_sr, nc_sr = max_component(g_sr)
    a = ari(g_cd, g_sr, list(base.nodes()))
    print(
        f"  {name:<40}  "
        f"E0={base.number_of_edges():>5}  "
        f"cd={len(e_cd):>5} (max {max_cd}/{cap})  "
        f"sr={len(e_sr):>5} (max {max_sr}/{cap})  "
        f"only_cd={len(only_cd):>4}  only_sr={len(only_sr):>4}  "
        f"J={jacc:.3f}  ARI={a:.3f}  "
        f"t_cd={t_cd*1000:.0f}ms  t_sr={t_sr*1000:.0f}ms"
    )


# ---------------------------------------------------------------------------
# Synthetic comparison
# ---------------------------------------------------------------------------


def make_random_sym(n, density=0.4, seed=0):
    rng = np.random.default_rng(seed)
    m = rng.random((n, n)).astype(float)
    m = (m + m.T) / 2
    thr = np.quantile(m, 1 - density)
    m[m < thr] = 0.0
    np.fill_diagonal(m, 1.0)
    return m


def build_graph_from_matrix(sim, cut_off, top_n, max_links, link_method="single"):
    scores = Scores({"score": sim})
    net = SimilarityNetworkMod(
        score_cutoff=cut_off,
        top_n=top_n,
        max_links=max_links,
        link_method=link_method,
    )
    net.create_network(scores, score_name="score")
    return net.graph


SYNTHETIC_CASES = [
    # (name, n, density, cut_off, top_n, max_links, max_comp, seed)
    ("tiny-star      (n=8,  dens=.9)", 8, 0.9, 0.5, 7, 7, 3, 1),
    ("small-dense    (n=20, dens=.8)", 20, 0.8, 0.55, 8, 5, 5, 2),
    ("med-dense      (n=50, dens=.6)", 50, 0.6, 0.6, 10, 6, 8, 3),
    ("med-sparse     (n=50, dens=.3)", 50, 0.3, 0.6, 10, 6, 8, 4),
    ("large-dense    (n=150,dens=.5)", 150, 0.5, 0.65, 15, 8, 15, 5),
    ("large-sparse   (n=150,dens=.25)", 150, 0.25, 0.65, 15, 8, 15, 6),
    ("xlarge         (n=400,dens=.3)", 400, 0.3, 0.6, 20, 10, 20, 7),
]


def run_synthetic():
    print("Synthetic cases:")
    print("-" * 80)
    for name, n, dens, cut_off, top_n, max_links, max_c, seed in SYNTHETIC_CASES:
        sim = make_random_sym(n, density=dens, seed=seed)
        base = build_graph_from_matrix(sim, cut_off, top_n, max_links)
        t0 = time.perf_counter()
        g_cd = filter_cosine_delta(base, max_c, 0.05)
        t_cd = time.perf_counter() - t0
        t0 = time.perf_counter()
        g_sr = filter_greedy(base, max_c)
        t_sr = time.perf_counter() - t0
        report(name, base, g_cd, g_sr, t_cd, t_sr, max_c)


# ---------------------------------------------------------------------------
# Real-data comparison
# ---------------------------------------------------------------------------


def run_real():
    if not REAL_SCORES_FILE.exists():
        print(
            f"Real-data scores file not found at {REAL_SCORES_FILE}; skipping real cases."
        )
        return

    print(f"\nReal cases (NP dataset, cosine scores at {REAL_SCORES_FILE.name}):")
    print("-" * 80)

    raw = np.load(REAL_SCORES_FILE, allow_pickle=True)
    scores = Scores({"score": raw["score"], "matches": raw["matches"]})
    score_name = (
        scores.score_fields[0]
        if hasattr(scores, "score_fields")
        else scores.scores.data.dtype.names[0]
    )
    n = scores.shape[0]
    ids = list(range(n))

    real_cases = [
        # (label, cut_off, max_links, max_comp_size, matching_peaks)
        ("default   (0.70 / 10 / 100)", 0.70, 10, 100, 6),
        ("top-1     (0.74 /  6 /  68)", 0.74, 6, 68, 9),
        ("top-2     (0.70 /  7 /  62)", 0.70, 7, 62, 7),
        ("permissive(0.60 / 20 / 200)", 0.60, 20, 200, 3),
    ]

    from matchms.networking.networking_functions import get_top_hits

    for label, cut_off, max_links, max_c, mp in real_cases:
        net = SimilarityNetworkMod(
            score_cutoff=cut_off,
            top_n=max(50, max_links + 1),
            max_links=max_links,
            min_peaks=mp,
            link_method="single",
        )
        sim_idx, sim_scores = get_top_hits(
            scores,
            top_n=net.top_n,
            axis=1,
            score_name=score_name,
            identifiers=ids,
            ignore_diagonal=True,
        )
        net.create_network(
            scores,
            score_name=score_name,
            similars_idx=sim_idx,
            similars_scores=sim_scores,
            identifiers=ids,
        )
        base = net.graph

        t0 = time.perf_counter()
        g_cd = filter_cosine_delta(base, max_c, 0.05)
        t_cd = time.perf_counter() - t0
        t0 = time.perf_counter()
        g_sr = filter_greedy(base, max_c)
        t_sr = time.perf_counter() - t0
        report(label, base, g_cd, g_sr, t_cd, t_sr, max_c)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--synthetic-only", action="store_true")
    ap.add_argument("--real-only", action="store_true")
    args = ap.parse_args()

    if not args.real_only:
        run_synthetic()
    if not args.synthetic_only:
        run_real()

    print(
        "\nLegend:\n"
        "  E0         edges in the candidate graph (before any component filter)\n"
        "  cd / sr    edges surviving cosine-delta vs. greedy union-find\n"
        "  only_cd    edges kept ONLY by cosine-delta (expected to be 0 — cd ⊂ sr)\n"
        "  only_sr    edges kept ONLY by greedy (these are the within-cluster edges\n"
        "             cosine-delta trims)\n"
        "  J          Jaccard of surviving edge sets\n"
        "  ARI        agreement of component partitions (sklearn adjusted Rand)\n"
        "  max        max component size after filter / configured cap\n"
    )


if __name__ == "__main__":
    main()
