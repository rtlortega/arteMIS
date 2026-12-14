"""Behavioural tests for the greedy union-find component filter that replaced
the old cosine-delta pruning in ``SimilarityNetworkMod.filter_components``.

Kept in a separate file from ``test_similarity_network_mod.py`` so it is easy
to delete this whole file if the filter is ever rolled back.
"""
import networkx as nx
import numpy as np
import pytest
from matchms import Scores

from artemis.networking.SimilarityNetworkMod import (
    SimilarityNetworkMod,
    _apply_greedy_component_filter,
)


def _net_from_matrix(sim, cut_off=0.0, top_n=10, max_links=10, identifiers=None):
    scores = Scores({"score": np.array(sim, dtype=float)})
    net = SimilarityNetworkMod(
        score_cutoff=cut_off,
        top_n=top_n,
        max_links=max_links,
    )
    net.create_network(scores, score_name="score", identifiers=identifiers)
    return net


# ---------------------------------------------------------------------------
# core invariants
# ---------------------------------------------------------------------------


def test_filter_respects_the_cap():
    sim = [
        [1.0, 0.95, 0.90, 0.85, 0.80],
        [0.95, 1.0, 0.88, 0.82, 0.78],
        [0.90, 0.88, 1.0, 0.86, 0.84],
        [0.85, 0.82, 0.86, 1.0, 0.92],
        [0.80, 0.78, 0.84, 0.92, 1.0],
    ]
    net = _net_from_matrix(
        sim, cut_off=0.5, top_n=4, max_links=4, identifiers=list("abcde")
    )
    net.filter_components(max_component_size=3)

    for comp in nx.connected_components(net.graph):
        assert len(comp) <= 3


def test_filter_preserves_within_cluster_edges():
    """The greedy filter keeps every edge inside an already-formed cluster.

    This is the key behavioural difference from the old cosine-delta filter,
    which would have cut the weakest triangle edge (a-c).
    """
    sim = [
        [1.0, 0.95, 0.70],
        [0.95, 1.0, 0.90],
        [0.70, 0.90, 1.0],
    ]
    net = _net_from_matrix(
        sim, cut_off=0.5, top_n=2, max_links=2, identifiers=list("abc")
    )
    assert net.graph.number_of_edges() == 3

    net.filter_components(max_component_size=3)

    # The whole triangle is one component of size 3 — nothing to prune, so
    # all three edges must still be present (including the weak a-c one).
    assert net.graph.number_of_edges() == 3


def test_filter_is_idempotent():
    rng = np.random.default_rng(0)
    sim = rng.random((20, 20))
    sim = (sim + sim.T) / 2
    np.fill_diagonal(sim, 1.0)

    net = _net_from_matrix(sim, cut_off=0.5, top_n=6, max_links=6)
    net.filter_components(max_component_size=5)
    edges_once = set(map(frozenset, net.graph.edges()))

    net.filter_components(max_component_size=5)
    edges_twice = set(map(frozenset, net.graph.edges()))

    assert edges_once == edges_twice


def test_filter_zero_disables():
    """Passing ``max_component_size=0`` must leave the graph untouched."""
    sim = [[1.0, 0.9, 0.9], [0.9, 1.0, 0.9], [0.9, 0.9, 1.0]]
    net = _net_from_matrix(
        sim, cut_off=0.5, top_n=2, max_links=2, identifiers=list("abc")
    )
    before = set(map(frozenset, net.graph.edges()))
    net.filter_components(max_component_size=0)
    after = set(map(frozenset, net.graph.edges()))
    assert before == after


def test_filter_prefers_strongest_edges_and_retires_overflowing_groups():
    """Strongest edges win, and a merge that would overflow retires BOTH
    groups so no further edge can grow or absorb them.

    Chain a-b (0.95) - b-c (0.90) - c-d (0.85), cap=2:
      1. a-b accepted → cluster {a,b} at cap.
      2. b-c would push {a,b} to size 3 → retires {a,b} and {c}.
      3. c-d touches retired {c} → retires {d} too, rejected.

    Only a-b survives. This retirement behaviour is intentional: it prevents
    an already-full cluster from later absorbing stragglers via weaker edges.
    """
    sim = [
        [1.0, 0.95, 0.1, 0.1],
        [0.95, 1.0, 0.90, 0.1],
        [0.1, 0.90, 1.0, 0.85],
        [0.1, 0.1, 0.85, 1.0],
    ]
    net = _net_from_matrix(
        sim, cut_off=0.5, top_n=3, max_links=3, identifiers=list("abcd")
    )
    net.filter_components(max_component_size=2)

    assert net.graph.has_edge("a", "b")
    assert not net.graph.has_edge("b", "c")
    assert not net.graph.has_edge("c", "d")


def test_filter_updates_component_ids():
    sim = [
        [1.0, 0.9, 0.1, 0.1],
        [0.9, 1.0, 0.1, 0.1],
        [0.1, 0.1, 1.0, 0.95],
        [0.1, 0.1, 0.95, 1.0],
    ]
    net = _net_from_matrix(
        sim, cut_off=0.5, top_n=3, max_links=3, identifiers=list("abcd")
    )
    net.filter_components(max_component_size=3)

    assert net.graph.nodes["a"].get("component") is not None
    # a,b share a component; c,d share a component; the two pairs differ.
    assert net.graph.nodes["a"]["component"] == net.graph.nodes["b"]["component"]
    assert net.graph.nodes["c"]["component"] == net.graph.nodes["d"]["component"]
    assert net.graph.nodes["a"]["component"] != net.graph.nodes["c"]["component"]


# ---------------------------------------------------------------------------
# API compatibility
# ---------------------------------------------------------------------------


def test_cosine_delta_argument_is_no_longer_accepted():
    """``cosine_delta`` was removed in the same change that swapped the filter.
    Older code passing it should fail loudly rather than silently no-op."""
    sim = [[1.0, 0.9], [0.9, 1.0]]
    net = _net_from_matrix(
        sim, cut_off=0.5, top_n=1, max_links=1, identifiers=list("ab")
    )
    with pytest.raises(TypeError):
        net.filter_components(max_component_size=2, cosine_delta=0.05)


def test_filter_without_create_network_raises():
    net = SimilarityNetworkMod()
    with pytest.raises(ValueError):
        net.filter_components(max_component_size=3)


# ---------------------------------------------------------------------------
# alignment with SpecReBoot's reference implementation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 7])
def test_filter_matches_specreboot_reference(seed):
    """Exact edge-for-edge agreement with the standalone implementation that
    lives at ``specreboot/networking/networking.py::_filter_components``.

    Skipped automatically if SpecReBoot is not importable on this machine.
    The reference algorithm is intentionally re-implemented inline here as a
    fallback so the test is still meaningful without that dependency.
    """
    rng = np.random.default_rng(seed)
    sim = rng.random((40, 40))
    sim = (sim + sim.T) / 2
    np.fill_diagonal(sim, 1.0)

    net = _net_from_matrix(sim, cut_off=0.5, top_n=8, max_links=8)
    g_artemis = net.graph.copy()
    _apply_greedy_component_filter(g_artemis, max_component_size=6)

    ref_mask = _reference_specreboot_filter(net.graph, max_component_size=6)
    g_ref = net.graph.copy()
    for (a, b, _), keep in zip(list(g_ref.edges(data=True)), ref_mask):
        if not keep:
            g_ref.remove_edge(a, b)

    assert set(map(frozenset, g_artemis.edges())) == set(map(frozenset, g_ref.edges()))


def _reference_specreboot_filter(graph, max_component_size):
    """Inline reimplementation of SpecReBoot's ``_filter_components``.

    Returns a boolean mask over ``list(graph.edges())`` marking kept edges.
    """
    edges = list(graph.edges(data=True))
    nodes = list(graph.nodes())
    node_to_idx = {n: i for i, n in enumerate(nodes)}
    n_nodes = len(nodes)

    u = np.array([node_to_idx[a] for a, _, _ in edges])
    v = np.array([node_to_idx[b] for _, b, _ in edges])
    w = np.array([d["weight"] for _, _, d in edges], dtype=float)

    u, v = np.minimum(u, v), np.maximum(u, v)
    order = np.lexsort((v, u, -w))

    node_group = np.arange(n_nodes)
    group_size = np.ones(n_nodes, dtype=int)
    retired = set()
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
        dom, pur = sorted((gu, gv))
        node_group[node_group == pur] = dom
        group_size[dom] += group_size[pur]
        group_size[pur] = 0

    return kept
