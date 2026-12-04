import json
from typing import Optional
import networkx as nx
import numpy as np
from matchms import Scores
from matchms.networking.networking_functions import get_top_hits
import pandas as pd


def _apply_greedy_component_filter(graph: nx.Graph, max_component_size: int) -> None:
    """Keep connected components below ``max_component_size`` via a greedy pass.

    Vendored from ``specreboot/networking/networking.py::_filter_components``
    to keep the two repositories' network-building output identical. Operates
    on a networkx graph in place (removes edges that the greedy pass rejects).

    Algorithm: sort candidate edges by weight descending; walk them with a flat
    union-find; accept an edge if its two groups' combined size stays under the
    cap, otherwise retire both groups so weaker edges cannot grow or absorb
    them later. Within-cluster edges (same group) are always accepted.
    """
    edges = list(graph.edges(data=True))
    if not edges:
        return

    nodes = list(graph.nodes())
    node_to_idx = {n: i for i, n in enumerate(nodes)}
    n_nodes = len(nodes)

    u_arr = np.fromiter(
        (node_to_idx[a] for a, _, _ in edges), dtype=np.int64, count=len(edges)
    )
    v_arr = np.fromiter(
        (node_to_idx[b] for _, b, _ in edges), dtype=np.int64, count=len(edges)
    )
    w_arr = np.fromiter(
        (d.get("weight", 0.0) for _, _, d in edges), dtype=np.float64, count=len(edges)
    )

    # Canonicalise endpoint order so ties break deterministically on (u, v).
    u_arr, v_arr = np.minimum(u_arr, v_arr), np.maximum(u_arr, v_arr)
    order = np.lexsort((v_arr, u_arr, -w_arr))

    node_group = np.arange(n_nodes)
    group_size = np.ones(n_nodes, dtype=np.int64)
    retired: set[int] = set()
    kept = np.zeros(len(edges), dtype=bool)

    for i in order:
        u, v = int(u_arr[i]), int(v_arr[i])
        gu, gv = int(node_group[u]), int(node_group[v])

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
            graph.remove_edge(a, b)


class SimilarityNetworkMod:
    """Create a spectral network from spectrum similarities."""

    def __init__(
        self,
        identifier_key: str = "spectrum_id",
        top_n: int = 20,
        max_links: int = 10,
        score_cutoff: float = 0.7,
        min_peaks: Optional[int] = None,  # allow None
        link_method: str = "single",
        keep_unconnected_nodes: bool = True,
    ):
        self.identifier_key = identifier_key
        self.top_n = top_n
        self.max_links = max_links
        self.score_cutoff = score_cutoff
        self.min_peaks = min_peaks
        self.link_method = link_method
        self.keep_unconnected_nodes = keep_unconnected_nodes
        self.graph: Optional[nx.Graph] = None

    def create_network(
        self,
        scores: Scores,
        score_name: str = None,
        similars_idx=None,
        similars_scores=None,
        identifiers=None,
    ):
        if score_name is None:
            if hasattr(scores, "score_fields"):
                score_name = scores.score_fields[0] if scores.score_fields else None
            else:
                score_name = scores.scores.data.dtype.names[0]
        assert self.top_n >= self.max_links, "top_n must be >= max_links"
        if scores.shape[0] != scores.shape[1]:
            raise TypeError("Expected symmetric scores")

        if identifiers is None:
            identifiers = list(range(scores.shape[0]))

        msnet = nx.Graph()
        msnet.add_nodes_from(identifiers)

        if similars_idx is None:
            similars_idx, similars_scores = get_top_hits(
                scores,
                top_n=self.top_n,
                axis=1,
                score_name=score_name,
                identifiers=identifiers,
                ignore_diagonal=True,
            )

        # Pre-extract matches matrix once for vectorized min_peaks filtering
        matches_matrix = None
        query_id_to_idx = {}
        score_fields = (
            scores.score_fields
            if hasattr(scores, "score_fields")
            else (scores.scores.data.dtype.names or ())
        )
        if self.min_peaks is not None and "matches" in score_fields:
            matches_matrix = (
                scores.to_array("matches")
                if hasattr(scores, "to_array")
                else scores.scores.data["matches"]
            )
            query_id_to_idx = {id_: i for i, id_ in enumerate(identifiers)}

        # Add edges
        for i, query_id in enumerate(identifiers):
            ref_candidates = np.array([identifiers[x] for x in similars_idx[query_id]])

            score_mask = similars_scores[query_id] >= self.score_cutoff
            if matches_matrix is not None:
                r_indices = np.array(similars_idx[query_id])
                q_idx = query_id_to_idx[query_id]
                peaks_mask = matches_matrix[q_idx, r_indices] >= self.min_peaks
            else:
                peaks_mask = np.ones(len(ref_candidates), dtype=bool)

            self_link_mask = ref_candidates != query_id
            combined_mask = score_mask & peaks_mask & self_link_mask
            idx_all = np.where(combined_mask)[0]
            idx = idx_all[: self.max_links]

            if self.link_method == "single":
                new_edges = [
                    (query_id, ref_candidates[x], float(similars_scores[query_id][x]))
                    for x in idx
                ]
            elif self.link_method == "mutual":
                new_edges = [
                    (query_id, ref_candidates[x], float(similars_scores[query_id][x]))
                    for x in idx
                    if i in similars_idx[ref_candidates[x]][:]
                ]
            else:
                raise ValueError("Link method not known")

            msnet.add_weighted_edges_from(new_edges)

        if not self.keep_unconnected_nodes:
            msnet.remove_nodes_from(list(nx.isolates(msnet)))

        for i, comp in enumerate(nx.connected_components(msnet)):
            for node in comp:
                msnet.nodes[node]["component"] = i

        self.graph = msnet

    def add_node_metadata(self, spectra, attributes=("precursor_mz",)):
        """Add spectrum metadata fields as node attributes.

        Call this after create_network (and filter_components) but before
        exporting, so the attributes appear as columns in Cytoscape.

        Parameters
        ----------
        spectra
            Iterable of matchms Spectrum objects (must carry 'feature_id').
        attributes
            Tuple of metadata keys to copy onto each node.
            Defaults to ('precursor_mz',). Pass any extra keys as needed,
            e.g. ('precursor_mz', 'retention_time').
        """
        if self.graph is None:
            raise ValueError("Graph not yet created. Run create_network first.")
        for spec in spectra:
            node_id = spec.get(self.identifier_key)
            if node_id is None:
                continue
            # graph nodes may be int even if metadata stores the id as str
            if not self.graph.has_node(node_id):
                try:
                    node_id = int(node_id)
                except (ValueError, TypeError):
                    pass
            if not self.graph.has_node(node_id):
                continue
            for attr in attributes:
                val = spec.get(attr)
                if val is not None:
                    self.graph.nodes[node_id][attr] = val

    def filter_components(self, max_component_size: int = 0):
        """Cap component size with a greedy union-find pass over the current edges.

        Edges are considered strongest-first. An edge is accepted only if merging
        the two groups it connects would not exceed ``max_component_size``; a
        merge that would overflow retires both groups, so no further edge can
        grow or absorb them. Within-cluster edges are always kept.

        This matches the component filter in the SpecReBoot repository so the
        two pipelines produce the same network given the same candidate edges.

        The previous ``cosine_delta`` argument was removed in the same change
        that replaced the old sweep filter; pass only ``max_component_size``.

        Parameters
        ----------
        max_component_size
            Maximum allowed connected-component size. 0 disables filtering.
        """
        if self.graph is None:
            raise ValueError("Graph not yet created. Run create_network first.")

        if max_component_size == 0:
            return

        _apply_greedy_component_filter(self.graph, max_component_size)

        for i, comp in enumerate(nx.connected_components(self.graph)):
            for node in comp:
                self.graph.nodes[node]["component"] = i

    def min_component_size(self, min_size=None):
        """Remove components smaller than min_size."""
        if self.graph is None:
            raise ValueError("Graph not yet created. Run create_network first.")
        if min_size is None:
            return

        for component in list(nx.connected_components(self.graph)):
            if len(component) < min_size:
                for node in component:
                    self.graph.remove_node(node)

    def export_to_file(self, filename: str, graph_format: str = "graphml"):
        """
        Save the network to a file with chosen format.

        Parameters
        ----------
        filename
            Path to file to write to.
        graph_format
            Format, in which to store the network. Supported formats are: "cyjs", "gexf", "gml", "graphml", "json".
            Default is "graphml".
        """
        if not self.graph:
            raise ValueError(
                "No network found. Make sure to first run .create_network() step"
            )

        writer = self._generate_writer(graph_format)
        writer(filename)

    def _generate_writer(self, graph_format: str):
        writer = {
            "cyjs": self._export_to_cyjs,
            "gexf": self._export_to_gexf,
            "gml": self._export_to_gml,
            "graphml": self.export_to_graphml,
            "json": self._export_to_node_link_json,
        }

        assert graph_format in writer, (
            "Format not supported.\n"
            "Please use one of supported formats: 'cyjs', 'gexf', 'gml', 'graphml', 'json'"
        )
        return writer[graph_format]

    def export_to_graphml(self, filename: str):
        """Save the network as .graphml file.

        Parameters
        ----------
        filename
            Specify filename for exporting the graph.

        """
        nx.write_graphml_lxml(self.graph, filename)

    def _export_to_cyjs(self, filename: str):
        """Save the network in cyjs format."""
        graph = nx.cytoscape_data(self.graph)
        return self._write_to_json(graph, filename)

    def _export_to_node_link_json(self, filename: str):
        """Save the network in node-link format."""
        graph = nx.node_link_data(self.graph, edges="links")
        return self._write_to_json(graph, filename)

    @staticmethod
    def _write_to_json(graph: dict, filename: str):
        """Save the network as JSON file.

        Parameters
        ----------
        graph
            JSON-dictionary type graph to save.
        filename
            Specify filename for exporting the graph.

        """
        with open(filename, "w", encoding="utf-8") as file:
            json.dump(graph, file)

    def _export_to_gexf(self, filename: str):
        """Save the network as .gexf file."""
        nx.write_gexf(self.graph, filename)

    def _export_to_gml(self, filename: str):
        """Save the network as .gml file."""
        nx.write_gml(self.graph, filename)

    def to_dataframe(self, col_name: str) -> pd.DataFrame:
        """Return DataFrame with specified attributes from the graph."""
        if self.graph is None:
            raise ValueError("Graph not yet created. Run create_network first.")

        data = []
        for node, attrs in self.graph.nodes(
            data=True,
        ):
            scan = node  # or: attrs.get('spectrum_id') or another identifier
            component = attrs.get("component", None)
            data.append({col_name: scan, "component": component})

        return pd.DataFrame(data)
