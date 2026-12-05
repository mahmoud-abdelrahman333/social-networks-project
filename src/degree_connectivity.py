"""Reusable degree and connectivity analysis for the Email-Eu-core network.

Every function accepts a NetworkX graph.  ``compute_degree_features(G_train)``
is safe for link prediction as long as it is called on the training graph
*before* test edges are added; computing features on the full graph would leak
test-edge information into the model.

Definitions
-----------
* ``in_degree`` / ``out_degree``: directed degree counts.
* ``total_degree``: ``in_degree + out_degree`` (NetworkX ``G.degree``).
* WCC / SCC: weakly / strongly connected components.
* ``clustering_coefficient``: directed local clustering (``nx.clustering``).
"""

from __future__ import annotations

from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

DEGREE_TYPES = ("in", "out", "total")


def load_email_graph(edges_path: str | Path, nodes_path: str | Path):
    """Load the cleaned edge list and labels into a directed graph.

    Isolated labelled nodes from ``nodes.csv`` are added explicitly, so the
    returned graph always contains all 1,005 labelled nodes.
    """
    edges = pd.read_csv(edges_path)
    nodes = pd.read_csv(nodes_path)

    edges["source"] = edges["source"].astype(int)
    edges["target"] = edges["target"].astype(int)
    nodes["node_id"] = nodes["node_id"].astype(int)

    graph = nx.from_pandas_edgelist(
        edges,
        source="source",
        target="target",
        create_using=nx.DiGraph(),
    )
    graph.add_nodes_from(nodes["node_id"].tolist())
    return graph, edges, nodes


def degree_table(graph: nx.Graph) -> pd.DataFrame:
    """Per-node in-, out-, and total degree, sorted by node ID."""
    rows = [
        {
            "node_id": int(node),
            "in_degree": int(graph.in_degree(node)),
            "out_degree": int(graph.out_degree(node)),
            "total_degree": int(graph.degree(node)),
        }
        for node in sorted(graph.nodes())
    ]
    return pd.DataFrame(rows)


def average_degree_table(graph: nx.Graph, label: str) -> pd.DataFrame:
    """Average degree with the denominator made explicit.

    For a directed graph, ``E / N`` is both the average in-degree and the
    average out-degree; ``2E / N`` is the average total degree.
    """
    n_nodes = graph.number_of_nodes()
    n_edges = graph.number_of_edges()
    return pd.DataFrame(
        [
            {
                "scope": label,
                "nodes": n_nodes,
                "edges": n_edges,
                "avg_in_degree": n_edges / n_nodes,
                "avg_out_degree": n_edges / n_nodes,
                "avg_total_degree": 2 * n_edges / n_nodes,
                "formula": "avg in = avg out = E/N; avg total = 2E/N",
            }
        ]
    )


def degree_distribution(graph: nx.Graph, degree_type: str = "total") -> pd.DataFrame:
    """Count and probability for every value of one degree definition."""
    if degree_type == "in":
        values = [degree for _, degree in graph.in_degree()]
    elif degree_type == "out":
        values = [degree for _, degree in graph.out_degree()]
    elif degree_type == "total":
        values = [degree for _, degree in graph.degree()]
    else:
        raise ValueError(f"degree_type must be one of {DEGREE_TYPES}")

    counts = np.bincount(values, minlength=max(values) + 1)
    return pd.DataFrame(
        {
            "degree_type": degree_type,
            "k": np.arange(counts.size),
            "count": counts,
            "probability": counts / len(values),
        }
    )


def special_properties_table(graph: nx.Graph) -> pd.DataFrame:
    """Checklist of standard graph properties plus three structural metrics."""
    n_nodes = graph.number_of_nodes()
    n_edges = graph.number_of_edges()
    undirected = graph.to_undirected()
    degrees = [degree for _, degree in graph.degree()]
    is_regular = len(set(degrees)) == 1
    is_complete = n_edges == n_nodes * (n_nodes - 1)
    is_planar = nx.check_planarity(undirected)[0] if n_nodes else False

    rows = [
        ("Directed", nx.is_directed(graph), "Edges have a sender and a receiver."),
        (
            "Weighted",
            nx.is_weighted(graph),
            "False means unweighted: every edge has weight 1.",
        ),
        (
            "Simple",
            not graph.is_multigraph() and nx.number_of_selfloops(graph) == 0,
            "No self-loops and no parallel edges.",
        ),
        ("Sparse", nx.density(graph) < 0.05, "Density below 5%."),
        ("Regular", is_regular, "All nodes have the same total degree."),
        (
            "Complete (directed)",
            is_complete,
            "Every ordered pair of distinct nodes is connected.",
        ),
        (
            "Bipartite (undirected projection)",
            nx.is_bipartite(undirected),
            "No odd cycles.",
        ),
        (
            "Tree (undirected projection)",
            nx.is_tree(undirected) if n_nodes else False,
            "Connected and acyclic.",
        ),
        ("DAG", nx.is_directed_acyclic_graph(graph), "No directed cycles."),
        (
            "Planar (undirected projection)",
            is_planar,
            "Can be drawn without crossing edges.",
        ),
        ("Density", nx.density(graph), "E / (N(N-1)) for a directed graph."),
        (
            "Reciprocity",
            nx.reciprocity(graph),
            "Fraction of directed edges whose reverse edge also exists.",
        ),
        (
            "Average local clustering (directed)",
            nx.average_clustering(graph),
            "Mean directed local clustering over all nodes.",
        ),
    ]
    return pd.DataFrame(rows, columns=["property", "value", "interpretation"])


def component_table(graph: nx.Graph) -> pd.DataFrame:
    """Per-node WCC/SCC membership and component sizes.

    Components are numbered from largest to smallest; ties are broken by the
    smallest node ID so the output is deterministic.
    """
    wccs = sorted(
        nx.weakly_connected_components(graph),
        key=lambda component: (-len(component), min(component)),
    )
    sccs = sorted(
        nx.strongly_connected_components(graph),
        key=lambda component: (-len(component), min(component)),
    )

    wcc_id: dict[int, int] = {}
    wcc_size: dict[int, int] = {}
    for component_id, component in enumerate(wccs, start=1):
        for node in component:
            wcc_id[node] = component_id
            wcc_size[node] = len(component)

    scc_id: dict[int, int] = {}
    scc_size: dict[int, int] = {}
    for component_id, component in enumerate(sccs, start=1):
        for node in component:
            scc_id[node] = component_id
            scc_size[node] = len(component)

    rows = [
        {
            "node_id": int(node),
            "wcc_id": wcc_id[node],
            "wcc_size": wcc_size[node],
            "scc_id": scc_id[node],
            "scc_size": scc_size[node],
            "is_isolated": graph.degree(node) == 0,
        }
        for node in sorted(graph.nodes())
    ]
    return pd.DataFrame(rows)


def connectivity_summary(graph: nx.Graph) -> dict:
    """Giant-component sizes and path metrics with explicit definitions.

    Path metrics are computed inside the largest SCC (directed) and inside the
    largest WCC (undirected projection).
    """
    n_nodes = graph.number_of_nodes()
    wccs = list(nx.weakly_connected_components(graph))
    sccs = list(nx.strongly_connected_components(graph))
    largest_wcc = max(wccs, key=len)
    largest_scc = max(sccs, key=len)
    largest_wcc_undirected = graph.subgraph(largest_wcc).to_undirected()
    largest_scc_directed = graph.subgraph(largest_scc)

    return {
        "nodes": n_nodes,
        "edges": graph.number_of_edges(),
        "n_wcc": len(wccs),
        "largest_wcc": len(largest_wcc),
        "largest_wcc_fraction": len(largest_wcc) / n_nodes,
        "n_scc": len(sccs),
        "largest_scc": len(largest_scc),
        "largest_scc_fraction": len(largest_scc) / n_nodes,
        "n_isolates": sum(1 for _, degree in graph.degree() if degree == 0),
        "largest_scc_avg_path": nx.average_shortest_path_length(
            largest_scc_directed
        ),
        "largest_scc_diameter": nx.diameter(largest_scc_directed),
        "largest_wcc_undirected_avg_path": nx.average_shortest_path_length(
            largest_wcc_undirected
        ),
        "largest_wcc_undirected_diameter": nx.diameter(largest_wcc_undirected),
    }


def compute_degree_features(graph: nx.Graph) -> pd.DataFrame:
    """ML-ready node features derived from the graph structure.

    Returns ``node_id, in_degree, out_degree, total_degree, wcc_size,
    scc_size, is_isolated, clustering_coefficient``.

    ``clustering_coefficient`` is the directed local clustering coefficient
    (``nx.clustering``).  For link prediction, call this function on the
    training graph only, before adding test edges, to avoid leakage.
    """
    features = degree_table(graph).merge(
        component_table(graph), on="node_id", how="left"
    )
    clustering = nx.clustering(graph)
    features["clustering_coefficient"] = (
        features["node_id"].map(clustering).fillna(0.0).astype(float)
    )
    return features[
        [
            "node_id",
            "in_degree",
            "out_degree",
            "total_degree",
            "wcc_size",
            "scc_size",
            "is_isolated",
            "clustering_coefficient",
        ]
    ]
