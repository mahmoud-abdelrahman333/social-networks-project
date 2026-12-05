"""Centrality measures for the Email-Eu-core network (Part 4).

All functions take the directed NetworkX graph built by
``src.degree_connectivity.load_email_graph``.
"""

from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd

MEASURES = [
    "degree_centrality",
    "betweenness_centrality",
    "closeness_centrality",
    "pagerank",
]


def compute_centralities(graph: nx.DiGraph) -> pd.DataFrame:
    """One row per node with every centrality score used in the project."""
    reverse = graph.reverse(copy=False)
    df = pd.DataFrame(
        {
            "node_id": list(graph.nodes()),
            "in_degree_centrality": pd.Series(nx.in_degree_centrality(graph)),
            "out_degree_centrality": pd.Series(nx.out_degree_centrality(graph)),
            "degree_centrality": pd.Series(nx.degree_centrality(graph)),
            "betweenness_centrality": pd.Series(nx.betweenness_centrality(graph)),
            # outgoing reach: closeness on the reversed graph
            "closeness_centrality": pd.Series(nx.closeness_centrality(reverse)),
            "closeness_in": pd.Series(nx.closeness_centrality(graph)),
            "pagerank": pd.Series(nx.pagerank(graph, alpha=0.85)),
        }
    ).reset_index(drop=True)
    # Note: for a digraph, total degree / (N-1) can exceed 1 (max here is 0.54).
    return df.sort_values("node_id").reset_index(drop=True)


def cytoscape_style_closeness(graph: nx.DiGraph) -> pd.Series:
    """Closeness exactly as Cytoscape's Analyzer reports it (no WF correction).

    Used only to validate our numbers against Person 2's Cytoscape output.
    """
    return pd.Series(
        nx.closeness_centrality(graph.reverse(copy=False), wf_improved=False)
    )


def top_n(df: pd.DataFrame, measure: str, n: int = 10) -> pd.DataFrame:
    """Top-n nodes for one measure with rank, score and department."""
    out = df.sort_values(measure, ascending=False).head(n).copy()
    out.insert(0, "rank", range(1, len(out) + 1))
    return out[["rank", "node_id", "department", measure]]


def rank_table(df: pd.DataFrame, measures=MEASURES) -> pd.DataFrame:
    """Rank (1 = most central) of every node under each measure + mean rank."""
    ranks = df[measures].rank(ascending=False, method="min").astype(int)
    ranks.columns = [f"rank_{m}" for m in measures]
    out = pd.concat([df[["node_id", "department"]], ranks], axis=1)
    out["mean_rank"] = ranks.mean(axis=1)
    out["best_rank"] = ranks.min(axis=1)
    return out.sort_values("mean_rank").reset_index(drop=True)
