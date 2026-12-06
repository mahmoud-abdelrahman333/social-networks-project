# SNA Findings Summary

**Network:** 1005 nodes, 24929 edges (directed). Average degree 31.97, density 0.0318.

**Connectivity:** 20 component(s); the largest holds 98.1% of nodes. Diameter 7, average path length 2.59.

**Structure:** average clustering 0.399 vs density 0.0318 -> high clustering with short paths: small-world behaviour. Degree assortativity -0.026 (no strong degree mixing).

**Hubs / influence:** top degree nodes: 160(0.344), 121(0.231), 82(0.230), 107(0.218), 86(0.215). Top betweenness (bridges): 160(0.087), 86(0.038), 5(0.031), 82(0.028), 121(0.028). Top PageRank: 160(0.007), 62(0.006), 86(0.006), 107(0.006), 121(0.005).

**Communities:** Louvain found 27 communities, modularity 0.416 (moderate community structure). Largest sizes: [248, 144, 142, 127, 109].

**Validation:** 12/12 automated checks passed.

**Handoff to ML team:** `node_features.csv` (degree, betweenness, closeness, PageRank, clustering, community_id). Pair features must be computed after removing test edges.
