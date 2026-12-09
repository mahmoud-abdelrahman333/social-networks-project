# Social Networks Analysis — Email-Eu-core Project

## Project Overview

This project applies Social Network Analysis (SNA) and Machine Learning (ML) techniques to a real-world institutional email communication network.

The main objective is to analyze the network structure, identify important nodes and communities, and investigate whether network-related features improve machine learning performance.

The project is divided into two main parts:

- **Part A – Social Network Analysis:** Explore the network structure, graph representations, degree distributions, connectivity, centrality measures, and community detection.
- **Part B – Machine Learning:** Apply a supervised/unsupervised ML task and compare models using non-network features versus network-based features.

---

## Dataset

We use the **Email-Eu-core Network** dataset from the Stanford Network Analysis Project (SNAP).

Dataset source: [Email-Eu-core Network – SNAP](https://snap.stanford.edu/data/email-Eu-core.html)
### Dataset Source

- [Official Dataset Page – Stanford SNAP](https://snap.stanford.edu/data/email-Eu-core.html)
- [Email Network Edge List](https://snap.stanford.edu/data/email-Eu-core.txt.gz)
- [Department Labels](https://snap.stanford.edu/data/email-Eu-core-department-labels.txt.gz)

### Dataset Description

The dataset represents email communication between members of a large European research institution. Each node represents a person in the institution, and each directed edge represents an email communication from one person to another (e.g., `12 25` means person `12` sent at least one email to person `25`). Each person is assigned to one of 42 departments (`0`–`41`).

| Property | Description |
|---|---|
| Dataset | Email-Eu-core |
| Source | Stanford SNAP |
| Network Type | Directed |
| Edge Type | Unweighted (simple graph) |
| Nodes | People (1,005 labeled; 986 connected) |
| Edges | Email communications (24,929 cleaned directed edges) |
| Node Labels | Department IDs |
| Number of Departments | 42 |

---

## Repository Structure

```text
social-networks-project/
│
├── cytoscape/
│   ├── email_eu_core_network.cx2
│   ├── email_network_graph_visualization.png
│   ├── indegree_frequency_distribution.png
│   ├── indegree_vs_betweenness_centrality.png
│   ├── outdegree_frequency_distribution.png
│   ├── outdegree_vs_betweenness_centrality.png
│   └── analyzer_01_number_of_nodes.png ... analyzer_10_multi_edge_node_pairs.png
│
├── data/
│   ├── raw/
│   │   ├── email-Eu-core.txt.gz
│   │   └── email-Eu-core-department-labels.txt.gz
│   │
│   └── processed/
│       ├── adjacency_list.json
│       ├── adjacency_matrix.csv
│       ├── centrality_by_department.csv
│       ├── centrality_ranks.csv
│       ├── centrality_scores.csv
│       ├── centrality_spearman.csv
│       ├── components.csv
│       ├── connectivity_summary.csv
│       ├── cytoscape_edges.csv
│       ├── degree_distribution.csv
│       ├── degree_table.csv
│       ├── edges.csv
│       ├── email_network.png
│       ├── feature_comparison.csv
│       ├── lp_split.csv
│       ├── ml_results/
│       │   ├── before_after.csv
│       │   ├── feature_importance.csv
│       │   ├── feature_importance_grouped.csv
│       │   ├── model_comparison.csv
│       │   ├── model_selection.csv
│       │   ├── stability.csv
│       │   └── test_predictions.csv
│       ├── most_influential_nodes.csv
│       ├── node_features.csv
│       ├── node_network_features.csv
│       ├── nodes.csv
│       └── top10_*.csv  (degree, betweenness, closeness, pagerank, side_by_side)
│
├── figures/
│   ├── degree_connectivity/
│   │   ├── 01_degree_distribution.png
│   │   ├── 02_top_hubs.png
│   │   ├── 03_in_vs_out_degree.png
│   │   ├── 04_component_sizes.png
│   │   └── 05_network_components.png
│   ├── centrality/
│   │   ├── 01_top10_by_measure.png
│   │   ├── 02_distributions.png
│   │   ├── 03_correlation_heatmap.png
│   │   ├── 04_network_by_centrality.png
│   │   └── 05_department_betweenness.png
│   └── ml/
│       ├── 01_model_selection.png
│       ├── 02_before_vs_after.png
│       └── task9/
│           ├── confusion_k-nearest_neighbours.png
│           ├── confusion_logistic_regression.png
│           ├── confusion_random_forest.png
│           ├── grouped_feature_importance.png
│           ├── roc_after_sna.png
│           └── roc_before_sna.png
│
├── notebooks/
│   ├── 01_data_preprocessing.ipynb
│   ├── 02_sna_analysis.ipynb
│   ├── 03_degree_connectivity.ipynb
│   ├── 04_centrality.ipynb
│   ├── 05_community_detection.ipynb
│   ├── 06_sna_integration.ipynb
│   ├── 07_ml_problem.ipynb
│   ├── 08_ml_models.ipynb
│   └── 09_ml_evaluation.ipynb
│
├── src/
│   ├── __init__.py
│   ├── degree_connectivity.py
│   ├── centrality.py
│   └── link_prediction.py
│
├── project/
│   └── Project Introduction to Social Networks.pdf
│
├── degree_connectivity.readme
├── requirements.txt
└── readme.md
```

### Data Files

| File | Description |
|---|---|
| [`email-Eu-core.txt.gz`](data/raw/email-Eu-core.txt.gz) | Original raw edge list containing email communications |
| [`email-Eu-core-department-labels.txt.gz`](data/raw/email-Eu-core-department-labels.txt.gz) | Node IDs and their corresponding department labels |
| [`edges.csv`](data/processed/edges.csv) | Cleaned directed edge list |
| [`nodes.csv`](data/processed/nodes.csv) | Node information, department labels, and degree features (all 1,005 nodes) |
| [`cytoscape_edges.csv`](data/processed/cytoscape_edges.csv) | Edge list formatted with node attributes for Cytoscape import |
| [`adjacency_list.json`](data/processed/adjacency_list.json) | Directed outgoing-neighbor adjacency list representation |
| [`adjacency_matrix.csv`](data/processed/adjacency_matrix.csv) | Square binary adjacency matrix representation |
| [`email_network.png`](data/processed/email_network.png) | NetworkX / Matplotlib spring-layout visualization |
| [`degree_table.csv`](data/processed/degree_table.csv) | Per-node in-, out-, and total degree (Person 3) |
| [`degree_distribution.csv`](data/processed/degree_distribution.csv) | Counts and probabilities for in-, out-, and total degree (Person 3) |
| [`components.csv`](data/processed/components.csv) | Per-node WCC/SCC membership and sizes (Person 3) |
| [`connectivity_summary.csv`](data/processed/connectivity_summary.csv) | Giant-component sizes and path metrics (Person 3) |
| [`node_network_features.csv`](data/processed/node_network_features.csv) | ML-ready network features for all 1,005 nodes (Person 3) |
| [`centrality_scores.csv`](data/processed/centrality_scores.csv) | Degree, betweenness, closeness and PageRank scores for all 1,005 nodes (Person 4) |
| [`centrality_ranks.csv`](data/processed/centrality_ranks.csv) | Rank of every node under each measure plus mean rank (Person 4) |
| [`most_influential_nodes.csv`](data/processed/most_influential_nodes.csv) | Nodes in the top 10 of at least one measure (Person 4) |
| `top10_*.csv`, `centrality_spearman.csv`, `centrality_by_department.csv` | Top-10 tables per measure, rank correlations, and department averages (Person 4) |

---

## Data Preprocessing

The preprocessing stage was completed using Python, Pandas, and NetworkX in [`notebooks/01_data_preprocessing.ipynb`](notebooks/01_data_preprocessing.ipynb):

1. Loaded the original edge list and department labels, inspected structure, and checked for missing values.
2. Converted node IDs to integer values.
3. Checked for and removed duplicate edges and self-loops (`642` self-loops removed).
4. Compared the nodes appearing in the edge list with the labeled nodes and identified `19` isolated nodes.
5. Constructed a simple directed graph using NetworkX and added all labeled nodes to preserve the 19 isolated nodes.
6. Calculated basic graph statistics and node degrees (`in_degree`, `out_degree`).
7. Exported cleaned edge/node tables, graph representations, and a Cytoscape-ready edge file.

### Cleaning & Reconciliation Results

| Stage / Source | Nodes | Edges | Notes |
|---|---:|---:|---|
| Raw SNAP dataset (`data/raw/`) | 1,005 | 25,571 | Includes 642 self-loops |
| Preprocessed CSVs (`nodes.csv` & `edges.csv`) | 1,005 | 24,929 | Self-loops & duplicates removed; 19 isolated nodes retained |
| **Cytoscape Analyzer ([`email_eu_core_network.cx2`](cytoscape/email_eu_core_network.cx2))** | **986** | **24,929** | Edge-list import excludes the **19 isolated nodes** (`1,005 − 19 = 986`) |

> [!NOTE]
> The 19 isolated nodes have department labels but do not appear in any remaining edge. They are retained in `nodes.csv` for node-level ML modeling, while Cytoscape analyzes the 986 active nodes present in `cytoscape_edges.csv`. All 986 active nodes in Cytoscape retain their `department` attribute across all 42 departments (`0`–`41`).

---

## Graph Representation & NetworkX Visualization

The email communication dataset was represented as a **simple directed, unweighted graph** using NetworkX, where each node represents an individual and each directed edge represents an email sent from a sender to a receiver. Duplicate edges and self-loops were removed during preprocessing.

Three standard graph representations were generated and exported to `data/processed/`:

1. **Edge List ([`edges.csv`](data/processed/edges.csv)):** Stores connections as `(source, target)` node pairs, providing a compact representation of all 24,929 directed communication links.
2. **Adjacency List ([`adjacency_list.json`](data/processed/adjacency_list.json)):** Maps each node to its list of outgoing neighbors, enabling fast traversal of direct email recipients.
3. **Adjacency Matrix ([`adjacency_matrix.csv`](data/processed/adjacency_matrix.csv)):** A square matrix where rows and columns represent nodes; an entry of `1` indicates an existing directed edge and `0` indicates its absence.

The network was first visualized using NetworkX and Matplotlib with a spring layout ([`email_network.png`](data/processed/email_network.png)), illustrating the dense central core and clusters of connected individuals, before conducting full interactive layout and statistical analysis in Cytoscape.

---

## Part A: Social Network Analysis (Cytoscape Report)

Using **Cytoscape Web (Analyzer)** on the cleaned directed edge list (saved as [`email_eu_core_network.cx2`](cytoscape/email_eu_core_network.cx2)), the active network comprises **986 nodes** and **24,929 directed edges** across **42 departments**, forming **1 weakly connected component**.

### 1. Global Network Metrics (Cytoscape Analyzer)

Captured from the Cytoscape Analyzer panel ([`analyzer_01_number_of_nodes.png`](cytoscape/analyzer_01_number_of_nodes.png) through [`analyzer_10_multi_edge_node_pairs.png`](cytoscape/analyzer_10_multi_edge_node_pairs.png), analysis runtime: **0.074 s**):

| Metric | Value | Analytical Interpretation | Screenshot |
|---|---:|---|---|
| **Number of nodes** | **986** | Connected individuals present in the edge list (excluding 19 isolates) | [`analyzer_01_number_of_nodes.png`](cytoscape/analyzer_01_number_of_nodes.png) |
| **Number of edges** | **24,929** | Simple directed email relationships (sender → receiver) | [`analyzer_02_number_of_edges.png`](cytoscape/analyzer_02_number_of_edges.png) |
| **Avg. number of neighbors** | **32.584** | Average undirected degree across all 986 nodes (`16,064 × 2 / 986`) | [`analyzer_03_avg_number_of_neighbors.png`](cytoscape/analyzer_03_avg_number_of_neighbors.png) |
| **Network diameter** | **7** | Longest directed shortest path between any reachable pair of nodes | [`analyzer_04_network_diameter.png`](cytoscape/analyzer_04_network_diameter.png) |
| **Network radius** | **1** | Smallest non-zero directed eccentricity (driven by boundary nodes `846` and `995` with `Outdegree = 1`) | [`analyzer_05_network_radius.png`](cytoscape/analyzer_05_network_radius.png) |
| **Characteristic path length** | **2.653** | Average directed shortest-path length across all reachable ordered node pairs | [`analyzer_06_characteristic_path_length.png`](cytoscape/analyzer_06_characteristic_path_length.png) |
| **Clustering coefficient** | **0.352** | High local transitivity relative to density (`0.026`), indicating tight local/departmental cliques | [`analyzer_07_clustering_coefficient.png`](cytoscape/analyzer_07_clustering_coefficient.png) |
| **Network density** | **0.026** | Sparse global connectivity: `24,929 / (986 × 985) = 0.0257` (~2.6% of possible directed ties) | [`analyzer_08_network_density.png`](cytoscape/analyzer_08_network_density.png) |
| **Connected components** | **1** | All 986 active nodes form a single weakly connected component | [`analyzer_09_connected_components.png`](cytoscape/analyzer_09_connected_components.png) |
| **Multi-edge node pairs** | **8,865** | Unordered node pairs connected in **both** directions (reciprocal email ties) | [`analyzer_10_multi_edge_node_pairs.png`](cytoscape/analyzer_10_multi_edge_node_pairs.png) |
| **Number of self-loops** | **0** | Confirms clean removal of all 642 self-loops prior to Cytoscape import | [`analyzer_10_multi_edge_node_pairs.png`](cytoscape/analyzer_10_multi_edge_node_pairs.png) |

#### Key Structural Takeaways
- **High Reciprocity:** Because duplicate directed edges were removed during preprocessing, every one of Cytoscape's **8,865** multi-edge node pairs represents a **bidirectional (reciprocal)** relationship (`u ↔ v`). Out of **16,064** unique unordered pairs, **8,865 (55.19%)** are reciprocal (`17,730` directed edges, or **71.12%** of all edges) and **7,199 (44.81%)** are one-way.
- **Small-World Structure:** A random directed graph with $N = 986$ and density $p = 0.026$ would have an expected clustering coefficient near $0.026$. The observed clustering coefficient of **0.352** (>13× higher) alongside a short characteristic path length (**2.653**) confirms strong small-world organization.
- **Why Network Radius Equals 1:** In directed mode, eccentricity is the longest shortest path from a node along outgoing edges. Nodes `846` (Dept 1) and `995` (Dept 6) each have `Indegree = 0` and `Outdegree = 1` pointing to a sink (`Outdegree = 0`), yielding a directed eccentricity of `1` and `ClosenessCentrality = 1.0`. Core nodes typically exhibit directed eccentricities of `4` or `5`.

### 2. Cytoscape Network Visualization

![Cytoscape Email Network Visualization](cytoscape/email_network_graph_visualization.png)

*Figure 1: Force-directed Cytoscape visualization of the 986-node Email-Eu-core network ([`email_network_graph_visualization.png`](cytoscape/email_network_graph_visualization.png)).*

- **Visual Encoding (from `email_eu_core_network.cx2`):**
  - **Node Color:** Discrete mapping by `department` (42 colors).
  - **Node Size (`NODE_WIDTH` & `NODE_HEIGHT`) & Font Size:** Continuous linear mapping by `in_degree` (node size 1–100 across `in_degree` 0–211).
  - **Node Label:** Passthrough label of node ID (`name`).
  - **Edges:** Solid grey lines (`#848484`, opacity `0.2`, width `2`).
- **Visual Observations:** The graph exhibits a pronounced **core–periphery** structure. Large dark-maroon hubs from **Department 36** (`160`, `62`, `107`, `121`, `86`) anchor the core alongside prominent hubs from Departments 34 (`434`), 4 (`183`, `129`), 25 (`5`, `64`), and 5 (`128`), surrounded by sparser peripheral nodes.

### 3. Node-Level Metric & Degree Distributions

Summary statistics across all **986** connected nodes in [`email_eu_core_network.cx2`](cytoscape/email_eu_core_network.cx2):

| Node Metric | Min | Median | Mean | Max |
|---|---:|---:|---:|---:|
| **Indegree** | 0 | 18 | 25.28 | 211 |
| **Outdegree** | 0 | 15 | 25.28 | 333 |
| **Total Degree** | 1 | 33 | 50.57 | 544 |
| **Betweenness Centrality** | 0.000000 | 0.000155 | 0.001370 | 0.074931 |
| **Closeness Centrality** | 0.000000 | 0.371484 | 0.322693 | 1.000000 |
| **Clustering Coefficient** | 0.000000 | 0.321212 | 0.352247 | 1.000000 |
| **Neighborhood Connectivity** | 4.00 | 72.22 | 75.00 | 260.00 |
| **Average Shortest Path Length** | 0.000000 | 2.503112 | 2.213598 | 4.288382 |
| **Stress** | 0 | 3,815 | 27,975.69 | 1,188,634 |
| **Partner of Multi-Edged Node Pairs** | 0 | 10 | 17.98 | 199 |

| Indegree Frequency Distribution | Outdegree Frequency Distribution |
|---|---|
| ![Indegree Frequency Distribution](cytoscape/indegree_frequency_distribution.png) | ![Outdegree Frequency Distribution](cytoscape/outdegree_frequency_distribution.png) |
| [`indegree_frequency_distribution.png`](cytoscape/indegree_frequency_distribution.png) | [`outdegree_frequency_distribution.png`](cytoscape/outdegree_frequency_distribution.png) |

- **Heavy-Tailed Skew:** **198 nodes (20.08%)** have a total degree of 5 or fewer, whereas only **38 hubs (3.85%)** reach a total degree of `200` or more. Outdegree (`max = 333`) has a longer tail than Indegree (`max = 211`), reflecting institution-wide senders.
- **Role Asymmetry:** **21 nodes** have `Indegree = 0` (send-only initiators), while **162 nodes (16.43%)** have `Outdegree = 0` (receive-only sinks, which receive `0` for directed closeness and average shortest path length).

### 4. Centrality & Brokerage Analysis

| Indegree vs. Betweenness Centrality | Outdegree vs. Betweenness Centrality |
|---|---|
| ![Indegree vs Betweenness](cytoscape/indegree_vs_betweenness_centrality.png) | ![Outdegree vs Betweenness](cytoscape/outdegree_vs_betweenness_centrality.png) |
| [`indegree_vs_betweenness_centrality.png`](cytoscape/indegree_vs_betweenness_centrality.png) | [`outdegree_vs_betweenness_centrality.png`](cytoscape/outdegree_vs_betweenness_centrality.png) |

Both scatter plots show a **positive, super-linear (convex)** relationship: low-degree nodes (`< 50`) remain near zero betweenness (`< 0.005`), whereas hubs above `100` exhibit rapidly increasing brokerage importance, with **Node 160** standing out as the top outlier. Vertical spread at similar degrees (e.g., Node `86` with `Outdegree = 201`, `Betweenness = 0.03889` vs. Node `82` with `Outdegree = 226`, `Betweenness = 0.01894`) highlights that cross-group bridging position matters beyond raw email count.

#### Top 10 Nodes by Total Degree

| Rank | Node ID | Dept | Total Degree | Indegree | Outdegree | Betweenness | Closeness | Stress | Clustering Coeff. |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **160** | 36 | 544 | 211 | 333 | 0.074931 | 0.5807 | 1,188,634 | 0.0764 |
| 2 | **121** | 36 | 377 | 156 | 221 | 0.025488 | 0.5359 | 493,910 | 0.1367 |
| 3 | **107** | 36 | 371 | 168 | 203 | 0.022710 | 0.5242 | 492,258 | 0.1396 |
| 4 | **62** | 36 | 367 | 178 | 189 | 0.025466 | 0.5211 | 544,480 | 0.1233 |
| 5 | **86** | 36 | 354 | 153 | 201 | 0.038892 | 0.5233 | 628,155 | 0.0984 |
| 6 | **82** | 36 | 346 | 120 | 226 | 0.018940 | 0.5422 | 380,334 | 0.1338 |
| 7 | **434** | 34 | 306 | 150 | 156 | 0.015351 | 0.5111 | 355,803 | 0.1633 |
| 8 | **183** | 4 | 300 | 142 | 158 | 0.015538 | 0.5055 | 327,075 | 0.1670 |
| 9 | **5** | 25 | 278 | 123 | 155 | 0.028036 | 0.5037 | 430,725 | 0.0918 |
| 10 | **129** | 4 | 273 | 138 | 135 | 0.016176 | 0.4982 | 307,655 | 0.1766 |

#### Top 10 Nodes by Betweenness Centrality (Information Brokers)

| Rank | Node ID | Dept | Betweenness | Stress | Total Degree | Indegree | Outdegree |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **160** | 36 | 0.074931 | 1,188,634 | 544 | 211 | 333 |
| 2 | **86** | 36 | 0.038892 | 628,155 | 354 | 153 | 201 |
| 3 | **5** | 25 | 0.028036 | 430,725 | 278 | 123 | 155 |
| 4 | **121** | 36 | 0.025488 | 493,910 | 377 | 156 | 221 |
| 5 | **62** | 36 | 0.025466 | 544,480 | 367 | 178 | 189 |
| 6 | **107** | 36 | 0.022710 | 492,258 | 371 | 168 | 203 |
| 7 | **64** | 25 | 0.019393 | 335,112 | 247 | 135 | 112 |
| 8 | **82** | 36 | 0.018940 | 380,334 | 346 | 120 | 226 |
| 9 | **377** | 7 | 0.016853 | 285,274 | 217 | 87 | 130 |
| 10 | **129** | 4 | 0.016176 | 307,655 | 273 | 138 | 135 |

- **Inverse Hub–Clustering Pattern:** Top brokers exhibit low clustering coefficients (`160`: `0.0764`; `5`: `0.0918`; `86`: `0.0984`) relative to the network mean (`0.3522`), confirming they connect otherwise separate communities rather than sitting inside dense local cliques.
- **Closeness Centrality Leaders:** Excluding boundary nodes `995` and `846` (`Closeness = 1.0` due to `Outdegree = 1`), the fastest-reaching nodes are **`160`** (`0.5807`, avg path `1.722`), **`82`** (`0.5422`, `1.844`), **`121`** (`0.5359`, `1.866`), **`107`** (`0.5242`, `1.908`), and **`86`** (`0.5233`, `1.911`).
- **Top Bridging Edges (by Edge Betweenness):** `443 → 414` (`2854.40`), `415 → 86` (`2011.44`), `843 → 290` (`1927.00`), `825 → 306` (`1926.00`), and `160 → 435` (`1856.88`).

### 5. Department-Level Structural Patterns

| Largest Departments (Connected Nodes) | Nodes | Avg. Degree | Max Degree | Most Active Departments (≥5 Nodes) | Nodes | Avg. Degree | Avg. Betweenness |
|---|---:|---:|---:|---|---:|---:|---:|
| **Dept 4** | 107 | 48.75 | 300 | **Dept 36** | 22 | **191.23** | **0.01199** |
| **Dept 14** | 91 | 46.82 | 270 | **Dept 25** | 6 | **137.17** | **0.01020** |
| **Dept 1** | 62 | 38.69 | 165 | **Dept 34** | 12 | **128.25** | **0.00372** |
| **Dept 21** | 56 | 47.70 | 216 | **Dept 26** | 9 | **96.22** | **0.00401** |
| **Dept 15** | 54 | 39.74 | 179 | **Dept 35** | 13 | **83.38** | **0.00251** |

**Department 36** comprises only **2.23%** of connected nodes (22 of 986) yet supplies **all 6** of the top 6 nodes by total degree and **6 of the top 8** nodes by betweenness centrality, indicating a central administrative or institution-wide coordination hub.

### 6. Cytoscape Artifact Inventory

| File in `cytoscape/` | Description |
|---|---|
| [`email_eu_core_network.cx2`](cytoscape/email_eu_core_network.cx2) | Cytoscape CX2 network with layout coordinates, node/edge attributes, and visual mappings |
| [`email_network_graph_visualization.png`](cytoscape/email_network_graph_visualization.png) | Exported network graph colored by department and sized by indegree |
| [`indegree_frequency_distribution.png`](cytoscape/indegree_frequency_distribution.png) | Histogram of node Indegree distribution |
| [`indegree_vs_betweenness_centrality.png`](cytoscape/indegree_vs_betweenness_centrality.png) | Scatter plot of Indegree vs. Betweenness Centrality |
| [`outdegree_frequency_distribution.png`](cytoscape/outdegree_frequency_distribution.png) | Histogram of node Outdegree distribution |
| [`outdegree_vs_betweenness_centrality.png`](cytoscape/outdegree_vs_betweenness_centrality.png) | Scatter plot of Outdegree vs. Betweenness Centrality |
| [`analyzer_01_number_of_nodes.png`](cytoscape/analyzer_01_number_of_nodes.png) | Cytoscape Analyzer summary highlighting Number of nodes (`986`) |
| [`analyzer_02_number_of_edges.png`](cytoscape/analyzer_02_number_of_edges.png) | Cytoscape Analyzer summary highlighting Number of edges (`24,929`) |
| [`analyzer_03_avg_number_of_neighbors.png`](cytoscape/analyzer_03_avg_number_of_neighbors.png) | Cytoscape Analyzer summary highlighting Avg. number of neighbors (`32.584`) |
| [`analyzer_04_network_diameter.png`](cytoscape/analyzer_04_network_diameter.png) | Cytoscape Analyzer summary highlighting Network diameter (`7`) |
| [`analyzer_05_network_radius.png`](cytoscape/analyzer_05_network_radius.png) | Cytoscape Analyzer summary highlighting Network radius (`1`) |
| [`analyzer_06_characteristic_path_length.png`](cytoscape/analyzer_06_characteristic_path_length.png) | Cytoscape Analyzer summary highlighting Characteristic path length (`2.653`) |
| [`analyzer_07_clustering_coefficient.png`](cytoscape/analyzer_07_clustering_coefficient.png) | Cytoscape Analyzer summary highlighting Clustering coefficient (`0.352`) |
| [`analyzer_08_network_density.png`](cytoscape/analyzer_08_network_density.png) | Cytoscape Analyzer summary highlighting Network density (`0.026`) |
| [`analyzer_09_connected_components.png`](cytoscape/analyzer_09_connected_components.png) | Cytoscape Analyzer summary highlighting Connected components (`1`) |
| [`analyzer_10_multi_edge_node_pairs.png`](cytoscape/analyzer_10_multi_edge_node_pairs.png) | Cytoscape Analyzer summary highlighting Multi-edge node pairs (`8,865`) |

---

## Person 3 – Degree & Connectivity Analysis (NetworkX)

This section is the primary **reproducible NetworkX analysis** for Person 3's tasks. Person 2's Cytoscape Analyzer results above remain the supporting screenshots. Full definitions and tables are in [`degree_connectivity.readme`](degree_connectivity.readme); the executed notebook is [`notebooks/03_degree_connectivity.ipynb`](notebooks/03_degree_connectivity.ipynb).

### Scope and validation

- **Primary dataset:** all **1,005 nodes** and **24,929 edges**, including the 19 isolated nodes.
- **Cytoscape reconciliation scope:** the **986 active nodes** with at least one edge.
- The saved adjacency matrix has shape `(1005, 1005)`, and its row sums equal each node's out-degree.
- The `in_degree` / `out_degree` columns in `nodes.csv` match the values recomputed from `edges.csv`.
- Reusable helper module: [`src/degree_connectivity.py`](src/degree_connectivity.py).

### Degree results

| Metric | In-degree | Out-degree | Total degree |
|---|---:|---:|---:|
| Maximum | 211 | 333 | 544 |
| Mean (1,005 nodes) | 24.805 | 24.805 | 49.610 |
| Median | 17 | 14 | 31 |
| Standard deviation | 27.784 | 33.140 | 59.779 |
| Sum | 24,929 | 24,929 | 49,858 |

**Average degree.** For a directed graph, average in-degree = average out-degree = `E/N`, and average total degree = `2E/N`:

| Scope | Nodes | Edges | Average in/out | Average total |
|---|---:|---:|---:|---:|
| Full graph | 1,005 | 24,929 | 24.805 | 49.610 |
| Active subgraph | 986 | 24,929 | 25.283 | 50.566 |

The difference is only the denominator: the active subgraph excludes the 19 isolates.

**Top hubs.** Node 160 (Department 36) has total degree 544 (211 in, 333 out). Department 36 contains 22 nodes but supplies the top six hubs by total degree.

### Degree distribution

The distributions are strongly right-skewed: most nodes have low degree, while a small number of hubs account for a large share of all edges. Counts and probabilities for in-, out-, and total degree are in [`degree_distribution.csv`](data/processed/degree_distribution.csv).

**Figure:** [`01_degree_distribution.png`](figures/degree_connectivity/01_degree_distribution.png) — linear in/out/total histograms.

### Special graph properties

The graph is directed, unweighted, simple, sparse (density **0.024706**), non-regular, non-complete, non-bipartite, not a tree, not a DAG, and non-planar. Reciprocity is **0.7112**, and average directed local clustering is **0.3657**.

### Components and connectivity

| Metric | Full graph (1,005 nodes) | Active subgraph (986 nodes) |
|---|---:|---:|
| Weakly connected components | 20 | 1 |
| Largest WCC | 986 (98.11%) | 986 (100%) |
| Strongly connected components | 203 | 184 |
| Largest SCC | 803 (79.90%) | 803 (81.44%) |
| Isolated nodes | 19 | 0 |
| Largest SCC: average path / diameter | 2.547 / 6 | 2.547 / 6 |
| Largest WCC (undirected): average path / diameter | 2.587 / 7 | 2.587 / 7 |

The full graph is weakly disconnected only because of the 19 isolates. The active graph is weakly connected but not strongly connected.

### Cytoscape reconciliation

- Cytoscape and NetworkX agree **exactly** on in-, out-, and total degree for all **986 active nodes**.
- The apparent average-degree difference is explained by the denominator: 986 active nodes versus 1,005 total nodes.
- Cytoscape's characteristic path length **2.653** and diameter **7** use directed reachable pairs; the largest-SCC values are 2.547 / 6, and the undirected largest-WCC values are 2.587 / 7.
- Cytoscape's mean directed clustering is **0.3522**. NetworkX's mean directed clustering is **0.3727** on the **986 active nodes** (and **0.3657** across all **1,005 nodes**). The small difference comes from the two tools using slightly different directed clustering formulas.

### ML feature export

[`node_network_features.csv`](data/processed/node_network_features.csv) contains **1,005 rows** and **9 columns**:

`node_id, department, in_degree, out_degree, total_degree, wcc_size, scc_size, is_isolated, clustering_coefficient`

The graph-only helper is `compute_degree_features(G)`. For link prediction, call it on `G_train` **before** adding test edges to avoid leakage.

### Figures

![Degree distribution](figures/degree_connectivity/01_degree_distribution.png)

*Figure 1: Linear in-, out-, and total-degree histograms for all 1,005 nodes.*

| <img src="figures/degree_connectivity/02_top_hubs.png" alt="Top 15 hubs by total degree" width="100%"> | <img src="figures/degree_connectivity/03_in_vs_out_degree.png" alt="In-degree vs out-degree scatter" width="100%"> |
|:--:|:--:|
| *Figure 2: Top 15 nodes by total degree, split into in- and out-degree.* | *Figure 3: In-degree vs out-degree scatter with the top hubs labelled.* |

![Component sizes](figures/degree_connectivity/04_component_sizes.png)

*Figure 4: WCC and SCC size distributions.*

![Network components](figures/degree_connectivity/05_network_components.png)

*Figure 5: Giant WCC plus the 19 isolated nodes on an outer ring.*

---

## Person 4 – Centrality Measures (NetworkX)

This section is the reproducible **NetworkX centrality analysis**. It computes the four required measures on the same directed graph as Part 3 (1,005 nodes, 24,929 edges; the 19 isolated nodes score 0) and compares them with Person 2's Cytoscape results. The executed notebook is [`notebooks/04_centrality.ipynb`](notebooks/04_centrality.ipynb) and the helper module is [`src/centrality.py`](src/centrality.py).

### What each measure tells us

| Measure | Definition | Reading in an email network |
|---|---|---|
| **Degree centrality** | `degree / (N-1)` (in, out and total) | Number of direct contacts. High in-degree = many people write to you; high out-degree = you write to many. |
| **Betweenness centrality** | Fraction of shortest directed paths between other pairs that pass through the node | Brokers: people who connect otherwise distant parts of the organisation. |
| **Closeness centrality** (outgoing) | Inverse average shortest-path distance from the node to all nodes it can reach, with the Wasserman-Faust correction | How fast a message sent by this person can spread. Receive-only people score 0. |
| **PageRank** (damping 0.85) | Stationary probability of a random walker following email links | Receiving email from other well-connected people counts more than receiving it from peripheral ones. |

Implementation notes: betweenness is exact (about 3 s, so no sampling was needed). Closeness is computed on the reversed graph, because NetworkX's default measures *incoming* distance. Incoming closeness is kept as `closeness_in` in [`centrality_scores.csv`](data/processed/centrality_scores.csv).

### Top 10 per measure (node, department)

| Rank | Degree | Betweenness | Closeness (out) | PageRank |
|---:|---|---|---|---|
| 1 | 160 (36) | 160 (36) | 160 (36) | 160 (36) |
| 2 | 121 (36) | 86 (36) | 82 (36) | 62 (36) |
| 3 | 107 (36) | 5 (25) | 121 (36) | 86 (36) |
| 4 | 62 (36) | 121 (36) | 107 (36) | 107 (36) |
| 5 | 86 (36) | 62 (36) | 86 (36) | 121 (36) |
| 6 | 82 (36) | 107 (36) | 62 (36) | 5 (25) |
| 7 | 434 (34) | 64 (25) | 249 (14) | 129 (4) |
| 8 | 183 (4) | 82 (36) | 434 (34) | 183 (4) |
| 9 | 5 (25) | 377 (7) | 183 (4) | 64 (25) |
| 10 | 129 (4) | 129 (4) | 5 (25) | 434 (34) |

![Top 10 nodes by centrality measure](figures/centrality/01_top10_by_measure.png)

*Figure 1: Top 10 nodes under each of the four measures (label = node, department).*

### Most influential nodes

Node **160** (department 36) is ranked **#1 on all four measures**. It has 544 total connections (211 in, 333 out), a betweenness of 0.072 (about twice the runner-up), and the highest PageRank and closeness.

Nodes **121, 86, 62 and 107** (all department 36) and **5** (department 25) are in the top 10 of all four measures. Nodes 82, 183, 434 and 129 are in the top 10 of three.

Two nodes stand out for a single measure: **82** is #2 in closeness but only #16 in PageRank (it sends a lot but is not often written to by other hubs), and **377** (department 7) is #9 in betweenness but #56 in closeness, which suggests a bridge between groups rather than a hub.

**Department 36** has only 22 of the 986 active nodes, but supplies 6 of the top 10 nodes in degree, betweenness and closeness, and 5 of the top 10 in PageRank. Its mean betweenness (0.0115) is the highest of any department with at least 5 members, followed by department 25 (0.0098).

![Mean betweenness by department](figures/centrality/05_department_betweenness.png)

*Figure 2: Departments with at least 5 nodes, ranked by mean betweenness.*

### How the measures relate

- Spearman rank correlations between the four measures are all high (0.85 to 0.97). Degree and PageRank agree most (0.97). Closeness and PageRank agree least (0.85).
- The measures agree on the core but differ further down the ranking. Betweenness is the most distinct, because brokerage depends on position, not on how many emails someone sends.
- All four distributions are heavily right-skewed: most nodes score near zero and a handful of hubs score very high. This matches the heavy-tailed degree distribution found in Part 3.

| <img src="figures/centrality/03_correlation_heatmap.png" alt="Spearman correlation heatmap" width="100%"> | <img src="figures/centrality/02_distributions.png" alt="Centrality distributions" width="100%"> |
|:--:|:--:|
| *Figure 3: Spearman rank correlation between the measures.* | *Figure 4: Distributions of the four measures (log y-axis).* |

![Network coloured by centrality](figures/centrality/04_network_by_centrality.png)

*Figure 5: The 986 active nodes sized and coloured by percentile rank of each measure; the top 5 nodes are circled.*

### Conclusion

The network has a clear **core-periphery structure**. A small core of about 10 to 15 people, mostly in department 36, dominates every centrality measure. Importance is concentrated in that core, whichever way it is measured.

The measures are not interchangeable. Degree finds the busiest people. Betweenness finds the connectors between departments (nodes 5, 64 and 377). Closeness finds the best broadcasters (node 82). PageRank finds the people most written to by other important people. Using all four gives a more complete picture than any single one.

### Cytoscape reconciliation

- Closeness without the Wasserman-Faust correction gives node 160 = 0.5807 and the one-edge nodes 846 and 995 = 1.0, which matches Person 2's Cytoscape results.
- NetworkX betweenness for node 160 is 0.0721; Cytoscape reports 0.0749 because it normalises by the 986 active nodes instead of all 1,005 (`0.0721 × 1005×1004 / (986×985) = 0.0749`). The department averages differ for the same reason (department 36: 0.0115 here, 0.0120 in Cytoscape).

---

## Current Progress

### Completed — shared / Person 2 (Cytoscape)

- [x] Dataset selection and download.
- [x] Understanding the dataset structure, node labels, directionality, and edge type.
- [x] Data inspection, cleaning, duplicate check, and self-loop removal (`642` removed).
- [x] Identifying isolated nodes (`19` preserved in `nodes.csv`).
- [x] Directed graph construction and export of Edge List, Adjacency List, and Adjacency Matrix.
- [x] NetworkX and Cytoscape visualizations.
- [x] Cytoscape degree histograms and connectivity screenshots (density, clustering, path length, diameter, reciprocity, connected components).
- [x] Centrality measures in Cytoscape (Indegree, Outdegree, Total Degree, Betweenness Centrality, Closeness Centrality, Stress).

### Completed — Person 3 (reproducible NetworkX analysis)

- [x] Degree table with in-, out-, and total degree for all 1,005 nodes, plus top hubs.
- [x] Average degree for the full graph and the 986-node active subgraph, with denominators stated.
- [x] Degree distribution: linear histograms and per-degree counts/probabilities.
- [x] Special graph properties checklist: directed, unweighted, simple, sparse, regular, complete, bipartite, tree, DAG, planar, density, reciprocity, directed clustering.
- [x] WCC/SCC components, giant-component fractions, and the 19 isolates.
- [x] Connectivity: largest-SCC and undirected-largest-WCC average path length and diameter.
- [x] Five report-ready figures under `figures/degree_connectivity/`.
- [x] Cytoscape vs NetworkX reconciliation table (1,005 vs 986 scopes).
- [x] ML feature export (`node_network_features.csv`) with degree, component, and directed clustering features.
- [x] Reusable `src/degree_connectivity.py` helper with a link-prediction leakage warning.

### Completed — Person 4 (NetworkX centrality)

- [x] Degree centrality (in, out and total) for all 1,005 nodes.
- [x] Betweenness centrality (exact, directed).
- [x] Closeness centrality (outgoing, with incoming kept for comparison).
- [x] PageRank (damping 0.85).
- [x] Top-10 tables per measure, a side-by-side comparison, and a mean-rank table of the most influential nodes.
- [x] Five figures under `figures/centrality/` and a Cytoscape reconciliation.
- [x] Reusable `src/centrality.py` helper.

### Remaining Work

- [x] Community detection and modularity analysis (e.g., Louvain / Leiden vs. the 42 ground-truth departments).
- [x] Part B Machine Learning task selection and implementation — link prediction, three models, frozen split (see [Person 8](#person-8--task-8-ml-models--training-link-prediction)).
- [x] Part B evaluation: ROC curves, confusion matrices, grouped feature importance, and model stability (Person 9).
- [ ] Results analysis and final PDF report (`Project Report + Email-Eu-core`).

---

## Technologies

- Python (Pandas, NumPy, NetworkX, Matplotlib, Seaborn, Scikit-learn)
- Jupyter Notebook
- Cytoscape Web (Analyzer & Visualization)


### Completed — Person 6 
## SNA Results Integration & Validation

`notebooks/sna_integration_v2.py` collects the SNA metrics, validates them, summarizes the network structure, and exports node features for the ML part.

### How to run
From a notebook cell (inside `notebooks/`):
```python
%run sna_integration_v2.py
```
Or from a terminal:
```
python sna_integration_v2.py data/processed/edges.csv --directed --nodes_csv data/processed/nodes.csv
```
Inside Jupyter the script finds `edges.csv` and `nodes.csv` automatically.
Requires: `networkx`, `pandas`, `numpy`, `scipy`.

### What it does
1. **Metrics:** degree, betweenness, closeness, PageRank, clustering coefficient, Louvain community ID for every node.
2. **Validation (12 checks):** handshake lemma, average degree, density, component sizes, adjacency-matrix symmetry and row sums, triangle count, degree centrality, PageRank sums to 1, centralities in [0, 1], communities partition all nodes, modularity range.
3. **Structure analysis:** components, diameter, average path length, clustering, assortativity, hubs, communities.
4. **ML handoff:** exports `node_features.csv`.

### Outputs
| File | Purpose |
|---|---|
| `node_features.csv` | One row per node: network features + `department`. Used by the ML part. |
| `validation_report.txt` | Log of all checks (PASS/FAIL) and metrics. |
| `sna_summary.md` | Summary of the SNA findings. |

### Key findings
- 1005 nodes, 24,929 directed edges, average degree 31.97, density 0.032.
- 986 nodes (98.1%) in one connected component; 19 isolated nodes.
- Diameter 7, average path length 2.59, average clustering 0.399 (small-world behavior).
- Louvain: 27 communities, modularity 0.416.
- Node 160 is the most central (highest degree, betweenness and PageRank).

### Note for the ML part (avoid data leakage)
`node_features.csv` is computed on the **full** graph. For link prediction, remove the test edges first and recompute all network features (including pair features: common neighbors, Jaccard, Adamic-Adar, preferential attachment) on the training graph only.

### Person 7 — B1 / B2: ML Problem & Feature Engineering

#### B1. The problem

| | |
|---|---|
| **Task** | link prediction |
| **Input** | a pair of employees `(u, v)` |
| **Output** | `1` if at least one email exists between them in either direction, `0` otherwise |

The raw file is directed (24,929 rows). Collapsing it to *"a link exists if either direction was used"* gives **16,064 undirected pairs** — the same graph the SNA section analyses, so Part A and Part B describe one network.

**Why this task and not node classification.** The dataset has no node attributes — no age, salary or job title — so a node-level feature set is limited. Measured on the earlier formulation: only **26.8%** of a person's ten closest structural neighbours share their department, and eight different learners all scored **40–48%** accuracy. Link prediction asks about a *pair*, which is exactly what a network describes, and B2 supplies the four classic pair features for it.

#### B2. The two feature sets

**Before SNA** — `same_department`, the "group" attribute B2 allows as a non-network feature. It comes from the organisation, not from the graph.

**After SNA** — the same attribute plus six structural pair features.

| Feature | Kind | Before | After | What it measures | Why it should predict a link |
|---|---|:---:|:---:|---|---|
| `same_department` | non-network (group) | True | True | do the two people belong to the same department | colleagues email each other more than strangers do |
| `common_neighbours` | network, pair | — | True | how many people both of them email | a shared contact means the same social circle |
| `jaccard` | network, pair | — | True | shared neighbours ÷ all neighbours | the same signal, size-normalised, so a hub does not look close to everyone |
| `adamic_adar` | network, pair | — | True | shared neighbours weighted by rarity | sharing a *rare* contact is stronger evidence than sharing a hub |
| `preferential_attachment` | network, pair | — | True | degree(u) × degree(v) | well-connected people accumulate links |
| `degree_sum` | network, pair | — | True | combined activity of the two | activity raises the chance of at least one email |
| `degree_diff` | network, pair | — | True | how unequal their activity is | peer-to-peer looks different from hub-to-periphery |

**1 feature before SNA, 7 after** — B2's *"the same features plus network features"*, not a separate set. The table is exported to `data/processed/feature_comparison.csv`; the notebook is `notebooks/07_ml_problem.ipynb`.

#### Leakage rule and hand-off

This section **defines** the features; it does not compute them. The six network features must be produced **after the test edges are removed** (B4), or they encode the answer they are meant to predict. That computation lives in `src/link_prediction.py`, where the feature graph is asserted to contain zero hold-out edges.

`data/processed/node_features.csv` remains a valid Part A artefact and supplies the degree statistics, but it is a **node-level** table computed on the full graph and is therefore not the model input for a pair-level task.

---

## Person 8 — Task 8: ML Models & Training (Link Prediction)

Deliverables: `src/link_prediction.py`, `notebooks/08_ml_models.ipynb`, `data/processed/lp_split.csv`, `data/processed/ml_results/`, `figures/ml/`.

### How to run

```bash
python -m src.link_prediction
```

or open `notebooks/08_ml_models.ipynb` — it is executed, with outputs embedded.

### Scope (B1–B4)

- **B1** — link prediction on a pair of employees; input `(u, v)`, output edge / no edge.
- **B2** — Before SNA: `same_department`. After SNA: the same plus six structural pair features (Person 7's table).
- **B3** — three models kept, six rejected after measurement (below).
- **B4** — one frozen split for both feature sets; the 1,607 held-out links are deleted *before* any feature is computed, and the code asserts that none survives into the training graph.

### Models and why

| Model | Why it is kept | What it would prove if it won |
|---|---|---|
| Logistic Regression | small feature set, near-linear boundary, one readable coefficient per feature | structure predicts links additively |
| Random Forest | thresholds and interactions, ignores scaling, tolerates heavy-tailed degrees | structure predicts links through combinations |
| K-Nearest Neighbours | assumption-free: "matching structural profiles are linked" | the signal is local similarity |

Rejected on a validation slice of the **training** pairs (never the test set): MLP 0.959, Naive Bayes 0.957, HistGradientBoosting 0.952, soft-vote ensemble 0.947, Extra Trees 0.939, SVM-RBF 0.936. The top three overall — MLP, Naive Bayes and Logistic Regression — sit within 0.002 of each other, inside the ±0.005 split noise, so the extra accuracy is not measurable and the two rejected ones lose on interpretability and on the false independence assumption.

### Results (seed 42; 1,607 held-out links vs 1,607 non-links)

| Model | Before SNA | After SNA | Change |
|---|---|---|---|
| Logistic Regression | 0.652 | **0.957** | +0.306 |
| Random Forest | 0.652 | 0.951 | +0.299 |
| K-Nearest Neighbours | 0.500 \* | 0.941 | +0.441 |

\* KNN is degenerate on the Before set: a single binary feature puts every neighbour at distance 0, so the vote collapses to a constant. It stays in the table so that B4's "same model" rule remains visible; the informative Before result is 0.652.

At the 0.5 threshold, Logistic Regression with network features reaches precision 0.898, recall 0.881, F1 0.889 and accuracy 0.890 on the balanced test set. Repeating the whole protocol on five edge splits gives 0.955 ± 0.005, so the ranking is not a lucky draw.

**Read AUC, not accuracy.** The test pairs are balanced 50/50; the real network is 3.2% dense, so balanced accuracy flatters any model. Average precision is reported alongside for the same reason.

### Outputs

| File | Purpose |
|---|---|
| `data/processed/lp_split.csv` | every pair used: source, target, split, label |
| `ml_results/model_comparison.csv` | AUC, AP, accuracy, precision, recall, F1 per model × feature set |
| `ml_results/before_after.csv` | the B4 improvement table |
| `ml_results/model_selection.csv` | all nine candidates on the validation slice (B3 evidence) |
| `ml_results/stability.csv` | five edge splits, mean ± sd |
| `ml_results/test_predictions.csv` | probability per test pair — for Person 9's ROC and confusion matrix |
| `ml_results/feature_importance.csv`, `ml_results/feature_importance_grouped.csv` | B6 data |
| `figures/ml/01_model_selection.png`, `figures/ml/02_before_vs_after.png` | results figures |

## Person 9 — Task 9: ML Evaluation & Results

This task evaluates the three link prediction models and compares their performance before and after adding network features.

### Evaluation

The evaluation includes:

- Model performance comparison using ROC-AUC, accuracy, precision, recall, and F1-score.
- Confusion matrices using a classification threshold of 0.5.
- ROC curves for Before SNA and After SNA.
- Grouped feature importance.
- Model stability across five runs.

### Results

| Model | Before SNA (ROC-AUC) | After SNA (ROC-AUC) |
|---|---:|---:|
| Logistic Regression | 0.652 | **0.957** |
| Random Forest | 0.652 | 0.951 |
| K-Nearest Neighbours | 0.500* | 0.941 |

\* KNN's Before-SNA result is degenerate because it uses only one binary feature, making all observations equally distant.

### Key Findings

- Logistic Regression achieved the best performance after adding network features, with a ROC-AUC of 0.957.
- Shared-neighbour features had the highest grouped importance, followed by department and degree-based features.
- Logistic Regression maintained a mean ROC-AUC of 0.955 ± 0.005 across five runs.
- Network-based features significantly improved link prediction performance.

### Outputs

| File / Folder | Description |
|---|---|
| `notebooks/09_ml_evaluation.ipynb` | Task 9 evaluation notebook |
| `figures/ml/task9/` | Confusion matrices, ROC curves, and grouped feature importance |

### Conclusion

Adding network-based features significantly improved link prediction performance. Logistic Regression achieved the best overall results, while shared-neighbour features provided the strongest contribution.
