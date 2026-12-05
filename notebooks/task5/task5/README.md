
# Task 5: Community Detection and Modularity

## 1. Project Overview

This task focuses on identifying communities
in the Email-Eu-core social network dataset.

The main objective is to discover groups of
nodes that are more densely connected to
each other than to the rest of the network.

The Louvain community detection algorithm
is used to identify these groups.

## 2. Dataset Description

Dataset: Email-Eu-core Network

Source: Stanford SNAP

- Nodes represent people in an organization.
- Edges represent email communication.
- The original network is directed.
- The network is unweighted.

The original dataset contains:
- 1005 nodes
- 24929 directed edges

## 3. Libraries Used

- NetworkX: Graph construction and community detection.
- Pandas: Dataset processing and result tables.
- Matplotlib: Community visualization.
- Pathlib: File and directory management.

## 4. Graph Preparation

The original graph is directed.

For Louvain community detection, an
undirected version of the graph is created.

This allows connections in either direction
to contribute to community structure.

The original directed graph is preserved.

## 5. Community Detection Algorithm

The Louvain algorithm is used to identify
communities in the undirected network.

The algorithm optimizes modularity by
moving nodes between communities and
aggregating communities into larger groups.

The random seed is fixed to 42 to support
reproducibility.

## 6. Modularity

Modularity measures how strongly a network
is divided into communities compared with
a randomized network reference.

A higher modularity value generally indicates
a clearer community structure.

The modularity score is calculated using
NetworkX.

## 7. Community Analysis

The analysis includes:

- Number of detected communities.
- Number of nodes in each community.
- Percentage of nodes in each community.
- Department distribution across communities.
- Most represented department in each community.

## 8. Visualization

A network visualization is generated using
different colors for different communities.

The visualization is saved in:

results/figures/communities_visualization.png

## 9. Output Files

- communities.csv:
  Node-to-community assignments.

- community_summary.csv:
  Number and percentage of nodes per community.

- community_department_distribution.csv:
  Department distribution across communities.

- figures/communities_visualization.png:
  Community network visualization.

## 10. How to Run

Install the required libraries:

pip install -r requirements.txt

Run the analysis script:

python task5/community_detection.py

## 11. Conclusion

The Louvain algorithm provides a way to
identify groups within the Email-Eu-core
network based on its connection structure.

The detected communities and modularity
score help describe the organization of
the network.

Department comparisons provide additional
context for interpreting the detected groups.
