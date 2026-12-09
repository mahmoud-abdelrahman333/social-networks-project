

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from sklearn.base import clone

from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
f
from sklearn.neighbors import KNeighborsClassifier

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
RESULTS = PROCESSED / "ml_results"
FIGURES = ROOT / "figures" / "ml"

SEED = 42
#: Share of edges hidden to build the test set.
TEST_FRACTION = 0.10

BEFORE = ["same_department"]

NETWORK_FEATURES = [
    "common_neighbours",
    "jaccard",
    "adamic_adar",
    "pref_attachment",
    "degree_sum",
    "degree_diff",
]

AFTER = BEFORE + NETWORK_FEATURES

#: Seeds used to check that the ranking is not an artefact of one split.
STABILITY_SEEDS = [42, 7, 13, 21, 2024]


# --------------------------------------------------------------------------- #
# Data and graph
# --------------------------------------------------------------------------- #
def load_graph() -> tuple[pd.DataFrame, pd.DataFrame, nx.Graph, dict[int, int]]:

    nodes = pd.read_csv(PROCESSED / "nodes.csv")
    edges = pd.read_csv(PROCESSED / "edges.csv")

    pairs = {
        (int(a), int(b)) if a < b else (int(b), int(a))
        for a, b in edges[["source", "target"]].itertuples(index=False)
    }
    graph = nx.Graph()
    graph.add_nodes_from(sorted(nodes["node_id"]))
    graph.add_edges_from(pairs)

    department = dict(zip(nodes["node_id"], nodes["department"]))
    return nodes, edges, graph, department


def split_edges(graph, department, seed=SEED, test_fraction=TEST_FRACTION):
    
    edges = sorted(tuple(sorted(e)) for e in graph.edges())
    strata = [int(department[u] == department[v]) for u, v in edges]
    train_edges, test_edges = train_test_split(
        edges,
        test_size=test_fraction,
        random_state=seed,
        stratify=strata,
    )
    return [tuple(e) for e in train_edges], [tuple(e) for e in test_edges]


def sample_negatives(graph, n, seed=SEED):
    
    rng = np.random.default_rng(seed)
    nodes = np.array(sorted(graph.nodes()))
    existing = {tuple(sorted(e)) for e in graph.edges()}

    negatives: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    while len(negatives) < n:
        u, v = rng.choice(nodes, size=2, replace=False)
        pair = (int(min(u, v)), int(max(u, v)))
        if pair in existing or pair in seen:
            continue
        seen.add(pair)
        negatives.append(pair)
    return negatives


# --------------------------------------------------------------------------- #
# Pair features (computed on G_train only)
# --------------------------------------------------------------------------- #
def pair_features(graph, pairs):

    neighbours = {node: set(graph[node]) for node in graph.nodes()}
    degree = dict(graph.degree())

    rows = []
    for u, v in pairs:
        nu, nv = neighbours[u], neighbours[v]
        shared = nu & nv
        union = nu | nv
        du, dv = degree[u], degree[v]
        rows.append(
            (
                len(shared),
                len(shared) / len(union) if union else 0.0,
                sum(1.0 / np.log(max(degree[w], 2)) for w in shared),
                du * dv,
                du + dv,
                abs(du - dv),
            )
        )

    return pd.DataFrame(rows, columns=NETWORK_FEATURES)


def build_design(pairs, graph, department):
  
    frame = pair_features(graph, pairs)
    frame.insert(0, "same_department", [int(department[u] == department[v]) for u, v in pairs])
    return frame[AFTER]


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
def _scaled(estimator):
"
    return Pipeline(
        [
            ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("scale", StandardScaler()),
            ("model", estimator),
        ]
    )


def build_models():

    return {
        "Logistic Regression": _scaled(
            LogisticRegression(max_iter=5000, random_state=SEED)
        ),
        "Random Forest": RandomForestClassifier(n_estimators=600, random_state=SEED),
        "K-Nearest Neighbours": _scaled(
            KNeighborsClassifier(n_neighbors=10, weights="distance")
        ),
    }


# --------------------------------------------------------------------------- #
# Pipeline steps
# --------------------------------------------------------------------------- #
def prepare_split(graph=None, department=None, seed=SEED):
    """Split, drop the test edges, then compute every feature on ``G_train``."""
    if graph is None or department is None:
        _, _, graph, department = load_graph()

    train_edges, test_edges = split_edges(graph, department, seed=seed)

    graph_train = graph.copy()
    graph_train.remove_edges_from(test_edges)


    leaked = [edge for edge in test_edges if graph_train.has_edge(*edge)]
    assert not leaked, f"{len(leaked)} test edges survived into G_train"

    train_negatives = sample_negatives(graph, len(train_edges), seed=seed + 1)
    test_negatives = sample_negatives(graph, len(test_edges), seed=seed + 2)

    train_pairs = train_edges + train_negatives
    test_pairs = test_edges + test_negatives
    y_train = np.r_[np.ones(len(train_edges)), np.zeros(len(train_negatives))].astype(int)
    y_test = np.r_[np.ones(len(test_edges)), np.zeros(len(test_negatives))].astype(int)

    shared = sum(department[u] == department[v] for u, v in test_edges)
    stats = {
        "nodes": graph.number_of_nodes(),
        "undirected_edges": graph.number_of_edges(),
        "train_edges": len(train_edges),
        "test_edges": len(test_edges),
        "within_department_test_edges": shared / len(test_edges),
        "same_department_negatives": sum(
            department[u] == department[v] for u, v in test_negatives
        ) / len(test_negatives),
    }

    return {
        "graph": graph,
        "graph_train": graph_train,
        "department": department,
        "train_edges": train_edges,
        "test_edges": test_edges,
        "train_pairs": train_pairs,
        "test_pairs": test_pairs,
        "X_train": build_design(train_pairs, graph_train, department),
        "X_test": build_design(test_pairs, graph_train, department),
        "y_train": y_train,
        "y_test": y_test,
        "seed": seed,
        "stats": stats,
    }


def train_and_score(pkg, models=None, verbose=True):
    """Fit the same model on both feature sets, on identical rows."""
    models = models or build_models()
    rows, predictions = [], []

    for name, estimator in models.items():
        for feature_set, columns in (("Before SNA", BEFORE), ("After SNA", AFTER)):
            model = clone(estimator)
            model.fit(pkg["X_train"][columns], pkg["y_train"])
            probability = model.predict_proba(pkg["X_test"][columns])[:, 1]
            scores = evaluate(pkg["y_test"], probability)
            rows.append({"model": name, "feature_set": feature_set,
                         "n_features": len(columns), **scores})
            predictions.append(
                pd.DataFrame(
                    {
                        "model": name,
                        "feature_set": feature_set,
                        "source": [u for u, _ in pkg["test_pairs"]],
                        "target": [v for _, v in pkg["test_pairs"]],
                        "label": pkg["y_test"],
                        "probability": probability,
                    }
                )
            )
            if verbose:
                print(
                    f"{name:24s} {feature_set:10s} "
                    f"AUC={scores['roc_auc']:.3f}  AP={scores['average_precision']:.3f}  "
                    f"acc={scores['accuracy']:.3f}"
                )

    comparison = pd.DataFrame(rows)
    comparison["note"] = ""
    degenerate = (
        (comparison["feature_set"] == "Before SNA")
        & (comparison["model"] == "K-Nearest Neighbours")
    )
    comparison.loc[degenerate, "note"] = (
        "degenerate: a single binary feature puts every neighbour at distance 0, "
        "so the vote collapses to a constant"
    )
    before_after = (
        comparison.pivot(index="model", columns="feature_set", values="roc_auc")
        [["Before SNA", "After SNA"]]
        .reset_index()
    )
    before_after.columns = ["model", "before_auc", "after_auc"]
    before_after["delta_auc"] = before_after["after_auc"] - before_after["before_auc"]

    return comparison, before_after, pd.concat(predictions, ignore_index=True)


def select_models(pkg, sample=6000, verbose=True):
  
    rng = np.random.default_rng(SEED)
    positive = np.flatnonzero(pkg["y_train"] == 1)
    negative = np.flatnonzero(pkg["y_train"] == 0)
    chosen = np.r_[
        rng.choice(positive, min(sample, len(positive)), replace=False),
        rng.choice(negative, min(sample, len(negative)), replace=False),
    ]
    rng.shuffle(chosen)

    X = pkg["X_train"].iloc[chosen][AFTER]
    y = pkg["y_train"][chosen]
    X_fit, X_val, y_fit, y_val = train_test_split(
        X, y, test_size=0.25, random_state=SEED, stratify=y
    )

    rows = []
    for name, estimator in candidate_models().items():
        model = clone(estimator)
        model.fit(X_fit, y_fit)
        scores = evaluate(y_val, model.predict_proba(X_val)[:, 1])
        rows.append({"model": name, **scores})
        if verbose:
            print(f"{name:24s} AUC={scores['roc_auc']:.3f}  AP={scores['average_precision']:.3f}")

    return pd.DataFrame(rows).sort_values("roc_auc", ascending=False).reset_index(drop=True)


def stability_check(graph, department, seeds=STABILITY_SEEDS, verbose=True):
    """Repeat the whole protocol with different edge splits."""
    rows = []
    for seed in seeds:
        pkg = prepare_split(graph, department, seed=seed)
        comparison, _, _ = train_and_score(pkg, verbose=False)
        for _, row in comparison.iterrows():
            rows.append({"seed": seed, "model": row["model"],
                         "feature_set": row["feature_set"], "roc_auc": row["roc_auc"]})
        if verbose:
            print(f"  seed {seed:>4}: done")

    frame = pd.DataFrame(rows)
    return (
        frame.groupby(["model", "feature_set"])["roc_auc"]
        .agg(["mean", "std", "min", "max"])
        .reset_index()
        .rename(columns={"mean": "mean_auc", "std": "sd_auc"})
    )


def grouped_importance(pkg, repeats=10):

    model = RandomForestClassifier(n_estimators=600, random_state=SEED)
    model.fit(pkg["X_train"][AFTER].to_numpy(), pkg["y_train"])

    X = pkg["X_test"][AFTER].to_numpy()
    y = pkg["y_test"]
    baseline = roc_auc_score(y, model.predict_proba(X)[:, 1])
    rng = np.random.default_rng(SEED)

    groups = {
        "shared neighbours (CN + Jaccard + AA)": [1, 2, 3],
        "degree (PA + sum + diff)": [4, 5, 6],
        "same department": [0],
    }

    rows = []
    for label, columns in groups.items():
        drops = []
        for _ in range(repeats):
            shuffled = X.copy()
            order = rng.permutation(len(shuffled))
            shuffled[:, columns] = shuffled[order][:, columns]
            drops.append(baseline - roc_auc_score(y, model.predict_proba(shuffled)[:, 1]))
        rows.append(
            {
                "feature_group": label,
                "importance_mean": float(np.mean(drops)),
                "importance_sd": float(np.std(drops)),
            }
        )

    return pd.DataFrame(rows).sort_values("importance_mean", ascending=False).reset_index(drop=True)


def permutation_scores(pkg, repeats=10):
    """Per-feature permutation importance -- saved for Person 9's B6 analysis."""
    model = RandomForestClassifier(n_estimators=600, random_state=SEED)
    model.fit(pkg["X_train"][AFTER], pkg["y_train"])

    result = permutation_importance(
        model,
        pkg["X_test"][AFTER],
        pkg["y_test"],
        scoring="roc_auc",
        n_repeats=repeats,
        random_state=SEED,
    )
    return (
        pd.DataFrame(
            {
                "feature": AFTER,
                "importance_mean": result.importances_mean,
                "importance_sd": result.importances_std,
            }
        )
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )


# --------------------------------------------------------------------------- #
# Outputs
# --------------------------------------------------------------------------- #
def save_artifacts(pkg, comparison, before_after, predictions, selection,
                   stability, importance, importance_grouped):
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)

    split = pd.DataFrame(
        {
            "source": [u for u, _ in pkg["train_pairs"] + pkg["test_pairs"]],
            "target": [v for _, v in pkg["train_pairs"] + pkg["test_pairs"]],
            "split": ["train"] * len(pkg["train_pairs"]) + ["test"] * len(pkg["test_pairs"]),
            "label": np.r_[pkg["y_train"], pkg["y_test"]].astype(int),
        }
    )
    split.to_csv(PROCESSED / "lp_split.csv", index=False)

    comparison.to_csv(RESULTS / "model_comparison.csv", index=False)
    before_after.to_csv(RESULTS / "before_after.csv", index=False)
    selection.to_csv(RESULTS / "model_selection.csv", index=False)
    stability.to_csv(RESULTS / "stability.csv", index=False)
    importance.to_csv(RESULTS / "feature_importance.csv", index=False)
    importance_grouped.to_csv(RESULTS / "feature_importance_grouped.csv", index=False)
    predictions.to_csv(RESULTS / "test_predictions.csv", index=False)

    _plot_selection(selection)
    _plot_before_after(before_after)


def _plot_selection(selection):
    order = selection.sort_values("roc_auc")
    colors = ["#9aa5b1" if name not in build_models() else "#2f6f9f" for name in order["model"]]

    figure, axis = plt.subplots(figsize=(8, 4.6))
    axis.barh(order["model"], order["roc_auc"], color=colors)
    for y, value in enumerate(order["roc_auc"]):
        axis.text(value + 0.004, y, f"{value:.3f}", va="center", fontsize=9)
    axis.set_xlim(0, 1.02)
    axis.set_xlabel("ROC-AUC on the validation slice")
    axis.set_title("B3 - candidate models (blue = kept in the report)")
    axis.grid(axis="x", alpha=0.3)
    figure.tight_layout()
    figure.savefig(FIGURES / "01_model_selection.png", dpi=300)
    plt.close(figure)


def _plot_before_after(before_after):
    x = np.arange(len(before_after))
    width = 0.36

    figure, axis = plt.subplots(figsize=(7.2, 4.4))
    axis.bar(x - width / 2, before_after["before_auc"], width,
             label="Before SNA (same department)", color="#b8c4ce")
    axis.bar(x + width / 2, before_after["after_auc"], width,
             label="After SNA (+ 6 pair features)", color="#2f6f9f")
    for i, row in before_after.iterrows():
        axis.text(i - width / 2, row["before_auc"] + 0.01, f"{row['before_auc']:.2f}",
                  ha="center", fontsize=9)
        axis.text(i + width / 2, row["after_auc"] + 0.01, f"{row['after_auc']:.2f}",
                  ha="center", fontsize=9)
    axis.set_xticks(x)
    axis.set_xticklabels(before_after["model"])
    axis.set_ylim(0, 1.05)
    axis.set_ylabel("ROC-AUC")
    axis.set_title("B4 - same split, same model, two feature sets")
    axis.legend(frameon=False, loc="lower right")
    axis.grid(axis="y", alpha=0.3)
    figure.tight_layout()
    figure.savefig(FIGURES / "02_before_vs_after.png", dpi=300)
    plt.close(figure)


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def main():
    nodes, edges, graph, department = load_graph()
    print(f"nodes={graph.number_of_nodes()}  directed rows={len(edges)}  "
          f"undirected edges={graph.number_of_edges()}")

    pkg = prepare_split(graph, department)
    print(f"test edges={len(pkg['test_edges'])}  "
          f"within-department={pkg['stats']['within_department_test_edges']:.1%}")

    print("\nB3 - model selection (validation slice of the training pairs)")
    selection = select_models(pkg)

    print("\nB4 - fit and score on the real test set")
    comparison, before_after, predictions = train_and_score(pkg)

    print("\nStability over 5 edge splits")
    stability = stability_check(graph, department)

    importance = permutation_scores(pkg)
    importance_grouped = grouped_importance(pkg)

    save_artifacts(pkg, comparison, before_after, predictions, selection,
                   stability, importance, importance_grouped)

    print("\nBest model:", comparison.sort_values("roc_auc", ascending=False)
          .iloc[0][["model", "feature_set"]].to_dict())
    print(f"artifacts written to {RESULTS.relative_to(ROOT)} and {FIGURES.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
