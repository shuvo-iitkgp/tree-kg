# scripts/edge_pred_analysis.py
from __future__ import annotations

import argparse
import csv
import os
import pickle
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple

import matplotlib.pyplot as plt
import networkx as nx


SUBSEC_RE = re.compile(r"::subsec::([^:]+(?:\.[^:]+)*)::ent::")
BOOK_RE = re.compile(r"^([A-Za-z0-9_]+)::subsec::")


def load_pickle_graph(pkl_path: str) -> nx.MultiDiGraph:
    with open(pkl_path, "rb") as f:
        g = pickle.load(f)
    if not isinstance(g, nx.MultiDiGraph):
        raise TypeError(f"Expected networkx.MultiDiGraph in {pkl_path}, got {type(g)}")
    return g


def node_subsec_id(node_id: str) -> Optional[str]:
    m = SUBSEC_RE.search(str(node_id))
    return m.group(1) if m else None


def node_book_prefix(node_id: str) -> Optional[str]:
    m = BOOK_RE.search(str(node_id))
    return m.group(1) if m else None


def node_label(g: nx.MultiDiGraph, n: str) -> str:
    d = g.nodes[n]
    # try common fields, else fall back to id
    for k in ("name", "title", "label", "text"):
        v = d.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return str(n)


def is_predicted_edge(data: Dict[str, Any]) -> bool:
    return "pred_stage" in data or "pred_score" in data or "pred_model" in data


@dataclass
class PredEdgeRow:
    u: str
    v: str
    stage: str
    relation: str
    score: float
    strength: Optional[int]
    kind: str
    edge_type: str
    u_subsec: Optional[str]
    v_subsec: Optional[str]
    u_book: Optional[str]
    v_book: Optional[str]


def iter_pred_edges(g: nx.MultiDiGraph) -> Iterable[PredEdgeRow]:
    for u, v, k, d in g.edges(keys=True, data=True):
        if not is_predicted_edge(d):
            continue
        stage = str(d.get("pred_stage", "unknown"))
        rel = str(d.get("relation_label", "") or "")
        score = float(d.get("pred_score", float("nan")))
        strength = d.get("llm_strength", None)
        try:
            strength = int(strength) if strength is not None else None
        except Exception:
            strength = None

        yield PredEdgeRow(
            u=str(u),
            v=str(v),
            stage=stage,
            relation=rel,
            score=score,
            strength=strength,
            kind=str(d.get("kind", "")),
            edge_type=str(d.get("edge_type", "")),
            u_subsec=node_subsec_id(str(u)),
            v_subsec=node_subsec_id(str(v)),
            u_book=node_book_prefix(str(u)),
            v_book=node_book_prefix(str(v)),
        )


def ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)


def save_csv(path: str, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    ensure_dir(os.path.dirname(path))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def plot_bar(counter: Counter, title: str, out_path: str, top_k: int = 20) -> None:
    items = counter.most_common(top_k)
    labels = [k if k else "(empty)" for k, _ in items]
    values = [v for _, v in items]

    plt.figure(figsize=(12, 6))
    plt.bar(range(len(values)), values)
    plt.xticks(range(len(values)), labels, rotation=45, ha="right")
    plt.title(title)
    plt.tight_layout()
    ensure_dir(os.path.dirname(out_path))
    plt.savefig(out_path, dpi=220)
    plt.close()


def plot_hist(scores: List[float], title: str, out_path: str, bins: int = 40) -> None:
    scores = [s for s in scores if s == s]  # drop NaNs
    plt.figure(figsize=(10, 5))
    plt.hist(scores, bins=bins)
    plt.title(title)
    plt.tight_layout()
    ensure_dir(os.path.dirname(out_path))
    plt.savefig(out_path, dpi=220)
    plt.close()


def basic_graph_stats(g: nx.MultiDiGraph) -> Dict[str, Any]:
    kinds = Counter(g.nodes[n].get("kind") for n in g.nodes)
    edge_kinds = Counter(d.get("kind") for _, _, _, d in g.edges(keys=True, data=True))
    edge_types = Counter(d.get("edge_type") for _, _, _, d in g.edges(keys=True, data=True))
    return {
        "num_nodes": g.number_of_nodes(),
        "num_edges": g.number_of_edges(),
        "node_kind_counts": dict(kinds),
        "edge_kind_counts": dict(edge_kinds),
        "edge_type_counts": dict(edge_types),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--final_pkl", required=True, help="edge_pred_final.pkl")
    ap.add_argument(
        "--baseline_pkl",
        default=None,
        help="(optional) graph BEFORE edge prediction, to compute deltas",
    )
    ap.add_argument("--out_dir", default="results/edge_prediction/analysis")
    ap.add_argument("--top_k", type=int, default=30)
    args = ap.parse_args()

    g_final = load_pickle_graph(args.final_pkl)
    ensure_dir(args.out_dir)

    # Optional baseline for delta analysis
    g_base = load_pickle_graph(args.baseline_pkl) if args.baseline_pkl else None

    # Extract predicted edges
    pred_rows = list(iter_pred_edges(g_final))
    print(f"[ANALYSIS] Predicted edges found in final graph: {len(pred_rows)}")

    # Stage counts
    stage_counts = Counter(r.stage for r in pred_rows)
    print("[ANALYSIS] edges added by stage:", dict(stage_counts))

    # Relation label distribution overall + per stage
    rel_all = Counter(r.relation for r in pred_rows)
    rel_by_stage: Dict[str, Counter] = defaultdict(Counter)
    for r in pred_rows:
        rel_by_stage[r.stage][r.relation] += 1

    # Within-subsection vs cross-subsection + cross-book
    within = Counter()
    cross = Counter()
    cross_book = Counter()
    for r in pred_rows:
        if r.u_subsec is not None and r.v_subsec is not None and r.u_subsec == r.v_subsec:
            within[r.stage] += 1
        else:
            cross[r.stage] += 1
        if r.u_book is not None and r.v_book is not None and r.u_book != r.v_book:
            cross_book[r.stage] += 1

    # Scores per stage
    scores_by_stage: Dict[str, List[float]] = defaultdict(list)
    for r in pred_rows:
        scores_by_stage[r.stage].append(r.score)

    # Save raw predicted edges table
    pred_table = []
    for r in pred_rows:
        pred_table.append(
            {
                "u": r.u,
                "v": r.v,
                "stage": r.stage,
                "relation_label": r.relation,
                "pred_score": r.score,
                "llm_strength": r.strength,
                "kind": r.kind,
                "edge_type": r.edge_type,
                "u_subsec": r.u_subsec,
                "v_subsec": r.v_subsec,
                "u_book": r.u_book,
                "v_book": r.v_book,
                "u_label": node_label(g_final, r.u),
                "v_label": node_label(g_final, r.v),
            }
        )
    save_csv(os.path.join(args.out_dir, "predicted_edges.csv"), pred_table)

    # Top edges by score for PPT tables
    pred_table_sorted = sorted(pred_table, key=lambda x: (x["pred_score"] if x["pred_score"] == x["pred_score"] else -1e9), reverse=True)
    save_csv(os.path.join(args.out_dir, "top_edges_by_score.csv"), pred_table_sorted[: args.top_k])

    # Plots
    plot_bar(rel_all, "Predicted edges: relation_label distribution (top)", os.path.join(args.out_dir, "relation_label_top.png"), top_k=args.top_k)

    for st, cnt in rel_by_stage.items():
        safe_st = st.replace("/", "_")
        plot_bar(cnt, f"Stage {st}: relation_label distribution (top)", os.path.join(args.out_dir, f"relation_label_stage_{safe_st}.png"), top_k=args.top_k)

    for st, sc in scores_by_stage.items():
        safe_st = st.replace("/", "_")
        plot_hist(sc, f"Stage {st}: pred_score histogram", os.path.join(args.out_dir, f"pred_score_hist_stage_{safe_st}.png"))

    # Simple bar for within vs cross subsection
    stages = sorted(stage_counts.keys())
    within_vals = [within[s] for s in stages]
    cross_vals = [cross[s] for s in stages]

    plt.figure(figsize=(8, 5))
    x = list(range(len(stages)))
    plt.bar(x, within_vals, label="within subsection")
    plt.bar(x, cross_vals, bottom=within_vals, label="cross subsection")
    plt.xticks(x, stages)
    plt.title("Predicted edges: within vs cross subsection")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "within_vs_cross_subsection.png"), dpi=220)
    plt.close()

    # Cross-book counts
    plt.figure(figsize=(8, 5))
    cb_vals = [cross_book[s] for s in stages]
    plt.bar(x, cb_vals)
    plt.xticks(x, stages)
    plt.title("Predicted edges: cross-book (FCA↔PML etc.)")
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "cross_book_by_stage.png"), dpi=220)
    plt.close()

    # Baseline vs final deltas (only if baseline provided)
    if g_base is not None:
        base_stats = basic_graph_stats(g_base)
        final_stats = basic_graph_stats(g_final)

        delta = {
            "baseline_num_nodes": base_stats["num_nodes"],
            "final_num_nodes": final_stats["num_nodes"],
            "delta_num_nodes": final_stats["num_nodes"] - base_stats["num_nodes"],
            "baseline_num_edges": base_stats["num_edges"],
            "final_num_edges": final_stats["num_edges"],
            "delta_num_edges": final_stats["num_edges"] - base_stats["num_edges"],
        }

        with open(os.path.join(args.out_dir, "baseline_vs_final_summary.txt"), "w", encoding="utf-8") as f:
            for k, v in delta.items():
                f.write(f"{k}: {v}\n")

        # Important: node count should NOT change from edge prediction; edge count should increase.
        print("[ANALYSIS] baseline vs final:", delta)

    # Print compact summary for copy-paste into PPT speaker notes
    print("\n=== Edge Prediction Analysis Summary ===")
    print("edges_by_stage:", dict(stage_counts))
    print("within_subsec_by_stage:", {s: within[s] for s in stages})
    print("cross_subsec_by_stage:", {s: cross[s] for s in stages})
    print("cross_book_by_stage:", {s: cross_book[s] for s in stages})
    print(f"Saved analysis to: {args.out_dir}")


if __name__ == "__main__":
    main()
