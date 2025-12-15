# main_structural_integration.py

from __future__ import annotations

import argparse
import os

from src.treekg.io import load_graph, save_graph
from src.treekg.structure_integration import (
    run_structure_integration,
    IntegrationConfig,
)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Tree-KG structure integration (merge)")

    # Base graph should be the output of your previous edge prediction step.
    p.add_argument(
        "--base_prefix",
        type=str,
        default="results/edge_prediction/edge_pred_final",
        help="Path prefix for base KG (expects .pkl). Example: results/edge_prediction/edge_pred_final",
    )

    # New graph: already processed by conv/aggr/embed (or structured parser + then conv/aggr/embed).
    p.add_argument(
        "--new_prefix",
        type=str,
        required=True,
        help="Path prefix for new KG to integrate (expects .pkl).",
    )

    p.add_argument(
        "--out_prefix",
        type=str,
        default="results/structural_integration/structural_integration",
        help="Output path prefix (no extension).",
    )

    p.add_argument("--overlap_cos", type=float, default=0.92, help="Cosine threshold for overlap merge.")
    p.add_argument("--faiss_k", type=int, default=15, help="FAISS neighbors per new entity.")
    p.add_argument(
        "--require_same_role_if_present",
        action="store_true",
        help="If set: enforce same role when both nodes have role attribute.",
    )

    return p.parse_args()


def main() -> None:
    args = _parse_args()

    base = load_graph(args.base_prefix)
    new = load_graph(args.new_prefix)

    cfg = IntegrationConfig(
        overlap_cosine_thresh=args.overlap_cos,
        faiss_k=args.faiss_k,
        require_same_role_if_present=args.require_same_role_if_present,
    )

    merged, stats = run_structure_integration(base, new, cfg=cfg)

    print("\n=== Structural Integration Stats ===")
    print(stats)

    # save final merged graph
    save_graph(merged, args.out_prefix + "_final")


if __name__ == "__main__":
    main()
