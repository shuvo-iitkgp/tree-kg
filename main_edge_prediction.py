# main_edge_prediction.py
from __future__ import annotations

import argparse
import os

from src.treekg.io import load_graph, save_graph
from src.treekg.edge_prediction import run_edge_prediction_two_stage


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_pkl", required=True, help="Path to the input KG .pkl (dedup output).")
    ap.add_argument("--out_dir", default="results/edge_prediction", help="Output directory.")
    ap.add_argument("--delta_e_stage1", type=int, default=250, help="Edges to add in stage 1.")
    ap.add_argument("--delta_e_stage2", type=int, default=250, help="Edges to add in stage 2.")
    ap.add_argument("--candidate_k", type=int, default=20, help="FAISS kNN neighbors per entity.")
    ap.add_argument("--threshold_stren", type=float, default=7.0, help="LLM strength threshold (0-10).")
    ap.add_argument("--model", default="llama-3.1-8b-instant", help="Groq model name.")
    ap.add_argument("--sleep_between", type=float, default=1.0, help="Sleep seconds between LLM calls.")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    kg = load_graph(args.input_pkl)
    print("Loaded KG summary:", kg.summary())

    out_prefix = os.path.join(args.out_dir, "edge_pred")

    s1, s2 = run_edge_prediction_two_stage(
        kg=kg,
        delta_e_stage1=args.delta_e_stage1,
        delta_e_stage2=args.delta_e_stage2,
        candidate_k=args.candidate_k,
        threshold_stren=args.threshold_stren,
        model=args.model,
        sleep_between=args.sleep_between,
        out_dir_prefix=out_prefix,
    )

    print("\n=== Edge Prediction Summary ===")
    print("Stage 1:", s1)
    print("Stage 2:", s2)
    print("Final saved to:", out_prefix + "_final.*")


if __name__ == "__main__":
    main()
