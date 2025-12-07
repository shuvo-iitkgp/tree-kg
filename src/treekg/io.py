# src/treekg/io.py

from __future__ import annotations
import json
import os
import pickle
import networkx as nx
from src.treekg.graph import TreeKGGraph


def save_graph(kg: TreeKGGraph, path_prefix: str) -> None:
    """
    Saves the graph into three formats:
    - {prefix}.pkl (pickle)
    - {prefix}.json (node+edge metadata)
    - {prefix}.graphml (visualization compatible, best effort)
    """

    # ensure directory exists
    dir_name = os.path.dirname(path_prefix)
    if dir_name:
        os.makedirs(dir_name, exist_ok=True)

    # 1. Pickle
    pkl_path = f"{path_prefix}.pkl"
    with open(pkl_path, "wb") as f:
        pickle.dump(kg.g, f, protocol=pickle.HIGHEST_PROTOCOL)

    # 2. JSON
    json_path = f"{path_prefix}.json"
    data = {
        "nodes": [
            {
                "id": n,
                **d,
            }
            for n, d in kg.g.nodes(data=True)
        ],
        "edges": [
            {
                "source": u,
                "target": v,
                **d,
            }
            for u, v, d in kg.g.edges(data=True)
        ],
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

    # 3. GraphML (optional, normalize attrs)
    graphml_path = f"{path_prefix}.graphml"

    def _norm(v):
        if v is None:
            return ""
        if isinstance(v, (list, dict)):
            return json.dumps(v, ensure_ascii=False)
        return v

    try:
        H = kg.g.copy()
        # normalize node attrs
        for _, d in H.nodes(data=True):
            for k, v in list(d.items()):
                d[k] = _norm(v)
        # normalize edge attrs
        for _, _, d in H.edges(data=True):
            for k, v in list(d.items()):
                d[k] = _norm(v)

        nx.write_graphml(H, graphml_path)
    except Exception as e:
        print(f"Warning: could not write GraphML ({e}). Skipping GraphML export.")
        graphml_path = graphml_path + " (skipped)"

    print("Saved:")
    print(f" - {pkl_path}")
    print(f" - {json_path}")
    print(f" - {graphml_path}")



def load_graph(path_prefix: str) -> TreeKGGraph:
    """
    Load graph from the pickle file only.
    """
    pkl_path = f"{path_prefix}.pkl"

    kg = TreeKGGraph()
    with open(pkl_path, "rb") as f:
        kg.g = pickle.load(f)
    return kg
