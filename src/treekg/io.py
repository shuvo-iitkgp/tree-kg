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
    - {prefix}.graphml (visualization compatible)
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

    # 3. GraphML
    graphml_path = f"{path_prefix}.graphml"
    nx.write_graphml(kg.g, graphml_path)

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
