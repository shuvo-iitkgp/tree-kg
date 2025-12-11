# src/treekg/embeddings.py

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
from sklearn.manifold import TSNE
from sentence_transformers import SentenceTransformer
import matplotlib.pyplot as plt

from src.treekg.graph import TreeKGGraph, NodeLayer, VerticalEdgeType
from src.treekg.io import save_graph


def embed_entities(
    kg: TreeKGGraph,
    model_name: str = "all-MiniLM-L6-v2",
    batch_size: int = 64,
    save_every: Optional[int] = None,
    save_prefix: Optional[str] = None,
) -> int:
    """
    Embed each entity node's description into a vector z in R^d.

    Stores:
        node["embedding_model"] = model_name
        node["embedding"] = list[float] (L2 normalized)

    If save_every and save_prefix are set, save the graph after every
    save_every embedded entities by overwriting save_prefix.
    """
    g = kg.g
    entities = kg.nodes_by_layer(NodeLayer.ENTITY)

    texts: List[str] = []
    ids: List[str] = []

    for eid in entities:
        nd = g.nodes[eid]
        name = nd.get("name", str(eid))
        desc = (
            nd.get("description")
            or nd.get("summary")
            or nd.get("raw_text")
            or ""
        ).strip()
        if not desc:
            continue

        text = f"{name}. {desc}"
        texts.append(text)
        ids.append(eid)

    if not texts:
        print("[EMB] No entities with text to embed.")
        return 0

    model = SentenceTransformer(model_name)
    embs = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
    )

    embedded = 0
    for eid, vec in zip(ids, embs):
        g.nodes[eid]["embedding_model"] = model_name
        g.nodes[eid]["embedding"] = vec.tolist()
        embedded += 1

        if (
            save_every is not None
            and save_every > 0
            and save_prefix is not None
            and embedded % save_every == 0
        ):
            print(f"[EMB] Checkpoint after {embedded} embeddings to {save_prefix}.*")
            save_graph(kg, save_prefix)

    print(f"[EMB] Embedded {embedded} entities with model {model_name}")

    if (
        embedded > 0
        and save_prefix is not None
        and save_every is not None
        and save_every > 0
    ):
        print(f"[EMB] Final checkpoint after run to {save_prefix}.*")
        save_graph(kg, save_prefix)

    return embedded


def collect_entities_by_subsection(
    kg: TreeKGGraph,
) -> Dict[str, List[str]]:
    """
    Map subsection node -> list of entity node ids
    using vertical HAS_ENTITY edges.
    """
    g = kg.g
    mapping: Dict[str, List[str]] = {}

    entities = kg.nodes_by_layer(NodeLayer.ENTITY)
    for eid in entities:
        for parent, _, d in g.in_edges(eid, data=True):
            if (
                d.get("kind") == "vertical"
                and d.get("edge_type") == VerticalEdgeType.HAS_ENTITY.value
            ):
                mapping.setdefault(parent, []).append(eid)

    return mapping


def tsne_entities_by_subsection(
    kg: TreeKGGraph,
    output_path: str = "results/tsne_entities.png",
    min_entities_per_subsection: int = 5,
    max_subsections: int = 8,
    perplexity: float = 30.0,
    random_state: int = 0,
) -> None:
    """
    Run t SNE on entity embeddings and color points by subsection.

    Only subsections with at least `min_entities_per_subsection` entities
    are included, up to `max_subsections`.
    """
    g = kg.g
    sub_to_ents = collect_entities_by_subsection(kg)

    X_list: List[List[float]] = []
    labels: List[int] = []
    label_names: List[str] = []

    label_idx = 0
    for sub_id, ents in sub_to_ents.items():
        ents_with_emb = [
            eid for eid in ents if g.nodes[eid].get("embedding") is not None
        ]
        if len(ents_with_emb) < min_entities_per_subsection:
            continue

        if label_idx >= max_subsections:
            break

        for eid in ents_with_emb:
            X_list.append(g.nodes[eid]["embedding"])
            labels.append(label_idx)

        sub_name = g.nodes[sub_id].get("name", str(sub_id))
        label_names.append(sub_name)
        label_idx += 1

    if not X_list:
        print("[TSNE] No entities with embeddings to plot.")
        return

    X = np.array(X_list)
    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        random_state=random_state,
        init="random",
        learning_rate="auto",
    )
    X2 = tsne.fit_transform(X)

    plt.figure(figsize=(6, 6))
    scatter = plt.scatter(X2[:, 0], X2[:, 1], c=labels, s=20)
    plt.title("t SNE of entity embeddings grouped by subsection")
    plt.xlabel("dim 1")
    plt.ylabel("dim 2")

    handles, _ = scatter.legend_elements()
    legend_labels = [
        label_names[i] if i < len(label_names) else f"Subsection {i}"
        for i in range(len(handles))
    ]
    plt.legend(handles, legend_labels, fontsize="small", loc="best")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"[TSNE] Saved t SNE plot to {output_path}")
