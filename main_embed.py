# main_conv_aggr_embed.py

from __future__ import annotations
from src.treekg.io import load_graph, save_graph
from src.treekg.contextual_conv import contextual_convolution
from src.treekg.entity_aggregation import (
    assign_entity_roles,
    aggregate_non_core_neighbors,
)
from src.treekg.embeddings import embed_entities, tsne_entities_by_subsection


def main() -> None:
    # 1. load explicit KG
    path_prefix = "results/initial_kg_explicit"  # adjust if needed
    kg = load_graph(path_prefix)
    print("Loaded KG summary:", kg.summary())

    # 4. embed entities
    embed_entities(
        kg,
        model_name="all-MiniLM-L6-v2",
        batch_size=64,
    )
    save_graph(kg, "results/initial_kg_conv1_emb_explicit")
    print("Saved KG after embeddings to results/initial_kg_conv1_emb_explicit.*")

    # 5. t SNE sanity check
    tsne_entities_by_subsection(
        kg,
        output_path="results/tsne_entities_conv1_emb_explicit.png",
        min_entities_per_subsection=5,
        max_subsections=20,
    )


if __name__ == "__main__":
    main()
