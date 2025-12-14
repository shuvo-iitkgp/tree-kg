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
    path_prefix = "results/entity_aggregation/initial_kg_conv1_aggr_partial"  # adjust if needed
    kg = load_graph(path_prefix)
    print("Loaded KG summary:", kg.summary())

    # 2. contextual based convolution (one step) with checkpoints
    # contextual_convolution(
    #     kg,
    #     model="llama-3.1-8b-instant",
    #     max_entities_per_run=10_000_000,
    #     sleep_between=1.5,
    #     max_words=80,
    #     skip_if_updated=True,
    #     save_every=50,  # for example, checkpoint every 50 entities
    #     save_prefix="results/initial_kg_conv1_partial",
    # )
    # save_graph(kg, "results/initial_kg_conv1")
    # print("Saved KG after conv to results/initial_kg_conv1.*")

    # 3. assign roles and aggregate entities
    assign_entity_roles(
        kg,
        model="llama-3.1-8b-instant",
        max_entities_per_run=10_000_000,
        sleep_between=1.0,
        overwrite=False, save_every=50,
        save_prefix="results/entity_aggregation/initial_kg_conv1_aggr_partial"
    )
    aggregate_non_core_neighbors(kg)
    save_graph(kg, "results/entity_aggregation/initial_kg_conv1_aggr")
    print("Saved KG after aggregation to results/entity_aggregation/initial_kg_conv1_aggr.*")



if __name__ == "__main__":
    main()
