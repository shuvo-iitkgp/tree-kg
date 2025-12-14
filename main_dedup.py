# main_dedup.py

from __future__ import annotations

from src.treekg.io import load_graph, save_graph
from src.treekg.entity_deduplication import entity_deduplication


INPUT_PATH = "results/entity_aggregation/initial_kg_conv1_aggr_partial"   # change if your explicit KG lives elsewhere
OUTPUT_PATH = "results/entity_deduplication/initial_kg_dedup_2"     # prefix for saving after dedup


def main() -> None:
    kg = load_graph(INPUT_PATH)
    print("Loaded KG summary before dedup:")
    print(kg.summary())

    stats = entity_deduplication(
        kg,
        model="llama-3.1-8b-instant",
        k_neighbors=20,
        threshold=0.55,
        same_role_only=True,
        max_pairs_to_check=None,       # or set a hard cap like 500 if budget is tight
        sleep_between=1.0,
        save_every=50,                 # checkpoint every 50 LLM checks
        save_prefix=OUTPUT_PATH,
    )

    print("Dedup stats:", stats)
    print("KG summary after dedup (canonical ids written):")
    print(kg.summary())

    save_graph(kg, OUTPUT_PATH)


if __name__ == "__main__":
    main()
