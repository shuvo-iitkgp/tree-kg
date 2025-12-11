# main_explicit.py

from __future__ import annotations
import time

from src.treekg.io import load_graph, save_graph
from src.treekg.explicit_kg import run_explicit_kg_batch, print_basic_stats, sample_entity_neighborhoods


def main() -> None:
    kg = load_graph("results/initial_kg_explicit")
    print("Loaded KG summary:")
    print(kg.summary())

    def _save(kg_obj):
        save_graph(kg_obj, "results/initial_kg_explicit")

    # process until all chapters are done
    cycle = 0
    while True:
        cycle += 1
        print(f"\n========== CYCLE {cycle} ==========\n")

        # process 2 chapters in this batch
        run_explicit_kg_batch(
            kg,
            model="llama-3.1-8b-instant",
            max_chapters_per_run=2,
            sleep_between=4,
            save_callback=_save,
        )

        # detect if any chapters remain unprocessed
        remaining = 0
        for node_id, data in kg.g.nodes(data=True):
            if "Subsection" in data.get("name") :
                  if not data.get("entities_extracted"):
                    remaining += 1

        print(f"Remaining subsections not processed: {remaining}")

        # stop when done
        if remaining == 0:
            print("\nAll chapters processed.")
            break

        # rate-limiting rest
        print("\nSleeping 40 seconds to avoid Groq rate limits...\n")
        time.sleep(40)

    # final save
    save_graph(kg, "results/initial_kg_explicit")

    print("\nFinal KG summary after explicit KG step:")
    print(kg.summary())

    print_basic_stats(kg)
    sample_entity_neighborhoods(kg, k=10, seed=0)


if __name__ == "__main__":
    main()
