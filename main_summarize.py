import time
from src.treekg.io import load_graph, save_graph
from src.treekg.summarize import bottom_up_summarize


def all_summarized(kg):
    g = kg.g
    total = g.number_of_nodes()
    done = sum(1 for _, d in g.nodes(data=True) if "summary" in d)
    return done, total, (done == total)


def main():
    for round_id in range(40):   # maximum rounds
        print(f"\n=== ROUND {round_id + 1} ===")

        # load the latest graph
        kg = load_graph("results/initial_kg_summarized")

        done, total, finished = all_summarized(kg)
        print(f"Summaries completed: {done}/{total}")

        if finished:
            print("All nodes summarized. Stopping.")
            break

        # summarize next batch
        bottom_up_summarize(
            kg,
            max_nodes_per_run=15,
            sleep_between=4,

        )

        # save updated graph
        save_graph(kg, "results/initial_kg_summarized")
        print("Saved updated graph.")

        # rest to avoid rate limits
        print("Sleeping 45s to reset Groq TPM...")
        time.sleep(45)

    print("\nAll rounds complete.")


if __name__ == "__main__":
    main()
