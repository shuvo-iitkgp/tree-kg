# main_plot_toc.py

from src.treekg.parse import PDFTextbookParser
from src.treekg.visualize import get_subgraph_by_chapter, plot_subgraph
from src.treekg.graph import TreeKGGraph
import networkx as nx

from src.treekg.io import save_graph


def main():
    books = [
        {
            "pdf_path": "data/artificial_intelligence/foundations_of_computational_agents.pdf",
            "book_id": "FCA",
            "book_title": "Foundations of Computational Agents",
        },
        {
            "pdf_path": "data/artificial_intelligence/probabilistic_machine_learning.pdf",
            "book_id": "PML",
            "book_title": "Probabilistic Machine Learning",
        },
    ]

    all_graphs = []
    for spec in books:
        parser = PDFTextbookParser(
            pdf_path=spec["pdf_path"],
            book_id=spec["book_id"],
            book_title=spec["book_title"],
        )
        kg = parser.build_graph()
        print(spec["book_title"], kg.summary())
        all_graphs.append(kg)

    # merge graphs
    merged = TreeKGGraph()
    for kg in all_graphs:
        merged.g = nx.compose(merged.g, kg.g)

    print("Merged KG summary:", merged.summary())

    # pick one chapter from FCA for visualization, say chapter "3"
    subg = get_subgraph_by_chapter(
        merged,
        book_id="FCA",
        chapter_number="3",
        include_subsections=True,
    )

    plot_subgraph(
        subg,
        title="Tree like KG: FCA Chapter 3",
        output_path="figures/treekg_fca_ch3.png",
        show=False,  # do not open window, just save png
    )

    print("Saved figure to figures/treekg_fca_ch3.png")

    # Save the merged graph
    save_graph(merged, "results/initial_kg")

if __name__ == "__main__":
    main()
