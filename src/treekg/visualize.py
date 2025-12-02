# src/treekg/visualize.py

from __future__ import annotations
from typing import List, Optional, Set

import matplotlib.pyplot as plt
import networkx as nx

from src.treekg.graph import TreeKGGraph, NodeLayer


def get_subgraph_by_chapter(
    kg: TreeKGGraph,
    book_id: str,
    chapter_number: str,
    include_subsections: bool = True,
) -> nx.MultiDiGraph:
    """
    Take one book and one chapter and return a small induced subgraph:
    book node -> that chapter -> its sections -> optionally subsections.
    """
    g = kg.g

    # find chapter node id like "FCA::chap::3"
    chap_node = None
    for n, d in g.nodes(data=True):
        if (
            d.get("layer") == NodeLayer.CHAPTER.value
            and d.get("chapter_number") == chapter_number
            and n.startswith(f"{book_id}::chap::")
        ):
            chap_node = n
            break

    if chap_node is None:
        raise ValueError(f"Chapter {chapter_number} for book {book_id} not found")

    # collect nodes: book, chapter, its sections, its subsections
    nodes_to_keep: Set[str] = set()

    # book node
    nodes_to_keep.add(book_id)

    # chapter node
    nodes_to_keep.add(chap_node)

    # sections under this chapter
    section_nodes: List[str] = []
    for child in g.successors(chap_node):
        if g.nodes[child].get("layer") == NodeLayer.SECTION.value:
            section_nodes.append(child)
            nodes_to_keep.add(child)

    # subsections under each section
    if include_subsections:
        for sec in section_nodes:
            for child in g.successors(sec):
                if g.nodes[child].get("layer") == NodeLayer.SUBSECTION.value:
                    nodes_to_keep.add(child)

    return g.subgraph(nodes_to_keep).copy()


def plot_subgraph(
    subg: nx.MultiDiGraph,
    title: str = "Tree KG initial construction",
    output_path: Optional[str] = None,
    show: bool = True,
) -> None:
    """
    Plot a small Tree KG subgraph with nodes colored by layer
    and vertical vs horizontal edges styled differently.
    """
    # layout
    pos = nx.spring_layout(subg, seed=42, k=0.7)

    # node colors by layer
    layer_to_color = {
        NodeLayer.BOOK.value: "#1f77b4",       # blue
        NodeLayer.CHAPTER.value: "#2ca02c",    # green
        NodeLayer.SECTION.value: "#ff7f0e",    # orange
        NodeLayer.SUBSECTION.value: "#9467bd", # purple
        NodeLayer.ENTITY.value: "#d62728",     # red, reserved
    }

    node_colors = []
    node_labels = {}

    for n, d in subg.nodes(data=True):
        layer = d.get("layer")
        color = layer_to_color.get(layer, "#7f7f7f")
        node_colors.append(color)

        name = d.get("name", n)
        if layer == NodeLayer.BOOK.value:
            label = d.get("name", "Book")
        elif layer == NodeLayer.CHAPTER.value:
            label = name.split(":", 1)[0]  # "Chapter k"
        elif layer == NodeLayer.SECTION.value:
            label = name.split(":", 1)[0]  # "Section k.l"
        else:
            label = name.split(":", 1)[0]
        node_labels[n] = label

    plt.figure(figsize=(10, 7))

    # vertical edges
    vert_edges = [
        (u, v) for u, v, d in subg.edges(data=True) if d.get("kind") == "vertical"
    ]
    # horizontal edges if any
    horiz_edges = [
        (u, v) for u, v, d in subg.edges(data=True) if d.get("kind") == "horizontal"
    ]

    nx.draw_networkx_nodes(
        subg,
        pos,
        node_color=node_colors,
        node_size=800,
        alpha=0.9,
    )

    if vert_edges:
        nx.draw_networkx_edges(
            subg,
            pos,
            edgelist=vert_edges,
            width=2.0,
            alpha=0.7,
        )

    if horiz_edges:
        nx.draw_networkx_edges(
            subg,
            pos,
            edgelist=horiz_edges,
            style="dashed",
            width=1.5,
            alpha=0.6,
        )

    nx.draw_networkx_labels(
        subg,
        pos,
        labels=node_labels,
        font_size=8,
    )

    plt.title(title)
    plt.axis("off")
    plt.tight_layout()

    if output_path is not None:
        plt.savefig(output_path, dpi=300)

    if show:
        plt.show()
    else:
        plt.close()
