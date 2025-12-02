# %%
# TreeKG - Global visualizations for slide 1 (Text Segmentation)

import os
import json
import pickle
from collections import Counter, defaultdict

import matplotlib.pyplot as plt
import networkx as nx

# Use a white style, simple and clean
plt.style.use("default")

# Change this if your path is different
BASE_PREFIX = "results/initial_kg"
PKL_PATH = f"{BASE_PREFIX}.pkl"
JSON_PATH = f"{BASE_PREFIX}.json"
GRAPHML_PATH = f"{BASE_PREFIX}.graphml"

# Output folder for figures
FIG_DIR = "figures"
os.makedirs(FIG_DIR, exist_ok=True)

print("Figure output directory:", FIG_DIR)

# %%
# Helper to load the graph
def load_graph():
    """
    Try to load the KG in this order:
    1. pickle
    2. graphml
    3. json (manual construction)
    """
    if os.path.exists(PKL_PATH):
        print("Loading graph from", PKL_PATH)
        with open(PKL_PATH, "rb") as f:
            g = pickle.load(f)
        return g

    if os.path.exists(GRAPHML_PATH):
        print("Loading graph from", GRAPHML_PATH)
        g = nx.read_graphml(GRAPHML_PATH)
        return g

    if os.path.exists(JSON_PATH):
        print("Loading graph from", JSON_PATH)
        with open(JSON_PATH, "r", encoding="utf8") as f:
            data = json.load(f)

        g = nx.MultiDiGraph()
        for node in data["nodes"]:
            node_id = node.pop("id")
            g.add_node(node_id, **node)

        for edge in data["edges"]:
            u = edge.pop("source")
            v = edge.pop("target")
            g.add_edge(u, v, **edge)

        return g

    raise FileNotFoundError(
        f"Could not find KG at {PKL_PATH}, {GRAPHML_PATH}, or {JSON_PATH}"
    )

G = load_graph()
print("Loaded graph with")
print("  nodes:", G.number_of_nodes())
print("  edges:", G.number_of_edges())

# Normalize numeric layers (0,1,2,3) to readable strings
LAYER_MAP = {
    0: "BOOK",
    1: "CHAPTER",
    2: "SECTION",
    3: "SUBSECTION",
    4: "ENTITY",
}

for n, d in G.nodes(data=True):
    val = d.get("layer")
    # convert ints to string labels
    if isinstance(val, int):
        d["layer"] = LAYER_MAP.get(val, "UNKNOWN")


# %%
# Helper: extract layer for each node
# Expected layers: BOOK, CHAPTER, SECTION, SUBSECTION, ENTITY

layers = [d.get("layer", "UNKNOWN") for _, d in G.nodes(data=True)]
layer_counts = Counter(layers)
print("Layer counts:", layer_counts)

# %%
# 1. Global hierarchy bar chart: BOOK vs CHAPTER vs SECTION vs SUBSECTION vs ENTITY

def plot_layer_counts(layer_counts, out_path):
    # Order layers in a nice fixed order
    desired_order = ["BOOK", "CHAPTER", "SECTION", "SUBSECTION", "ENTITY"]
    labels = []
    counts = []
    for layer in desired_order:
        if layer in layer_counts:
            labels.append(layer)
            counts.append(layer_counts[layer])

    plt.figure(figsize=(6, 4))
    bars = plt.bar(labels, counts)

    for bar, c in zip(bars, counts):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            str(c),
            ha="center",
            va="bottom",
            fontsize=10,
        )

    plt.ylabel("Number of nodes")
    plt.title("TreeKG hierarchy size\nBooks → Chapters → Sections → Subsections")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    print("Saved", out_path)

plot_layer_counts(layer_counts, os.path.join(FIG_DIR, "kg_layer_counts.png"))

# %%
# 2. Per book structure comparison:
# For each book, count chapters, sections, subsections

def get_book_id(node_id, attrs):
    """
    Try to use explicit book_id, fallback to prefix in node_id.
    """
    if "book_id" in attrs:
        return attrs["book_id"]

    # Fallback: assume id looks like "FCA::chap::3"
    if isinstance(node_id, str) and "::" in node_id:
        return node_id.split("::", 1)[0]

    # Book nodes might just have id equal to book id
    return node_id

book_stats = defaultdict(lambda: Counter())

for n, d in G.nodes(data=True):
    layer = d.get("layer")
    if layer not in ["BOOK", "CHAPTER", "SECTION", "SUBSECTION"]:
        continue
    b_id = get_book_id(n, d)
    book_stats[b_id][layer] += 1

print("Book level stats:")
for b, cnt in book_stats.items():
    print(b, dict(cnt))

# %%
# Plot per book counts as grouped bar chart

def plot_book_structure(book_stats, out_path):
    books = sorted(book_stats.keys())
    layers_to_show = ["CHAPTER", "SECTION", "SUBSECTION"]

    x = range(len(books))
    width = 0.25

    plt.figure(figsize=(7, 4))

    for i, layer in enumerate(layers_to_show):
        vals = [book_stats[b][layer] for b in books]
        offset = (i - 1) * width
        bars = plt.bar(
            [xx + offset for xx in x],
            vals,
            width=width,
            label=layer.title().capitalize(),
        )
        for xv, c in zip([xx + offset for xx in x], vals):
            plt.text(
                xv,
                c,
                str(c),
                ha="center",
                va="bottom",
                fontsize=8,
            )

    plt.xticks(list(x), books)
    plt.ylabel("Count")
    plt.title("Structure comparison by book\nChapters, sections, subsections")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    print("Saved", out_path)

plot_book_structure(book_stats, os.path.join(FIG_DIR, "kg_book_structure.png"))

# %%
# 3. Pretty subgraph visualization for one chapter
# Use the same idea as your get_subgraph_by_chapter, but keep it self contained.

def get_subgraph_by_chapter(
    g,
    book_id,
    chapter_number,
    include_subsections=True,
):
    # find chapter node like "FCA::chap::3" or with matching attributes
    chap_node = None
    for n, d in g.nodes(data=True):
        if d.get("layer") == "CHAPTER":
            # Try explicit attrs
            chap_num = d.get("chapter_number")
            b_id = d.get("book_id") or (n.split("::", 1)[0] if isinstance(n, str) and "::" in n else None)
            if str(chap_num) == str(chapter_number) and b_id == book_id:
                chap_node = n
                break

    if chap_node is None:
        raise ValueError(f"Chapter {chapter_number} for book {book_id} not found")

    nodes_to_keep = set()

    # book node
    nodes_to_keep.add(book_id)
    # chapter node
    nodes_to_keep.add(chap_node)

    # sections
    section_nodes = []
    for child in g.successors(chap_node):
        if g.nodes[child].get("layer") == "SECTION":
            section_nodes.append(child)
            nodes_to_keep.add(child)

    # subsections
    if include_subsections:
        for sec in section_nodes:
            for child in g.successors(sec):
                if g.nodes[child].get("layer") == "SUBSECTION":
                    nodes_to_keep.add(child)

    return g.subgraph(nodes_to_keep).copy()

def plot_subgraph(
    subg,
    title,
    out_path,
):
    # Simple spring layout
    pos = nx.spring_layout(subg, seed=42, k=0.7)

    layer_to_color = {
        "BOOK": "#1f77b4",       # blue
        "CHAPTER": "#2ca02c",    # green
        "SECTION": "#ff7f0e",    # orange
        "SUBSECTION": "#9467bd", # purple
        "ENTITY": "#d62728",
    }

    node_colors = []
    labels = {}

    for n, d in subg.nodes(data=True):
        layer = d.get("layer", "UNKNOWN")
        node_colors.append(layer_to_color.get(layer, "#7f7f7f"))
        name = d.get("name", n)
        # Short labels for readability
        if layer == "BOOK":
            label = d.get("name", str(n))
        elif layer == "CHAPTER":
            label = name.split(":", 1)[0]  # "Chapter k"
        elif layer == "SECTION":
            label = name.split(":", 1)[0]  # "Section k.l"
        else:
            label = name.split(":", 1)[0]
        labels[n] = label

    plt.figure(figsize=(8, 6))
    nx.draw_networkx_nodes(subg, pos, node_color=node_colors, node_size=700, alpha=0.9)

    # vertical and horizontal edges if you have them
    vert_edges = [(u, v) for u, v, d in subg.edges(data=True) if d.get("kind") == "vertical"]
    horiz_edges = [(u, v) for u, v, d in subg.edges(data=True) if d.get("kind") == "horizontal"]

    if vert_edges:
        nx.draw_networkx_edges(subg, pos, edgelist=vert_edges, width=2.0, alpha=0.7)
    if horiz_edges:
        nx.draw_networkx_edges(subg, pos, edgelist=horiz_edges, style="dashed", width=1.5, alpha=0.6)

    nx.draw_networkx_labels(subg, pos, labels=labels, font_size=8)

    plt.title(title)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    print("Saved", out_path)

try:
    subg = get_subgraph_by_chapter(G, book_id="FCA", chapter_number="3", include_subsections=True)
    plot_subgraph(subg,
                  title="TreeKG for FCA chapter 3",
                  out_path=os.path.join(FIG_DIR, "kg_fca_ch3_subgraph.png"))
except Exception as e:
    print("Could not plot FCA chapter 3 subgraph:", e)


print("Done. Generated candidate figures:")
print(" - figures/kg_layer_counts.png")
print(" - figures/kg_book_structure.png")
print(" - figures/kg_fca_ch3_subgraph.png")

