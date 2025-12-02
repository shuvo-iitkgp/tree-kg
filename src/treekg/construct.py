# src/treekg/construct.py

from src.treekg.parse import PDFTextbookParser
from src.treekg.graph import TreeKGGraph
import networkx as nx

def build_corpus_graph(book_specs):
    """
    book_specs: list of dicts with keys:
        - pdf_path
        - book_id
        - book_title
    """
    corpus_kg = TreeKGGraph()

    for spec in book_specs:
        parser = PDFTextbookParser(
            pdf_path=spec["pdf_path"],
            book_id=spec["book_id"],
            book_title=spec.get("book_title"),
        )
        kg = parser.build_graph()

        # simple union merge
        corpus_kg.g = nx.compose(corpus_kg.g, kg.g)

    return corpus_kg
