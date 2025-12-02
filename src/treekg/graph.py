# src/treekg/graph.py

from __future__ import annotations
from dataclasses import dataclass
from enum import Enum, auto
from typing import Any, Dict, Optional

import networkx as nx


class NodeLayer(Enum):
    BOOK = 0
    CHAPTER = 1
    SECTION = 2
    SUBSECTION = 3
    ENTITY = 4  # reserved for later


class VerticalEdgeType(str, Enum):
    HAS_SUBSECTION = "has_subsection"
    HAS_ENTITY = "has_entity"
    HAS_SUBORDINATE = "has_subordinate"


class HorizontalEdgeType(str, Enum):
    SECTION_RELATED = "section_related"
    ENTITY_RELATED = "entity_related"


@dataclass
class KGNode:
    node_id: str
    layer: NodeLayer
    name: str
    description: str = ""
    attrs: Dict[str, Any] = None


class TreeKGGraph:
    """
    Tree like hierarchical graph:
    - vertical edges connect adjacent layers (book, chapter, section, subsection, entity)
    - horizontal edges connect nodes within the same layer
    """

    def __init__(self):
        # use MultiDiGraph to allow multiple edge types between nodes if needed
        self.g = nx.MultiDiGraph()

    def add_node(self, node: KGNode) -> None:
        if node.attrs is None:
            node.attrs = {}
        self.g.add_node(
            node.node_id,
            layer=node.layer.value,
            name=node.name,
            description=node.description,
            **node.attrs,
        )

    def add_vertical_edge(
        self,
        parent_id: str,
        child_id: str,
        edge_type: VerticalEdgeType = VerticalEdgeType.HAS_SUBSECTION,
    ) -> None:
        parent_layer = self.g.nodes[parent_id]["layer"]
        child_layer = self.g.nodes[child_id]["layer"]
        if abs(parent_layer - child_layer) != 1:
            raise ValueError(
                f"Vertical edge must connect adjacent layers, got {parent_layer} and {child_layer}"
            )
        self.g.add_edge(
            parent_id,
            child_id,
            kind="vertical",
            edge_type=edge_type.value,
        )

    def add_horizontal_edge(
        self,
        u: str,
        v: str,
        edge_type: HorizontalEdgeType,
        relation_label: Optional[str] = None,
    ) -> None:
        u_layer = self.g.nodes[u]["layer"]
        v_layer = self.g.nodes[v]["layer"]
        if u_layer != v_layer:
            raise ValueError(
                f"Horizontal edge must connect nodes in the same layer, got {u_layer} and {v_layer}"
            )
        self.g.add_edge(
            u,
            v,
            kind="horizontal",
            edge_type=edge_type.value,
            relation_label=relation_label,
        )

    def nodes_by_layer(self, layer: NodeLayer):
        return [
            n for n, d in self.g.nodes(data=True) if d.get("layer") == layer.value
        ]

    def summary(self) -> Dict[str, Any]:
        out = {}
        for layer in NodeLayer:
            nodes = self.nodes_by_layer(layer)
            out[layer.name] = len(nodes)
        out["num_vertical_edges"] = sum(
            1
            for _, _, d in self.g.edges(data=True)
            if d.get("kind") == "vertical"
        )
        out["num_horizontal_edges"] = sum(
            1
            for _, _, d in self.g.edges(data=True)
            if d.get("kind") == "horizontal"
        )
        return out
