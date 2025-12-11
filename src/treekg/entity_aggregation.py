# src/treekg/entity_aggregation.py

from __future__ import annotations

import time
from typing import Dict, List, Tuple

from src.treekg.graph import (
    TreeKGGraph,
    NodeLayer,
    VerticalEdgeType,
    HorizontalEdgeType,
)
from src.treekg.llm_interface import call_llm
from src.treekg.io import save_graph  # NEW


ROLE_SYSTEM_PROMPT = """
You are labeling entities in a knowledge graph as either CORE or NON_CORE.

CORE entity:
- Fundamental concept in the local topic.
- Other related entities can be treated as examples, consequences or specific cases.

NON_CORE entity:
- Peripheral, specific, or dependent on other more fundamental entities.

Only output exactly one token: CORE or NON_CORE.
""".strip()


def make_role_prompt(name: str, description: str) -> str:
    return f"""
Entity name: {name}

Entity description:
\"\"\"{description}\"\"\"

Decide if this entity should be CORE or NON_CORE in its local neighborhood.
Answer with a single word: CORE or NON_CORE.
""".strip()


def assign_entity_roles(
    kg: TreeKGGraph,
    model: str = "llama-3.1-8b-instant",
    max_entities_per_run: int = 200,
    sleep_between: float = 1.0,
    overwrite: bool = False,
    save_every: int | None = None,
    save_prefix: str | None = None,
) -> int:
    """
    Assign a local role r in {core, non-core} for each entity using the LLM.

    Stores:
        node["role"] = "core" or "non-core"

    If save_every and save_prefix are set, save the graph after every
    save_every labeled entities by overwriting save_prefix.
    """
    g = kg.g
    entities = kg.nodes_by_layer(NodeLayer.ENTITY)

    labeled = 0
    for eid in entities:
        if labeled >= max_entities_per_run:
            break

        ndata = g.nodes[eid]
        if not overwrite and ndata.get("role") in {"core", "non-core"}:
            continue

        name = ndata.get("name", str(eid))
        desc = (ndata.get("description") or "").strip()
        if not desc:
            desc = (ndata.get("summary") or ndata.get("raw_text") or "").strip()

        if not desc:
            continue

        prompt = make_role_prompt(name=name, description=desc)

        try:
            out = call_llm(
                prompt=prompt,
                model=model,
                system_prompt=ROLE_SYSTEM_PROMPT,
                max_tokens=4,
                temperature=0.0,
            )
        except Exception as e:
            print(f"[AGGR] LLM error for entity {eid}: {e}")
            continue

        out_clean = out.strip().upper()
        role = "core" if "CORE" in out_clean and "NON" not in out_clean else "non-core"

        g.nodes[eid]["role"] = role
        labeled += 1
        print(f"[AGGR] Entity {eid} ({name}) labeled as {role}")

        if (
            save_every is not None
            and save_every > 0
            and save_prefix is not None
            and labeled % save_every == 0
        ):
            print(f"[AGGR] Checkpoint after {labeled} labeled entities to {save_prefix}.*")
            save_graph(kg, save_prefix)

        if sleep_between > 0:
            time.sleep(sleep_between)

    print(f"[AGGR] Total entities labeled this run: {labeled}")

    if (
        labeled > 0
        and save_prefix is not None
        and save_every is not None
        and save_every > 0
    ):
        print(f"[AGGR] Final checkpoint after run to {save_prefix}.*")
        save_graph(kg, save_prefix)

    return labeled


def aggregate_non_core_neighbors(
    kg: TreeKGGraph,
) -> int:
    """
    For each core entity, aggregate neighboring non core entities as children.

    Procedure:
    - For each core entity v
    - For each neighbor u with horizontal ENTITY_RELATED edge
    - If u is non core, convert that edge into a vertical HAS_SUBORDINATE edge
      and treat u as a subordinate of v.

    Returns number of horizontal edges converted.
    """
    g = kg.g
    converted = 0

    entities = kg.nodes_by_layer(NodeLayer.ENTITY)
    core_entities = [eid for eid in entities if g.nodes[eid].get("role") == "core"]

    for v in core_entities:
        vdata = g.nodes[v]
        vname = vdata.get("name", str(v))

        edges_to_convert: List[Tuple[str, str, Dict]] = []

        # outgoing
        for _, u, d in g.out_edges(v, data=True):
            if (
                d.get("kind") == "horizontal"
                and d.get("edge_type") == HorizontalEdgeType.ENTITY_RELATED.value
                and g.nodes[u].get("role") == "non-core"
            ):
                edges_to_convert.append((v, u, d))

        # incoming
        for u, _, d in g.in_edges(v, data=True):
            if (
                d.get("kind") == "horizontal"
                and d.get("edge_type") == HorizontalEdgeType.ENTITY_RELATED.value
                and g.nodes[u].get("role") == "non-core"
            ):
                edges_to_convert.append((v, u, d))

        for parent, child, d in edges_to_convert:
            if g.has_edge(parent, child, key=d.get("key")):
                g.remove_edge(parent, child, key=d.get("key"))

            g.add_edge(
                parent,
                child,
                kind="vertical",
                edge_type=VerticalEdgeType.HAS_SUBORDINATE.value,
            )
            converted += 1
            print(
                f"[AGGR] Converted relation {parent} -> {child} "
                f"into HAS_SUBORDINATE (parent core entity {vname})"
            )

    print(f"[AGGR] Total horizontal ENTITY_RELATED edges converted: {converted}")
    return converted
