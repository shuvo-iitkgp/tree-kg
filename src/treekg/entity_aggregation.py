# src/treekg/entity_aggregation.py

from __future__ import annotations

import time
from typing import Dict, List, Tuple, DefaultDict
from collections import defaultdict

from src.treekg.graph import (
    TreeKGGraph,
    NodeLayer,
    VerticalEdgeType,
    HorizontalEdgeType,
)
from src.treekg.llm_interface import call_llm
from src.treekg.io import save_graph
ROLE_SYSTEM_PROMPT = """
You are labeling entities in a knowledge graph as either CORE or NON_CORE.

CORE entity:
- Fundamental concept in the local topic.
- The topic would be hard to understand without this entity.
- Other entities are examples, consequences, subtypes, or specific cases.

NON_CORE entity:
- Peripheral, specific, or dependent on other more fundamental entities.
- Example, subtype, instance, use case, detail, or supporting artifact.

Important:
- In a typical local topic, only a small number of entities should be CORE.
- Default to NON_CORE if you are unsure.
- You must output exactly one token: CORE or NON_CORE.

Examples:

[Example 1: Smart Home topic]
Local topic: Smart Home

Entities:
- Smart Home -> CORE
- Sensors -> CORE
- Actuators -> CORE
- Inhabitants -> CORE
- Cleaning System -> NON_CORE
- Diagnosis System -> NON_CORE
- Tutorials -> NON_CORE
- Purchasing Agent -> NON_CORE

[Example 2: Probabilistic Learning topic]
Local topic: Learning Probabilities

Entities:
- Boolean Random Variable -> CORE
- Bayes' Rule -> CORE
- Posterior Distribution -> CORE
- Training Examples -> CORE
- Uniform Distribution -> NON_CORE
- Independent and Identically Distributed (i.i.d.) Assumption -> NON_CORE
- Bits -> NON_CORE

[Example 3: Tutoring Agent topic]
Local topic: Tutoring Agent

Entities:
- Tutoring Agent -> CORE
- Student -> CORE
- Problem -> CORE
- Feedback -> CORE
- Prior Knowledge -> NON_CORE
- Past Experience -> NON_CORE
- Preferences -> NON_CORE
- Test Result -> NON_CORE
- Report -> NON_CORE
- Student Interaction -> NON_CORE

[Example 4: Modularity topic]
Local topic: Modularity

Entities:
- Modularity -> CORE
- System -> CORE
- Module -> CORE
- Hierarchical structure -> CORE
- Flat structure -> NON_CORE

End of examples.

When you answer for a new entity, think about these examples and follow the same pattern.

You must answer with a single word only:
CORE
or
NON_CORE
""".strip()


def make_role_prompt(
    name: str,
    description: str,
    topic_name: str | None = None,
    neighbor_names: List[str] | None = None,
) -> str:
    """
    Build the LLM prompt for deciding CORE vs NON_CORE.

    We add local topic and sibling entity names to give context and discourage
    marking everything as core.
    """
    topic_block = ""
    if topic_name:
        topic_block = f"Local topic: {topic_name}\n"

    neighbors_block = ""
    if neighbor_names:
        neighbors_str = ", ".join(neighbor_names[:20])
        neighbors_block = f"Other entities in this local topic: {neighbors_str}\n"

    return f"""
{topic_block}{neighbors_block}
Candidate entity:
Name: {name}

Description:
\"\"\"{description}\"\"\"

Decide if this entity should be CORE or NON_CORE in this local topic.
Most entities should be NON_CORE. Only mark CORE if the topic would be hard to
understand without this entity.

Answer with a single word: CORE or NON_CORE.
""".strip()


def _build_subsection_entity_map(kg: TreeKGGraph) -> Dict[str, List[str]]:
    """
    Map subsection nodes to entity node ids using vertical HAS_ENTITY edges.
    """
    g = kg.g
    mapping: DefaultDict[str, List[str]] = defaultdict(list)

    entities = kg.nodes_by_layer(NodeLayer.ENTITY)
    for eid in entities:
        for parent, _, d in g.in_edges(eid, data=True):
            if (
                d.get("kind") == "vertical"
                and d.get("edge_type") == VerticalEdgeType.HAS_ENTITY.value
            ):
                mapping[parent].append(eid)

    return dict(mapping)


def assign_entity_roles(
    kg: TreeKGGraph,
    model: str = "llama-3.1-8b-instant",
    max_entities_per_run: int = 200,
    sleep_between: float = 1.0,
    overwrite: bool = False,
    save_every: int | None = None,
    save_prefix: str | None = None,
    max_core_per_subsection: int = 3,
) -> int:
    """
    Assign a local role r in {core, non-core} for each entity using the LLM.

    Stores:
        node["role"] = "core" or "non-core"

    Strategy:
    - Use local subsection and sibling entities as context for each decision.
    - Strong prior toward NON_CORE.
    - After labeling, cap the number of core entities per subsection to
      max_core_per_subsection by keeping the most central ones.

    If save_every and save_prefix are set, save the graph after every
    save_every labeled entities by overwriting save_prefix.
    """
    g = kg.g
    entities = kg.nodes_by_layer(NodeLayer.ENTITY)
    subsec_to_entities = _build_subsection_entity_map(kg)

    labeled = 0

    # First pass: LLM labeling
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

        # Find a local topic (subsection) and sibling entities for context
        topic_name: str | None = None
        neighbor_names: List[str] = []

        local_parents: List[str] = []
        for parent, _, d in g.in_edges(eid, data=True):
            if (
                d.get("kind") == "vertical"
                and d.get("edge_type") == VerticalEdgeType.HAS_ENTITY.value
            ):
                local_parents.append(parent)

        if local_parents:
            topic_node = local_parents[0]
            topic_name = g.nodes[topic_node].get("name", str(topic_node))
            sib_ids = subsec_to_entities.get(topic_node, [])
            for sid in sib_ids:
                if sid == eid:
                    continue
                sname = g.nodes[sid].get("name", str(sid))
                neighbor_names.append(sname)

        prompt = make_role_prompt(
            name=name,
            description=desc,
            topic_name=topic_name,
            neighbor_names=neighbor_names,
        )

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

        # Stricter parsing: only accept clean CORE tokens, else default to non-core.
        if out_clean.startswith("CORE"):
            role = "core"
        elif (
            out_clean.startswith("NON_CORE")
            or out_clean.startswith("NON-CORE")
            or out_clean.startswith("NON CORE")
        ):
            role = "non-core"
        else:
            role = "non-core"

        g.nodes[eid]["role"] = role
        labeled += 1
        print(f"[AGGR] Entity {eid} ({name}) labeled as {role} (raw='{out_clean}')")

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

    # Second pass: cap number of core entities per subsection
    if max_core_per_subsection is not None and max_core_per_subsection > 0:
        print(
            f"[AGGR] Enforcing at most {max_core_per_subsection} core entities per subsection"
        )
        _enforce_core_cap_per_subsection(
            kg,
            subsec_to_entities=subsec_to_entities,
            max_core_per_subsection=max_core_per_subsection,
        )

    if (
        labeled > 0
        and save_prefix is not None
        and save_every is not None
        and save_every > 0
    ):
        print(f"[AGGR] Final checkpoint after run to {save_prefix}.*")
        save_graph(kg, save_prefix)

    return labeled


def _enforce_core_cap_per_subsection(
    kg: TreeKGGraph,
    subsec_to_entities: Dict[str, List[str]],
    max_core_per_subsection: int,
) -> None:
    """
    For each subsection, if more than max_core_per_subsection entities are core,
    keep only the most central ones and downgrade the rest to non-core.

    Centrality heuristic:
    - higher degree in the entity subgraph
    - if tie, longer description wins
    """
    g = kg.g
    total_downgraded = 0

    for subsec, ents in subsec_to_entities.items():
        core_ents = [eid for eid in ents if g.nodes[eid].get("role") == "core"]
        if len(core_ents) <= max_core_per_subsection:
            continue

        # Rank core entities
        def score(eid: str) -> tuple[int, int]:
            deg = g.degree[eid]
            desc = (
                g.nodes[eid].get("description")
                or g.nodes[eid].get("summary")
                or ""
            )
            return deg, len(desc)

        core_ents_sorted = sorted(core_ents, key=score, reverse=True)
        keep = set(core_ents_sorted[:max_core_per_subsection])
        drop = [eid for eid in core_ents_sorted[max_core_per_subsection:]]

        for eid in drop:
            g.nodes[eid]["role"] = "non-core"
            total_downgraded += 1

        sub_name = g.nodes[subsec].get("name", str(subsec))
        print(
            f"[AGGR] Subsection '{sub_name}' had {len(core_ents)} core entities, "
            f"kept {len(keep)}, downgraded {len(drop)} to non-core"
        )

    print(f"[AGGR] Total core entities downgraded after cap: {total_downgraded}")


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
