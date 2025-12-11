# src/treekg/contextual_conv.py

from __future__ import annotations

import time
from typing import Dict, List, Tuple, Optional

from src.treekg.graph import (
    TreeKGGraph,
    NodeLayer,
    VerticalEdgeType,
    HorizontalEdgeType,
)
from src.treekg.llm_interface import call_llm
from src.treekg.io import save_graph  # NEW


CONV_SYSTEM_PROMPT = """
You are a subject matter expert constructing a domain knowledge graph.

You receive:
- a central entity and its current description,
- a summary of the parent subsection,
- neighboring entities and their relations.

Your job is to write a refined description for the central entity that:
- gives a concise but precise definition,
- uses the subsection summary and neighbors as context,
- explains the role of the entity within this local neighborhood.

Keep it factual. Do not invent new entities or facts that are unsupported by the context.
Use at most the requested number of words.
""".strip()


def _gather_parent_context(
    kg: TreeKGGraph,
    entity_id: str,
) -> Tuple[Optional[str], str, str]:
    """Return (parent_id, parent_title, parent_summary_or_desc)."""
    g = kg.g
    parents: List[str] = []
    for u, v, d in g.in_edges(entity_id, data=True):
        if (
            d.get("kind") == "vertical"
            and d.get("edge_type") == VerticalEdgeType.HAS_ENTITY.value
        ):
            parents.append(u)

    parent_id = parents[0] if parents else None
    if parent_id is None:
        return None, "", ""

    pdata = g.nodes[parent_id]
    title = pdata.get("name", str(parent_id))
    summary = (
        pdata.get("summary")
        or pdata.get("description")
        or pdata.get("raw_text")
        or ""
    )
    return parent_id, title, summary.strip()


def _gather_neighbors(
    kg: TreeKGGraph,
    entity_id: str,
) -> Dict[str, List[str]]:
    """Return neighbor_id -> list of relation labels."""
    g = kg.g
    neighbors: Dict[str, List[str]] = {}

    # outgoing
    for _, v, d in g.out_edges(entity_id, data=True):
        if (
            d.get("kind") == "horizontal"
            and d.get("edge_type") == HorizontalEdgeType.ENTITY_RELATED.value
        ):
            rel = d.get("relation_label") or ""
            if v not in neighbors:
                neighbors[v] = []
            if rel and rel not in neighbors[v]:
                neighbors[v].append(rel)

    # incoming
    for u, _, d in g.in_edges(entity_id, data=True):
        if (
            d.get("kind") == "horizontal"
            and d.get("edge_type") == HorizontalEdgeType.ENTITY_RELATED.value
        ):
            rel = d.get("relation_label") or ""
            if u not in neighbors:
                neighbors[u] = []
            if rel and rel not in neighbors[u]:
                neighbors[u].append(rel)

    return neighbors


def _format_neighbor_block(
    kg: TreeKGGraph,
    neighbors: Dict[str, List[str]],
    max_desc_len: int = 200,
) -> str:
    if not neighbors:
        return "None."

    g = kg.g
    lines: List[str] = []
    for nid, rels in neighbors.items():
        nd = g.nodes[nid]
        nname = nd.get("name", str(nid))
        ndesc = (nd.get("description") or nd.get("summary") or "")[:max_desc_len]
        rel_str = ", ".join(rels) if rels else "related"
        lines.append(f"- {nname} [relations: {rel_str}]\n  {ndesc}")

    return "\n".join(lines)


def make_conv_prompt(
    entity_name: str,
    entity_desc: str,
    parent_title: str,
    parent_summary: str,
    neighbor_blocks: str,
    max_words: int = 120,
) -> str:
    return f"""
Central entity: {entity_name}

Current description:
\"\"\"{entity_desc}\"\"\"

Parent subsection: {parent_title}
Parent summary:
\"\"\"{parent_summary}\"\"\"

Neighboring entities and relations:
{neighbor_blocks}

Task:
Write an improved description of the central entity in at most {max_words} words.

The description must:
- clearly define the entity,
- situate it within the above subsection,
- briefly describe how it interacts with the key neighbors as a coherent whole,
  not as a bullet list.

Do not mention that you are an AI model.
Do not repeat the instructions.
""".strip()


def contextual_convolution(
    kg: TreeKGGraph,
    model: str = "llama-3.1-8b-instant",
    max_entities_per_run: int = 200,
    sleep_between: float = 1.5,
    max_words: int = 120,
    skip_if_updated: bool = True,
    save_every: Optional[int] = None,
    save_prefix: Optional[str] = None,
) -> int:
    """
    Perform one contextual based convolution step.

    For each entity v with neighbors N(v), update its description:
        h_v_new = conv(h_v, {h_u: u in N(v)})

    If save_every and save_prefix are set, save the graph after every
    save_every updated entities by overwriting save_prefix.

    Returns number of entities updated in this run.
    """
    g = kg.g
    entities = kg.nodes_by_layer(NodeLayer.ENTITY)

    updated = 0
    for eid in entities:
        if updated >= max_entities_per_run:
            break

        ndata = g.nodes[eid]
        if skip_if_updated and ndata.get("conv_updated"):
            continue

        name = ndata.get("name", str(eid))
        desc = (ndata.get("description") or "").strip()

        parent_id, parent_title, parent_summary = _gather_parent_context(kg, eid)
        neighbors = _gather_neighbors(kg, eid)
        neighbor_block = _format_neighbor_block(kg, neighbors)

        prompt = make_conv_prompt(
            entity_name=name,
            entity_desc=desc,
            parent_title=parent_title,
            parent_summary=parent_summary,
            neighbor_blocks=neighbor_block,
            max_words=max_words,
        )

        try:
            new_desc = call_llm(
                prompt=prompt,
                model=model,
                system_prompt=CONV_SYSTEM_PROMPT,
                max_tokens=256,
                temperature=0.2,
            )
        except Exception as e:
            print(f"[CONV] LLM error for entity {eid}: {e}")
            continue

        g.nodes[eid]["description_conv_old"] = desc
        g.nodes[eid]["description"] = new_desc.strip()
        g.nodes[eid]["conv_updated"] = True

        updated += 1
        print(f"[CONV] Updated entity {eid} ({name})")

        # checkpoint
        if (
            save_every is not None
            and save_every > 0
            and save_prefix is not None
            and updated % save_every == 0
        ):
            print(f"[CONV] Checkpoint after {updated} entities to {save_prefix}.*")
            save_graph(kg, save_prefix)

        if sleep_between > 0:
            time.sleep(sleep_between)

    print(f"[CONV] Total entities updated this run: {updated}")

    # final safety save if we did any updates and user gave a prefix
    if (
        updated > 0
        and save_prefix is not None
        and (save_every is not None and save_every > 0)
    ):
        print(f"[CONV] Final checkpoint after run to {save_prefix}.*")
        save_graph(kg, save_prefix)

    return updated
