# src/treekg/explicit_kg.py

from __future__ import annotations

import itertools
import json
import random
import time
from typing import Any, Dict, List, Tuple, Optional

from src.treekg.graph import (
    TreeKGGraph,
    NodeLayer,
    KGNode,
    VerticalEdgeType,
    HorizontalEdgeType,
)
from src.treekg.llm_interface import call_llm


ENTITY_SYSTEM_PROMPT = """You are a subject matter expert specializing in entity and relationship extraction.

Users will provide a chapter or subsection summary from a subject-specific textbook. Your job is to extract entities closely related to that subject, in JSON format.

Constraints:
- Entities should be concise, specific, and strongly relevant to the subject.
- Different names for the same entity must be merged into the 'alias' field.
- Extracted entities should be noun phrases.
- Output must be valid JSON and follow the exact template.

Output template:
{
  "entities": [
    {
      "name": "Entity Name",
      "alias": ["Alias 1", "Alias 2"],
      "type": "Entity Type",
      "raw_content": "Original text describing the entity"
    }
  ]
}
"""

RELATION_SYSTEM_PROMPT = """You are a subject matter expert in knowledge graph construction.

You will receive a subsection title, its summary, and a list of entities. You must infer meaningful relations between entities based only on the given summary.

Only output relations that are clearly supported by the summary. Do not invent new entities or facts beyond the text.
"""


def _make_entity_prompt(node_title: str, summary: str) -> str:
    return f"""Chapter or subsection title: {node_title}

Summary:
\"\"\"{summary}\"\"\"

Task:
Extract entities closely related to this subject in JSON format.

Follow all constraints:
- Entities should be concise, specific, and strongly relevant to the subject.
- Different names for the same entity must be merged into the 'alias' field.
- Extracted entities should be noun phrases.
- Output must be valid JSON.

Output format:
{{
  "entities": [
    {{
      "name": "Entity Name",
      "alias": ["Alias 1", "Alias 2"],
      "type": "Entity Type",
      "raw_content": "Original text describing the entity"
    }}
  ]
}}

Return only the JSON object. Nothing else.
"""


def _make_relation_prompt(
    node_title: str,
    summary: str,
    entities: List[Dict[str, Any]],
) -> str:
    entity_lines = []
    for e in entities:
        name = e.get("name", "").strip()
        etype = e.get("type", "").strip()
        aliases = e.get("alias") or []
        alias_str = ", ".join(aliases) if aliases else ""
        line = f"- {name}"
        if etype:
            line += f" (type: {etype})"
        if alias_str:
            line += f" [aliases: {alias_str}]"
        entity_lines.append(line)

    entities_block = "\n".join(entity_lines)

    return f"""Subsection title: {node_title}

Subsection summary:
\"\"\"{summary}\"\"\"

Extracted entities:
{entities_block}

Task:
Infer important relations between pairs of entities based only on this summary.

Return a JSON object with the following structure:
{{
  "relations": [
    {{
      "source": "Entity Name A",
      "target": "Entity Name B",
      "type": "Relation type phrase"
    }}
  ]
}}

Rules:
- Only use entity names from the list above.
- Only include relations that are directly or strongly implied by the summary.
- Use short, clear relation type phrases (for example: "is a special case of", "depends on", "is defined by").
- Return valid JSON only, no extra text.
"""


def _safe_json_load(obj: str, key: str) -> List[Dict[str, Any]]:
    """
    Try to parse JSON from LLM output and return obj[key] if it is a list.
    If parsing fails, try a crude bracket-based recovery once.
    """
    obj = obj.strip()
    try:
        data = json.loads(obj)
    except json.JSONDecodeError:
        start = obj.find("{")
        end = obj.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                data = json.loads(obj[start : end + 1])
            except json.JSONDecodeError:
                return []
        else:
            return []
    if not isinstance(data, dict):
        return []
    value = data.get(key, [])
    if not isinstance(value, list):
        return []
    return [x for x in value if isinstance(x, dict)]


def extract_entities_for_subsection(
    kg: TreeKGGraph,
    subsection_id: str,
    model: str = "llama-3.1-8b-instant",
    sleep_between: float = 1.5,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """
    Run entity extraction for a single subsection node and add entity nodes
    plus has_entity edges to the KG.

    Returns:
        (entities_json, entity_node_ids)
    """
    g = kg.g
    node_data = g.nodes[subsection_id]

    if node_data.get("entities_extracted"):
        # already processed
        summary = node_data.get("summary") or node_data.get("description") or ""
        entities_raw = node_data.get("entities_raw_json", "")
        entities = _safe_json_load(entities_raw, "entities") if entities_raw else []
        entity_ids = [
            v
            for _, v, ed in g.out_edges(subsection_id, data=True)
            if ed.get("kind") == "vertical"
            and ed.get("edge_type") == VerticalEdgeType.HAS_ENTITY.value
        ]
        return entities, entity_ids

    summary = node_data.get("summary") or node_data.get("description", "")
    summary = summary.strip()
    if not summary:
        g.nodes[subsection_id]["entities_extracted"] = True
        return [], []

    title = node_data.get("name", subsection_id)

    prompt = _make_entity_prompt(title, summary)
    raw = call_llm(
        prompt,
        system_prompt=ENTITY_SYSTEM_PROMPT,
        model=model,
        max_tokens=512,
    )

    entities = _safe_json_load(raw, "entities")

    entity_node_ids: List[str] = []

    # create entity nodes
    for idx, ent in enumerate(entities):
        name = (ent.get("name") or "").strip()
        if not name:
            continue
        aliases = ent.get("alias") or []
        etype = ent.get("type") or ""
        raw_content = ent.get("raw_content") or ""

        # simple, stable id
        ent_id = f"{subsection_id}::ent::{idx}"

        if ent_id in g.nodes:
            # already exists from a previous run
            entity_node_ids.append(ent_id)
            continue

        kg.add_node(
            KGNode(
                node_id=ent_id,
                layer=NodeLayer.ENTITY,
                name=name,
                description=raw_content,
                attrs={
                    "type": etype,
                    "aliases": aliases,
                    "source_subsection": subsection_id,
                },
            )
        )
        kg.add_vertical_edge(
            parent_id=subsection_id,
            child_id=ent_id,
            edge_type=VerticalEdgeType.HAS_ENTITY,
        )
        entity_node_ids.append(ent_id)

    # mark subsection as processed and stash raw JSON for debugging
    g.nodes[subsection_id]["entities_extracted"] = True
    g.nodes[subsection_id]["entities_raw_json"] = raw

    print(f"[ENT] Subsection {subsection_id} -> {len(entity_node_ids)} entities")
    time.sleep(sleep_between)

    return entities, entity_node_ids


def extract_entity_relations_for_subsection(
    kg: TreeKGGraph,
    subsection_id: str,
    entities: List[Dict[str, Any]],
    entity_node_ids: List[str],
    model: str = "llama-3.1-8b-instant",
    sleep_between: float = 1.5,
) -> None:
    """
    Use LLM to infer entity_related edges between entities in a subsection.
    """
    g = kg.g
    node_data = g.nodes[subsection_id]

    if not entities or len(entity_node_ids) < 2:
        return

    summary = node_data.get("summary") or node_data.get("description", "")
    summary = summary.strip()
    if not summary:
        return

    title = node_data.get("name", subsection_id)

    prompt = _make_relation_prompt(title, summary, entities)
    raw = call_llm(
        prompt,
        system_prompt=RELATION_SYSTEM_PROMPT,
        model=model,
        max_tokens=512,
    )

    relations = _safe_json_load(raw, "relations")
    g.nodes[subsection_id]["entity_relations_raw_json"] = raw

    # map entity name (lowercased) to node id, simple heuristic
    name_to_id: Dict[str, str] = {}
    for nid in entity_node_ids:
        ndata = g.nodes[nid]
        name = (ndata.get("name") or "").strip().lower()
        if name and name not in name_to_id:
            name_to_id[name] = nid


    for rel in relations:
        src_name = (rel.get("source") or "").strip().lower()
        tgt_name = (rel.get("target") or "").strip().lower()
        rel_type = (rel.get("type") or "").strip()

        if not src_name or not tgt_name or src_name == tgt_name:
            continue

        u = name_to_id.get(src_name)
        v = name_to_id.get(tgt_name)
        if not u or not v or u == v:
            continue

        # avoid duplicate entity_related edges 
        exists = any(
            v2 == v
            and d.get("kind") == "horizontal"
            and d.get("edge_type") == HorizontalEdgeType.ENTITY_RELATED.value
            for _, v2, d in g.out_edges(u, data=True)
        )
        if exists:
            continue


        kg.add_horizontal_edge(
            u,
            v,
            edge_type=HorizontalEdgeType.ENTITY_RELATED,
            relation_label=rel_type or None,
        )

    print(
        f"[REL] Subsection {subsection_id} -> {len(relations)} entity relations added"
    )
    time.sleep(sleep_between)


def get_subsections_under_chapter(kg: TreeKGGraph, chapter_id: str) -> List[str]:
    """
    Collect all descendant subsection nodes under a chapter by following
    vertical edges downward.
    """
    g = kg.g
    result: List[str] = []
    queue = [chapter_id]
    visited = set(queue)

    while queue:
        u = queue.pop(0)
        for _, v, ed in g.out_edges(u, data=True):
            if ed.get("kind") != "vertical":
                continue
            if v in visited:
                continue
            visited.add(v)
            layer = g.nodes[v].get("layer")
            if layer == NodeLayer.SUBSECTION.value:
                result.append(v)
            elif layer in {
                NodeLayer.CHAPTER.value,
                NodeLayer.SECTION.value,
            }:
                queue.append(v)

    return result


def build_section_related_edges(kg: TreeKGGraph) -> None:
    """
    Add simple section_related edges between children that share the same parent.
    No LLM needed. This is deterministic and safe to rerun.
    """
    g = kg.g
    count_new = 0

    for parent in g.nodes:
        # children at TOC layers only
        children = [
            v
            for _, v, ed in g.out_edges(parent, data=True)
            if ed.get("kind") == "vertical"
            and g.nodes[v].get("layer") in {
                NodeLayer.CHAPTER.value,
                NodeLayer.SECTION.value,
                NodeLayer.SUBSECTION.value,
            }
        ]
        if len(children) < 2:
            continue

        children = sorted(set(children))
        for u, v in itertools.combinations(children, 2):
            # same layer enforced by add_horizontal_edge
            if g.nodes[u].get("layer") != g.nodes[v].get("layer"):
                continue

            exists = any(
                v2 == v
                and d.get("kind") == "horizontal"
                and d.get("edge_type") == HorizontalEdgeType.SECTION_RELATED.value
                for _, v2, d in g.out_edges(u, data=True)
            )
            if exists:
                continue


            kg.add_horizontal_edge(
                u,
                v,
                edge_type=HorizontalEdgeType.SECTION_RELATED,
                relation_label=None,
            )
            count_new += 1

    print(f"[SEC] Added {count_new} section_related edges")


def run_explicit_kg_batch(
    kg: TreeKGGraph,
    model: str = "llama-3.1-8b-instant",
    max_chapters_per_run: int = 3,
    sleep_between: float = 1.5,
    save_callback: Optional[callable] = None,
) -> None:
    """
    Process all chapters, but in batches.

    In each run:
    - Iterate through all chapter nodes.
    - Skip chapters whose subsections already have entities_extracted = True.
    - For each new chapter, process all its subsections:
        * extract entities
        * extract entity relations
    - After each chapter, optionally call save_callback(kg).

    max_chapters_per_run controls how many chapters are processed in one call.
    Re-running this function will continue from where you stopped.
    """
    g = kg.g
    chapters = sorted(kg.nodes_by_layer(NodeLayer.CHAPTER))

    chapters_processed = 0

    for chap_id in chapters:
        subsecs = get_subsections_under_chapter(kg, chap_id)
        if not subsecs:
            continue

        # check if all subsections already processed
        if all(g.nodes[s].get("entities_extracted") for s in subsecs):
            continue

        print(
            f"[BATCH] Processing chapter {chap_id} with {len(subsecs)} subsections"
        )

        for sub_id in subsecs:
            entities, ent_ids = extract_entities_for_subsection(
                kg,
                sub_id,
                model=model,
                sleep_between=sleep_between,
            )
            if entities and ent_ids:
                extract_entity_relations_for_subsection(
                    kg,
                    sub_id,
                    entities=entities,
                    entity_node_ids=ent_ids,
                    model=model,
                    sleep_between=sleep_between,
                )

        chapters_processed += 1

        if save_callback is not None:
            save_callback(kg)

        if chapters_processed >= max_chapters_per_run:
            print(
                f"[BATCH] Reached max_chapters_per_run = {max_chapters_per_run}. Stopping."
            )
            break

    # section_related edges can be rebuilt every time, safe and cheap
    build_section_related_edges(kg)


def print_basic_stats(kg: TreeKGGraph) -> None:
    """
    Print simple sanity checks:
    - Node counts per layer.
    - Average degree per layer.
    """
    g = kg.g

    print("=== Node counts by layer ===")
    for layer in NodeLayer:
        nodes = kg.nodes_by_layer(layer)
        print(f"{layer.name}: {len(nodes)}")

    print("=== Degree stats by layer ===")
    for layer in NodeLayer:
        nodes = kg.nodes_by_layer(layer)
        if not nodes:
            continue
        degrees = [g.degree(n) for n in nodes]
        avg_deg = sum(degrees) / len(degrees)
        print(
            f"{layer.name}: min={min(degrees)}, max={max(degrees)}, avg={avg_deg:.2f}"
        )


def sample_entity_neighborhoods(
    kg: TreeKGGraph,
    k: int = 10,
    seed: int = 0,
) -> None:
    """
    Print k random entity nodes and their entity_related neighbors,
    for quick manual sanity checking.
    """
    g = kg.g
    entities = kg.nodes_by_layer(NodeLayer.ENTITY)
    if not entities:
        print("[STATS] No ENTITY nodes present.")
        return

    rng = random.Random(seed)
    if len(entities) <= k:
        sample = entities
    else:
        sample = rng.sample(entities, k)

    print(f"=== Sample of {len(sample)} ENTITY nodes and their relations ===")
    for nid in sample:
        data = g.nodes[nid]
        name = data.get("name")
        etype = data.get("type")
        aliases = data.get("aliases") or []
        print(f"\nEntity node: {nid}")
        print(f"  name    : {name}")
        print(f"  type    : {etype}")
        print(f"  aliases : {aliases}")

        # outgoing entity_related edges
        neighbors: List[Tuple[str, str]] = []
        for u, v, d in g.out_edges(nid, data=True):
            if (
                d.get("kind") == "horizontal"
                and d.get("edge_type") == HorizontalEdgeType.ENTITY_RELATED.value
            ):
                rel_label = d.get("relation_label")
                neighbors.append((v, rel_label))

        if not neighbors:
            print("  relations: none")
        else:
            print("  relations:")
            for v, rel_label in neighbors:
                v_name = g.nodes[v].get("name")
                print(f"    -> {v} ({v_name}) [{rel_label}]")
