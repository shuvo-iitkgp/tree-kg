# src/treekg/summarize.py

from __future__ import annotations
from typing import List
import time

from src.treekg.graph import TreeKGGraph, NodeLayer
from src.treekg.llm_interface import call_llm


def make_leaf_prompt(node_name: str, raw_text: str, max_words: int = 80) -> str:
    return f"""
You are summarizing a subsection of an artificial intelligence / machine learning textbook.

Node title: {node_name}

Text:
\"\"\"{raw_text}\"\"\"

Task:
Write a concise summary of this text in at most {max_words} words.
Keep the main concepts and definitions.
Do not add new information.
"""


def make_parent_prompt(node_name: str, child_summaries: List[str], max_words: int = 120) -> str:
    joined = "\n\n".join(child_summaries)
    return f"""
You are summarizing a higher level textbook node from its children summaries.

Parent node title: {node_name}

Children summaries:
\"\"\"{joined}\"\"\"

Task:
Write a higher level summary for the parent node in at most {max_words} words.
Capture the main themes that unify the children.
Avoid low level details and repetition.
Do not add new information.
"""


def bottom_up_summarize(
    kg: TreeKGGraph,
    model: str = "llama-3.1-8b-instant",
    overwrite_existing: bool = False,
    max_nodes_per_run: int = 30,
    sleep_between: float = 1.5,
) -> None:
    """
    Summarize at most max_nodes_per_run nodes in this call.

    This avoids slamming the API. Run this script multiple times.
    Already summarized nodes are skipped if overwrite_existing is False.
    """
    g = kg.g

    # deepest layer first
    all_layers = sorted(
        {d.get("layer") for _, d in g.nodes(data=True) if d.get("layer") is not None},
        reverse=True,
    )

    summarized_count = 0

    for layer in all_layers:
        nodes_at_layer = [n for n, d in g.nodes(data=True) if d.get("layer") == layer]

        for n in nodes_at_layer:
            if summarized_count >= max_nodes_per_run:
                print(f"[SUM] Reached max_nodes_per_run = {max_nodes_per_run}, stopping this run.")
                return

            node_data = g.nodes[n]

            # skip if already summarized
            if not overwrite_existing and "summary" in node_data:
                continue

            # vertical children
            children = [
                v
                for _, v, ed in g.out_edges(n, data=True)
                if ed.get("kind") == "vertical"
            ]

            # leaf node
            if not children:
                raw_text = node_data.get("description", "").strip()
                if not raw_text:
                    continue

                # truncate raw text to keep token usage low
                raw_text = raw_text[:2000]

                prompt = make_leaf_prompt(
                    node_name=node_data.get("name", n),
                    raw_text=raw_text,
                    max_words=80,
                )

                summary = call_llm(prompt, model=model, max_tokens=160)
                g.nodes[n]["summary"] = summary.strip()
                summarized_count += 1
                print(f"[SUM] Leaf summarized: {n}")
                time.sleep(sleep_between)
            else:
                # internal node: summarize over child summaries
                child_summaries: List[str] = []
                for c in children:
                    c_data = g.nodes[c]
                    s = c_data.get("summary") or c_data.get("description", "")
                    if s:
                        child_summaries.append(str(s)[:600])  # clip child summaries

                if not child_summaries:
                    continue

                prompt = make_parent_prompt(
                    node_name=node_data.get("name", n),
                    child_summaries=child_summaries,
                    max_words=120,
                )

                summary = call_llm(prompt, model=model, max_tokens=180)
                g.nodes[n]["summary"] = summary.strip()
                summarized_count += 1
                print(f"[SUM] Parent summarized: {n}")
                time.sleep(sleep_between)

    print(f"[SUM] Finished all layers in this run. Total summarized this run: {summarized_count}")
