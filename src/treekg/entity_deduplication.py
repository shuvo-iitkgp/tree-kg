# src/treekg/entity_deduplication.py

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional, Any

import numpy as np

from src.treekg.graph import TreeKGGraph, NodeLayer
from src.treekg.llm_interface import call_llm
from src.treekg.io import save_graph

try:
    import faiss  # type: ignore
except ImportError as e:
    faiss = None


DEDUP_SYSTEM_PROMPT = """
You are an expert in entity normalization and knowledge graphs.

You will be given two entities from the same domain with their names,
aliases and descriptions.

Your job is to judge whether they refer to the same real-world concept
or not.

Treat spelling variants and obvious paraphrases as the same entity.
Treat different levels of granularity as different entities. For example,
"Newton's law of gravitation" is different from "gravity" as a general concept.

Answer with a single token:
- SAME if they refer to the same entity
- DIFFERENT otherwise
""".strip()


def make_dedup_prompt(
    name_a: str,
    desc_a: str,
    aliases_a: List[str],
    name_b: str,
    desc_b: str,
    aliases_b: List[str],
) -> str:
    alias_str_a = ", ".join(aliases_a) if aliases_a else "None"
    alias_str_b = ", ".join(aliases_b) if aliases_b else "None"

    return f"""
Entity A:
  name: {name_a}
  aliases: {alias_str_a}
  description:
\"\"\"{desc_a}\"\"\"

Entity B:
  name: {name_b}
  aliases: {alias_str_b}
  description:
\"\"\"{desc_b}\"\"\"

Question:
Do Entity A and Entity B refer to the same underlying concept?

Answer with EXACTLY one token:
SAME
or
DIFFERENT
""".strip()


@dataclass
class DedupStats:
    num_entities: int
    num_with_emb: int
    num_candidates: int
    num_pairs_checked: int
    num_unions: int
    num_classes_before: int
    num_classes_after: int


class UnionFind:
    def __init__(self, items: List[str]) -> None:
        self.parent: Dict[str, str] = {x: x for x in items}
        self.size: Dict[str, int] = {x: 1 for x in items}

    def find(self, x: str) -> str:
        # path compression
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> bool:
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return False
        # union by size
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]
        return True

    def num_classes(self) -> int:
        reps = {self.find(x) for x in self.parent.keys()}
        return len(reps)

    def classes(self) -> Dict[str, List[str]]:
        groups: Dict[str, List[str]] = {}
        for x in self.parent.keys():
            r = self.find(x)
            groups.setdefault(r, []).append(x)
        return groups


def _build_entity_matrix(
    kg: TreeKGGraph,
) -> Tuple[List[str], np.ndarray]:
    """
    Collect ENTITY nodes that have embeddings and return:
        ids, matrix (n_entities, dim)
    """
    g = kg.g
    entity_ids = kg.nodes_by_layer(NodeLayer.ENTITY)

    ids: List[str] = []
    vecs: List[List[float]] = []

    for eid in entity_ids:
        data = g.nodes[eid]
        emb = data.get("embedding")
        if emb is None:
            continue
        if not isinstance(emb, list):
            continue
        ids.append(eid)
        vecs.append(emb)

    if not ids:
        return [], np.zeros((0, 0), dtype="float32")

    mat = np.asarray(vecs, dtype="float32")
    return ids, mat


def _build_faiss_index(mat: np.ndarray) -> Any:
    if faiss is None:
        raise RuntimeError(
            "faiss is not installed. Install faiss to use entity deduplication."
        )

    n, d = mat.shape
    if n == 0:
        raise ValueError("No embeddings provided to build FAISS index.")
    index = faiss.IndexFlatL2(d)
    index.add(mat)
    return index


def _collect_candidate_pairs(
    kg: TreeKGGraph,
    entity_ids: List[str],
    mat: np.ndarray,
    k: int,
    threshold: float,
    same_role_only: bool,
) -> List[Tuple[str, str, float]]:
    """
    Use FAISS k-NN search to collect candidate dedup pairs.

    Returns list of (eid_i, eid_j, dist) sorted by increasing dist.
    """
    if mat.shape[0] == 0:
        return []

    g = kg.g
    index = _build_faiss_index(mat)

    # search self + k nearest neighbors, then skip self
    k_eff = min(k + 1, len(entity_ids))
    D, I = index.search(mat, k_eff)

    candidates: List[Tuple[str, str, float]] = []

    for i, eid in enumerate(entity_ids):
        role_i = g.nodes[eid].get("role")
        for rank in range(k_eff):
            j = int(I[i, rank])
            if j < 0:
                continue
            if j == i:
                continue

            eid_j = entity_ids[j]
            # symmetric pruning: enforce ordered pair (min, max)
            if eid_j <= eid:
                continue

            role_j = g.nodes[eid_j].get("role")

            if same_role_only:
                if role_i is None or role_j is None:
                    continue
                if role_i != role_j:
                    continue

            dist = float(D[i, rank])
            if dist >= threshold:
                continue

            candidates.append((eid, eid_j, dist))

    # sort by increasing distance (closest first)
    candidates.sort(key=lambda t: t[2])
    return candidates


def _llm_same_entity(
    kg: TreeKGGraph,
    eid_a: str,
    eid_b: str,
    model: str,
) -> bool:
    g = kg.g
    da = g.nodes[eid_a]
    db = g.nodes[eid_b]

    name_a = da.get("name", eid_a)
    name_b = db.get("name", eid_b)
    desc_a = (
        da.get("description")
        or da.get("summary")
        or da.get("raw_text")
        or ""
    ).strip()
    desc_b = (
        db.get("description")
        or db.get("summary")
        or db.get("raw_text")
        or ""
    ).strip()
    aliases_a = da.get("aliases") or []
    aliases_b = db.get("aliases") or []

    if not isinstance(aliases_a, list):
        aliases_a = [str(aliases_a)]
    if not isinstance(aliases_b, list):
        aliases_b = [str(aliases_b)]

    prompt = make_dedup_prompt(
        name_a=name_a,
        desc_a=desc_a,
        aliases_a=aliases_a,
        name_b=name_b,
        desc_b=desc_b,
        aliases_b=aliases_b,
    )

    out = call_llm(
        prompt=prompt,
        system_prompt=DEDUP_SYSTEM_PROMPT,
        model=model,
        max_tokens=8,
        temperature=0.0,
    )

    ans = out.strip().upper()
    if "SAME" in ans and "DIFFERENT" not in ans:
        return True
    if ans == "SAME":
        return True
    return False


def entity_deduplication(
    kg: TreeKGGraph,
    model: str = "llama-3.1-8b-instant",
    k_neighbors: int = 20,
    threshold: float = 0.55,
    same_role_only: bool = True,
    max_pairs_to_check: Optional[int] = None,
    sleep_between: float = 1.0,
    save_every: Optional[int] = None,
    save_prefix: Optional[str] = None,
) -> DedupStats:
    """
    Perform entity deduplication as in Tree-KG Section 3.3.4.

    Steps:
    1. Use entity embeddings to build a FAISS index.
    2. For each entity, retrieve k nearest neighbors.
    3. Keep candidate pairs with dist < threshold and same local role r.
    4. Sort candidates by increasing distance.
    5. For each candidate pair, ask the LLM if they are the same entity.
       If SAME, merge their equivalence classes in a union-find structure.
    6. Write canonical representative id back to nodes as 'canonical_entity_id'.

    Returns DedupStats with basic counts.
    """
    g = kg.g
    all_entities = kg.nodes_by_layer(NodeLayer.ENTITY)
    num_entities = len(all_entities)

    ids, mat = _build_entity_matrix(kg)
    num_with_emb = len(ids)
    if num_with_emb == 0:
        print("[DEDUP] No entities with embeddings. Skipping deduplication.")
        return DedupStats(
            num_entities=num_entities,
            num_with_emb=0,
            num_candidates=0,
            num_pairs_checked=0,
            num_unions=0,
            num_classes_before=num_entities,
            num_classes_after=num_entities,
        )

    print(f"[DEDUP] Total entities: {num_entities}")
    print(f"[DEDUP] Entities with embeddings: {num_with_emb}")

    candidates = _collect_candidate_pairs(
        kg=kg,
        entity_ids=ids,
        mat=mat,
        k=k_neighbors,
        threshold=threshold,
        same_role_only=same_role_only,
    )
    num_candidates = len(candidates)
    print(f"[DEDUP] Candidate pairs after thresholding: {num_candidates}")

    uf = UnionFind(ids)
    num_classes_before = uf.num_classes()

    pairs_checked = 0
    unions = 0

    for idx, (eid_a, eid_b, dist) in enumerate(candidates):
        if max_pairs_to_check is not None and pairs_checked >= max_pairs_to_check:
            print(
                f"[DEDUP] Reached max_pairs_to_check = {max_pairs_to_check}. Stopping."
            )
            break

        # quick skip if already same class
        if uf.find(eid_a) == uf.find(eid_b):
            continue

        try:
            is_same = _llm_same_entity(kg, eid_a, eid_b, model=model)
        except Exception as e:
            print(f"[DEDUP] LLM error for pair {eid_a}, {eid_b}: {e}")
            continue

        pairs_checked += 1

        if is_same:
            merged = uf.union(eid_a, eid_b)
            if merged:
                unions += 1
                print(
                    f"[DEDUP] SAME: merged {eid_a} and {eid_b} at dist={dist:.4f}"
                )
        else:
            print(
                f"[DEDUP] DIFFERENT: kept {eid_a} and {eid_b} separate at dist={dist:.4f}"
            )

        if (
            save_every is not None
            and save_every > 0
            and save_prefix is not None
            and pairs_checked % save_every == 0
        ):
            # checkpoint current canonical mapping
            _write_canonical_ids(kg, uf)
            print(
                f"[DEDUP] Checkpoint after {pairs_checked} LLM checks to {save_prefix}.*"
            )
            save_graph(kg, save_prefix)

        if sleep_between > 0:
            time.sleep(sleep_between)

    # final mapping
    _write_canonical_ids(kg, uf)
    num_classes_after = uf.num_classes()

    print("[DEDUP] Summary:")
    print(f"  total entities        : {num_entities}")
    print(f"  with embeddings       : {num_with_emb}")
    print(f"  candidate pairs       : {num_candidates}")
    print(f"  pairs checked by LLM  : {pairs_checked}")
    print(f"  successful unions     : {unions}")
    print(f"  classes before        : {num_classes_before}")
    print(f"  classes after         : {num_classes_after}")

    return DedupStats(
        num_entities=num_entities,
        num_with_emb=num_with_emb,
        num_candidates=num_candidates,
        num_pairs_checked=pairs_checked,
        num_unions=unions,
        num_classes_before=num_classes_before,
        num_classes_after=num_classes_after,
    )


def _write_canonical_ids(kg: TreeKGGraph, uf: UnionFind) -> None:
    """
    For each entity, write its canonical representative to node["canonical_entity_id"].
    Canonical is the union-find representative id.
    """
    g = kg.g
    for eid in kg.nodes_by_layer(NodeLayer.ENTITY):
        rep = uf.find(eid)
        g.nodes[eid]["canonical_entity_id"] = rep
