# src/treekg/structure_integration.py

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import math
import numpy as np
import networkx as nx

from src.treekg.graph import (
    TreeKGGraph,
    NodeLayer,
    VerticalEdgeType,
    HorizontalEdgeType,
)

try:
    import faiss  # type: ignore
except ImportError:
    faiss = None


# -----------------------------
# Config / stats
# -----------------------------

@dataclass
class IntegrationConfig:
    # cosine threshold for entity overlap (embeddings assumed L2-normalized)
    overlap_cosine_thresh: float = 0.92

    # if roles exist, only merge if same role; if roles missing, ignore role
    require_same_role_if_present: bool = True

    # how many nearest neighbors to search per new entity (FAISS)
    faiss_k: int = 15

    # graph-coloring / labeling behavior
    prefer_anchor_labels: bool = True

    # when linking isolated components, we attach all entities under the chosen subsection
    link_isolated_attach_all: bool = True


@dataclass
class IntegrationStats:
    num_new_nodes_added: int = 0
    num_new_edges_added: int = 0
    num_entity_overlaps_merged: int = 0
    num_components_total: int = 0
    num_components_anchored: int = 0
    num_components_isolated: int = 0
    num_isolated_components_linked: int = 0
    num_entities_relabelled: int = 0


# -----------------------------
# Helpers: embeddings + similarity
# -----------------------------

def _is_entity_node(g: nx.MultiDiGraph, nid: str) -> bool:
    return g.nodes[nid].get("layer") == NodeLayer.ENTITY.value


def _get_embedding(g: nx.MultiDiGraph, nid: str) -> Optional[np.ndarray]:
    emb = g.nodes[nid].get("embedding")
    if not isinstance(emb, list) or not emb:
        return None
    try:
        v = np.asarray(emb, dtype=np.float32)
        return v
    except Exception:
        return None


def _cosine_from_normalized(a: np.ndarray, b: np.ndarray) -> float:
    # if already normalized, cosine == dot
    return float(np.dot(a, b))


def _l2_normalize_inplace(mat: np.ndarray) -> np.ndarray:
    if mat.size == 0:
        return mat
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return mat / norms


def _entity_subsection_id(kg: TreeKGGraph, eid: str) -> Optional[str]:
    """
    Best-effort: use node["source_subsection"], else climb via vertical parents until SUBSECTION.
    This matches the logic you used in edge_prediction.py. :contentReference[oaicite:3]{index=3}
    """
    g = kg.g
    nd = g.nodes[eid]
    src = nd.get("source_subsection")
    if isinstance(src, str) and src:
        return src

    # climb up
    cur = [eid]
    seen = set(cur)
    for _ in range(8):
        nxt: List[str] = []
        for x in cur:
            for p, _, ed in g.in_edges(x, data=True):
                if ed.get("kind") != "vertical":
                    continue
                if p in seen:
                    continue
                if g.nodes[p].get("layer") == NodeLayer.SUBSECTION.value:
                    return p
                seen.add(p)
                nxt.append(p)
        cur = nxt
        if not cur:
            break
    return None


def _entity_role(g: nx.MultiDiGraph, eid: str) -> Optional[str]:
    r = g.nodes[eid].get("role")
    if isinstance(r, str) and r:
        return r.strip().lower()
    return None


# -----------------------------
# Helpers: copying graph content
# -----------------------------

def _copy_nodes_and_edges_into(
    base: TreeKGGraph,
    new: TreeKGGraph,
    origin_tag: str = "new",
) -> Tuple[int, int]:
    """
    Adds all nodes/edges from `new` into `base`.
    Marks imported nodes with node["origin"] = origin_tag unless already present.
    """
    gb = base.g
    gn = new.g

    nodes_added = 0
    edges_added = 0

    for nid, nd in gn.nodes(data=True):
        if nid not in gb.nodes:
            gb.add_node(nid, **nd)
            gb.nodes[nid]["origin"] = origin_tag
            nodes_added += 1
        else:
            # structured merge case: same IDs. Keep base attrs, but you can optionally fill missing.
            for k, v in nd.items():
                if k not in gb.nodes[nid]:
                    gb.nodes[nid][k] = v

    # MultiDiGraph edges: preserve keys; easiest is to add as fresh edges (keys will be assigned).
    def _edge_sig(u: str, v: str, ed: dict) -> tuple:
        # turn edge attrs into a stable, hashable signature
        return (u, v, tuple(sorted(ed.items())))

    existing_sigs = set()
    for u, v, ed2 in gb.edges(data=True):
        existing_sigs.add(_edge_sig(u, v, ed2))

    for u, v, ed in gn.edges(data=True):
        if u not in gb.nodes or v not in gb.nodes:
            continue

        sig = _edge_sig(u, v, ed)
        if sig in existing_sigs:
            continue

        gb.add_edge(u, v, **ed)
        existing_sigs.add(sig)
        edges_added += 1



    return nodes_added, edges_added


# -----------------------------
# Entity overlap detection (FAISS if available)
# -----------------------------

def _collect_entity_matrix(
    g: nx.MultiDiGraph,
    ids: List[str],
) -> Tuple[List[str], np.ndarray]:
    kept: List[str] = []
    vecs: List[np.ndarray] = []
    for nid in ids:
        emb = _get_embedding(g, nid)
        if emb is None:
            continue
        kept.append(nid)
        vecs.append(emb)
    if not kept:
        return [], np.zeros((0, 0), dtype=np.float32)
    mat = np.vstack(vecs).astype(np.float32)
    return kept, mat


def _faiss_search_ip(
    base_ids: List[str],
    base_mat: np.ndarray,
    query_ids: List[str],
    query_mat: np.ndarray,
    k: int,
) -> List[List[Tuple[str, float]]]:
    """
    Inner product (dot) search; if vectors normalized, this is cosine similarity.
    Returns for each query: list of (base_id, score) sorted desc by score.
    """
    if faiss is None:
        raise RuntimeError("faiss not installed. Install faiss-cpu or faiss-gpu to use fast overlap search.")

    if base_mat.size == 0 or query_mat.size == 0:
        return [[] for _ in query_ids]

    d = base_mat.shape[1]
    index = faiss.IndexFlatIP(d)
    index.add(base_mat)

    k_eff = min(k, len(base_ids))
    scores, idxs = index.search(query_mat, k_eff)

    out: List[List[Tuple[str, float]]] = []
    for i in range(len(query_ids)):
        cur: List[Tuple[str, float]] = []
        for j in range(k_eff):
            bi = int(idxs[i, j])
            if bi < 0:
                continue
            cur.append((base_ids[bi], float(scores[i, j])))
        out.append(cur)
    return out


def find_overlapping_entity_pairs(
    kg: TreeKGGraph,
    new_entity_ids: List[str],
    base_entity_ids: List[str],
    cfg: IntegrationConfig,
) -> List[Tuple[str, str, float]]:
    """
    Returns list of (base_eid, new_eid, cosine) to merge, highest cosine first.
    """
    g = kg.g

    # Build matrices
    base_ids, base_mat = _collect_entity_matrix(g, base_entity_ids)
    new_ids, new_mat = _collect_entity_matrix(g, new_entity_ids)

    if not base_ids or not new_ids:
        return []

    # Normalize for cosine-as-dot safety
    base_mat = _l2_normalize_inplace(base_mat)
    new_mat = _l2_normalize_inplace(new_mat)

    pairs: List[Tuple[str, str, float]] = []

    if faiss is not None:
        nbrs = _faiss_search_ip(base_ids, base_mat, new_ids, new_mat, k=cfg.faiss_k)
        for qi, cand in enumerate(nbrs):
            new_eid = new_ids[qi]
            new_role = _entity_role(g, new_eid)
            for base_eid, cos in cand:
                if cos < cfg.overlap_cosine_thresh:
                    continue
                if cfg.require_same_role_if_present:
                    base_role = _entity_role(g, base_eid)
                    # only enforce if both exist
                    if base_role is not None and new_role is not None and base_role != new_role:
                        continue
                pairs.append((base_eid, new_eid, float(cos)))
    else:
        # fallback: brute force (slow)
        for i, new_eid in enumerate(new_ids):
            a = new_mat[i]
            new_role = _entity_role(g, new_eid)
            for j, base_eid in enumerate(base_ids):
                b = base_mat[j]
                cos = _cosine_from_normalized(a, b)
                if cos < cfg.overlap_cosine_thresh:
                    continue
                if cfg.require_same_role_if_present:
                    base_role = _entity_role(g, base_eid)
                    if base_role is not None and new_role is not None and base_role != new_role:
                        continue
                pairs.append((base_eid, new_eid, float(cos)))

    pairs.sort(key=lambda x: x[2], reverse=True)

    # Ensure each new entity maps to at most one base (greedy)
    used_new: Set[str] = set()
    used_base: Set[str] = set()
    out: List[Tuple[str, str, float]] = []
    for b, n, c in pairs:
        if n in used_new:
            continue
        # allow many new -> one base if you want; but merging many into one can be messy.
        # keep it 1-1 for stability.
        if b in used_base:
            continue
        used_new.add(n)
        used_base.add(b)
        out.append((b, n, c))
    return out


# -----------------------------
# Merging nodes (redirect edges)
# -----------------------------

def merge_nodes(
    kg: TreeKGGraph,
    keep_id: str,
    drop_id: str,
) -> None:
    """
    Merge drop_id into keep_id:
    - redirect all in/out edges from drop to keep
    - copy over some metadata (aliases, merged_from)
    - remove drop_id
    """
    g = kg.g
    if keep_id == drop_id:
        return
    if keep_id not in g.nodes or drop_id not in g.nodes:
        return

    keep = g.nodes[keep_id]
    drop = g.nodes[drop_id]

    # preserve original subsection labels: keep's attrs win by default
    # but track provenance
    mf = keep.get("merged_from")
    if not isinstance(mf, list):
        mf = []
    mf.append(drop_id)
    keep["merged_from"] = mf

    # merge aliases if present
    a_keep = keep.get("aliases")
    a_drop = drop.get("aliases")
    if isinstance(a_keep, list) or isinstance(a_drop, list):
        aset: Set[str] = set()
        if isinstance(a_keep, list):
            aset.update([str(x) for x in a_keep if x])
        if isinstance(a_drop, list):
            aset.update([str(x) for x in a_drop if x])
        keep["aliases"] = sorted(aset)

    # redirect incoming edges
    in_edges = list(g.in_edges(drop_id, keys=True, data=True))
    for u, _, k, d in in_edges:
        if u == keep_id:
            continue
        g.add_edge(u, keep_id, **d)

    # redirect outgoing edges
    out_edges = list(g.out_edges(drop_id, keys=True, data=True))
    for _, v, k, d in out_edges:
        if v == keep_id:
            continue
        g.add_edge(keep_id, v, **d)

    # remove drop node (and all attached edges)
    g.remove_node(drop_id)


# -----------------------------
# Components + labeling (graph coloring-ish heuristic)
# -----------------------------

def _entity_adjacency_undirected_entity_graph(kg: TreeKGGraph, entity_ids: List[str]) -> nx.Graph:
    """
    Build an undirected simple graph over the given entity ids using:
    - horizontal entity_related
    - vertical has_subordinate (core -> non-core) (treat as undirected constraint)
    """
    g = kg.g
    H = nx.Graph()
    H.add_nodes_from(entity_ids)

    entity_set = set(entity_ids)

    for u, v, d in g.edges(data=True):
        if u not in entity_set or v not in entity_set:
            continue

        kind = d.get("kind")
        et = d.get("edge_type")

        if kind == "horizontal" and et == HorizontalEdgeType.ENTITY_RELATED.value:
            H.add_edge(u, v)
        elif kind == "vertical" and et == VerticalEdgeType.HAS_SUBORDINATE.value:
            H.add_edge(u, v)

    return H


def _connected_entity_components(kg: TreeKGGraph, new_entity_ids: List[str]) -> List[Set[str]]:
    H = _entity_adjacency_undirected_entity_graph(kg, new_entity_ids)
    comps = [set(c) for c in nx.connected_components(H)]
    comps.sort(key=lambda s: (-len(s), sorted(s)[0] if s else ""))
    return comps


def _anchors_for_component(kg: TreeKGGraph, comp: Set[str]) -> Dict[str, str]:
    """
    Anchors = entities in comp that were merged into base OR already have a source_subsection from base.
    Returns mapping eid -> subsection_id.
    """
    out: Dict[str, str] = {}
    for eid in comp:
        sub = _entity_subsection_id(kg, eid)
        if isinstance(sub, str) and sub:
            out[eid] = sub
    return out


def _propagate_labels_min_conflicts(
    kg: TreeKGGraph,
    comp: Set[str],
    anchors: Dict[str, str],
) -> Dict[str, str]:
    """
    Cheap “graph coloring to minimize cross-subsection edges” heuristic:
    - fixed labels for anchor nodes
    - iterative majority-vote propagation on the entity adjacency graph
    - ties broken by nearest-anchor cosine similarity
    """
    g = kg.g
    H = _entity_adjacency_undirected_entity_graph(kg, list(comp))

    labels: Dict[str, str] = dict(anchors)

    # precompute anchor embeddings
    anchor_items: List[Tuple[str, str, np.ndarray]] = []
    for a, sub in anchors.items():
        emb = _get_embedding(g, a)
        if emb is None:
            continue
        anchor_items.append((a, sub, emb))

    def nearest_anchor_sub(eid: str) -> Optional[str]:
        e = _get_embedding(g, eid)
        if e is None or not anchor_items:
            return None
        best_sub = None
        best = -1e9
        for _, sub, ae in anchor_items:
            # assume normalized
            c = float(np.dot(_l2_normalize_inplace(e.reshape(1, -1))[0], _l2_normalize_inplace(ae.reshape(1, -1))[0]))
            if c > best:
                best = c
                best_sub = sub
        return best_sub

    # iterative propagation
    nodes = list(comp)
    for _ in range(6):
        changed = 0
        for v in nodes:
            if v in anchors:
                continue
            neigh = list(H.neighbors(v))
            if not neigh:
                continue
            votes: Dict[str, int] = {}
            for u in neigh:
                lab = labels.get(u)
                if not lab:
                    continue
                votes[lab] = votes.get(lab, 0) + 1
            if not votes:
                continue
            # pick top
            best_count = max(votes.values())
            best_labs = [k for k, c in votes.items() if c == best_count]
            if len(best_labs) == 1:
                pick = best_labs[0]
            else:
                pick = nearest_anchor_sub(v) or best_labs[0]
            if labels.get(v) != pick:
                labels[v] = pick
                changed += 1
        if changed == 0:
            break

    # any unlabeled nodes: assign nearest anchor if possible, else leave unset
    for v in comp:
        if v not in labels:
            labels[v] = nearest_anchor_sub(v) or ""

    # drop empties
    labels = {k: v for k, v in labels.items() if v}
    return labels


# -----------------------------
# Isolated component linking via embedding centers
# -----------------------------

def _subsection_entity_centers(kg: TreeKGGraph) -> Dict[str, np.ndarray]:
    """
    For each subsection node, compute mean embedding of its descendant entities (direct HAS_ENTITY and HAS_SUBORDINATE descendants).
    Minimal implementation: direct children entities via vertical edges.
    """
    g = kg.g
    centers: Dict[str, np.ndarray] = {}
    subsecs = kg.nodes_by_layer(NodeLayer.SUBSECTION)

    for sid in subsecs:
        vecs: List[np.ndarray] = []

        for _, v, d in g.out_edges(sid, data=True):
            if d.get("kind") != "vertical":
                continue
            if g.nodes[v].get("layer") != NodeLayer.ENTITY.value:
                continue
            emb = _get_embedding(g, v)
            if emb is not None:
                vecs.append(emb)

        if not vecs:
            continue
        M = np.vstack(vecs).astype(np.float32)
        c = np.mean(M, axis=0, keepdims=False)
        c = _l2_normalize_inplace(c.reshape(1, -1))[0]
        centers[sid] = c

    return centers


def _component_center(kg: TreeKGGraph, comp: Set[str]) -> Optional[np.ndarray]:
    g = kg.g
    vecs: List[np.ndarray] = []
    for eid in comp:
        emb = _get_embedding(g, eid)
        if emb is not None:
            vecs.append(emb)
    if not vecs:
        return None
    M = np.vstack(vecs).astype(np.float32)
    c = np.mean(M, axis=0, keepdims=False)
    c = _l2_normalize_inplace(c.reshape(1, -1))[0]
    return c


def _nearest_subsection_by_center(
    centers: Dict[str, np.ndarray],
    comp_center: np.ndarray,
) -> Optional[str]:
    best = -1e9
    best_sid = None
    for sid, c in centers.items():
        cos = float(np.dot(comp_center, c))
        if cos > best:
            best = cos
            best_sid = sid
    return best_sid


def link_isolated_component_to_subsection(
    kg: TreeKGGraph,
    comp: Set[str],
    subsection_id: str,
    cfg: IntegrationConfig,
) -> int:
    """
    Attach isolated comp under subsection via HAS_ENTITY edges (subsection -> entity).
    Also set node["source_subsection"] for those entities.
    Returns number of vertical edges added.
    """
    g = kg.g
    added = 0

    for eid in comp:
        # skip if already has a subsection
        if _entity_subsection_id(kg, eid) is not None:
            continue
        # ensure layer sanity
        if g.nodes[eid].get("layer") != NodeLayer.ENTITY.value:
            continue

        # add vertical edge: subsection -> entity
        kg.add_vertical_edge(
            parent_id=subsection_id,
            child_id=eid,
            edge_type=VerticalEdgeType.HAS_ENTITY,
        )
        g.nodes[eid]["source_subsection"] = subsection_id
        added += 1

        if not cfg.link_isolated_attach_all:
            break

    return added


# -----------------------------
# Main integration API
# -----------------------------

def run_structure_integration(
    base_kg: TreeKGGraph,
    new_kg: TreeKGGraph,
    cfg: Optional[IntegrationConfig] = None,
) -> Tuple[TreeKGGraph, IntegrationStats]:
    """
    Implements 3.3.6 merge logic at a practical level:

    1) Merge graphs (structured IDs merge naturally; unstructured are appended).
    2) Find overlapping entities (embedding similarity) and merge nodes.
       Retain original subsection labels by keeping base nodes as canonical.
    3) For each connected component of NEW entities:
       - if anchored (has subsection labels through anchors), propagate labels to minimize cross-subsection edges
       - if isolated, link the component to nearest subsection by embedding-center distance.
    """
    cfg = cfg or IntegrationConfig()
    stats = IntegrationStats()

    # Step 0: copy content in
    nodes_added, edges_added = _copy_nodes_and_edges_into(base_kg, new_kg, origin_tag="new")
    stats.num_new_nodes_added += nodes_added
    stats.num_new_edges_added += edges_added

    g = base_kg.g

    # Identify "new entities" after merge
    new_entity_ids = [
        nid for nid, nd in g.nodes(data=True)
        if nd.get("origin") == "new" and _is_entity_node(g, nid)
    ]
    base_entity_ids = [
        nid for nid, nd in g.nodes(data=True)
        if nd.get("origin") != "new" and _is_entity_node(g, nid)
    ]

    # Step 1: overlapping entities merge (new -> base)
    overlaps = find_overlapping_entity_pairs(
        kg=base_kg,
        new_entity_ids=new_entity_ids,
        base_entity_ids=base_entity_ids,
        cfg=cfg,
    )

    # merge in cosine-desc order
    merged_new: Set[str] = set()
    for base_eid, new_eid, cos in overlaps:
        if new_eid in merged_new:
            continue
        if base_eid not in g.nodes or new_eid not in g.nodes:
            continue
        merge_nodes(base_kg, keep_id=base_eid, drop_id=new_eid)
        merged_new.add(new_eid)
        stats.num_entity_overlaps_merged += 1

    # refresh list of new entities after merges
    new_entity_ids = [
        nid for nid, nd in g.nodes(data=True)
        if nd.get("origin") == "new" and _is_entity_node(g, nid)
    ]

    # Step 2: component-wise labeling / linking
    comps = _connected_entity_components(base_kg, new_entity_ids)
    stats.num_components_total = len(comps)

    sub_centers = _subsection_entity_centers(base_kg)

    for comp in comps:
        anchors = _anchors_for_component(base_kg, comp)

        if anchors:
            stats.num_components_anchored += 1
            # propagate labels (graph coloring-ish)
            labels = _propagate_labels_min_conflicts(base_kg, comp, anchors)

            # apply labels
            relabeled = 0
            for eid, sid in labels.items():
                if not sid:
                    continue
                if g.nodes[eid].get("source_subsection") != sid:
                    g.nodes[eid]["source_subsection"] = sid
                    relabeled += 1
            stats.num_entities_relabelled += relabeled

        else:
            stats.num_components_isolated += 1
            c = _component_center(base_kg, comp)
            if c is None or not sub_centers:
                continue
            sid = _nearest_subsection_by_center(sub_centers, c)
            if not sid:
                continue
            added = link_isolated_component_to_subsection(base_kg, comp, sid, cfg=cfg)
            if added > 0:
                stats.num_isolated_components_linked += 1

    return base_kg, stats
