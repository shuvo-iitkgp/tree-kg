# src/treekg/edge_prediction.py
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from src.treekg.graph import TreeKGGraph, NodeLayer, HorizontalEdgeType
from src.treekg.llm_interface import call_llm
from src.treekg.io import save_graph

try:
    import faiss  # type: ignore
except ImportError:
    faiss = None


# -----------------------------
# LLM prompt for edge judgment
# -----------------------------

EDGE_PRED_SYSTEM_PROMPT = """
You are a knowledge graph relationship prediction expert.

You will be given two entities with their names, descriptions, and some graph context.
Decide whether there should be a meaningful relationship edge between them.

You must output valid JSON exactly in this schema:
{
  "is_relevant": true/false,
  "type": "short relation type phrase or empty string",
  "strength": 0-10,
  "reason": "brief rationale grounded in given info"
}

Rules:
- If you are unsure, set is_relevant=false and strength <= 4.
- Use a concise relation type (examples: "causes", "depends on", "is a type of", "part of", "measured by").
- Do not invent new entities or facts.
""".strip()


def _safe_json_dict(s: str) -> Dict[str, Any]:
    s = (s or "").strip()
    if not s:
        return {}
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else {}
    except json.JSONDecodeError:
        # recovery: first {...}
        a = s.find("{")
        b = s.rfind("}")
        if a != -1 and b != -1 and b > a:
            try:
                obj = json.loads(s[a : b + 1])
                return obj if isinstance(obj, dict) else {}
            except json.JSONDecodeError:
                return {}
        return {}


def make_edge_pred_prompt(
    name_u: str,
    desc_u: str,
    name_v: str,
    desc_v: str,
    u_neighbors: List[str],
    v_neighbors: List[str],
    common_neighbors: List[str],
    common_ancestors: List[str],
) -> str:
    def _clip(xs: List[str], k: int) -> str:
        xs = [x for x in xs if x]
        return ", ".join(xs[:k]) if xs else "None"

    return f"""
Entity U:
Name: {name_u}
Description:
\"\"\"{desc_u}\"\"\"

Entity V:
Name: {name_v}
Description:
\"\"\"{desc_v}\"\"\"

Graph context:
- U neighbors (entity-related): {_clip(u_neighbors, 18)}
- V neighbors (entity-related): {_clip(v_neighbors, 18)}
- Common neighbors: {_clip(common_neighbors, 18)}
- Common ancestors (vertical lineage): {_clip(common_ancestors, 18)}

Task:
Decide if there is a strong, meaningful relationship between U and V.
Output JSON only.
""".strip()


# -----------------------------
# Scoring pieces: cos, AA, CA
# -----------------------------

@dataclass(frozen=True)
class PredWeights:
    alpha: float = 0.6
    beta: float = 0.3
    gamma: float = 0.1


@dataclass
class PairScore:
    u: str
    v: str
    score: float
    cos: float
    aa: float
    ca: float


def _entity_text(g, eid: str) -> Tuple[str, str]:
    nd = g.nodes[eid]
    name = nd.get("name", str(eid))
    desc = (nd.get("description") or nd.get("summary") or nd.get("raw_text") or "").strip()
    return name, desc


def _entity_subsection_id(kg: TreeKGGraph, eid: str) -> Optional[str]:
    """
    Minimal structural unit = subsection. We try:
    1) node["source_subsection"] if present (from explicit_kg extractor)
    2) any vertical parent whose layer is SUBSECTION
    """
    g = kg.g
    nd = g.nodes[eid]
    src = nd.get("source_subsection")
    if isinstance(src, str) and src:
        return src

    # climb one step up: entities usually have subsection parent via has_entity / has_subordinate chain.
    for parent, _, ed in g.in_edges(eid, data=True):
        if ed.get("kind") != "vertical":
            continue
        if g.nodes[parent].get("layer") == NodeLayer.SUBSECTION.value:
            return parent

    # fallback: walk upward a few steps
    cur = [eid]
    seen = set(cur)
    for _ in range(6):
        nxt = []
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


def _entity_neighbors_undirected(kg: TreeKGGraph, eid: str) -> Set[str]:
    """
    Treat entity_related as undirected neighbor relation for AA/common-neighbor counting.
    """
    g = kg.g
    out_n = {
        v
        for _, v, d in g.out_edges(eid, data=True)
        if d.get("kind") == "horizontal"
        and d.get("edge_type") == HorizontalEdgeType.ENTITY_RELATED.value
        and g.nodes[v].get("layer") == NodeLayer.ENTITY.value
    }
    in_n = {
        u
        for u, _, d in g.in_edges(eid, data=True)
        if d.get("kind") == "horizontal"
        and d.get("edge_type") == HorizontalEdgeType.ENTITY_RELATED.value
        and g.nodes[u].get("layer") == NodeLayer.ENTITY.value
    }
    out_n.discard(eid)
    in_n.discard(eid)
    return out_n | in_n


def _adamic_adar(kg: TreeKGGraph, u: str, v: str, neigh_cache: Dict[str, Set[str]]) -> float:
    g = kg.g
    Nu = neigh_cache[u]
    Nv = neigh_cache[v]
    inter = Nu.intersection(Nv)
    if not inter:
        return 0.0

    s = 0.0
    for w in inter:
        deg = max(1, len(neigh_cache[w]))
        # AA uses 1/log(deg). handle deg=1 => log(1)=0 -> treat as 0 contribution.
        if deg <= 1:
            continue
        s += 1.0 / math.log(deg)
    return float(s)


def _build_upward_parents(kg: TreeKGGraph, node_id: str) -> List[str]:
    g = kg.g
    parents = [
        p
        for p, _, d in g.in_edges(node_id, data=True)
        if d.get("kind") == "vertical"
    ]
    # deterministic order helps caching/repro
    return sorted(set(parents))


def _ancestor_paths_to_root(
    kg: TreeKGGraph,
    start: str,
    max_depth: int = 8,
    _memo: Optional[Dict[str, List[List[str]]]] = None,
) -> List[List[str]]:
    """
    Enumerate vertical ancestor paths from start upwards (including start).
    Multi-parent case => multiple paths. Depth-limited for safety.
    """
    if _memo is None:
        _memo = {}

    if start in _memo:
        return _memo[start]

    g = kg.g
    if max_depth <= 0:
        _memo[start] = [[start]]
        return _memo[start]

    parents = _build_upward_parents(kg, start)
    if not parents:
        _memo[start] = [[start]]
        return _memo[start]

    paths: List[List[str]] = []
    for p in parents:
        subpaths = _ancestor_paths_to_root(kg, p, max_depth=max_depth - 1, _memo=_memo)
        for sp in subpaths:
            paths.append([start] + sp)

    _memo[start] = paths
    return paths


def _common_ancestors_count(
    kg: TreeKGGraph,
    u: str,
    v: str,
    path_memo: Dict[str, List[List[str]]],
    max_depth: int = 8,
) -> Tuple[float, List[str]]:
    """
    CA(u,v) = max |Pu_i ∩ Pv_j| over ancestor paths.
    Also returns the witness ancestor ids (one of the maximizing intersections).
    """
    Pu = _ancestor_paths_to_root(kg, u, max_depth=max_depth, _memo=path_memo)
    Pv = _ancestor_paths_to_root(kg, v, max_depth=max_depth, _memo=path_memo)

    best = 0
    best_set: Set[str] = set()

    for p1 in Pu:
        s1 = set(p1)
        for p2 in Pv:
            inter = s1.intersection(p2)
            if len(inter) > best:
                best = len(inter)
                best_set = inter

    # drop u and v themselves from "ancestors" witness if present
    best_set.discard(u)
    best_set.discard(v)
    return float(best), sorted(best_set)


def _cosine_from_normalized_embeddings(emb_u: Sequence[float], emb_v: Sequence[float]) -> float:
    # embeddings from your embed_entities are L2-normalized lists. :contentReference[oaicite:4]{index=4}
    a = np.asarray(emb_u, dtype=np.float32)
    b = np.asarray(emb_v, dtype=np.float32)
    # dot for cosine under normalization
    return float(np.dot(a, b))


# -----------------------------
# Candidate generation (FAISS)
# -----------------------------

def _entity_embedding_matrix(kg: TreeKGGraph) -> Tuple[List[str], np.ndarray]:
    g = kg.g
    eids = kg.nodes_by_layer(NodeLayer.ENTITY)
    ids: List[str] = []
    vecs: List[List[float]] = []
    for eid in eids:
        emb = g.nodes[eid].get("embedding")
        if isinstance(emb, list) and emb:
            ids.append(eid)
            vecs.append(emb)
    if not ids:
        return [], np.zeros((0, 0), dtype="float32")
    mat = np.asarray(vecs, dtype="float32")
    return ids, mat


def _faiss_knn_pairs(
    ids: List[str],
    mat: np.ndarray,
    k: int,
) -> List[Tuple[str, str]]:
    if faiss is None:
        raise RuntimeError("faiss is not installed. Install faiss to use fast candidate generation.")

    n, d = mat.shape
    if n == 0:
        return []

    index = faiss.IndexFlatL2(d)
    index.add(mat)

    k_eff = min(k + 1, n)
    _, I = index.search(mat, k_eff)

    pairs: List[Tuple[str, str]] = []
    for i, u in enumerate(ids):
        for r in range(k_eff):
            j = int(I[i, r])
            if j < 0 or j == i:
                continue
            v = ids[j]
            # enforce canonical ordering to dedup pairs
            if v <= u:
                continue
            pairs.append((u, v))

    # unique
    pairs = sorted(set(pairs))
    return pairs


# -----------------------------
# Main scoring + LLM add edges
# -----------------------------

@dataclass
class EdgePredStats:
    stage_name: str
    num_entities: int
    num_candidates: int
    num_llm_checked: int
    num_edges_added: int


def _edge_exists_entity_related(kg: TreeKGGraph, u: str, v: str) -> bool:
    g = kg.g
    # check any u->v or v->u entity_related
    for _, vv, d in g.out_edges(u, data=True):
        if vv == v and d.get("kind") == "horizontal" and d.get("edge_type") == HorizontalEdgeType.ENTITY_RELATED.value:
            return True
    for _, uu, d in g.out_edges(v, data=True):
        if uu == u and d.get("kind") == "horizontal" and d.get("edge_type") == HorizontalEdgeType.ENTITY_RELATED.value:
            return True
    return False


def score_candidate_pairs(
    kg: TreeKGGraph,
    pairs: List[Tuple[str, str]],
    weights: PredWeights,
    restrict_cross_subsection: bool,
) -> List[PairScore]:
    g = kg.g

    # caches for speed
    neigh_cache: Dict[str, Set[str]] = {}
    for eid in kg.nodes_by_layer(NodeLayer.ENTITY):
        neigh_cache[eid] = _entity_neighbors_undirected(kg, eid)

    path_memo: Dict[str, List[List[str]]] = {}
    subsec_cache: Dict[str, Optional[str]] = {}

    scored: List[PairScore] = []
    for u, v in pairs:
        if u not in g.nodes or v not in g.nodes:
            continue
        if _edge_exists_entity_related(kg, u, v):
            continue

        if restrict_cross_subsection:
            su = subsec_cache.get(u)
            if su is None and u not in subsec_cache:
                subsec_cache[u] = _entity_subsection_id(kg, u)
                su = subsec_cache[u]
            sv = subsec_cache.get(v)
            if sv is None and v not in subsec_cache:
                subsec_cache[v] = _entity_subsection_id(kg, v)
                sv = subsec_cache[v]
            if su is not None and sv is not None and su == sv:
                continue

        emb_u = g.nodes[u].get("embedding")
        emb_v = g.nodes[v].get("embedding")
        if not (isinstance(emb_u, list) and isinstance(emb_v, list)):
            continue

        cos = _cosine_from_normalized_embeddings(emb_u, emb_v)
        aa = _adamic_adar(kg, u, v, neigh_cache=neigh_cache)
        ca, _ = _common_ancestors_count(kg, u, v, path_memo=path_memo)

        score = weights.alpha * cos + weights.beta * aa + weights.gamma * ca
        scored.append(PairScore(u=u, v=v, score=float(score), cos=float(cos), aa=float(aa), ca=float(ca)))

    scored.sort(key=lambda x: x.score, reverse=True)
    return scored


def _llm_judge_pair(
    kg: TreeKGGraph,
    u: str,
    v: str,
    threshold_stren: float,
    model: str,
    sleep_between: float,
    neigh_cache: Dict[str, Set[str]],
    ancestor_witness: List[str],
) -> Tuple[bool, Dict[str, Any]]:
    g = kg.g

    name_u, desc_u = _entity_text(g, u)
    name_v, desc_v = _entity_text(g, v)

    Nu = sorted(neigh_cache[u])
    Nv = sorted(neigh_cache[v])
    common = sorted(set(Nu).intersection(Nv))

    # convert ids to names for readability
    def _names(eids: List[str], k: int) -> List[str]:
        out = []
        for eid in eids[:k]:
            out.append(g.nodes[eid].get("name", str(eid)))
        return out

    prompt = make_edge_pred_prompt(
        name_u=name_u,
        desc_u=desc_u,
        name_v=name_v,
        desc_v=desc_v,
        u_neighbors=_names(Nu, 18),
        v_neighbors=_names(Nv, 18),
        common_neighbors=_names(common, 18),
        common_ancestors=[g.nodes[x].get("name", str(x)) for x in ancestor_witness[:12]],
    )

    raw = call_llm(
        prompt=prompt,
        system_prompt=EDGE_PRED_SYSTEM_PROMPT,
        model=model,
        max_tokens=256,
        temperature=0.0,
    )

    obj = _safe_json_dict(raw)
    is_rel = bool(obj.get("is_relevant", False))
    try:
        strength = float(obj.get("strength", 0))
    except Exception:
        strength = 0.0

    if sleep_between > 0:
        time.sleep(sleep_between)

    if is_rel and strength >= threshold_stren:
        return True, obj
    return False, obj


def run_edge_prediction_stage(
    kg: TreeKGGraph,
    stage_name: str,
    weights: PredWeights,
    edges_to_add: int,
    candidate_k: int = 30,
    restrict_cross_subsection: bool = False,
    threshold_stren: float = 7.0,
    model: str = "llama-3.1-8b-instant",
    sleep_between: float = 1.0,
    save_every: Optional[int] = None,
    save_prefix: Optional[str] = None,
) -> EdgePredStats:
    g = kg.g
    entity_ids, mat = _entity_embedding_matrix(kg)
    num_entities = len(entity_ids)

    if num_entities == 0:
        print(f"[PRED-{stage_name}] No entity embeddings found. Skipping.")
        return EdgePredStats(stage_name, 0, 0, 0, 0)

    pairs = _faiss_knn_pairs(entity_ids, mat, k=candidate_k)
    print(f"[PRED-{stage_name}] kNN candidate pairs: {len(pairs)}")

    scored = score_candidate_pairs(
        kg=kg,
        pairs=pairs,
        weights=weights,
        restrict_cross_subsection=restrict_cross_subsection,
    )
    print(f"[PRED-{stage_name}] scored candidates after filtering: {len(scored)}")

    # caches reused inside LLM loop
    neigh_cache: Dict[str, Set[str]] = {eid: _entity_neighbors_undirected(kg, eid) for eid in kg.nodes_by_layer(NodeLayer.ENTITY)}
    path_memo: Dict[str, List[List[str]]] = {}

    added = 0
    checked = 0

    for ps in scored:
        if added >= edges_to_add:
            break
        if _edge_exists_entity_related(kg, ps.u, ps.v):
            continue

        # CA witness (names in prompt)
        ca_val, anc_witness = _common_ancestors_count(kg, ps.u, ps.v, path_memo=path_memo)

        ok, obj = _llm_judge_pair(
            kg=kg,
            u=ps.u,
            v=ps.v,
            threshold_stren=threshold_stren,
            model=model,
            sleep_between=sleep_between,
            neigh_cache=neigh_cache,
            ancestor_witness=anc_witness,
        )
        checked += 1

        if ok:
            rel_type = (obj.get("type") or "").strip()
            strength = obj.get("strength", None)
            reason = obj.get("reason", "")

            kg.add_horizontal_edge(
                ps.u,
                ps.v,
                edge_type=HorizontalEdgeType.ENTITY_RELATED,
                relation_label=rel_type or None,
            )
            # annotate the (latest) edge with metadata (MultiDiGraph: set on last added edge)
            # networkx uses edge keys; easiest is to update all matching new edges u->v of entity_related without label collision.
            for key, d in g.get_edge_data(ps.u, ps.v, default={}).items():
                if d.get("kind") == "horizontal" and d.get("edge_type") == HorizontalEdgeType.ENTITY_RELATED.value:
                    d["pred_stage"] = stage_name
                    d["pred_score"] = ps.score
                    d["pred_cos"] = ps.cos
                    d["pred_aa"] = ps.aa
                    d["pred_ca"] = ps.ca
                    d["llm_strength"] = strength
                    d["llm_reason"] = reason
                    d["pred_model"] = model

            added += 1
            print(f"[PRED-{stage_name}] +edge {ps.u} -> {ps.v} score={ps.score:.4f} strength={obj.get('strength')} type='{rel_type}'")
        else:
            print(f"[PRED-{stage_name}] skip {ps.u} vs {ps.v} score={ps.score:.4f} (LLM not strong enough)")

        if save_every and save_prefix and checked % save_every == 0:
            save_graph(kg, save_prefix)

    if save_prefix:
        save_graph(kg, save_prefix)

    return EdgePredStats(
        stage_name=stage_name,
        num_entities=num_entities,
        num_candidates=len(scored),
        num_llm_checked=checked,
        num_edges_added=added,
    )


def run_edge_prediction_two_stage(
    kg: TreeKGGraph,
    delta_e_stage1: int,
    delta_e_stage2: int,
    candidate_k: int = 30,
    threshold_stren: float = 7.0,
    model: str = "llama-3.1-8b-instant",
    sleep_between: float = 1.0,
    out_dir_prefix: str = "results/edge_prediction/edge_pred",
) -> Tuple[EdgePredStats, EdgePredStats]:
    """
    Stage 1: beta=0, gamma=0.4 (initialize connectivity)
    Stage 2: beta=0.3, gamma=0.1, restrict to cross-subsection pairs (edge completion)
    alpha fixed at 0.6.
    """
    # stage 1 weights
    s1 = run_edge_prediction_stage(
        kg=kg,
        stage_name="stage1",
        weights=PredWeights(alpha=0.6, beta=0.0, gamma=0.4),
        edges_to_add=delta_e_stage1,
        candidate_k=candidate_k,
        restrict_cross_subsection=False,
        threshold_stren=threshold_stren,
        model=model,
        sleep_between=sleep_between,
        save_every=50,
        save_prefix=f"{out_dir_prefix}_stage1_checkpoint",
    )

    # stage 2 weights
    s2 = run_edge_prediction_stage(
        kg=kg,
        stage_name="stage2",
        weights=PredWeights(alpha=0.6, beta=0.3, gamma=0.1),
        edges_to_add=delta_e_stage2,
        candidate_k=candidate_k,
        restrict_cross_subsection=True,
        threshold_stren=threshold_stren,
        model=model,
        sleep_between=sleep_between,
        save_every=50,
        save_prefix=f"{out_dir_prefix}_stage2_checkpoint",
    )

    # final save
    save_graph(kg, f"{out_dir_prefix}_final")
    return s1, s2
