from __future__ import annotations

import argparse
import json
import re

import numpy as np

from evolvespi import config as cfg

RESULTS_DIR = cfg.RESULTS_DIR
RETR_DIR = RESULTS_DIR / "data" / "retr_val"
VAL_NORMS = RETR_DIR / "val_norms.jsonl"
EFFECT_LABELS = RETR_DIR / "effect_labels.jsonl"
TOP_KS = (1, 3, 5)
LAMBDA_NEG = 0.5
BASELINE_STRATEGY = {
    "use_action": True, "w_action": 1.0,
    "use_scene": True, "w_scene": 0.5,
    "use_obj": True, "w_obj": 0.0,
    "use_clue": True, "w_clue": 0.0,
    "recall_top_k": 20,
    "use_principle": False, "w_principle": 0.0,
    "use_scene_ent": False, "w_scene_ent": 0.0,
    "use_clue_mood": False, "w_clue_mood": 0.0,
    "neg_penalty": 0.0,
    "fusion_mode": "linear",
}
MOOD_SUBTYPE = " "
RRF_K = 60

def _embed(texts: list[str]) -> np.ndarray:
    """  Qwen3-Embedding-4B   DashScope L2   """
    from graph_memory.entity_faiss import EntityEmbedder
    from graph_memory import config as gcfg

    if not texts:
        return np.zeros((0, gcfg.ENTITY_EMBED_DIM), dtype="float32")
    v = EntityEmbedder().embed_texts(texts)
    v = np.asarray(v, dtype="float32")
    v = np.clip(v, -1e6, 1e6)
    nrm = np.linalg.norm(v, axis=1, keepdims=True) + 1e-8
    return (v / nrm).astype("float32")

def load_library() -> dict:
    """  norm →   keys/scenes/objects/clues/action_emb +   """
    keys, scenes, actions, norms = [], [], [], []
    objs, clues, principles, scene_ents = [], [], [], []
    clue_moods, is_neg = [], []
    for line in VAL_NORMS.read_text("utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        keys.append(f"{r['sample_id']}||{r['action_id']}")
        scenes.append(r.get("scene", ""))
        actions.append(r.get("action_text") or r.get("gen_norm") or "")
        norms.append(r.get("gen_norm") or "")
        objs.append(set(r.get("objects") or []))
        clist = [c for c in (r.get("clues") or []) if isinstance(c, dict)]
        clues.append({c["name"] for c in clist})
        clue_moods.append({c["name"] for c in clist if c.get("subtype") == MOOD_SUBTYPE})
        principles.append(str(r.get("deep_principle") or "").strip())
        scene_ents.append(set(r.get("scene_ent") or []))
        is_neg.append(1.0 if str(r.get("polarity") or "").lower() == "negative" else 0.0)
    principle_texts = [p or nm for p, nm in zip(principles, norms)]
    obj_texts = [_facet_set_text(s) or " " for s in objs]
    clue_texts = [_facet_set_text(s) or " " for s in clues]
    return {
        "keys": keys,
        "scenes": scenes,
        "objects": objs,
        "clues": clues,
        "clue_moods": clue_moods,
        "scene_ents": scene_ents,
        "is_neg": np.asarray(is_neg, dtype="float32"),
        "norms": norms,
        "action_texts": actions,
        "action_emb": _embed(actions),
        "principle_emb": _embed(principle_texts),
        "object_emb": _embed(obj_texts),
        "clue_emb": _embed(clue_texts),
        "key2idx": {k: i for i, k in enumerate(keys)},
        "scenes_arr": np.asarray(scenes, dtype=object),
    }

def build_query_facets() -> dict[str, dict]:
    """  sample_id     val
      {sample_id: {scene, objects, clues, clue_moods, scene_ents}}
    """
    q: dict[str, dict] = {}
    for line in VAL_NORMS.read_text("utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        sid = r["sample_id"]
        slot = q.setdefault(sid, {
            "scene": r.get("scene", ""),
            "objects": set(),
            "clues": set(),
            "clue_moods": set(),
            "scene_ents": set(),
        })
        slot["objects"].update(r.get("objects") or [])
        clist = [c for c in (r.get("clues") or []) if isinstance(c, dict)]
        slot["clues"].update(c["name"] for c in clist)
        slot["clue_moods"].update(
            c["name"] for c in clist if c.get("subtype") == MOOD_SUBTYPE
        )
        slot["scene_ents"].update(r.get("scene_ent") or [])
    return q

def load_effect_labels() -> list[dict]:
    if not EFFECT_LABELS.exists():
        raise SystemExit(f"  {EFFECT_LABELS}   prep_effect_labels.py")
    rows = []
    for line in EFFECT_LABELS.read_text("utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows

def _overlap_vec(query_set: set, lib_sets: list[set]) -> np.ndarray:
    """|query ∩  |   (N,) """
    return np.asarray(
        [len(query_set & s) if query_set else 0 for s in lib_sets], dtype="float32"
    )

def _token_set(text: str) -> set[str]:
    """ /    +   bigram +   """
    text = (text or "").strip().lower()
    if not text:
        return set()
    toks = set(re.findall(r"[a-z0-9]+", text))
    cjk = re.findall(r"[\u4e00-\u9fff]", text)
    toks.update(cjk)
    for i in range(len(cjk) - 1):
        toks.add(cjk[i] + cjk[i + 1])
    return toks

def _jaccard_sets(a: set, b: set) -> float:
    if not a and not b:
        return 0.0
    if not a or not b:
        return 0.0
    return float(len(a & b) / len(a | b))

def _jaccard_set_vec(query_set: set, lib_sets: list[set]) -> np.ndarray:
    """  Jaccard   (N,) """
    return np.asarray([_jaccard_sets(query_set, s) for s in lib_sets], dtype="float32")

def _jaccard_text_vec(query_text: str, lib_texts: list[str]) -> np.ndarray:
    """  token-Jaccard   (N,) """
    q = _token_set(query_text)
    return np.asarray(
        [_jaccard_sets(q, _token_set(t)) for t in lib_texts], dtype="float32"
    )

def _facet_set_text(s: set) -> str:
    return " ".join(sorted(str(x) for x in s)) if s else ""

def _blend_emb_jac(emb: np.ndarray, jac: np.ndarray, emb_ratio: float) -> np.ndarray:
    r = float(emb_ratio)
    r = 0.0 if r < 0 else (1.0 if r > 1 else r)
    return (r * emb + (1.0 - r) * jac).astype("float32")

def _rrf_from_scores(comp_scores: list[np.ndarray], k: int = RRF_K) -> np.ndarray:
    """  → reciprocal-rank fusion   EvolveMem multi_retriever._fuse   rrf
      r 0-based   1/(k+r+1)     0
    """
    if not comp_scores:
        return np.zeros(0, dtype="float32")
    n = len(comp_scores[0])
    fused = np.zeros(n, dtype="float32")
    for s in comp_scores:
        if not np.any(s):
            continue
        order = np.argsort(-s)
        rr = np.empty(n, dtype="float32")
        rr[order] = 1.0 / (k + np.arange(n) + 1.0)
        fused += rr
    return fused

def retrieve_scores(
    strategy: dict,
    lib: dict,
    q_action_emb: np.ndarray,
    q_scene: str,
    q_objs: set,
    q_clues: set,
    q_principle_emb: np.ndarray | None = None,
    q_scene_ents: set | None = None,
    q_clue_moods: set | None = None,
    q_action_text: str | None = None,
    q_object_emb: np.ndarray | None = None,
    q_clue_emb: np.ndarray | None = None,
) -> np.ndarray:
    """  strategy   →   (N,)

    fusion_mode=linear     w_*
    fusion_mode=rrf      reciprocal-rank   w_*
    neg_penalty   polarity==negative   ≥0

    v2 strategy   *_embed_ratio
      action = embed_ratio·  + (1-ratio)· Jaccard
      obj/clue = embed_ratio·  + (1-ratio)· Jaccard
        emb/
    """
    n = len(lib["keys"])
    fusion = strategy.get("fusion_mode", "linear")
    comps: list[tuple[float, np.ndarray]] = []

    if strategy.get("use_action", True):
        emb_s = lib["action_emb"] @ q_action_emb
        ratio = strategy.get("action_embed_ratio", None)
        lib_texts = lib.get("action_texts")
        if (
            ratio is not None
            and q_action_text is not None
            and lib_texts is not None
            and len(lib_texts) == n
        ):
            jac_s = _jaccard_text_vec(q_action_text, list(lib_texts))
            action_s = _blend_emb_jac(emb_s, jac_s, float(ratio))
        else:
            action_s = emb_s
        comps.append((strategy.get("w_action", 1.0), action_s))

    if strategy.get("use_principle", False) and q_principle_emb is not None:
        comps.append(
            (strategy.get("w_principle", 0.0), lib["principle_emb"] @ q_principle_emb)
        )
    if strategy.get("use_scene", True) and q_scene:
        comps.append((
            strategy.get("w_scene", 0.5),
            np.asarray(
                [1.0 if sc == q_scene else 0.0 for sc in lib["scenes"]],
                dtype="float32",
            ),
        ))
    if strategy.get("use_scene_ent", False) and q_scene_ents:
        comps.append((
            strategy.get("w_scene_ent", 0.0),
            _overlap_vec(q_scene_ents, lib["scene_ents"]),
        ))

    if strategy.get("use_obj", False) and q_objs:
        ratio = strategy.get("obj_embed_ratio", None)
        jac_s = _jaccard_set_vec(q_objs, lib["objects"])
        obj_emb = lib.get("object_emb")
        if (
            ratio is not None
            and q_object_emb is not None
            and obj_emb is not None
            and getattr(obj_emb, "shape", [0])[0] == n
        ):
            emb_s = obj_emb @ q_object_emb
            obj_s = _blend_emb_jac(emb_s, jac_s, float(ratio))
        elif ratio is not None:
            obj_s = jac_s
        else:
            obj_s = _overlap_vec(q_objs, lib["objects"])
        comps.append((strategy.get("w_obj", 0.0), obj_s))

    if strategy.get("use_clue", False) and q_clues:
        ratio = strategy.get("clue_embed_ratio", None)
        jac_s = _jaccard_set_vec(q_clues, lib["clues"])
        clue_emb = lib.get("clue_emb")
        if (
            ratio is not None
            and q_clue_emb is not None
            and clue_emb is not None
            and getattr(clue_emb, "shape", [0])[0] == n
        ):
            emb_s = clue_emb @ q_clue_emb
            clue_s = _blend_emb_jac(emb_s, jac_s, float(ratio))
        elif ratio is not None:
            clue_s = jac_s
        else:
            clue_s = _overlap_vec(q_clues, lib["clues"])
        comps.append((strategy.get("w_clue", 0.0), clue_s))

    if strategy.get("use_clue_mood", False) and q_clue_moods:
        comps.append((
            strategy.get("w_clue_mood", 0.0),
            _overlap_vec(q_clue_moods, lib["clue_moods"]),
        ))

    if not comps:
        score = np.zeros(n, dtype="float32")
    elif fusion == "rrf":
        weighted = [w * _rrf_from_scores([s]) for w, s in comps]
        score = np.sum(weighted, axis=0).astype("float32")
    else:
        score = np.zeros(n, dtype="float32")
        for w, s in comps:
            score += w * s

    neg_pen = float(strategy.get("neg_penalty", 0.0) or 0.0)
    if neg_pen:
        score = score - neg_pen * lib["is_neg"]
    return score

def eval_chain(
    strategy: dict,
    lib: dict,
    qfacets: dict,
    labels: list[dict],
    *,
    lambda_neg: float = LAMBDA_NEG,
) -> dict:
    """  effect   pos_hit@k / neg_hit@k / self_hit@1 / composite """
    top_ks = TOP_KS
    pos_hit = {k: [] for k in top_ks}
    neg_hit = {k: [] for k in top_ks}
    self_hit1 = []
    n_eval = 0
    for row in labels:
        pos = [k for k in row.get("pos_norms", []) if k in lib["key2idx"]]
        neg = [k for k in row.get("neg_norms", []) if k in lib["key2idx"]]
        if not pos and not neg:
            continue
        sid = row["sample_id"]
        qf = qfacets.get(sid, {
            "scene": row.get("scene", ""),
            "objects": set(),
            "clues": set(),
            "scene_ents": set(),
            "clue_moods": set(),
        })
        self_key = row.get("self_norm_key")
        qi = lib["key2idx"].get(self_key)
        if qi is None:
            continue
        score = retrieve_scores(
            strategy, lib, lib["action_emb"][qi], qf.get("scene", ""),
            qf.get("objects", set()), qf.get("clues", set()),
            q_principle_emb=lib["principle_emb"][qi],
            q_scene_ents=qf.get("scene_ents", set()),
            q_clue_moods=qf.get("clue_moods", set()),
        )
        order = np.argsort(-score)
        ranked_keys = [lib["keys"][j] for j in order]
        pos_set, neg_set = set(pos), set(neg)
        n_eval += 1
        self_hit1.append(1.0 if ranked_keys and ranked_keys[0] == self_key else 0.0)
        for k in top_ks:
            topk = set(ranked_keys[:k])
            if pos_set:
                pos_hit[k].append(len(topk & pos_set) / len(pos_set))
            if neg_set:
                neg_hit[k].append(len(topk & neg_set) / k)

    def _mean(xs):
        return round(sum(xs) / len(xs), 4) if xs else 0.0

    report = {
        "n_eval": n_eval,
        "pos_hit": {f"@{k}": _mean(pos_hit[k]) for k in top_ks},
        "neg_hit": {f"@{k}": _mean(neg_hit[k]) for k in top_ks},
        "self_hit@1": _mean(self_hit1),
    }
    ph = report["pos_hit"]
    comp = (ph["@1"] + ph["@3"] + ph["@5"]) / 3.0 - lambda_neg * report["neg_hit"]["@5"]
    report["composite"] = round(comp, 4)
    return report

def set_sources(norms: str, tag: str) -> None:
    """ /    evolve_chain   fixed   """
    global VAL_NORMS, EFFECT_LABELS
    VAL_NORMS = RETR_DIR / norms
    EFFECT_LABELS = RETR_DIR / f"effect_labels_{tag}.jsonl"

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--lambda-neg", type=float, default=LAMBDA_NEG)
    ap.add_argument("--norms", default="")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    if a.norms and a.tag:
        set_sources(a.norms, a.tag)
    print(f"[chain]  ={VAL_NORMS.name}  ={EFFECT_LABELS.name}", flush=True)
    if not a.eval:
        return
    lib = load_library()
    qfacets = build_query_facets()
    labels = load_effect_labels()
    print(
        f"[chain]   {len(lib['keys'])} norm   {len(labels)}   strategy  …",
        flush=True,
    )
    rep = eval_chain(
        BASELINE_STRATEGY, lib, qfacets, labels, lambda_neg=a.lambda_neg,
    )
    print(json.dumps(rep, ensure_ascii=False, indent=2), flush=True)

if __name__ == "__main__":
    main()
