from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from evolvespi import retr_chain as RC

SHARED = Path(__file__).resolve().parent / "outer_loop" / "shared"
DEFAULT_CFG = SHARED / "retr_strategy_v3_gated.json"

QUOTE_INNER_RE = re.compile(r'[“ "]([^“” "]+)[” "]')

def load_v3_config(path: Path | None = None) -> dict:
    p = path or DEFAULT_CFG
    return json.loads(p.read_text("utf-8"))

def extract_inners(text: str) -> list[str]:
    text = text or ""
    inners = QUOTE_INNER_RE.findall(text) + re.findall(r'"([^"]+)"', text)
    seen, out = set(), []
    for x in inners:
        x = x.strip()
        if x and x not in seen:
            seen.add(x)
            out.append(x)
    return out

def _stack_embs(names: list[str], table: dict[str, np.ndarray]):
    vecs = [table[n] for n in names if n in table]
    if not vecs:
        return None
    return np.stack(vecs, axis=0)

def _pairwise_max_sum(q_embs, c_embs) -> tuple[float, float]:
    if q_embs is None or c_embs is None or len(q_embs) == 0 or len(c_embs) == 0:
        return 0.0, 0.0
    sim = q_embs @ c_embs.T
    return float(sim.max()), float(sim.max(axis=1).sum())

_V3_LIB_CACHE: dict = {}   # id(lib) ->   _v3 embedding   embedding     embed

def prepare_v3_lib(lib: dict, cfg: dict | None = None) -> dict:
    """  build_lib   quote/clue/ent
    embedding   lib   cfg     id(lib)   cfg   """
    cfg = cfg or load_v3_config()
    key = id(lib)
    cached = _V3_LIB_CACHE.get(key)
    if cached is None:
        texts = list(lib.get("action_texts") or [])
        inners_list = [extract_inners(t) for t in texts]
        inner_joined = [" ".join(xs) if xs else "" for xs in inners_list]
        quote_mask = np.array([bool(xs) for xs in inners_list], dtype=bool)

        nz = [i for i, s in enumerate(inner_joined) if s]
        emb_dim = int(lib["action_emb"].shape[1])
        inner_emb = np.zeros((len(texts), emb_dim), dtype="float32")
        if nz:
            nz_emb = RC._embed([inner_joined[i] for i in nz])
            for k, i in enumerate(nz):
                inner_emb[i] = nz_emb[k]

        all_clue = sorted({c for s in lib["clues"] for c in s})
        all_ent = sorted({e for s in lib["scene_ents"] for e in s})
        clue_name_emb: dict[str, np.ndarray] = {}
        ent_name_emb: dict[str, np.ndarray] = {}
        if all_clue:
            ce = RC._embed(all_clue)
            for i, name in enumerate(all_clue):
                clue_name_emb[name] = ce[i]
        if all_ent:
            ee = RC._embed(all_ent)
            for i, name in enumerate(all_ent):
                ent_name_emb[name] = ee[i]
        cached = {
            "inners_list": inners_list,
            "inner_emb": inner_emb,
            "quote_mask": quote_mask,
            "clue_name_emb": clue_name_emb,
            "ent_name_emb": ent_name_emb,
            "action_texts": texts,
        }
        _V3_LIB_CACHE[key] = cached
        if len(_V3_LIB_CACHE) > 4:   #     1   lib
            _V3_LIB_CACHE.clear(); _V3_LIB_CACHE[key] = cached
    lib = dict(lib)
    lib["_v3"] = {"cfg": cfg, **cached}
    return lib

def retrieve_v3_keys(
    query_sid: str,
    q_facet: dict,
    q_action_texts: list[str],
    q_action_embs: list[np.ndarray],
    q_principle_emb: np.ndarray | None,
    lib: dict,
    *,
    apply_clue_soft: bool = False,
) -> list[str]:
    """  v3   key     full/ent/clue     top_k """
    if "_v3" not in lib:
        raise RuntimeError("lib   prepare_v3_lib")
    v3 = lib["_v3"]
    cfg = v3["cfg"]
    texts = v3["action_texts"]
    inners_list = v3["inners_list"]
    inner_emb = v3["inner_emb"]
    quote_mask = v3["quote_mask"]
    n = len(lib["keys"])

    tau_p = float(cfg["hard"]["principle_min"])
    tau_full = float(cfg["action"]["full_min"])
    tau_quote = float(cfg["action"]["quote_min"])
    ratio = float(cfg["action"]["full_blend"]["embed_ratio"])
    ent_min = float(cfg["scene_ent"]["ent_max_min"])
    clue_soft = float(cfg["clue"].get("clue_max_soft_min") or 0.7)
    top_k = int(cfg["output"].get("top_k") or 10)

    q_scene = q_facet.get("scene") or ""
    q_clues = sorted(q_facet.get("clues") or [])
    q_ents = sorted(q_facet.get("scene_ents") or [])
    q_inners: list[str] = []
    for t in q_action_texts:
        q_inners.extend(extract_inners(t))
    q_inners = list(dict.fromkeys(q_inners))

    scenes_arr = lib["scenes_arr"]
    row_sids = np.asarray(lib["row_sids"], dtype=object)
    base = (scenes_arr == q_scene) & (row_sids != query_sid)
    if q_principle_emb is None:
        return []
    princ = lib["principle_emb"] @ np.asarray(q_principle_emb, dtype="float32")
    hard = base & (princ >= tau_p)
    hard_idx = np.where(hard)[0]
    if len(hard_idx) == 0:
        return []

    full = np.full(n, -1.0, dtype="float32")
    for emb, txt in zip(q_action_embs, q_action_texts):
        emb_s = lib["action_emb"] @ np.asarray(emb, dtype="float32")
        jac = RC._jaccard_text_vec(txt, texts)
        full = np.maximum(full, RC._blend_emb_jac(emb_s, jac, ratio))

    quote = np.full(n, -1.0, dtype="float32")
    qvf = np.full(n, -1.0, dtype="float32")
    if q_inners:
        qv = RC._embed([" ".join(q_inners)])[0]
        quote = np.where(quote_mask, inner_emb @ qv, -1.0).astype("float32")
        qvf = (lib["action_emb"] @ qv).astype("float32")
    else:
        for emb in q_action_embs:
            cos = np.where(quote_mask, inner_emb @ np.asarray(emb, dtype="float32"), -1.0)
            quote = np.maximum(quote, cos.astype("float32"))

    q_clue_emb = _stack_embs(q_clues, v3["clue_name_emb"])
    q_ent_emb = _stack_embs(q_ents, v3["ent_name_emb"])

    cands = []
    for j in hard_idx:
        f = float(full[j])
        qq = float(quote[j])
        both = bool(q_inners) and bool(inners_list[j])
        pass_full = f >= tau_full
        pass_quote = (bool(inners_list[j]) and qq >= tau_quote) or (
            bool(q_inners) and not inners_list[j] and float(qvf[j]) >= tau_quote
        )
        if both:
            ok_a = qq >= tau_quote
        else:
            ok_a = pass_full or pass_quote
        if not ok_a:
            continue

        c_ents = sorted(lib["scene_ents"][j])
        ent_max, ent_sum = _pairwise_max_sum(
            q_ent_emb, _stack_embs(c_ents, v3["ent_name_emb"])
        )
        if ent_max < ent_min:
            continue

        c_clues = sorted(lib["clues"][j])
        clue_max, clue_sum = _pairwise_max_sum(
            q_clue_emb, _stack_embs(c_clues, v3["clue_name_emb"])
        )
        if apply_clue_soft and clue_max < clue_soft:
            continue

        cands.append((lib["keys"][j], f, ent_max, clue_sum))

    cands.sort(key=lambda x: (-x[1], -x[2], -x[3]))
    return [k for k, *_ in cands[:top_k]]
