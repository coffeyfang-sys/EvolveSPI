from __future__ import annotations
import copy, json, os, time
import numpy as np
from evolvespi import retr_v3_gated as V3
from evolvespi import retr_chain as RC
from evolvespi import eval_dev_top5 as E
from evolvespi.retriever.retr_evolve import (
    _qctx, _llm_call, _agent_llm_call, _parse_json_loose, _log, _guidance_hint)
from evolvespi.retriever.tracks import (
    eval_macro_f1, _lib_text)

SHORT2PATH = {
    "principle_min": ("hard", "principle_min"),
    "full_min": ("action", "full_min"),
    "quote_min": ("action", "quote_min"),
    "ent_max_min": ("scene_ent", "ent_max_min"),
    "clue_max_soft_min": ("clue", "clue_max_soft_min"),
    "norm_text_min": ("norm_text", "min"),
    "scene_sim_weight": ("scene", "sim_weight"),
    "embed_ratio": ("action", "full_blend", "embed_ratio"),
}
RANGES = {  # short -> (lo, hi, step)
    "principle_min": (0.20, 0.80, 0.05),
    "full_min": (0.10, 0.80, 0.05),  #     0.20→0.10   jaccard
    "quote_min": (0.40, 0.90, 0.05),
    "ent_max_min": (0.50, 0.99, 0.03),  #     0.70→0.50   same_scene
    "clue_max_soft_min": (0.50, 0.90, 0.05),
    "norm_text_min": (0.15, 0.60, 0.05),
    "scene_sim_weight": (0.0, 0.5, 0.1),
    "embed_ratio": (0.50, 0.95, 0.05),
}
_DEFAULTS = {  #     cfg json
    "principle_min": 0.4, "full_min": 0.25, "quote_min": 0.65,
    "ent_max_min": 0.75, "clue_max_soft_min": 0.7,
    "norm_text_min": 0.30, "scene_sim_weight": 0.3, "embed_ratio": 0.9,
}
MAX_STEP = {s: max(round((hi - lo) * 0.3, 3), 0.10) for s, (lo, hi, _) in RANGES.items()}

def _get(cfg, path, default=None):
    x = cfg
    for k in path:
        if not isinstance(x, dict) or k not in x:
            return default
        x = x[k]
    return x

def _set(cfg, path, v):
    x = cfg
    for k in path[:-1]:
        if not isinstance(x, dict):
            return
        if k not in x or not isinstance(x[k], dict):
            x[k] = {}
        x = x[k]
    if isinstance(x, dict):
        x[path[-1]] = v

def _clamp(lo, hi, v):
    return float(max(lo, min(hi, v)))

_Q_EMB_CACHE: dict = {}   # sid -> {"action": [...], "principle": np.ndarray} embedding     run

_SCENE_EMB_CACHE: dict = {}
_LIB_SCENE_EMB_CACHE: dict = {}

def _scene_emb(scene_text):
    """  scene   -> embedding   """
    if not scene_text:
        return None
    if scene_text in _SCENE_EMB_CACHE:
        return _SCENE_EMB_CACHE[scene_text]
    e = RC._embed([scene_text])[0]
    _SCENE_EMB_CACHE[scene_text] = e
    if len(_SCENE_EMB_CACHE) > 2000:
        _SCENE_EMB_CACHE.clear(); _SCENE_EMB_CACHE[scene_text] = e
    return e

def _lib_scene_embs(vlib):
    """  scene   -> embedding   (n, dim)   id(vlib)   """
    key = id(vlib)
    if key in _LIB_SCENE_EMB_CACHE:
        return _LIB_SCENE_EMB_CACHE[key]
    scenes = list(vlib["scenes_arr"])
    if not scenes:
        return None
    uniq = list(dict.fromkeys(scenes))  #   embed
    embs = RC._embed(uniq)
    s2e = {s: embs[i] for i, s in enumerate(uniq)}
    arr = np.stack([s2e[s] for s in scenes]).astype("float32")
    _LIB_SCENE_EMB_CACHE[key] = arr
    if len(_LIB_SCENE_EMB_CACHE) > 4:
        _LIB_SCENE_EMB_CACHE.clear(); _LIB_SCENE_EMB_CACHE[key] = arr
    return arr

def q_principle_emb(rec):
    sid = rec.get("sample_id")
    if sid and sid in _Q_EMB_CACHE and _Q_EMB_CACHE[sid].get("principle") is not None:
        return _Q_EMB_CACHE[sid]["principle"]
    q = (rec.get("question") or "")[:240]
    texts = [a.get("text", "") for a in (rec.get("actions") or [])]
    s = (q + " " + " | ".join(texts)).strip() or " "
    e = RC._embed([s])[0]
    if sid:
        _Q_EMB_CACHE.setdefault(sid, {})["principle"] = e
    return e

def _q_action_embs(rec):
    sid = rec.get("sample_id")
    if sid and sid in _Q_EMB_CACHE and _Q_EMB_CACHE[sid].get("action") is not None:
        return _Q_EMB_CACHE[sid]["action"]
    texts = [a.get("text", "") for a in (rec.get("actions") or [])]
    if not texts:
        return []
    embs = RC._embed(texts)
    out = [embs[i] for i in range(len(texts))] if embs.shape[0] == len(texts) else []
    if sid:
        _Q_EMB_CACHE.setdefault(sid, {})["action"] = out
    return out

def _gate_recall_full(sid, qf, q_texts, q_embs, q_princ, vlib, cfg):
    """Replicate retrieve_v3_keys gate logic with the given cfg, no top-k cut.
      2026-09
      - same_scene   scene
      -   norm_text vs action       same_scene
      -   principle + norm_text + ent
    Returns per-candidate component scores + pass flags."""
    v3 = vlib["_v3"]
    texts = v3["action_texts"]; inners_list = v3["inners_list"]
    inner_emb = v3["inner_emb"]; quote_mask = v3["quote_mask"]
    n = len(vlib["keys"])
    tau_p = float(cfg.get("hard", {}).get("principle_min", 0.4))
    tau_full = float(cfg.get("action", {}).get("full_min", 0.25))
    tau_quote = float(cfg.get("action", {}).get("quote_min", 0.65))
    ratio = float(cfg.get("action", {}).get("full_blend", {}).get("embed_ratio", 0.9))
    ent_min = float(cfg.get("scene_ent", {}).get("ent_max_min", 0.75))
    tau_norm_text = float(cfg.get("norm_text", {}).get("min", 0.30))
    scene_w = float(cfg.get("scene", {}).get("sim_weight", 0.3))
    ent_w = float(cfg.get("scene_ent", {}).get("soft_weight", 0.2))
    q_scene = qf.get("scene") or ""
    q_inners = list(dict.fromkeys(_i for t in q_texts for _i in V3.extract_inners(t)))
    row_sids = np.asarray(vlib["row_sids"], dtype=object)
    not_self = (row_sids != sid)
    if q_princ is None:
        return []
    princ = vlib["principle_emb"] @ np.asarray(q_princ, dtype="float32")
    hard = not_self & (princ >= tau_p)
    hard_idx = np.where(hard)[0]
    if len(hard_idx) == 0:
        return []
    full = np.full(n, -1.0, dtype="float32")
    norm_text_sim = np.full(n, -1.0, dtype="float32")
    for emb, txt in zip(q_embs, q_texts):
        emb_s = vlib["action_emb"] @ np.asarray(emb, dtype="float32")
        jac = RC._jaccard_text_vec(txt, texts)
        full = np.maximum(full, RC._blend_emb_jac(emb_s, jac, ratio))
        norm_text_sim = np.maximum(norm_text_sim, emb_s.astype("float32"))
    quote = np.full(n, -1.0, dtype="float32"); qvf = np.full(n, -1.0, dtype="float32")
    if q_inners:
        qv = RC._embed([";".join(q_inners)])[0]
        quote = np.where(quote_mask, inner_emb @ qv, -1.0).astype("float32")
        qvf = (vlib["action_emb"] @ qv).astype("float32")
    else:
        for emb in q_embs:
            cos = np.where(quote_mask, inner_emb @ np.asarray(emb, dtype="float32"), -1.0)
            quote = np.maximum(quote, cos.astype("float32"))
    scene_sim = np.zeros(n, dtype="float32")
    if q_scene and scene_w > 0:
        qse = _scene_emb(q_scene)
        lib_se = _lib_scene_embs(vlib)
        if qse is not None and lib_se is not None:
            scene_sim = (lib_se @ np.asarray(qse, dtype="float32")).astype("float32")
    q_clue_emb = V3._stack_embs(sorted(qf.get("clues") or []), v3["clue_name_emb"])
    q_ent_emb = V3._stack_embs(sorted(qf.get("scene_ents") or []), v3["ent_name_emb"])
    out = []
    for j in hard_idx:
        f = float(full[j]); qq = float(quote[j])
        nt = float(norm_text_sim[j])
        if nt < tau_norm_text:
            continue
        both = bool(q_inners) and bool(inners_list[j])
        pass_full = f >= tau_full
        pass_quote = (bool(inners_list[j]) and qq >= tau_quote) or (
            bool(q_inners) and not inners_list[j] and float(qvf[j]) >= tau_quote)
        ok_a = (qq >= tau_quote) if both else (pass_full or pass_quote)
        if not ok_a:
            continue
        ent_max, _ = V3._pairwise_max_sum(
            q_ent_emb, V3._stack_embs(sorted(vlib["scene_ents"][j]), v3["ent_name_emb"]))
        _, clue_sum = V3._pairwise_max_sum(
            q_clue_emb, V3._stack_embs(sorted(vlib["clues"][j]), v3["clue_name_emb"]))
        composite = f + scene_w * float(scene_sim[j]) + ent_w * float(ent_max)
        out.append({"key": vlib["keys"][j], "full": f, "quote": qq,
                    "norm_text_sim": nt, "scene_sim": float(scene_sim[j]),
                    "ent_max": float(ent_max), "clue_sum": float(clue_sum),
                    "composite": composite,
                    "pass_full": bool(pass_full), "pass_quote": bool(pass_quote),
                    "both": bool(both)})
    out.sort(key=lambda c: c["composite"], reverse=True)
    return out

_REL_SYS = ("You judge whether a recalled norm is relevant to the question context. "
            "Output JSON: {\"relevant\": true/false}.")

def _llm_relevance(ctx, cands):
    if not cands:
        return []
    lib = ctx["lib"]
    k2t = {k: _lib_text(lib, k) for k in [c["key"] for c in cands]}
    items = "\n".join(f"[{i}] {k2t[c['key']]}" for i, c in enumerate(cands))
    usr = (f"Question: {ctx['question']}\nActions: {ctx['actions']}\n"
           f"Scene: {ctx['scene']}\nCandidates:\n{items}\n"
           f"For each candidate, output a JSON list of relevant booleans in order.")
    out = _llm_call([{"role": "system", "content": _REL_SYS},
                           {"role": "user", "content": usr}], temperature=0.0, max_tokens=1024)
    arr = _parse_json_loose(out)
    if isinstance(arr, list) and len(arr) == len(cands):
        return [bool(x) for x in arr]
    res = []
    for line in str(out).splitlines():
        s = line.strip().lower()
        if "true" in s:
            res.append(True)
        elif "false" in s:
            res.append(False)
    while len(res) < len(cands):
        res.append(False)
    return res[:len(cands)]

_PROP_SYS = ("You are the gate-threshold tuner. Given the current gate thresholds, "
             "the per-gate irrelevant-leak rate, a few recalled candidates with "
             "their component scores and relevance labels, AND a self-introspection "
             "analysis of whether the recalled norms are reasonable, propose ONE adjusted set of "
             "thresholds. Goal: let more relevant candidates pass, block more irrelevant "
             "ones. Note: same_scene is now a SOFT gate (scene_sim_weight scores it, not a hard "
             "filter); a new hard gate norm_text_min (norm_text vs action cosine) replaces the "
             "old same_scene hard filter — tune it to control recall. "
             "Output ONLY JSON: "
             "{\"principle_min\":x,\"full_min\":x,\"quote_min\":x,\"ent_max_min\":x,"
             "\"clue_max_soft_min\":x,\"norm_text_min\":x,\"scene_sim_weight\":x,"
             "\"embed_ratio\":x,\"reason\":\"...\"}.")

_INTRO_SYS = ("  gate     norm       component   "
              "      norm     gate   principle/action/ent/clue "
              " /      JSON: {\"analysis\":\"...\",\"suggested_gate\":\"principle|action|ent|clue\","
              "\"direction\":\"loosen|tighten|keep\"}.")

def _gate_introspect(leak, samples, temperature=0.2):
    """  norm   LLM   +   """
    if not samples:
        return ""
    def lr(c):
        return leak[c][0] / max(leak[c][1], 1)
    leak_str = {c: round(lr(c), 2) for c in leak}
    samp = [{"key": s.get("key", "")[:24], "full": round(s.get("full", 0), 2),
             "quote": round(s.get("quote", 0), 2), "ent_max": round(s.get("ent_max", 0), 2),
             "norm_text_sim": round(s.get("norm_text_sim", 0), 2),
             "scene_sim": round(s.get("scene_sim", 0), 2),
             "relevant": s.get("relevant")} for s in samples[:15]]
    usr = (f"Per-gate leak rate: {json.dumps(leak_str, ensure_ascii=False)}\n"
           f"Recalled samples (key/component scores/relevance): {json.dumps(samp, ensure_ascii=False)}\n"
           f"      JSON only {_guidance_hint()}")
    out = _agent_llm_call([{"role": "system", "content": _INTRO_SYS},
                           {"role": "user", "content": usr}], temperature=temperature, max_tokens=768)
    obj = _parse_json_loose(out)
    if isinstance(obj, dict):
        return json.dumps(obj, ensure_ascii=False)
    return str(out)[:400]

def _llm_propose_gate(base_cfg, leak, samples, temperature=0.4, analysis=""):
    """samples: [{key, full, quote, ent_max, relevant}...]. analysis: gate   Returns new cfg dict or None."""
    cur = {s: round(_get(base_cfg, p, _DEFAULTS.get(s, 0.0)), 3) for s, p in SHORT2PATH.items()}
    def lr(c):
        return leak[c][0] / max(leak[c][1], 1)
    leak_str = {c: round(lr(c), 2) for c in leak}
    samp = [{"key": s["key"][:24], "full": round(s["full"], 2),
             "quote": round(s["quote"], 2), "ent_max": round(s["ent_max"], 2),
             "norm_text_sim": round(s.get("norm_text_sim", 0), 2),
             "scene_sim": round(s.get("scene_sim", 0), 2),
             "relevant": s["relevant"]} for s in samples[:15]]
    usr = (f"Current thresholds: {json.dumps(cur, ensure_ascii=False)}\n"
           f"Per-gate irrelevant leak rate: {json.dumps(leak_str, ensure_ascii=False)}\n"
           f"Recalled samples (component scores + relevance): "
           f"{json.dumps(samp, ensure_ascii=False)}\n"
           f"Self-introspection analysis ( / ): {analysis or '( )'}\n"
           f"Propose adjusted thresholds, output JSON only.{_guidance_hint()}")
    out = _agent_llm_call([{"role": "system", "content": _PROP_SYS},
                           {"role": "user", "content": usr}],
                          temperature=temperature, max_tokens=1024)
    obj = _parse_json_loose(out)
    if not isinstance(obj, dict):
        return None
    new = copy.deepcopy(base_cfg)
    for short, path in SHORT2PATH.items():
        if short in obj:
            lo, hi, _ = RANGES[short]
            cur_val = _get(base_cfg, path, _DEFAULTS.get(short, 0.0))
            v = _clamp(lo, hi, float(obj[short]))
            v = _clamp(cur_val - MAX_STEP[short], cur_val + MAX_STEP[short], v)
            _set(new, path, round(v, 3))
    return new

def _validate_cfg(vcfg, gate_sids, recs, vlib, c, m, b, workers=4):
    """  cfg   top-10 →   → dev macro-F1 vlib   embeddings   cfg
      < 30%   0     cfg   judge   """
    per_q = {}
    n_have = 0
    for sid in gate_sids:
        rec = recs.get(sid)
        if not rec:
            continue
        qf = E._q_facet(rec)
        q_texts = [a.get("text", "") for a in (rec.get("actions") or [])]
        qembs = _q_action_embs(rec)
        qp = q_principle_emb(rec)
        cands = _gate_recall_full(sid, qf, q_texts, qembs, qp, vlib, vcfg)
        keys = [cnd["key"] for cnd in cands[:10]]
        if keys:
            n_have += 1
        per_q[sid] = [_lib_text(vlib, k) for k in keys]
    if not per_q:
        return 0.0
    if n_have / len(per_q) < 0.30:
        return 0.0
    return eval_macro_f1(recs, per_q, c, m, b, workers, voted=False)["macro_f1"]

def _recall_relevance(gate_sids, recs, lib, vlib, cfg, c, m, b):
    """  cfg   gate_sids   + VLM   → (leak, samples, n_rel, n_irr)
        sid   _gate_recall_full + _llm_relevance   ThreadPool   90 sid × vLLM   """
    from concurrent.futures import ThreadPoolExecutor, as_completed
    leak = {"principle": [0, 0], "action": [0, 0], "ent": [0, 0],
            "norm_text": [0, 0], "scene": [0, 0]}
    n_rel = 0; n_irr = 0; samples = []
    tau_p = float(cfg.get("hard", {}).get("principle_min", 0.4))
    tau_full = float(cfg.get("action", {}).get("full_min", 0.35))
    tau_quote = float(cfg.get("action", {}).get("quote_min", 0.65))
    ent_min = float(cfg.get("scene_ent", {}).get("ent_max_min", 0.75))
    tau_norm_text = float(cfg.get("norm_text", {}).get("min", 0.30))

    def _one_sid(sid):
        """  sid   +   →   (sid, cands, rels)   None """
        rec = recs.get(sid)
        if not rec:
            return None
        qf = E._q_facet(rec)
        q_texts = [a.get("text", "") for a in (rec.get("actions") or [])]
        qembs = _q_action_embs(rec)
        qp = q_principle_emb(rec)
        cands = _gate_recall_full(sid, qf, q_texts, qembs, qp, vlib, cfg)
        ctx = {"lib": lib, "question": rec.get("question", ""),
               "actions": "; ".join(a.get("text", "") for a in (rec.get("actions") or [])[:6]),
               "scene": rec.get("scene", "")}
        rels = _llm_relevance(ctx, cands)
        return (sid, cands, rels)

    _nworkers = int(os.environ.get("GATE_REL_WORKERS", "8"))
    results = {}
    with ThreadPoolExecutor(max_workers=_nworkers) as ex:
        futs = {ex.submit(_one_sid, sid): sid for sid in gate_sids}
        for f in as_completed(futs):
            try:
                res = f.result(timeout=float(os.environ.get("GATE_REL_TIMEOUT", "180")))
                if res is not None:
                    results[res[0]] = res
            except Exception as e:
                _log(f"    [_recall_relevance] sid  / : {str(e)[:80]}")

    for sid in gate_sids:
        res = results.get(sid)
        if res is None:
            continue
        _, cands, rels = res
        for cnd, rel in zip(cands, rels):
            if rel:
                n_rel += 1
            else:
                n_irr += 1
                leak["principle"][1] += 1
                leak["action"][1] += 1
                leak["ent"][1] += 1
                leak["norm_text"][1] += 1
                leak["scene"][1] += 1
                if cnd["full"] < tau_full + 0.10 or cnd["quote"] < tau_quote + 0.10:
                    leak["action"][0] += 1
                if cnd["ent_max"] < ent_min + 0.05:
                    leak["ent"][0] += 1
                if cnd.get("pass_full") or cnd.get("pass_quote"):
                    leak["principle"][0] += 1
                if cnd.get("norm_text_sim", 0) < tau_norm_text + 0.10:
                    leak["norm_text"][0] += 1
                if cnd.get("scene_sim", 0) < 0.3:
                    leak["scene"][0] += 1
            samples.append({"key": cnd["key"], "full": cnd["full"], "quote": cnd["quote"],
                            "ent_max": cnd["ent_max"], "norm_text_sim": cnd.get("norm_text_sim", 0),
                            "scene_sim": cnd.get("scene_sim", 0), "relevant": rel})
    return leak, samples, n_rel, n_irr

def tune_gate(gate_sids, recs, lib, base_cfg, c, m, b, trace, rid, workers=4,
              max_rounds: int | None = None, patience: int | None = None,
              prev_traj: str | None = None):
    """gate   LLM        +  →   → LLM  (MAP)
    → macro-F1  (REDUCE) →     base     patience

    prev_traj:   win/f1/lift
      RETR_EVO_GATE_TUNE_MAX_ROUNDS   3   8
    patience RETR_EVO_GATE_TUNE_PATIENCE   2
      {gold_gate_config, macro_f1, kept, variants, leak_report, n_rel, n_irr, n_rounds}
    """
    import os
    if max_rounds is None:
        max_rounds = max(1, int(os.environ.get("RETR_EVO_GATE_TUNE_MAX_ROUNDS", "3") or "3"))
    if patience is None:
        patience = max(1, int(os.environ.get("RETR_EVO_GATE_TUNE_PATIENCE", "2") or "2"))
    t0 = time.time()
    vlib = V3.prepare_v3_lib(lib, base_cfg)
    cur_cfg = copy.deepcopy(base_cfg)
    cur_f1 = _validate_cfg(cur_cfg, gate_sids, recs, vlib, c, m, b, workers)
    best_cfg = copy.deepcopy(cur_cfg); best_f1 = cur_f1
    best_kept = ["base"]; best_variants = {"base": {"macro_f1": cur_f1}}
    best_leak = {"principle": [0, 0], "action": [0, 0], "ent": [0, 0]}
    best_n_rel = best_n_irr = 0
    no_improve = 0
    traj_note = (f"\n##       \n{prev_traj}\n"
                 if prev_traj else "")
    _log(f"  [gate ] base f1={cur_f1:.4f} n_gate={len(gate_sids)} "
         f"→  (max {max_rounds}, patience {patience}"
         f"{', +prev_traj' if prev_traj else ''})")
    for it in range(1, max_rounds + 1):
        leak, samples, n_rel, n_irr = _recall_relevance(gate_sids, recs, lib, vlib, cur_cfg, c, m, b)
        trace.log(step_id=f"r{rid}_gate_rel_it{it}", phase="gate-relevance", round=rid,
                  input_obj={"iter": it, "cfg": cur_cfg, "n_q": len(gate_sids)},
                  output_obj={"n_rel": n_rel, "n_irr": n_irr, "leak": leak},
                  summary_in=f"gate  it{it}", summary_out=f"rel{n_rel} irr{n_irr}")
        try:
            analysis = _gate_introspect(leak, samples)
            if traj_note:
                analysis = (analysis or "") + traj_note
        except Exception as e:
            analysis = traj_note; _log(f"      it{it}  : {e}")
        trace.log(step_id=f"r{rid}_gate_intro_it{it}", phase="gate-introspect", round=rid,
                  input_obj={"leak": leak, "n_samples": len(samples)},
                  output_obj={"analysis": analysis[:300]},
                  summary_in=f"gate  it{it}", summary_out=str(analysis)[:60])
        proposals = {}
        for i, temp in enumerate([0.3, 0.5, 0.8]):
            try:
                p = _llm_propose_gate(cur_cfg, leak, samples, temperature=temp, analysis=analysis)
                if p is not None and p != cur_cfg:
                    proposals[f"it{it}_t{i}"] = p
            except Exception as e:
                _log(f"      it{it} t{i}  : {e}")
        variants = {f"it{it}_base": copy.deepcopy(cur_cfg)}; variants.update(proposals)
        trace.log(step_id=f"r{rid}_gate_propose_it{it}", phase="gate-propose", round=rid,
                  input_obj={"leak": leak, "n_samples": len(samples), "analysis": analysis[:200]},
                  output_obj={"variants": list(variants.keys())},
                  summary_in=f"LLM gate  it{it}", summary_out=f"{len(variants)} ")
        scores = {}
        for nm, vcfg in variants.items():
            try:
                f1 = _validate_cfg(vcfg, gate_sids, recs, vlib, c, m, b, workers)
            except Exception as e:
                f1 = 0.0; _log(f"      {nm}  : {e}")
            scores[nm] = f1
            trace.log(step_id=f"r{rid}_gate_validate_{nm}", phase="gate-validate", round=rid,
                      input_obj={"variant": nm, "cfg": vcfg}, output_obj={"macro_f1": f1},
                      summary_in=nm, summary_out=f"f1={f1:.4f}", inline=True)
            _log(f"    it{it} {nm}: f1={f1:.4f}")
        rk = sorted(scores.items(), key=lambda x: -x[1])
        win = rk[0][0]; win_f1 = rk[0][1]
        kept = [win] + ([rk[1][0]] if len(rk) >= 2 and rk[0][1] - rk[1][1] < 0.01 and rk[1][1] > 0 else [])
        trace.log(step_id=f"r{rid}_gate_tour_it{it}", phase="gate-tournament", round=rid,
                  input_obj=scores, output_obj={"winner": win, "kept": kept, "it": it},
                  summary_in=f"gate  it{it}", summary_out=f"win={win} f1={win_f1:.4f}")
        if win_f1 > cur_f1 + 0.005:
            cur_cfg = copy.deepcopy(variants[win]); cur_f1 = win_f1; no_improve = 0
            _log(f"  [gate ] it{it}   {win} f1={win_f1:.4f} (↑)")
        else:
            no_improve += 1
            _log(f"  [gate ] it{it}   (best var {win}={win_f1:.4f} vs cur {cur_f1:.4f}) patience={no_improve}/{patience}")
        if cur_f1 > best_f1:
            best_f1 = cur_f1; best_cfg = copy.deepcopy(cur_cfg)
            best_kept = kept; best_variants = {nm: {"macro_f1": f} for nm, f in scores.items()}
            best_leak = leak; best_n_rel = n_rel; best_n_irr = n_irr
        if no_improve >= patience:
            _log(f"  [gate ] it{it}   {patience}    ")
            break
    trace.log(step_id=f"r{rid}_gate_gold", phase="gate-gold", round=rid,
              input_obj={"base_cfg": base_cfg}, output_obj={"gold_cfg": best_cfg, "macro_f1": best_f1},
              summary_in="gate tuned (multi-round)", summary_out=f"gold_f1={best_f1:.4f}")
    _log(f"  [gate ] done: gold_f1={best_f1:.4f} ({time.time()-t0:.1f}s) best_variants={list(best_variants)}")
    return {"gold_gate_config": best_cfg, "macro_f1": best_f1, "kept": best_kept,
            "variants": best_variants, "leak_report": best_leak,
            "n_rel": best_n_rel, "n_irr": best_n_irr, "n_rounds": it}
