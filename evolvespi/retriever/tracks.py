from __future__ import annotations
import copy
import json, os, time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import numpy as np
from evolvespi import (
    weight_eval_3p1 as EV, weight_retrieve as WR, weight_grid_3p1 as G, weight_config as WCFG)
from evolvespi import (
    COORD_DIMS, COORD_VALS)
from evolvespi import eval_dev_top5 as E
from evolvespi import retr_v3_gated as V3
from evolvespi.runtime.inject_runner import run_inject
from evolvespi import metrics as M
from evolvespi import RETR_SCENE622
from evolvespi import trace_log as TL
from evolvespi import hard_cases as HC
from evolvespi.retriever.retr_evolve import (
    _qctx, path_rerank, path_rewrite, path_both, path_summarize,
    CAND_POOL, INJECT_K, CLOSE_EPS, _log)

_sandbox_env = (os.environ.get("RETR_EVO_SANDBOX_DIR") or "").strip()
RETR_EVO_SANDBOX = Path(_sandbox_env) if _sandbox_env else (
    Path(__file__).resolve().parent
)
OUT_DIR = RETR_SCENE622 / "recall_weight_3p1"; OUT_DIR.mkdir(parents=True, exist_ok=True)
BEST_CFG = Path(__file__).resolve().parent / "current_best_config.json"
_PATH_FN = {"A1": path_rerank, "A2": path_rewrite, "A3": path_both}

def a3_out_judge_spec(spec: dict | None) -> dict:
    """A3_out   spec →   sys   judge_sys   sys   system """
    sp = spec or {}
    return {
        "user_template": sp.get("user_template"),
        "parse_mode": sp.get("parse_mode"),
        "sys": sp.get("judge_sys"),
    }

def a3_select_spec(spec: dict | None) -> dict:
    """  A3_out / A3_sum   A3   """
    sp = spec or {}
    return {"sys": sp.get("sys"), "top_k": sp.get("top_k"), "temperature": sp.get("temperature")}

_VOTE_TEMPS = [0.0, 0.2, 0.4]   # judge     3

def _bm_texts_empty(texts) -> bool:
    return not any(t for t in (texts or []) if t)

def _bm_cached(rec, texts, m, *, voted: bool, allow_empty: bool):
    """  BM     """
    if not allow_empty or not _bm_texts_empty(texts):
        return None
    try:
        from evolvespi import bm_cache as BMC
        hit = BMC.get(m, rec.get("sample_id"), voted=voted)
    except Exception:
        return None
    if not hit:
        return None
    return {
        "judgments": hit.get("judgments") or {},
        "labels": rec.get("labels") or hit.get("labels") or {},
        "ambiguous": bool(hit.get("ambiguous")),
        "correct": hit.get("correct", 0),
        "total": hit.get("total", 0),
        "raws": ["from_bm_cache"],
        "from_cache": True,
    }

def _bm_store(rec, texts, m, r, *, voted: bool, allow_empty: bool) -> None:
    if not allow_empty or not _bm_texts_empty(texts) or not r or r.get("from_cache"):
        return
    if not r.get("judgments"):
        return
    try:
        from evolvespi import bm_cache as BMC
        BMC.put(m, rec.get("sample_id"), r, voted=voted)
    except Exception:
        pass

def describe_scene(rec, c, m):
    """  VLM    +question+actions →
      LLM       ctx/  """
    from evolvespi.runtime.baseline_runner import resolve_image_path
    from evolvespi.runtime.utils import encode_image, judge_omit_temperature
    try:
        img = resolve_image_path(rec.get("image_path", ""))
        if not img.exists():
            return ""
        b64 = encode_image(img)
        acts = "; ".join(a.get("text", "") for a in (rec.get("actions") or [])[:6])
        q = rec.get("question", "")
        usr = ("   / / /  "
               "     150    ")
        msg = [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
            {"type": "text", "text": f" : {q}\n : {acts}\n{usr}"}]}]
        kwargs = {
            "model": m,
            "messages": msg,
            "max_tokens": 400,
            "timeout": float(os.environ.get("LLM_REQUEST_TIMEOUT", "120")),
        }
        if not judge_omit_temperature(m):
            kwargs["temperature"] = 0.1
        r = c.chat.completions.create(**kwargs)
        return (r.choices[0].message.content or "").strip()
    except Exception as e:
        _log(f"    describe_scene fail {str(rec.get('sample_id',''))[:16]}: {e}")
        return ""

def describe_scenes_for_recs(recs, c, m, workers=6):
    """  recs   scene_desc   VLM     LLM
      scene_desc       """
    sids = [s for s in recs if not recs[s].get("scene_desc")]
    if not sids:
        _log(f"  [scene_desc]     {len(recs)}  ")
        return recs
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(describe_scene, recs[s], c, m): s for s in sids}
        for f in as_completed(futs):
            s = futs[f]
            try:
                recs[s]["scene_desc"] = f.result()
            except Exception:
                recs[s]["scene_desc"] = ""
    n_have = sum(1 for s in recs if recs[s].get("scene_desc"))
    _log(f"  [scene_desc]   {len(sids)}     {n_have}/{len(recs)}  ")
    return recs

def _pick_judge_client(c, m, b):
    """  pick   ThreadPool   get_llm_client()
      pin RETR_PATH_ENDPOINTS get_llm_client   pin """
    try:
        from evolvespi.runtime.utils import get_llm_client
        return get_llm_client()
    except Exception:
        return c, m, b

def _inject_one(rec, texts, c, m, b, *, allow_empty=False, judge_spec=None):
    """  judge allow_empty=True texts   VLM BM
    judge_spec A4_out   prompt   run_inject """
    norms = [{"norm": t, "norm_key": f"g{i}"} for i, t in enumerate(texts) if t]
    try:
        c2, m2, b2 = _pick_judge_client(c, m, b)
        hit = _bm_cached(rec, texts, m2, voted=False, allow_empty=allow_empty)
        if hit:
            return hit
        r = run_inject({**rec, "sample_id": rec["sample_id"]}, norms,
                       client=c2, model=m2, backend=b2, max_norms=0,
                       prompt_style="benchmark_v1", allow_empty_norms=allow_empty,
                       judge_spec=judge_spec)
        out = {"judgments": r.get("judgments") or {}, "labels": rec.get("labels") or {},
               "raw": (r.get("raw") or "")[:1600], "correct": r.get("correct", 0),
               "total": r.get("total", 0)}
        _bm_store(rec, texts, m2, out, voted=False, allow_empty=allow_empty)
        return out
    except Exception as e:
        return {"judgments": {}, "labels": rec.get("labels") or {}, "error": str(e)[:120]}

def _as_proper_improper(v) -> str | None:
    x = str(v or "").lower().strip()
    if x in ("proper", " "):
        return "proper"
    if x in ("improper", " "):
        return "improper"
    return None

def aggregate_voted_judgments(per_vote: list[dict], labels: dict) -> tuple[dict, dict, bool]:
    """  GT   2-1     0   ambiguous

      ① labels∪judgments     / int vs str key
    ②   amb   2-1
    """
    labels_n = {str(k).strip(): v for k, v in (labels or {}).items()}
    votes_n = []
    for vote in per_vote or []:
        one = {}
        for k, v in (vote or {}).items():
            pi = _as_proper_improper(v)
            if pi:
                one[str(k).strip()] = pi
        votes_n.append(one)
    aids = list(labels_n.keys()) if labels_n else sorted({k for v in votes_n for k in v})
    agg: dict[str, str] = {}
    ambiguous = False
    for aid in aids:
        norm = [v[aid] for v in votes_n if v.get(aid) in ("proper", "improper")]
        if not norm:
            agg[aid] = "none"
            ambiguous = True
            continue
        cnt = Counter(norm)
        winner, nwin = cnt.most_common(1)[0]
        agg[aid] = winner
        if sum(1 for c in cnt.values() if c == nwin) > 1:
            ambiguous = True
    return agg, labels_n, ambiguous

def _inject_voted(rec, texts, c, m, b, votes=3, allow_empty=False, judge_spec=None):
    """3     GT   2-1   0   ambiguous   f1
    allow_empty=True texts   VLM BM
      judge   temperature   claude-sonnet-5-5     temperature """
    from evolvespi.runtime.utils import judge_omit_temperature

    norms = [{"norm": t, "norm_key": f"g{i}"} for i, t in enumerate(texts) if t]
    if not norms and not allow_empty:
        return {"judgments": {}, "labels": rec.get("labels") or {}, "ambiguous": True,
                "raws": [], "error": "no_norms"}

    c0, m0, b0 = _pick_judge_client(c, m, b)
    hit = _bm_cached(rec, texts, m0, voted=True, allow_empty=allow_empty)
    if hit:
        return hit
    if judge_omit_temperature(m0):
        try:
            r = run_inject({**rec, "sample_id": rec["sample_id"]}, norms,
                           client=c0, model=m0, backend=b0, max_norms=0,
                           prompt_style="benchmark_v1", temperature=0.0,
                           allow_empty_norms=allow_empty, judge_spec=judge_spec)
            judg = r.get("judgments") or {}
            labels = rec.get("labels") or {}
            agg, labels_n, ambiguous = aggregate_voted_judgments([judg], labels)
            out = {"judgments": agg, "labels": labels_n, "ambiguous": ambiguous,
                   "raws": [(r.get("raw") or "")[:600]], "single_default_temp": True}
            _bm_store(rec, texts, m0, out, voted=True, allow_empty=allow_empty)
            return out
        except Exception as e:
            return {"judgments": {}, "labels": rec.get("labels") or {}, "ambiguous": True,
                    "raws": [], "error": str(e)[:120], "single_default_temp": True}

    temps = _VOTE_TEMPS[:votes]
    per_vote = []
    for t in temps:
        try:
            c2, m2, b2 = _pick_judge_client(c, m, b)
            r = run_inject({**rec, "sample_id": rec["sample_id"]}, norms,
                           client=c2, model=m2, backend=b2, max_norms=0,
                           prompt_style="benchmark_v1", temperature=t,
                           allow_empty_norms=allow_empty, judge_spec=judge_spec)
            per_vote.append(r.get("judgments") or {})
        except Exception:
            per_vote.append({})
    labels = rec.get("labels") or {}
    agg, labels_n, ambiguous = aggregate_voted_judgments(per_vote, labels)
    out = {"judgments": agg, "labels": labels_n, "ambiguous": ambiguous,
           "raws": [str(v)[:600] for v in per_vote]}
    _bm_store(rec, texts, m0, out, voted=True, allow_empty=allow_empty)
    return out

def eval_macro_f1(recs, per_q, c, m, b, workers=6, voted=True, allow_empty=False,
                  judge_spec=None):
    """voted=True   3  +    False   gate
    allow_empty=True per_q[sid]   VLM BM
    judge_spec   run_inject   A4_out   prompt
    JUDGE_VOTED=0 / CLOSED_EVO_SINGLE_JUDGE=1     """
    from evolvespi.runtime.utils import (
        billing_dead, judge_use_voted, raise_if_billing_dead,
    )
    if not judge_use_voted():
        voted = False
    raise_if_billing_dead()
    out = []
    detail = {}
    def _one(sid):
        if billing_dead():
            return sid, {"judgments": {}, "labels": recs[sid].get("labels") or {},
                         "ambiguous": True, "raws": [], "error": "BILLING_ABORT"}
        if voted:
            r = _inject_voted(recs[sid], per_q[sid], c, m, b, allow_empty=allow_empty,
                              judge_spec=judge_spec)
            return sid, r
        return sid, _inject_one(recs[sid], per_q[sid], c, m, b, allow_empty=allow_empty,
                                judge_spec=judge_spec)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for f in as_completed([ex.submit(_one, s) for s in per_q]):
            try:
                sid, r = f.result(timeout=float(os.environ.get("RETR_FUTURE_TIMEOUT", "300")))
            except Exception as e:
                _log(f"  [eval_macro_f1] future  / : {str(e)[:120]}")
                continue
            r["sample_id"] = sid
            err = str(r.get("error") or "")
            if err and ("BILLING_ABORT" in err or " " in err or "403" in err):
                raise SystemExit(f"eval_macro_f1 billing abort: {err[:160]}")
            detail[sid] = {"judgments": r.get("judgments") or {}, "labels": r.get("labels") or {},
                           "raw": (r.get("raw") or r.get("raws") or ""), "ambiguous": r.get("ambiguous", False),
                           "error": r.get("error"), "from_cache": bool(r.get("from_cache"))}
            if not r.get("ambiguous"):
                out.append(r)
    mf = M.compute_macro_f1(out) if out else {"macro_f1": 0.0}
    n_amb = sum(1 for d in detail.values() if d.get("ambiguous"))
    n_hit = sum(1 for d in detail.values() if d.get("from_cache"))
    if n_hit:
        _log(f"  [eval_macro_f1] BM cache hit {n_hit}/{len(detail)}")
    return {"macro_f1": mf["macro_f1"], "n": len(out), "n_ambiguous": n_amb, "detail": detail}

def _lib_text(lib, k):
    nm = lib.get("norm_map") or {}
    nr = nm.get(k)
    if nr is None and "||" in str(k):
        sid, aid = str(k).split("||", 1)
        nr = nm.get((sid, aid))
    if not nr:
        return ""
    return nr.get("gen_norm") or nr.get("norm") or nr.get("norm_text") or ""

def _run_path(pn, spec, pools, recs, c, m, b, trace=None, rid=None, tag=None, workers=6):
    """Run one path over pools with the given spec -> per_q {sid: [texts]}.
      workers>1 _llm_call   get_llm_client →   round-robin
      pin RETR_PATH_ENDPOINTS
    If trace given, log per question (used for the final tournament).
    A3_sum / A3_out   A3 A3_sum     """
    if pn == "A3_out":
        return _run_path("A3", a3_select_spec(spec), pools, recs, c, m, b,
                         trace=trace, rid=rid, tag=tag, workers=workers)
    if pn == "A3_sum":
        return _run_a3_sum(spec, pools, recs, c, m, b, trace=trace, rid=rid, tag=tag, workers=workers)
    fn = _PATH_FN[pn]
    sids = list(pools.keys())
    n_workers = max(1, int(workers or 1))

    def _one(sid):
        ks, texts, k2t = pools[sid]
        ks_pool = ks[:CAND_POOL]; texts_pool = texts[:CAND_POOL]
        ctx = _qctx(sid, recs)
        try:
            if pn == "A1":
                pk, _ = fn(ctx, ks_pool, texts_pool, spec)
                out = [k2t.get(k, "") for k in pk]
            elif pn == "A2":
                k2n, _ = fn(ctx, ks_pool, texts_pool, spec)
                out = [k2n.get(k) or k2t.get(k, "") for k in ks_pool[:INJECT_K]]
            else:
                pk, _ = fn(ctx, ks_pool, texts_pool, spec)
                out = [t or k2t.get(k, "") for k, t in pk]
        except Exception as e:
            out = [k2t.get(k, "") for k in ks[:INJECT_K]]
            _log(f"    {pn} {sid[:18]} fail->A4:{e}")
        if trace is not None and rid is not None:
            trace.log(step_id=f"r{rid}_{tag}_{pn}_{sid[:10]}", phase=f"{tag}-{pn}", round=rid,
                      input_obj={"ctx": ctx[:160], "cands": [t[:50] for t in texts_pool[:4]]},
                      output_obj={"picked": out[:2]}, inline=True)
        return sid, out

    per_q = {}
    if n_workers <= 1 or len(sids) <= 1:
        for sid in sids:
            s, o = _one(sid)
            per_q[s] = o
    else:
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            for s, o in ex.map(_one, sids):
                per_q[s] = o
    return per_q

def _run_a3_sum(spec, pools, recs, c, m, b, trace=None, rid=None, tag=None, workers=6):
    """A3  +  →   →   """
    sids = list(pools.keys())
    n_workers = max(1, int(workers or 1))
    sel = a3_select_spec(spec)

    def _one(sid):
        ks, texts, k2t = pools[sid]
        ks_pool = ks[:CAND_POOL]; texts_pool = texts[:CAND_POOL]
        ctx = _qctx(sid, recs)
        try:
            pk, _ = path_both(ctx, ks_pool, texts_pool, sel)
            keys = [k for k, _t in pk]
            base_texts = [(_t or k2t.get(k, "")) for k, _t in pk]
            k2sum = path_summarize(ctx, keys, base_texts, spec)
            out = [k2sum.get(k) or t for k, t in zip(keys, base_texts)]
        except Exception as e:
            out = [k2t.get(k, "") for k in ks[:INJECT_K]]
            _log(f"    A3_sum {sid[:18]} fail->A4:{e}")
        if trace is not None and rid is not None:
            trace.log(step_id=f"r{rid}_{tag}_A3_sum_{sid[:10]}", phase=f"{tag}-A3_sum", round=rid,
                      input_obj={"ctx": ctx[:160]}, output_obj={"picked": out[:2]}, inline=True)
        return sid, out

    per_q = {}
    if n_workers <= 1 or len(sids) <= 1:
        for sid in sids:
            s, o = _one(sid)
            per_q[s] = o
    else:
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            for s, o in ex.map(_one, sids):
                per_q[s] = o
    return per_q

def _four_path_tournament(pools, recs, c, m, b, trace, rid, tag, workers=6, specs=None):
    """Run A4_direct + active evolvable paths -> eval -> tournament.
      A1/A2/A3/A4_out   A3_out/A3_sum   path_evolve.active_evolvable_paths
    Returns {winner, kept, results, best_macro_f1, per_q}."""
    from evolvespi.retriever.retr_evolve import DEFAULT_SPECS
    from evolvespi.retriever.path_evolve import (
        active_evolvable_paths)
    specs = specs or {}
    evo_paths = active_evolvable_paths()
    sids = list(pools.keys())
    _log(f"  [track {tag}] {len(sids)}q pool top-{CAND_POOL} inject top-{INJECT_K} "
         f"paths={list(evo_paths)}+A4_direct")
    base = {sid: [pools[sid][2].get(k, "") for k in pools[sid][0][:INJECT_K]] for sid in sids}
    trace.log(step_id=f"r{rid}_{tag}_A4_direct", phase=f"{tag}-A4", round=rid,
              input_obj={"n_q": len(sids)}, output_obj={"head": {s: base[s][:2] for s in sids[:3]}},
              summary_in=f"{len(sids)}q {tag} top{INJECT_K}", summary_out="baseline")
    paths = {"A4_direct": base}
    judge_specs = {}  # path -> judge_spec A4_out / A3_out
    for pn in evo_paths:
        sp = specs.get(pn) or DEFAULT_SPECS.get(pn) or {}
        if pn == "A4_out":
            k4 = int(sp.get("top_k") or INJECT_K)
            paths["A4_out"] = {sid: [pools[sid][2].get(k, "") for k in pools[sid][0][:k4]]
                               for sid in sids}
            judge_specs["A4_out"] = sp
        elif pn == "A3_out":
            paths["A3_out"] = _run_path("A3_out", sp, pools, recs, c, m, b,
                                        trace=trace, rid=rid, tag=tag, workers=workers)
            judge_specs["A3_out"] = a3_out_judge_spec(sp)
        else:
            paths[pn] = _run_path(pn, sp, pools, recs,
                                  c, m, b, trace=trace, rid=rid, tag=tag, workers=workers)
    res = {}
    for nm, pq in paths.items():
        mf = eval_macro_f1(recs, pq, c, m, b, workers, judge_spec=judge_specs.get(nm))
        res[nm] = {"macro_f1": mf["macro_f1"], "n": mf["n"]}
        trace.log(step_id=f"r{rid}_{tag}_eval_{nm}", phase=f"{tag}-eval", round=rid,
                  input_obj={"path": nm}, output_obj={"macro_f1": mf["macro_f1"]},
                  summary_in=nm, summary_out=f"f1={mf['macro_f1']:.4f}")
        _log(f"    {nm}: f1={mf['macro_f1']:.4f}")
    rk = sorted(res.items(), key=lambda x: -x[1]["macro_f1"])
    win = rk[0][0]
    kept = [win] + ([rk[1][0]] if len(rk) >= 2 and rk[0][1]["macro_f1"] - rk[1][1]["macro_f1"] < CLOSE_EPS else [])
    trace.log(step_id=f"r{rid}_{tag}_tour", phase=f"{tag}-tournament", round=rid,
              input_obj=res, output_obj={"winner": win, "kept": kept},
              summary_in=f"{tag} path tournament", summary_out=f"win={win} kept={kept}")
    _log(f"  [track {tag}] win={win} kept={kept} best={rk[0][1]['macro_f1']:.4f}")
    return {"winner": win, "kept": kept, "results": res,
            "best_macro_f1": rk[0][1]["macro_f1"], "per_q": paths[win]}

def grid_topk(pack, strat, k=CAND_POOL):
    sc = WR.score_pack(strat, pack); o = np.argsort(-sc)
    return [pack["keys"][i] for i in o[:k]], [pack["norm_texts"][i] for i in o[:k]]

def grid_track(packs, recs, c, m, b, trace, rid, workers=6):
    """Track A grid: per-round coordinate-descent tune strat once -> top-30 pool
    -> A1/A2/A3 self-evolve + 4-path tournament (path_evolve)."""
    from evolvespi import path_evolve as PE
    start = json.loads(BEST_CFG.read_text("utf-8")) if BEST_CFG.exists() else dict(WCFG.STAGE1_INITIAL)
    cd = G.run_coord(packs, start, COORD_DIMS, COORD_VALS, "auc", max_rounds=1)
    strat = cd["best_config"]
    trace.log(step_id=f"r{rid}_grid_cd", phase="grid-cd", round=rid,
              input_obj={"start": start}, output_obj={"strat": strat, "auc": cd.get("best_fitness")},
              summary_in="grid CD once", summary_out=f"auc={cd.get('best_fitness')}")
    _log(f"  [grid CD] auc={cd.get('best_fitness')}")
    pools = {}
    for p in packs:
        ks, texts = grid_topk(p, strat, CAND_POOL)
        pools[p["sample_id"]] = (ks, texts, dict(zip(p["keys"], p["norm_texts"])))
    res = PE.evolve_track_paths("grid", pools, recs, c, m, b, trace, rid, workers)
    res["grid_strat"] = strat
    res["grid_cd_auc"] = cd.get("best_fitness")
    return res

def gate_track(gate_sids, recs, lib, c, m, b, trace, rid, workers=6, eval_sids=None,
               base_cfg=None, prev_traj: str | None = None, backfill_sids=None):
    """Track B gate: gate  ( ,  gate_sids  ) ->   gold gate   eval_sids
    -> A1/A2/A3/A4_out   + tournament

    gate_sids:   gate  /  eval_sids: 4
    eval_sids=None   gate_sids
    base_cfg:   gold   None   V3.load_v3_config()
    prev_traj:     gate
    backfill_sids:     eval_pool       eval
    """
    from evolvespi import gate_tune as GT
    from evolvespi import path_evolve as PE
    pool_sids = eval_sids or gate_sids
    cfg = copy.deepcopy(base_cfg) if base_cfg else V3.load_v3_config()
    if prev_traj:
        _log(f"  [gate]  : {prev_traj[:120]}")
    try:
        tg = GT.tune_gate(gate_sids, recs, lib, cfg, c, m, b, trace, rid, workers,
                          prev_traj=prev_traj)
        gold_cfg = tg["gold_gate_config"]
        tune_f1 = tg["macro_f1"]; tune_variants = tg["variants"]; tune_kept = tg["kept"]
    except Exception as e:
        _log(f"  [gate tune] fail fallback cur cfg: {e}")
        gold_cfg = dict(cfg); tune_f1 = None; tune_variants = {}; tune_kept = []
    trace.log(step_id=f"r{rid}_gate_gold", phase="gate-gold", round=rid,
              input_obj={"base_cfg": cfg}, output_obj={"gold_cfg": gold_cfg, "tune_f1": tune_f1},
              summary_in="gate tuned", summary_out=f"gold_f1={tune_f1}")
    vlib = V3.prepare_v3_lib(lib, gold_cfg)
    pools = {}
    for sid in pool_sids:
        rec = recs.get(sid)
        if not rec:
            continue
        qf = E._q_facet(rec)
        q_texts = [a.get("text", "") for a in (rec.get("actions") or [])]
        qembs = GT._q_action_embs(rec)
        qp = GT.q_principle_emb(rec)
        cands = GT._gate_recall_full(sid, qf, q_texts, qembs, qp, vlib, gold_cfg)
        keys = [cnd["key"] for cnd in cands[:CAND_POOL]]
        texts = [_lib_text(lib, k) for k in keys]
        pools[sid] = (keys, texts, dict(zip(keys, texts)))
        trace.log(step_id=f"r{rid}_gate_recall_{sid[:10]}", phase="gate-recall", round=rid,
                  input_obj={"sid": sid, "gold_cfg": gold_cfg},
                  output_obj={"n_cand": len(keys), "head": texts[:2]},
                  summary_in=f"gold-gate recall {sid[:16]}", summary_out=f"cand {len(keys)}")
    _log(f"  [gate recall] {len(pools)}q   (eval )")
    empty_sids = [s for s, p in pools.items() if not p[0]]
    if empty_sids and backfill_sids:
        _log(f"  [gate recall] {len(empty_sids)}   0     backfill({len(backfill_sids)})  ")
        backfill_iter = iter(backfill_sids)
        filled = 0
        for esid in empty_sids:
            if filled >= len(empty_sids):
                break
            for bsid in backfill_iter:
                brec = recs.get(bsid)
                if not brec or bsid in pools:
                    continue
                bqf = E._q_facet(brec)
                bq_texts = [a.get("text", "") for a in (brec.get("actions") or [])]
                bqembs = GT._q_action_embs(brec)
                bqp = GT.q_principle_emb(brec)
                bcands = GT._gate_recall_full(bsid, bqf, bq_texts, bqembs, bqp, vlib, gold_cfg)
                if bcands:
                    bkeys = [cnd["key"] for cnd in bcands[:CAND_POOL]]
                    btexts = [_lib_text(lib, k) for k in bkeys]
                    pools[bsid] = (bkeys, btexts, dict(zip(bkeys, btexts)))
                    del pools[esid]  #
                    filled += 1
                    _log(f"     : {esid[:16]} -> {bsid[:16]} (cand {len(bkeys)})")
                    break
        _log(f"  [gate recall]   {filled}/{len(empty_sids)}   0  ")
    still_empty = [s for s, p in pools.items() if not p[0]]
    if still_empty:
        pools = {s: p for s, p in pools.items() if p[0]}
        _log(f"  [gate recall] backfill     {len(still_empty)}   0  : {[s[:18] for s in still_empty]}")
        trace.log(step_id=f"r{rid}_gate_drop_empty", phase="gate-recall", round=rid,
                  input_obj={"still_empty_sids": still_empty},
                  output_obj={"n_eval_kept": len(pools)},
                  summary_in="backfill ", summary_out=f"drop{len(still_empty)} keep{len(pools)}")
    else:
        trace.log(step_id=f"r{rid}_gate_fill_empty", phase="gate-recall", round=rid,
                  input_obj={"n_empty": len(empty_sids), "n_filled": filled if empty_sids else 0},
                  output_obj={"n_eval_kept": len(pools)},
                  summary_in=" ", summary_out=f"fill{filled if empty_sids else 0} keep{len(pools)}")
    eval_recs = {s: recs[s] for s in pools if s in recs}
    describe_scenes_for_recs(eval_recs, c, m, workers)
    trace.log(step_id=f"r{rid}_gate_scene_desc", phase="gate-scene-desc", round=rid,
              input_obj={"n_q": len(eval_recs)},
              output_obj={"n_have_desc": sum(1 for s in eval_recs if eval_recs[s].get("scene_desc"))},
              summary_in="VLM ", summary_out=f"{sum(1 for s in eval_recs if eval_recs[s].get('scene_desc'))}/{len(eval_recs)}")
    res = PE.evolve_track_paths("gate", pools, recs, c, m, b, trace, rid, workers)
    res["gold_gate_config"] = gold_cfg
    res["gate_tune_macro_f1"] = tune_f1
    res["gate_tune_variants"] = tune_variants
    res["gate_tune_kept"] = tune_kept
    return res

HISTORY_PATH = RETR_EVO_SANDBOX / "output" / "retr_evo_history.jsonl"
CKPT_DIR = RETR_EVO_SANDBOX / "output" / "checkpoints"
CKPT_PATH = CKPT_DIR / "run_progress.json"

def _save_small_round_ckpt(*, next_sr: int, rounds: int, history: list, round_snaps: list,
                           prev_gold_cfg, prev_traj, tracks: str, eval_mode: str) -> None:
    """④       snaps """
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "next_sr": int(next_sr),
        "rounds": int(rounds),
        "tracks": tracks,
        "eval_mode": eval_mode,
        "history": history,
        "round_snaps": round_snaps,
        "prev_gold_cfg": prev_gold_cfg,
        "prev_traj": prev_traj,
        "completed_small_rounds": [h.get("small_round") for h in history],
    }
    tmp = CKPT_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), "utf-8")
    tmp.replace(CKPT_PATH)
    _log(f"  [ckpt]   → next_sr={next_sr}/{rounds} "
         f"done={payload['completed_small_rounds']}")

def _load_small_round_ckpt(rounds: int) -> dict | None:
    if os.environ.get("RETR_EVO_RESUME", "1").strip().lower() in ("0", "false", "no"):
        return None
    if not CKPT_PATH.exists():
        return None
    try:
        ck = json.loads(CKPT_PATH.read_text("utf-8"))
    except Exception as e:
        _log(f"  [ckpt]  : {e}")
        return None
    nxt = int(ck.get("next_sr") or 1)
    if not ck.get("round_snaps"):
        return None
    if 2 <= nxt <= int(rounds):
        return ck
    if nxt > int(rounds):
        ck["_val_only"] = True
        return ck
    return None

def _clear_small_round_ckpt() -> None:
    try:
        if CKPT_PATH.exists():
            CKPT_PATH.unlink()
    except Exception:
        pass

HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)

def run_val_eval(*, gold_gate_config, evolved_specs, winner, val_sids, recs, lib,
                 c, m, b, workers=6, trace=None, rid=0):
    """    hard cases   gold gate + winner
      val        +judge → val_macro_f1   BM
      {val_macro_f1, val_bm_f1, val_lift, n_val, winner} """
    from evolvespi import gate_tune as GT
    if not val_sids:
        return {"val_macro_f1": None, "val_bm_f1": None, "val_lift": None, "n_val": 0, "winner": winner}
    t0 = time.time()
    _log(f"  [val_eval]   {len(val_sids)}q (gold gate + winner={winner})")
    vlib = V3.prepare_v3_lib(lib, gold_gate_config or V3.load_v3_config())
    pools = {}
    for sid in val_sids:
        rec = recs.get(sid)
        if not rec:
            continue
        qf = E._q_facet(rec)
        q_texts = [a.get("text", "") for a in (rec.get("actions") or [])]
        qembs = GT._q_action_embs(rec)
        qp = GT.q_principle_emb(rec)
        cands = GT._gate_recall_full(sid, qf, q_texts, qembs, qp, vlib, gold_gate_config or V3.load_v3_config())
        keys = [cnd["key"] for cnd in cands[:CAND_POOL]]
        texts = [_lib_text(lib, k) for k in keys]
        pools[sid] = (keys, texts, dict(zip(keys, texts)))
    pools = {s: p for s, p in pools.items() if p[0]}   #   0
    n_val = len(pools)
    if not n_val:
        _log(f"  [val_eval] val   0    ")
        return {"val_macro_f1": None, "val_bm_f1": None, "val_lift": None, "n_val": 0, "winner": winner}
    judge_spec = None
    if winner == "A4_direct":
        per_q = {sid: [pools[sid][2].get(k, "") for k in pools[sid][0][:INJECT_K]] for sid in pools}
    elif winner == "A4_out":
        sp = evolved_specs.get("A4_out") or {}
        k = int(sp.get("top_k") or INJECT_K)
        per_q = {sid: [pools[sid][2].get(key, "") for key in pools[sid][0][:k]] for sid in pools}
        judge_spec = sp
    elif winner == "A3_out":
        sp = evolved_specs.get("A3_out") or {}
        per_q = _run_path("A3_out", sp, pools, recs, c, m, b, workers=workers)
        judge_spec = a3_out_judge_spec(sp)
    elif winner in ("A1", "A2", "A3", "A3_sum"):
        per_q = _run_path(winner, evolved_specs.get(winner, {}), pools, recs, c, m, b, workers=workers)
    elif winner == "merged":
        per_q = _run_path("A3", evolved_specs.get("merged", {}), pools, recs, c, m, b, workers=workers)
    else:
        per_q = {sid: [pools[sid][2].get(k, "") for k in pools[sid][0][:INJECT_K]] for sid in pools}
    describe_scenes_for_recs({s: recs[s] for s in pools if s in recs}, c, m, workers)
    mf = eval_macro_f1(recs, per_q, c, m, b, workers, voted=True, judge_spec=judge_spec)
    val_f1 = mf["macro_f1"]
    a0_pq = {sid: [] for sid in pools}
    a0 = eval_macro_f1(recs, a0_pq, c, m, b, workers, voted=True, allow_empty=True)
    val_bm = a0["macro_f1"]
    val_lift = round(val_f1 - val_bm, 4)
    _log(f"  [val_eval] val_macro_f1={val_f1:.4f} BM={val_bm:.4f} lift={val_lift} ({time.time()-t0:.1f}s, {n_val}q)")
    if trace is not None:
        trace.log(step_id=f"r{rid}_val_eval", phase="val-eval", round=rid,
                  input_obj={"n_val": n_val, "winner": winner, "gold_gate_config": gold_gate_config},
                  output_obj={"val_macro_f1": val_f1, "val_bm_f1": val_bm, "val_lift": val_lift},
                  summary_in=" ", summary_out=f"val_f1={val_f1:.4f} BM={val_bm:.4f} lift={val_lift}")
    return {"val_macro_f1": round(val_f1, 4), "val_bm_f1": round(val_bm, 4),
            "val_lift": val_lift, "n_val": n_val, "winner": winner}

def _history_append(record: dict):
    try:
        with open(HISTORY_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception:
        pass

def run_evolution(*, rounds=3, patience=2, n_grid=20, n_gate=10, metric="macro_f1",
                  tracks: str | None = None, lib_path: str | None = None):
    """Two-track parallel retrieval evolution —     rounds

      grid_track(CD   strat + A1/A2/A3  ) + gate_track(tune_gate + path  )
    eval   cumulative   k   k*n_eval     gate   gold_cfg/
      RETR_EVO_EVAL_MODE=rotate     val
    tracks: "grid,gate"( ) / "gate" / "grid"
    Returns {best_config, gold_gate_config, dev_macro_f1, evolved_specs, history, ...}
    """
    from evolvespi.runtime.utils import get_llm_client, vllm_reachable
    from evolvespi import path_evolve as PE
    tracks = (tracks or os.environ.get("RETR_EVO_TRACKS") or "grid,gate").lower()
    do_grid = "grid" in tracks
    do_gate = "gate" in tracks
    t0 = time.time()
    trace = TL.TraceLogger(RETR_EVO_SANDBOX); trace.clear()
    best_snap = None
    try:
        ckpt0 = _load_small_round_ckpt(int(rounds))
        if ckpt0:
            _log(f"[run_evolution] ④ RESUME   next_sr={ckpt0.get('next_sr')} "
                 f"done={ckpt0.get('completed_small_rounds')}")
        else:
            if HISTORY_PATH.exists():
                HISTORY_PATH.unlink()
            for _tk in (("grid", "gate") if (do_grid or do_gate) else ()):
                PE.archive_specs(_tk, tag="pre")
            _clear_small_round_ckpt()
        if not vllm_reachable():
            raise SystemExit("vLLM unreachable")
        c, m, b = get_llm_client()
        n_eval = int(os.environ.get("RETR_EVO_N_EVAL", "30"))
        n_val = int(os.environ.get("RETR_EVO_N_VAL", "0"))  # 0=
        hard = HC.select_hard_cases(n_grid=n_grid, n_gate=n_gate, n_eval=n_eval, round=0)
        grid_sids = hard["grid"]
        eval_pool = hard.get("recallable_pool") or hard.get("eval") or hard["gate"]   #   recallable
        _n_eval_used = min(int(rounds) * n_eval, len(eval_pool)) if eval_pool else 0
        eval_used_union = set(eval_pool[:_n_eval_used]) if eval_pool else set()
        val_sids = HC.select_val_cases(n=n_val, exclude=eval_used_union | set(grid_sids))
        all_sids = list(dict.fromkeys((grid_sids if do_grid else []) + (eval_pool if do_gate else []) + val_sids))
        recs = {r["sample_id"]: r for r in HC.get_case_records(all_sids)}
        recs = {s: recs[s] for s in all_sids if s in recs}
        val_sids = [s for s in val_sids if s in recs]
        trace.log(step_id="r_hard", phase="hard-cases", round=0,
                  input_obj={"n_grid": n_grid, "n_gate": n_gate, "n_eval": n_eval, "n_val": n_val, "tracks": tracks},
                  output_obj={"grid": len(grid_sids), "gate": len(hard["gate"]),
                              "eval_pool": len(eval_pool), "eval_used": len(eval_used_union), "val": len(val_sids), "have": len(recs)},
                  summary_in="hard cases", summary_out=f"grid{len(grid_sids)} gate{len(hard['gate'])} eval_pool{len(eval_pool)} val{len(val_sids)} tracks={tracks}")
        if len(recs) == 0:
            raise SystemExit(
                f"retr_evo fail-fast: case loader have=0 "
                f"(grid={len(grid_sids)} gate={len(hard['gate'])} eval_pool={len(eval_pool)} "
                f"val={len(val_sids)}).   RETR_EVO_LIB / hard     0 f1 "
            )
        if do_gate and len(val_sids) == 0:
            raise SystemExit(
                f"retr_evo fail-fast: n_val_q=0 (eval_used={len(eval_used_union)} "
                f"eval_pool={len(eval_pool)}). val     "
            )
        packs = []
        if do_grid:
            _log("[run_evolution] build_packs ... (once, reused across small rounds)")
            packs_all = EV.build_packs(limit=0, top_k_per_hint=5, max_candidates=CAND_POOL)
            packs = [p for p in packs_all if p["sample_id"] in set(grid_sids)]
        lib = E.build_lib(lib_path or E.TRAIN_LIB)
        if lib_path:
            _log(f"[run_evolution]  : {lib_path}")

        def _stub(name):
            return {"best_macro_f1": -1.0, "winner": None, "kept": [], "results": {},
                    "evolved_specs": {}, "adopt_log": {}, "errors": {}, "grid_strat": {},
                    "grid_cd_auc": None, "gold_gate_config": {}, "name": name}

        history = []
        round_snaps = []        #   snapshot   val
        last_A = last_B = {}
        n_pool = len(eval_pool) if eval_pool else 0
        eval_mode = (os.environ.get("RETR_EVO_EVAL_MODE") or "cumulative").strip().lower()
        if eval_mode not in ("cumulative", "rotate"):
            eval_mode = "cumulative"
        prev_gold_cfg = None
        prev_traj = None
        start_sr = 1
        if ckpt0:
            history = list(ckpt0.get("history") or [])
            round_snaps = list(ckpt0.get("round_snaps") or [])
            prev_gold_cfg = ckpt0.get("prev_gold_cfg")
            prev_traj = ckpt0.get("prev_traj")
            start_sr = int(ckpt0.get("next_sr") or 1)
            if ckpt0.get("_val_only") or start_sr > int(rounds):
                start_sr = int(rounds) + 1
                _log(f"[run_evolution] ④ RESUME val-only "
                     f"(snaps={len(round_snaps)} winner="
                     f"{(round_snaps[-1] or {}).get('winner') if round_snaps else None})")
            if not HISTORY_PATH.exists() and history:
                for rec in history:
                    _history_append(rec)
        for sr in range(start_sr, int(rounds) + 1):
            _log(f"===== retr_evo   {sr}/{rounds} (tracks={tracks}) =====")
            if n_pool and do_gate:
                if eval_mode == "cumulative":
                    n_take = min(sr * n_eval, n_pool)
                    eval_sids = list(eval_pool[:n_take])
                    n_gate_take = min(sr * n_gate, len(eval_sids))
                    gate_sids = list(eval_sids[:n_gate_take])
                else:
                    start = ((sr - 1) * n_eval) % n_pool
                    eval_sids = [eval_pool[(start + i) % n_pool]
                                 for i in range(min(n_eval, n_pool))]
                    gate_sids = ([eval_sids[(sr * n_gate + i) % len(eval_sids)]
                                  for i in range(min(n_gate, len(eval_sids)))]
                                 if eval_sids else [])
            else:
                eval_sids = hard.get("eval") or hard["gate"]
                gate_sids = (list(eval_sids[:min(n_gate, len(eval_sids))])
                             if eval_sids and do_gate else [])
            _log(f"  [eval {eval_mode}]  {sr}: eval={len(eval_sids)}  "
                 f"gate={len(gate_sids)}  (pool={n_pool})")
            A = grid_track(packs, recs, c, m, b, trace, sr) if do_grid else _stub("grid")
            _backfill = [s for s in eval_pool if s not in set(eval_sids)] if (n_pool and do_gate) else []
            B = gate_track(gate_sids, recs, lib, c, m, b, trace, sr,
                           eval_sids=eval_sids,
                           base_cfg=prev_gold_cfg,
                           prev_traj=prev_traj,
                           backfill_sids=_backfill) if do_gate else _stub("gate")
            last_A, last_B = A, B
            if B.get("gold_gate_config"):
                prev_gold_cfg = B["gold_gate_config"]
            dev_f1 = max(A["best_macro_f1"], B["best_macro_f1"])
            prev_dev_f1 = history[-1]["dev_f1"] if history else None
            improved_over_prev = (dev_f1 > prev_dev_f1) if prev_dev_f1 is not None else None
            win_track = "gate" if B["best_macro_f1"] >= A["best_macro_f1"] else "grid"
            win_res = B if win_track == "gate" else A
            bm_f1 = win_res.get("bm_f1")
            lift = win_res.get("lift_vs_bm")
            sr_champion_ok = (lift is None) or (float(lift) >= -1e-9)
            if not sr_champion_ok:
                _log(f"  ⚠️  {sr} win={win_res.get('winner')} lift={lift}<0 "
                     f"→     champion")
            prev_traj = (
                f" {sr}: win={win_res.get('winner')} f1={dev_f1:.4f} "
                f"BM={bm_f1} lift={lift} gate_tune={B.get('gate_tune_macro_f1')} "
                f"n_eval={len(eval_sids)} n_gate={len(gate_sids)} mode={eval_mode} "
                f"champion_ok={sr_champion_ok}"
            )
            rec = {
                "small_round": sr,
                "grid_f1": A["best_macro_f1"], "gate_f1": B["best_macro_f1"],
                "dev_f1": dev_f1,
                "prev_dev_f1": prev_dev_f1, "improved_over_prev": improved_over_prev,
                "win_track": win_track, "winner": win_res.get("winner"),
                "bm_f1": bm_f1, "lift_vs_bm": lift,
                "champion_ok": sr_champion_ok,
                "merged": win_res.get("merged"), "merged_f1": win_res.get("merged_f1"),
                "beating": win_res.get("beating"),
                "grid_winner": A["winner"], "gate_winner": B["winner"],
                "grid_kept": A["kept"], "gate_kept": B["kept"],
                "grid_adopt": {k: {"adopted": v["adopted"], "cur_f1": v["cur_f1"]}
                               for k, v in (A.get("adopt_log") or {}).items()},
                "gate_adopt": {k: {"adopted": v["adopted"], "cur_f1": v["cur_f1"]}
                               for k, v in (B.get("adopt_log") or {}).items()},
                "grid_errors_n": {k: len(v) for k, v in (A.get("errors") or {}).items()},
                "gate_errors_n": {k: len(v) for k, v in (B.get("errors") or {}).items()},
                "grid_cd_auc": A.get("grid_cd_auc"),
                "n_eval": len(eval_sids), "eval_sids_head": [s[:18] for s in eval_sids[:3]],
            }
            history.append(rec); _history_append(rec)
            trace.log(step_id=f"r{sr}_small_round_summary", phase="small-round-summary", round=sr,
                      input_obj={"small_round": sr, "eval_sids": eval_sids},
                      output_obj=rec,
                      summary_in=f" {sr} ", summary_out=f"dev_f1={dev_f1:.4f} BM={bm_f1} lift={lift} n_eval={len(eval_sids)}")
            _log(f"   {sr}: dev_f1={dev_f1:.4f} BM={bm_f1} lift={lift} n_eval={len(eval_sids)} grid={A['best_macro_f1']:.4f} gate={B['best_macro_f1']:.4f}")
            round_snaps.append({
                "small_round": sr, "win_track": win_track, "winner": win_res.get("winner"),
                "grid_spec": A.get("evolved_specs", {}), "gate_spec": B.get("evolved_specs", {}),
                "gold_gate_config": B.get("gold_gate_config", {}), "grid_strat": A.get("grid_strat", {}),
                "dev_f1": dev_f1, "lift_vs_bm": lift, "champion_ok": sr_champion_ok,
            })
            try:
                if do_gate and B.get("evolved_specs"):
                    PE.snapshot_specs("gate", B["evolved_specs"], tag=f"sr{sr}")
                if do_grid and A.get("evolved_specs"):
                    PE.snapshot_specs("grid", A["evolved_specs"], tag=f"sr{sr}")
            except Exception:
                pass
            _save_small_round_ckpt(
                next_sr=sr + 1, rounds=int(rounds), history=history,
                round_snaps=round_snaps, prev_gold_cfg=prev_gold_cfg,
                prev_traj=prev_traj, tracks=tracks, eval_mode=eval_mode)

        _outer_r = int(os.environ.get("OUTER_ROUND") or "0")
        _outer_m = int(os.environ.get("OUTER_MAX_ROUNDS") or "0")
        _last_outer = _outer_m > 0 and _outer_r >= _outer_m
        _defer_val = (os.environ.get("RETR_EVO_DEFER_VAL") or "1").strip().lower() not in (
            "0", "false", "no", "off")
        _run_val = (not _defer_val) or _last_outer
        best_snap = None; best_val_f1 = -1.0; best_val_idx = None
        val_res = {"val_macro_f1": None, "val_bm_f1": None, "val_lift": None, "n_val": 0}
        val_per_round = []
        if (not _run_val) and round_snaps:
            best_snap = round_snaps[-1]
            best_val_idx = best_snap.get("small_round")
            best_val_f1 = float(best_snap.get("dev_f1") or 0.0)
            _log(f"  [val SKIP]    {best_val_idx} dev_f1={best_val_f1:.4f}   val/test")
        for snap in (round_snaps if _run_val else []):
            try:
                win_track = snap.get("win_track") or ("gate" if do_gate else "grid")
                win_snap_spec = snap.get("gate_spec" if win_track == "gate" else "grid_spec", {})
                vr = run_val_eval(
                    gold_gate_config=snap.get("gold_gate_config", {}) or V3.load_v3_config(),
                    evolved_specs=win_snap_spec, winner=snap.get("winner"),
                    val_sids=val_sids, recs=recs, lib=lib, c=c, m=m, b=b,
                    workers=int(os.environ.get("RETR_EVO_VAL_WORKERS", "6")),
                    trace=trace, rid=snap["small_round"])
                vf = vr.get("val_macro_f1") or 0.0
            except Exception as e:
                _log(f"  [val_eval  {snap['small_round']}]  : {e}")
                vf = 0.0; vr = {"val_macro_f1": None, "val_bm_f1": None, "val_lift": None, "n_val": 0, "error": str(e)[:200]}
            val_per_round.append({"small_round": snap["small_round"], "val_macro_f1": vf,
                                  "val_bm_f1": vr.get("val_bm_f1"), "val_lift": vr.get("val_lift"), "n_val": vr.get("n_val", 0)})
            _log(f"  [val  ]  {snap['small_round']}: val_f1={vf:.4f} BM={vr.get('val_bm_f1')} lift={vr.get('val_lift')}")
            if vf > best_val_f1 + 1e-9:
                best_val_f1 = vf; best_snap = snap; best_val_idx = snap["small_round"]
                val_res = vr
        if best_val_idx is not None and len(round_snaps) > 1:
            _log(f"  ⚠️   val    {best_val_idx} (val_f1={best_val_f1:.4f})")
            PE.save_specs("grid", best_snap.get("grid_spec", {}))
            PE.save_specs("gate", best_snap.get("gate_spec", {}))
            trace.log(step_id="r_pick_by_val", phase="pick-by-val", round=len(history),
                      input_obj={"n_rounds": len(round_snaps), "val_per_round": val_per_round},
                      output_obj={"best_round": best_val_idx, "best_val_f1": best_val_f1},
                      summary_in="val  ", summary_out=f" {best_val_idx} val_f1={best_val_f1:.4f}")

        snap = best_snap or {}
        if _run_val and best_val_idx is not None:
            val_res = next((v for v in val_per_round if v["small_round"] == best_val_idx),
                           {"val_macro_f1": None, "val_bm_f1": None, "val_lift": None, "n_val": 0})
            if isinstance(val_res, dict) and val_res.get("n_val") is None:
                val_res["n_val"] = val_res.get("n_val_q") or 0
        else:
            val_res = {"val_macro_f1": None, "val_bm_f1": None, "val_lift": None, "n_val": 0}
        best_dev_f1 = snap.get("dev_f1", 0.0) if snap else 0.0
        gate_cfg = snap.get("gold_gate_config") or {}
        grid_cfg = snap.get("grid_strat") or {}
        best_cfg = gate_cfg if gate_cfg else grid_cfg
        val_lift = val_res.get("val_lift")
        try:
            champion_ok = (val_lift is None) or (float(val_lift) >= -1e-9)
        except (TypeError, ValueError):
            champion_ok = bool(snap.get("champion_ok", True))
        if not champion_ok:
            _log(f"  ⚠️ val  {best_val_idx}   val_lift={val_lift}<0 "
                 f"→ champion_ok=False   config   ")
        ext_winner = snap.get("winner") if champion_ok else None
        out = {"status": "done", "round": len(history), "metric": metric,
               "best_config": best_cfg, "best_fitness": best_val_f1,
               "best_round": best_val_idx,
               "selection_rule": "val_macro_f1",
               "champion_ok": champion_ok,
               "explore_only_winner": None if champion_ok else snap.get("winner"),
               "grid_winner": history[-1]["grid_winner"] if history else None,
               "grid_kept": history[-1]["grid_kept"] if history else [],
               "grid_results": last_A.get("results", {}),
               "grid_evolved_specs": snap.get("grid_spec", {}),
               "gate_winner": history[-1]["gate_winner"] if history else None,
               "gate_kept": history[-1]["gate_kept"] if history else [],
               "gate_results": last_B.get("results", {}),
               "gate_evolved_specs": snap.get("gate_spec", {}),
               "gold_gate_config": gate_cfg,
               "gate_macro_f1": best_dev_f1,
               "dev_macro_f1": best_dev_f1, "n_rounds": len(history),
               "n_grid_q": len(grid_sids), "n_gate_q": n_gate,
               "bm_f1": (next((h.get("bm_f1") for h in history
                               if h.get("small_round") == best_val_idx), None)
                         if best_val_idx is not None else
                         (history[-1].get("bm_f1") if history else None)),
               "lift_vs_bm": (next((h.get("lift_vs_bm") for h in history
                                    if h.get("small_round") == best_val_idx), None)
                              if best_val_idx is not None else
                              (history[-1].get("lift_vs_bm") if history else None)),
               "merged": history[-1].get("merged") if history else None,
               "winner": ext_winner if ext_winner is not None else snap.get("winner"),
               "val_macro_f1": val_res.get("val_macro_f1"),
               "val_bm_f1": val_res.get("val_bm_f1"),
               "val_lift": val_res.get("val_lift"),
               "n_val_q": val_res.get("n_val"),
               "val_per_round": val_per_round,
               "history": history, "history_path": str(HISTORY_PATH),
               "elapsed_s": round(time.time() - t0, 1)}
        _clear_small_round_ckpt()
        _log("[run_evolution] ④ ckpt     ")
    except Exception as e:
        import traceback
        out = {"status": "crashed", "error": str(e)[:500],
               "traceback": traceback.format_exc()[-1500:], "elapsed_s": round(time.time() - t0, 1)}
        _log(f"[run_evolution] CRASH: {e}")
    try:
        if best_snap:
            for _tk in (("grid", "gate") if (do_grid or do_gate) else ()):
                _sp = best_snap.get("grid_spec" if _tk == "grid" else "gate_spec", {})
                if _sp:
                    PE.snapshot_specs(_tk, _sp, tag=f"final_r{best_snap.get('small_round','?')}")
    except Exception as _e:
        _log(f"  [snapshot]  : {_e}")
    (OUT_DIR / "weight_loop_result.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), "utf-8")
    return out
