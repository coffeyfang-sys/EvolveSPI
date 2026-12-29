from __future__ import annotations

import json, re, sys, time, random, os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import numpy as np

def _env_truthy(name: str) -> bool:
    return (os.environ.get(name) or "").strip().lower() in ("1", "true", "yes")

def _apply_lean_closed_defaults() -> None:
    """    setdefault   export   """
    if not _env_truthy("NORM_GEN_LEAN_CLOSED"):
        return
    os.environ.setdefault("NORM_GEN_MAX_ROUNDS", "1")
    os.environ.setdefault("NORM_GEN_MAP_DATA_ROUNDS", "1")
    os.environ.setdefault("NORM_GEN_MAP_WORST_N", "40")
    os.environ.setdefault("NORM_GEN_MAP_BEST_N", "10")
    os.environ.setdefault("NORM_GEN_TOURNAMENT_N", "80")
    os.environ.setdefault("NORM_GEN_EVO_LIMIT", "120")
    os.environ.setdefault("NORM_GEN_LEAN_SKIP_REPEAT", "1")
    os.environ.setdefault("NORM_GEN_REP_INCREMENT", "0")

_apply_lean_closed_defaults()

_EARLY_STOP = _env_truthy("NORM_GEN_EARLY_STOP")
if os.environ.get("NORM_GEN_NO_EARLY_STOP", "").strip() not in ("", "0", "false", "False"):
    _EARLY_STOP = False  #   env
_NO_EARLY_STOP = not _EARLY_STOP
_REP_GUARD = _env_truthy("NORM_GEN_REP_GUARD")
_MAP_DATA_ROUNDS = max(1, int(os.environ.get("NORM_GEN_MAP_DATA_ROUNDS", "3") or "3"))
_MAP_MODE = (os.environ.get("NORM_GEN_MAP_MODE") or "cumulative").strip().lower()
if _MAP_MODE not in ("cumulative", "rotate"):
    _MAP_MODE = "cumulative"

def _resolve_tournament_n(evo_train: list) -> int:
    """REDUCE

      50 gen   ~1600   top-30 →   0~4   →   fitness=0
        evo_train   baseline/APPLY
    lean closed   TOURNAMENT_N=80   export NORM_GEN_TOURNAMENT_N=200
    """
    raw = (os.environ.get("NORM_GEN_TOURNAMENT_N") or "").strip()
    n_train = max(1, len(evo_train))
    if raw:
        return max(1, min(int(raw), n_train))
    return n_train
_MAP_WORST_N = max(4, int(os.environ.get("NORM_GEN_MAP_WORST_N", "8") or "8"))
_MAP_BEST_N = max(1, int(os.environ.get("NORM_GEN_MAP_BEST_N", "3") or "3"))

SANDBOX_DIR = Path(
    os.environ["NORM_GEN_SANDBOX_DIR"].strip()
) if (os.environ.get("NORM_GEN_SANDBOX_DIR") or "").strip() else Path(__file__).resolve().parent
OUTPUT_DIR = SANDBOX_DIR / "output"; OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR = OUTPUT_DIR / "checkpoints"; CKPT_DIR.mkdir(parents=True, exist_ok=True)
_FW_SHARED = Path(__file__).resolve().parent.parent.parent / "shared"
SHARED_DIR = Path(os.environ["NORM_GEN_SHARED_DIR"].strip()) if (
    os.environ.get("NORM_GEN_SHARED_DIR") or "").strip() else _FW_SHARED
TRACE_PATH = OUTPUT_DIR / "evolve_trace.log"
BEST_FITNESS_PATH = OUTPUT_DIR / "best_fitness.json"
BEST_PROMPTS_PATH = OUTPUT_DIR / "best_prompts.py"
HISTORY_PATH = CKPT_DIR / "history.jsonl"
_PROJ = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(_PROJ))

from evolvespi import trace_log as TL
_trace = TL.TraceLogger(SANDBOX_DIR)

random.seed(42)

def _evo_log(msg: str):
    ts = time.strftime("%H:%M:%S")
    line = f"[EVOLVE {ts}] {msg}"
    print(line, flush=True)
    with open(TRACE_PATH, "a") as f: f.write(line + "\n"); f.flush()

def _ckpt(name: str, data):
        p = CKPT_DIR / name
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2), "utf-8")

def _history_append(record: dict):
    with open(HISTORY_PATH, "a") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

def load_best_fitness() -> float:
    if BEST_FITNESS_PATH.exists():
        try: return json.loads(BEST_FITNESS_PATH.read_text("utf-8")).get("best_fitness", -999)
        except: pass
    return -999

def save_best_fitness(f: float, outer_r: int, inner_r: int):
    BEST_FITNESS_PATH.write_text(json.dumps(
        {"best_fitness": f, "outer_round": outer_r, "inner_round": inner_r},
        ensure_ascii=False), "utf-8")

def save_best_prompts(content: str):
    BEST_PROMPTS_PATH.write_text(content, "utf-8")

def load_best_prompts() -> str:
    if BEST_PROMPTS_PATH.exists():
        return BEST_PROMPTS_PATH.read_text("utf-8")
    return ""

def load_evo_library() -> list[dict]:
    evo_path = Path(os.environ.get("RETR_EVO_LIB") or str(SHARED_DIR / "evo_library.jsonl"))
    if not evo_path.exists(): return []
    effect_titles = [json.loads(l) for l in evo_path.read_text("utf-8").splitlines() if l.strip()]
    _is_scene622 = "scene622" in str(evo_path)
    idx_map = {}
    obj_clue_map = {}
    if _is_scene622:
        from evolvespi import SPLIT_PATH
        split = json.loads(SPLIT_PATH.read_text("utf-8"))
        for sn in ["train", "dev", "test"]:
            for t in split.get(sn, []):
                idx_map[f"{t.get('index','')}:{t.get('image_path','')}"] = t
        try:
            from evolvespi import TOTAL_LIB
            if TOTAL_LIB.exists():
                for line in TOTAL_LIB.read_text("utf-8").splitlines():
                    if not line.strip(): continue
                    r = json.loads(line); sid = r.get("sample_id","")
                    if sid not in obj_clue_map:
                        obj_clue_map[sid] = {"objects": r.get("objects",[]), "clues": r.get("clues",[]),
                                             "scene_ent": r.get("scene_ent",[])}
        except: pass
    titles = []
    for et in effect_titles:
        sid = et["sample_id"]
        if _is_scene622:
            parts = sid.split(":", 2)
            ft = idx_map.get(f"{parts[1]}:{parts[2]}" if len(parts)>=3 else "", {})
            img_path = parts[2] if len(parts)>=3 and "images/" in parts[2] else ft.get("image_path","")
            oc = obj_clue_map.get(sid, {})
            titles.append({**et, "question": ft.get("question","") or et.get("question",""),
                           "image_path": img_path or et.get("image_path",""),
                           "scene": et.get("scene",""), "objects": oc.get("objects",[]) or et.get("objects",[]),
                           "clues": oc.get("clues",[]) or et.get("clues",[])})
        else:
            titles.append(et)
    return titles

def load_heldout() -> list[dict]:
    p = SHARED_DIR / "heldout_val.jsonl"
    if not p.exists(): return []
    return [json.loads(l) for l in p.read_text("utf-8").splitlines() if l.strip()]

def load_rep_pool() -> list[dict]:
    p = SHARED_DIR / "rep_pool.jsonl"
    if not p.exists(): return []
    return [json.loads(l) for l in p.read_text("utf-8").splitlines() if l.strip()]

def save_rep_pool(pool: list[dict]):
    p = SHARED_DIR / "rep_pool.jsonl"
    p.write_text("\n".join(json.dumps(t, ensure_ascii=False) for t in pool), "utf-8")

_RETR_ORDER_CACHE: dict = {}   # (tsid, id(lib), cfg_id) -> order list  /  lib

def _retr_order_drop_local(tsid, qf, q_embs, lib, config, drop_set):
    """  per-action max cosine +   +   self + drop_set

      2026-09
      - per-action     action   cosine   max     action
      -     tsid +   lib +   cfg     train_lib
      test_del_grid_3p1.retr_order_drop   norm key

      NORM_GEN_RETR_TOPK —
      NORM_GEN_NEW_BOOST —   key   ||__gen__     0
    """
    keys = lib["keys"]
    if not keys:
        return []
    emb = lib.get("action_emb")
    if emb is None:
        return list(keys)
    action_emb = np.asarray(emb, dtype="float32")
    if action_emb.ndim != 2 or action_emb.shape[0] != len(keys) or action_emb.shape[0] == 0:
        return list(keys)
    qvs = list(q_embs.values()) if isinstance(q_embs, dict) else list(q_embs or [])
    if not qvs:
        return list(keys)
    try:
        qmat = np.stack([np.asarray(v, dtype="float32") for v in qvs], axis=0)
    except Exception:
        return list(keys)
    cfg_id = id(config) if config is not None else 0
    boost = float(os.environ.get("NORM_GEN_NEW_BOOST") or "0")
    ck = (tsid, id(lib), cfg_id, round(boost, 4))
    cached = _RETR_ORDER_CACHE.get(ck)
    if cached is not None:
        return cached
    en = np.linalg.norm(action_emb, axis=1) + 1e-9
    qn = np.linalg.norm(qmat, axis=1) + 1e-9
    cos_mat = (action_emb @ qmat.T) / (en[:, None] * qn[None, :])
    cos = cos_mat.max(axis=1).astype("float32")  # max over query actions
    q_scene = (qf or {}).get("scene", "")
    scenes = lib["scenes"]
    scene_w = float(os.environ.get("NORM_GEN_SCENE_BOOST") or "0.3")
    same = np.asarray([scene_w if (q_scene and scenes[i] == q_scene) else 0.0
                       for i in range(len(keys))], dtype="float32")
    selfp = np.asarray([-1.0 if keys[i].startswith(tsid + "||") else 0.0
                        for i in range(len(keys))], dtype="float32")
    ds = drop_set or set()
    keep_mask = np.asarray([keys[i] not in ds for i in range(len(keys))], dtype=bool)
    gen_boost = np.asarray(
        [boost if "||__gen__" in keys[i] else 0.0 for i in range(len(keys))],
        dtype="float32",
    )
    scores = cos + same + selfp + gen_boost
    order = [keys[i] for i in np.argsort(-scores) if keep_mask[i]]
    if len(_RETR_ORDER_CACHE) > 4000:
        _RETR_ORDER_CACHE.clear()
    _RETR_ORDER_CACHE[ck] = order
    return order

def _lookup_norm_weight(norm_weights, nk: str) -> float:
    """cross_results   norm_sid   weights   sid   sid||__gen__ """
    if not norm_weights:
        return 1.0
    if nk in norm_weights:
        return float(norm_weights[nk])
    if "||" in nk:
        return float(norm_weights.get(nk.split("||", 1)[0], 1.0))
    return float(norm_weights.get(f"{nk}||__gen__", 1.0))

def retrieval_cross_test(generated_norms, train_lib, best_config, client, model, backend,
                          max_cross_per_norm=15, norm_weights=None):
    from evolvespi.runtime.inject_runner import run_inject
    from evolvespi.runtime.utils import item_accuracy
    from evolvespi import eval_dev_top5 as E
    from evolvespi import retr_chain as RC

    valid_norms = [g for g in generated_norms if g.get("norm_text")]
    new_texts = [g["norm_text"] for g in valid_norms]
    action_emb_arr = np.asarray(train_lib["action_emb"])
    emb_dim = int(action_emb_arr.shape[1]) if action_emb_arr.ndim == 2 else 1
    _evo_log(f"embedding {len(new_texts)} new norms …")
    if new_texts:
        new_embs = RC._embed(new_texts)
        if (not isinstance(new_embs, np.ndarray) or new_embs.ndim != 2
                or new_embs.shape[0] != len(new_texts) or new_embs.shape[1] != emb_dim):
            _evo_log(f"WARN: embedding shape {getattr(new_embs, 'shape', None)} "
                     f"!= ({len(new_texts)}, {emb_dim}); drop gen norms from lib")
            valid_norms = []
            new_embs = np.zeros((0, emb_dim), dtype="float32")
    else:
        new_embs = np.zeros((0, emb_dim), dtype="float32")
    all_emb = np.vstack([action_emb_arr, new_embs])

    lib_keys = list(train_lib["keys"]); lib_scenes = list(train_lib["scenes"])
    lib_objects = list(train_lib["objects"]); lib_clues = list(train_lib["clues"])
    lib_clue_moods = list(train_lib["clue_moods"]); lib_scene_ents = list(train_lib["scene_ents"])
    lib_is_neg = list(train_lib["is_neg"]); lib_sids = list(train_lib["row_sids"])
    lib_norm_map = dict(train_lib["norm_map"])

    for gn in valid_norms:
        nk = f"{gn['sample_id']}||__gen__"; lib_keys.append(nk); lib_sids.append(gn["sample_id"])
        lib_norm_map[(gn["sample_id"],"__gen__")] = {"gen_norm": gn["norm_text"], "deep_principle":""}
        qf = E._q_facet(gn)
        lib_scenes.append(qf.get("scene","")); lib_objects.append(qf.get("objects",set()))
        lib_clues.append(qf.get("clues",set())); lib_clue_moods.append(qf.get("clue_moods",set()))
        lib_scene_ents.append(qf.get("scene_ents",set())); lib_is_neg.append(0.0)

    aug_lib = {"keys": lib_keys, "scenes": lib_scenes, "objects": lib_objects,
        "clues": lib_clues, "clue_moods": lib_clue_moods, "scene_ents": lib_scene_ents,
        "is_neg": np.asarray(lib_is_neg, dtype="float32"),
        "action_emb": all_emb, "key2idx": {k:i for i,k in enumerate(lib_keys)},
        "row_sids": lib_sids, "norm_map": lib_norm_map,
        "scenes_arr": np.asarray(lib_scenes, dtype=object)}

    q_data = {}
    for gn in generated_norms:
        sid = gn["sample_id"]
        aids = [str(a["id"]) for a in (gn.get("actions") or [])]
        texts = [a.get("text","") for a in (gn.get("actions") or [])]
        embs = RC._embed(texts) if texts else np.zeros((0,1), dtype="float32")
        qf_relaxed = {"scene": gn.get("scene",""), "objects": set(), "clues": set(),
                      "clue_moods": set(), "scene_ents": set()}
        q_data[sid] = {"qf": qf_relaxed,
                       "q_embs": {aid: embs[i] for i,aid in enumerate(aids)} if len(aids)==embs.shape[0] else {}}

    _topk = int(os.environ.get("NORM_GEN_RETR_TOPK") or "30")
    if _topk < 5:
        _topk = 5
    _cross_mode = (os.environ.get("NORM_GEN_CROSS_MODE") or "mixed").strip().lower()
    norm_to_targets = defaultdict(list); norm_ranks = defaultdict(dict)
    gen_nk_set = {f"{gn['sample_id']}||__gen__" for gn in valid_norms}
    if _cross_mode in ("gen_pool", "gen", "peer_primary"):
        _evo_log(
            f"CROSS_MODE=gen_pool action→norm_text   cosine   {len(valid_norms)}   gen  "
            f" topk={_topk} "
        )
        n_pairs = -1  #     peer
    else:
        for i, tg in enumerate(generated_norms):
            tsid = tg["sample_id"]; qd = q_data.get(tsid)
            if not qd or not qd["q_embs"]: continue
            try:
                order = _retr_order_drop_local(tsid, qd["qf"], qd["q_embs"], aug_lib, best_config, set())
                for rank, nk in enumerate(order[:_topk]):
                    if nk in gen_nk_set:
                        norm_sid = nk.split("||", 1)[0]
                        if norm_sid != tsid:
                            norm_to_targets[norm_sid].append(tsid)
                            norm_ranks[norm_sid][tsid] = rank + 1
            except: pass
            if (i+1)%100==0: _evo_log(f"  retrieval {i+1}/{len(generated_norms)}")
        n_pairs = sum(len(v) for v in norm_to_targets.values())
        _evo_log(f" : {n_pairs} norm-target   (mixed topk={_topk})")

    _min_pairs = int(os.environ.get("NORM_GEN_MIN_CROSS_PAIRS") or 0)
    if _min_pairs <= 0:
        _min_pairs = max(30, len(valid_norms))
    if (
        n_pairs < _min_pairs
        and len(valid_norms) >= 2
        and isinstance(new_embs, np.ndarray)
        and new_embs.ndim == 2
        and new_embs.shape[0] == len(valid_norms)
    ):
        if n_pairs < 0:
            pass  # gen_pool
        else:
            _evo_log(
                f"peer-retrieval fallback batch={len(valid_norms)} "
                f" ={n_pairs} < min={_min_pairs} …"
            )
        norm_to_targets = defaultdict(list)
        norm_ranks = defaultdict(dict)
        gen_mat = new_embs.astype("float32")
        norms = np.linalg.norm(gen_mat, axis=1, keepdims=True) + 1e-9
        gen_mat = gen_mat / norms
        sid_list = [g["sample_id"] for g in valid_norms]
        sid2i = {s: i for i, s in enumerate(sid_list)}
        for tg in generated_norms:
            tsid = tg["sample_id"]
            qd = q_data.get(tsid)
            if not qd or not qd.get("q_embs"):
                continue
            qvs = list(qd["q_embs"].values())
            if not qvs:
                continue
            seen_pairs = set()  # (norm_sid, target_sid)
            for qv_raw in qvs:
                qv = np.asarray(qv_raw, dtype="float32")
                qv = qv / (np.linalg.norm(qv) + 1e-9)
                sims = gen_mat @ qv
                if tsid in sid2i:
                    sims[sid2i[tsid]] = -1e9
                top_idx = np.argsort(-sims)[:max_cross_per_norm]
                for rank, j in enumerate(top_idx):
                    if sims[j] < 0.05:  #
                        break
                    nsid = sid_list[int(j)]
                    pair = (nsid, tsid)
                    if pair in seen_pairs:
                        continue
                    seen_pairs.add(pair)
                    norm_to_targets[nsid].append(tsid)
                    if tsid not in norm_ranks[nsid]:
                        norm_ranks[nsid][tsid] = rank + 1
        n_pairs = sum(len(v) for v in norm_to_targets.values())
        _evo_log(f"peer  (per-action): {n_pairs} norm-target  ")

    all_targets = set()
    for targets in norm_to_targets.values(): all_targets.update(targets[:max_cross_per_norm])
    target_map = {g["sample_id"]:g for g in generated_norms}
    baseline_cache = {}
    for g in generated_norms:
        bl = g.get("baseline", {})
        if bl and bl.get("judgments"):
            baseline_cache[g["sample_id"]] = {"judgments": bl["judgments"],
                                               "correct": bl.get("correct",0), "total": bl.get("total",1)}
    from evolvespi import bm_cache as BMC
    _fresh_bl = (os.environ.get("NORM_GEN_FRESH_BASELINE") or "").strip().lower() in (
        "1", "true", "yes")
    for sid in all_targets:
        if sid in baseline_cache:
            continue
        hit = BMC.get(model, sid, voted=False)
        if hit and hit.get("judgments"):
            baseline_cache[sid] = hit
    evo_path = SHARED_DIR / "evo_library.jsonl"
    if evo_path.exists() and not _fresh_bl:
        for line in evo_path.read_text("utf-8").splitlines():
            if not line.strip(): continue
            r = json.loads(line); sid = r.get("sample_id","")
            if sid in all_targets and sid not in baseline_cache:
                bj = r.get("baseline_judgments") or {}
                if bj:
                    baseline_cache[sid] = {"judgments": {str(k):str(v).lower() for k,v in bj.items()},
                                           "correct": r.get("baseline_correct",0), "total": r.get("baseline_total",1)}
    from evolvespi.runtime.baseline_runner import run_baseline as _bl_run
    missing = [tsid for tsid in all_targets if tsid not in baseline_cache]
    if missing:
        _evo_log(f"  {len(missing)} targets   baseline     …")
        for tsid in missing:
            tg = target_map.get(tsid)
            if tg:
                bl = _bl_run(tg, client, model, backend)
                rec = {"judgments": bl.get("judgments") or {},
                       "correct": bl.get("correct",0), "total": bl.get("total",1)}
                baseline_cache[tsid] = rec
                BMC.put(model, tsid, rec, voted=False)
            else:
                baseline_cache[tsid] = {"judgments":{}, "correct":0, "total":1}

    cross_tasks = []
    for nsid, targets in norm_to_targets.items():
        nt = next((g["norm_text"] for g in valid_norms if g["sample_id"]==nsid), "")
        for tsid in targets[:max_cross_per_norm]:
            if tsid in target_map: cross_tasks.append({"norm_sid":nsid,"norm_text":nt,"target":target_map[tsid]})

    from evolvespi.runtime.utils import get_llm_client, vllm_pool_workers
    n_workers = vllm_pool_workers(per_endpoint=6, cap=24)
    _evo_log(f"inject × {len(cross_tasks)} (workers={n_workers}) …")
    cross_results = []
    def _inj(t):
        c, m, b = get_llm_client()
        tsid = t["target"]["sample_id"]
        hit = BMC.inject_get(m, tsid, t["norm_text"] or "")
        if hit:
            return {"norm_sid": t["norm_sid"], "target_sid": tsid,
                    "judgments": hit.get("judgments") or {}, "error": None}
        norm = [{"norm":t["norm_text"],"norm_key":t["norm_sid"]}]
        try:
            r = run_inject(t["target"], norm, c, m, b)
            j = r.get("judgments") or {}
            BMC.inject_put(m, tsid, t["norm_text"] or "", j)
            return {"norm_sid":t["norm_sid"],"target_sid":tsid,
                    "judgments": j, "error":None}
        except Exception as e:
            return {"norm_sid":t["norm_sid"],"target_sid":tsid,
                    "judgments":{},"error":str(e)[:100]}
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        for f in as_completed([ex.submit(_inj, t) for t in cross_tasks]):
            cross_results.append(f.result())

    for cr in cross_results:
        tsid = cr["target_sid"]
        cr["gold"] = target_map.get(tsid, {}).get("labels", {})
        cr["baseline_judgment"] = baseline_cache.get(tsid, {}).get("judgments", {})
        cr["inject_judgment"] = cr.get("judgments", {})

    norm_stats = defaultdict(lambda: {"ext_pos":0,"ext_neg":0,"ext_other":0,"n_ret":0,"pos_titles":[],"neg_titles":[]})
    for cr in cross_results:
        if cr.get("error"): continue
        nk, tsid = cr["norm_sid"], cr["target_sid"]
        norm_stats[nk]["n_ret"] += 1  #   norm
        bl = baseline_cache.get(tsid,{}).get("judgments") or {}
        labels = target_map.get(tsid,{}).get("labels") or {}
        if not labels: continue
        bl_c,_,_ = item_accuracy(labels, bl)
        ij_c,_,_ = item_accuracy(labels, cr.get("judgments") or {})
        d = ij_c - bl_c
        w = _lookup_norm_weight(norm_weights, nk)
        if d>0: norm_stats[nk]["ext_pos"]+=w; norm_stats[nk]["pos_titles"].append(tsid)
        elif d<0: norm_stats[nk]["ext_neg"]+=w; norm_stats[nk]["neg_titles"].append(tsid)
        else: norm_stats[nk]["ext_other"]+=w

    for nk,s in norm_stats.items():
        s["fitness"] = (s["ext_pos"] - s["ext_neg"]) / max(s["n_ret"], 1)
    fl = [s["fitness"] for s in norm_stats.values()]; n = len(fl)

    rank_dist = {}
    for nsid, ranks in norm_ranks.items():
        rlist = list(ranks.values())
        rank_dist[nsid] = {"min":min(rlist),"max":max(rlist),"median":sorted(rlist)[len(rlist)//2],
            "top5":sum(1 for r in rlist if r<=5),"top10":sum(1 for r in rlist if r<=10),
            "n_retrieved":len(rlist)}

    _mean_f = round(sum(fl) / n, 2) if n else -999.0
    return {"norm_stats":dict(norm_stats), "mean_fitness":_mean_f,
            "n_pos_norms":sum(1 for f in fl if f>0), "n_neg_norms":sum(1 for f in fl if f<0),
            "n_neutral":sum(1 for f in fl if f==0),
            "total_pos":sum(s["ext_pos"] for s in norm_stats.values()),
            "total_neg":sum(s["ext_neg"] for s in norm_stats.values()),
            "n_cross_tests":len(cross_results), "norm_ranks":rank_dist,
            "cross_results":cross_results}

def shard_by_scene(evo_train, n_shards=2):
    by_scene = defaultdict(list)
    for t in evo_train:
        by_scene[t.get("scene", "unknown")].append(t)
    shards = [[] for _ in range(n_shards)]
    for scene, titles in by_scene.items():
        random.shuffle(titles)
        for i, t in enumerate(titles):
            shards[i % n_shards].append(t)
    return shards

def stratified_sample(titles, n=50, exclude=None, rng=None):
    """  scene   rng     """
    _rng = rng if rng is not None else random
    exclude_sids = {t["sample_id"] for t in (exclude or [])}
    pool = [t for t in titles if t["sample_id"] not in exclude_sids]
    by_scene = defaultdict(list)
    for t in pool:
        by_scene[t.get("scene", "unknown")].append(t)
    result = []
    per_scene = max(1, n // max(len(by_scene), 1))
    for scene, ts in by_scene.items():
        ts = list(ts)
        _rng.shuffle(ts)
        result.extend(ts[:per_scene])
    if len(result) < n:
        used = {t["sample_id"] for t in result}
        remaining = [t for t in pool if t["sample_id"] not in used]
        _rng.shuffle(remaining)
        result.extend(remaining[:n - len(result)])
    _rng.shuffle(result)
    return result[:n]

def _outer_sample_mode() -> str:
    return (os.environ.get("OUTER_SAMPLE_MODE") or "split").strip().lower()

def load_retrsplit_train_pool() -> list[dict]:
    """RETRSPLIT

    - split   train_query_facets.jsonl
    - full   all_query_facets.jsonl
    A3_sum     test:/dev:   sample_id
    """
    d = (os.environ.get("RETRSPLIT_DIR") or "").strip()
    if not d:
        return []
    full = _outer_sample_mode() == "full"
    p = Path(d) / ("all_query_facets.jsonl" if full else "train_query_facets.jsonl")
    if not p.exists() and full:
        titles = []
        for name in ("train_query_facets.jsonl", "dev_query_facets.jsonl", "test_query_facets.jsonl"):
            fp = Path(d) / name
            if fp.exists():
                titles.extend(_facet_file_to_titles(fp, default_split=name.split("_", 1)[0]))
        return titles
    if not p.exists():
        return []
    return _facet_file_to_titles(p, default_split="all" if full else "train")

def _facet_file_to_titles(p: Path, *, default_split: str) -> list[dict]:
    titles = []
    for line in p.read_text("utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        sid = r.get("sample_id") or ""
        if not sid:
            continue
        sp = r.get("split") or default_split
        if not sp or sp == "all":
            sp = sid.split(":")[0] if ":" in sid else default_split
        titles.append({
            "sample_id": sid,
            "index": r.get("index"),
            "image_path": r.get("image_path", ""),
            "scene": r.get("scene", ""),
            "question": r.get("question", ""),
            "objects": r.get("objects", []) or [],
            "clues": r.get("clues", []) or [],
            "actions": r.get("actions", []) or [],
            "labels": r.get("labels", {}) or {},
            "scene_ent": r.get("scene_ent", []) or [],
            "split": sp,
            "old_sample_id": r.get("old_sample_id", ""),
            "source": r.get("source", "retrsplit"),
        })
    return titles

def select_evo_train(round_idx: int, evo_lib_all: list[dict]) -> list[dict]:
    """  evo_train

      RETRSPLIT facets full→all / split→train   evo_library   train:
    NORM_GEN_EVO_SAMPLE: stratified   | slide | prefix
    """
    full = _outer_sample_mode() == "full"
    heldout_sids = set() if full else {t["sample_id"] for t in load_heldout()}
    pool = load_retrsplit_train_pool()
    source = "retrsplit_all_facets" if full else "retrsplit_train_facets"
    if not pool:
        if full:
            pool = list(evo_lib_all)
            source = "evo_library_all"
        else:
            pool = [t for t in evo_lib_all if str(t.get("sample_id", "")).startswith("train:")]
            source = "evo_library_train"
    pool = [t for t in pool if t["sample_id"] not in heldout_sids]
    try:
        from evolvespi.hard_cases import (
            load_exclude_sids,
        )
        _excl = load_exclude_sids()
        if _excl:
            n0 = len(pool)
            pool = [t for t in pool if t["sample_id"] not in _excl]
            _evo_log(f"evo_train   {n0 - len(pool)}     {len(pool)} ")
    except Exception as e:
        _evo_log(f"OUTER_EXCLUDE_SIDS  : {e}")

    bl_by_sid: dict[str, dict] = {}
    bl_by_img: dict[str, dict] = {}
    for t in evo_lib_all:
        if not t.get("baseline_judgments"):
            continue
        sid = t.get("sample_id", "")
        if sid:
            bl_by_sid[sid] = t
        img = t.get("image_path") or ""
        if not img and sid.count(":") >= 2:
            from evolvespi.runtime.baseline_runner import facet_image_path
            img = facet_image_path(t, sid)
        if img:
            bl_by_img[img] = t
    for t in pool:
        src = bl_by_sid.get(t["sample_id"]) or bl_by_img.get(t.get("image_path", ""))
        if not src:
            continue
        for k in ("baseline_judgments", "baseline_correct", "baseline_total",
                  "baseline_all_correct"):
            if k in src and k not in t:
                t[k] = src[k]

    _evo_limit = int(os.environ.get("NORM_GEN_EVO_LIMIT", "0") or "0")
    mode = (os.environ.get("NORM_GEN_EVO_SAMPLE") or "stratified").strip().lower()
    if mode not in ("stratified", "slide", "prefix"):
        mode = "stratified"

    if _evo_limit <= 0 or _evo_limit >= len(pool):
        selected = list(pool)
        mode_eff = "full"
    elif mode == "prefix":
        selected = list(pool[:_evo_limit])
        mode_eff = "prefix"
    elif mode == "slide":
        ordered = sorted(pool, key=lambda t: t["sample_id"])
        off = ((max(1, int(round_idx)) - 1) * _evo_limit) % len(ordered)
        selected = (ordered + ordered)[off:off + _evo_limit]
        mode_eff = f"slide(off={off})"
    else:
        rng = random.Random(622_000 + int(round_idx) * 997)
        selected = stratified_sample(pool, n=_evo_limit, rng=rng)
        mode_eff = f"stratified(seed={622_000 + int(round_idx) * 997})"

    scenes = {t.get("scene", "?") for t in selected}
    per = defaultdict(int)
    for t in selected:
        per[t.get("scene", "?")] += 1
    counts = sorted(per.values()) if per else [0]
    _evo_log(
        f"evo_train  : source={source} mode={mode_eff} "
        f"pool={len(pool)} → n={len(selected)} scenes={len(scenes)} "
        f"per_scene(min/med/max)="
        f"{counts[0]}/{counts[len(counts)//2]}/{counts[-1]}"
    )

    prev_path = CKPT_DIR / f"evo_train_r{int(round_idx) - 1}_sids.json"
    cur_sids = [t["sample_id"] for t in selected]
    if prev_path.exists() and cur_sids:
        try:
            prev = set(json.loads(prev_path.read_text("utf-8")))
            cur = set(cur_sids)
            inter = len(prev & cur)
            union = len(prev | cur) or 1
            _evo_log(
                f"evo_train vs R{int(round_idx)-1}: "
                f"overlap={inter}/{len(cur)} jaccard={inter/union:.3f}"
            )
        except Exception as e:
            _evo_log(f"evo_train overlap  : {e}")
    try:
        (CKPT_DIR / f"evo_train_r{int(round_idx)}_sids.json").write_text(
            json.dumps(cur_sids, ensure_ascii=False), "utf-8")
        (CKPT_DIR / f"evo_train_r{int(round_idx)}_meta.json").write_text(
            json.dumps({
                "round": int(round_idx), "source": source, "mode": mode_eff,
                "pool": len(pool), "n": len(selected), "n_scenes": len(scenes),
            }, ensure_ascii=False, indent=2), "utf-8")
    except Exception as e:
        _evo_log(f"evo_train ckpt  : {e}")

    return selected

LENSES = ["scene_dependence", "applicability_bounds", "mechanism_depth", "polarity_balance"]

def get_lenses_for_round(inner_r):
    i = (2 * (inner_r - 1)) % len(LENSES)
    j = (2 * (inner_r - 1) + 1) % len(LENSES)
    return LENSES[i], LENSES[j]

def compute_lens_stats(norm_stats, generated_norms, lens_name, cross_results=None):
    neg_norms = [(nk,s) for nk,s in norm_stats.items() if s["fitness"] < 0]
    neg_texts = []
    for nk, _ in neg_norms:
        sid = nk.split("||", 1)[0]
        txt = next((g["norm_text"] for g in generated_norms if g["sample_id"] == sid), "")
        neg_texts.append(txt)
    n = max(len(neg_texts), 1)

    if lens_name == "scene_dependence":
        has = sum(1 for t in neg_texts if re.search(r' .{2,8}( | | | | )', t))
        return f"{has}/{len(neg_texts)}   neg norm   ({has/n*100:.0f}%)"
    elif lens_name == "applicability_bounds":
        has = sum(1 for t in neg_texts if re.search(r' .* | | | ', t))
        return f"{has}/{len(neg_texts)}   neg norm  applicability_bounds ({has/n*100:.0f}%)"
    elif lens_name == "mechanism_depth":
        has = sum(1 for t in neg_texts if re.search(r' | | | | | ', t))
        return f"{has}/{len(neg_texts)}   neg norm   ({has/n*100:.0f}%)"
    elif lens_name == "polarity_balance":
        if cross_results:
            pi_flip = 0
            total_proper = 0
            for cr in cross_results:
                gold = cr.get("gold") or {}
                bl = cr.get("baseline_judgment") or {}
                ij = cr.get("inject_judgment") or {}
                if not isinstance(gold, dict):
                    continue
                for aid, g in gold.items():
                    if g != "proper":
                        continue
                    total_proper += 1
                    if (isinstance(bl, dict) and isinstance(ij, dict)
                            and bl.get(aid) == "proper" and ij.get(aid) == "improper"):
                        pi_flip += 1
            return f"proper→improper  : {pi_flip}/{total_proper} ({pi_flip/max(total_proper,1)*100:.0f}%)"
        return "polarity_balance  cross_results     "
    return ""

def extract_prompt_vars(prompts_path: Path) -> dict[str, str]:
    if not prompts_path.exists(): return {}
    text = prompts_path.read_text("utf-8")
    result = {}
    for m in re.finditer(r'^(SYSTEM_PROMPT_\w+)\s*=\s*', text, re.MULTILINE | re.DOTALL):
        result[m.group(1)] = m.group(2)
    return result

def replace_prompt_var(prompts_path: Path, var_name: str, new_content: str) -> bool:
    """  SYSTEM_PROMPT_*   ast.parse     prompts.py SyntaxError   """
    if not prompts_path.exists():
        return False
    safe = re.sub(r'"{3,}', '"', new_content)
    safe = re.sub(r"'{3,}", "'", safe)
    if safe.endswith('"') or safe.endswith("'"):
        safe = safe + "\n"
    text = prompts_path.read_text("utf-8")
    pattern = rf'({re.escape(var_name)}\s*=\s*)'
    new_text, n = re.subn(
        pattern,
        lambda m: m.group(1) + safe + ("\n" if not safe.endswith("\n") else "") + m.group(2),
        text, count=1, flags=re.DOTALL)
    if n <= 0:
        return False
    try:
        import ast
        ast.parse(new_text)
    except SyntaxError as e:
        _evo_log(f"replace_prompt_var   prompts   ({var_name}): {e}")
        return False
    prompts_path.write_text(new_text, "utf-8")
    return True

def extract_var_content(text: str, var_name: str) -> str:
    m = re.search(rf'{re.escape(var_name)}\s*=\s*', text, re.DOTALL)
    return m.group(1) if m else ""

ANALYST_SYSTEM = """You are a Map agent for generation-strategy RSI. Edit SYSTEM_PROMPT_* so the generator writes transferable norms. You are not the judge.
Every item must yield a real norm. No refusal gates. No universal bans. JSON only.
"""

ANALYST_PROMPT = """Failure traces for this shard.
Lens: {lens_name}
{lens_stats}
Current prompts:
{prompt_vars_display}
JSON: {{"diagnosis": "...", "target_var": "SYSTEM_PROMPT_PER_ACTION", "new_content": "full text"}}
"""

PROMPT_AUDIT_SYSTEM = """Audit generation-prompt hygiene. Delete refusal gates. JSON {"diagnosis","target_var","new_content"}.
"""

STAGE_PROPOSAL_SYSTEM = """Propose one generator post-process stage. stage_prompt must contain {norm}. JSON {"stage_name","stage_prompt","reason"}.
"""

def propose_with_lens(failure_context, prompt_vars, lens_name, lens_stats, temperature=0.3, active_var=None):
    from evolvespi.runtime.utils import get_agent_client, chat_completion, extract_json
    client, model, backend = get_agent_client()
    var_display = "\n".join(f"### {name}\n```\n{content}\n```" for name, content in prompt_vars.items())
    active_hint = (f"\n\n## ⚠️   `{active_var}`   cfg.PROMPT_STYLE   \n"
                   f"  `{active_var}`   SYSTEM_PROMPT_*   \n") if active_var else ""
    prompt = ANALYST_PROMPT.format(shard_name=" ", lens_name=lens_name,
                                    lens_stats=lens_stats, prompt_vars_display=var_display)
    out = chat_completion(client, model,
        [{"role":"system","content": ANALYST_SYSTEM},
         {"role":"user","content": failure_context + active_hint + "\n\n" + prompt}],
        temperature=temperature, max_tokens=4096, backend=backend)
    try: return extract_json(out["text"])
    except: return {"diagnosis":"parse_failed","target_var":"","new_content":""}

def propose_prompt_audit(prompt_vars, temperature=0.5, active_var=None):
    from evolvespi.runtime.utils import get_agent_client, chat_completion, extract_json
    client, model, backend = get_agent_client()
    var_display = "\n".join(f"### {name}\n```\n{content}\n```" for name, content in prompt_vars.items())
    active_hint = (f"\n\n## ⚠️   `{active_var}`  /  \n") if active_var else ""
    out = chat_completion(client, model,
        [{"role":"system","content":PROMPT_AUDIT_SYSTEM},
         {"role":"user","content": active_hint + f"  prompts:\n{var_display}"}],
        temperature=temperature, max_tokens=4096, backend=backend)
    try: return extract_json(out["text"])
    except: return {"diagnosis":"parse_failed","target_var":"","new_content":""}

def propose_stage(failure_context, pipeline_config, temperature=0.3):
    from evolvespi.runtime.utils import get_agent_client, chat_completion, extract_json
    client, model, backend = get_agent_client()
    existing = []
    if isinstance(pipeline_config, list):
        existing = [s.get("name","") for s in pipeline_config if isinstance(s, dict)]
    existing_str = ("  stage " + ", ".join(existing) + "       stage   \n\n") if existing else ""
    out = chat_completion(client, model,
        [{"role":"system","content":STAGE_PROPOSAL_SYSTEM},
         {"role":"user","content": existing_str + failure_context}],
        temperature=temperature, max_tokens=2048, backend=backend)
    try: return extract_json(out["text"])
    except: return {"stage_name":"","stage_prompt":"","reason":"parse_failed"}

DYNAMIC_PATH_SYSTEM = """Map paths A/B (lens), C (structural), D (audit). Return need=false if they cover the failure, else one extra prompt-edit path.
JSON {"need","diagnosis","name","target_var","new_content"}.
"""

def propose_dynamic_path(global_fc, existing_path_names, prompt_vars, temperature=0.4, active_var=None):
    from evolvespi.runtime.utils import get_agent_client, chat_completion, extract_json
    client, model, backend = get_agent_client()
    var_display = "\n".join(f"### {name}\n```\n{content[:500]}\n```" for name, content in prompt_vars.items())
    active_hint = (f"\n\n## ⚠️   `{active_var}`\n") if active_var else ""
    paths_str = " ".join(existing_path_names)
    out = chat_completion(client, model,
        [{"role":"system","content":DYNAMIC_PATH_SYSTEM},
         {"role":"user","content": f"  4   {paths_str}\n\n{active_hint}\n\n##   prompts\n{var_display}\n\n##   trace\n{global_fc[:4000]}"}],
        temperature=temperature, max_tokens=4096, backend=backend)
    try: return extract_json(out["text"])
    except: return {"need": False, "diagnosis": "parse_failed"}

PLAIN_AGENT_SYSTEM = "Edit the generation prompt. JSON only."

PLAIN_AGENT_USER = """Current prompt:
{var_display}
Failures:
{failure_context}
JSON: {{"diagnosis": "...", "target_var": "{active_var}", "new_content": "full text"}}
"""

def _plain_agent_on() -> bool:
    return _env_truthy("NORM_GEN_PLAIN_AGENT")

def propose_plain_agent(failure_context, prompt_vars, active_var, temperature=0.4):
    from evolvespi.runtime.utils import get_agent_client, chat_completion, extract_json
    client, model, backend = get_agent_client()
    var_display = "\n".join(f"### {name}\n```\n{content}\n```" for name, content in prompt_vars.items())
    user = PLAIN_AGENT_USER.format(
        var_display=var_display,
        failure_context=(failure_context or "")[:8000],
        active_var=active_var,
    )
    out = chat_completion(
        client, model,
        [{"role": "system", "content": PLAIN_AGENT_SYSTEM},
         {"role": "user", "content": user}],
        temperature=temperature, max_tokens=4096, backend=backend)
    try:
        return extract_json(out["text"])
    except Exception:
        return {"diagnosis": "parse_failed", "target_var": "", "new_content": ""}

def run_map_phase(shard_data, global_context, prompt_vars, pipeline_config, inner_r):
    from evolvespi.runtime import config as cfg
    _style = getattr(cfg, "PROMPT_STYLE", "scene_first")
    active_var = {"per_action": "SYSTEM_PROMPT_PER_ACTION",
                  "mechanism_first": "SYSTEM_PROMPT_MECHANISM_FIRST",
                  "scene_first": "SYSTEM_PROMPT_SCENE_FIRST"}.get(_style, "SYSTEM_PROMPT_SCENE_FIRST")
    if _plain_agent_on():
        fc = (global_context or "")[:8000]
        if not fc and shard_data:
            fc = (shard_data[0].get("failure_context") or "")[:8000]
        try:
            plan = propose_plain_agent(fc, prompt_vars, active_var)
        except Exception as e:
            _evo_log(f"PLAIN_AGENT failed: {e}")
            plan = {"diagnosis": str(e), "target_var": "", "new_content": ""}
        candidates = [{"name": "PLAIN_AGENT", "type": "prompt", "plan": plan}]
        _evo_log(f"MAP: PLAIN_AGENT  /  diag={(plan.get('diagnosis') or '')[:80]}")
        _trace.log(step_id=f"r{inner_r}_map", phase="norm-map", round=inner_r,
                   input_obj={"mode": "plain_agent"},
                   output_obj={"candidates": [{"name": "PLAIN_AGENT", "type": "prompt",
                                               "diagnosis": (plan.get("diagnosis") or "")[:120]}]},
                   summary_in=f"inner{inner_r} PLAIN_AGENT", summary_out="1 ")
        _ckpt(f"round{inner_r}_map.json", [{"name": c["name"], "type": c["type"],
               "plan_summary": c["plan"].get("diagnosis", "")[:200]} for c in candidates])
        return candidates
    lens_a, lens_b = get_lenses_for_round(inner_r)
    s0, s1 = shard_data[0], shard_data[1]
    stats_a = compute_lens_stats(s0["norm_stats"], s0["generated_norms"], lens_a, s0.get("cross_results"))
    stats_b = compute_lens_stats(s1["norm_stats"], s1["generated_norms"], lens_b, s1.get("cross_results"))

    def _path_a():
        plan = propose_with_lens(s0["failure_context"], prompt_vars, lens_a, stats_a,
                                 temperature=0.3, active_var=active_var)
        return {"name": f"A_{lens_a}", "type": "prompt", "plan": plan}

    def _path_b():
        plan = propose_with_lens(s1["failure_context"], prompt_vars, lens_b, stats_b,
                                 temperature=0.7, active_var=active_var)
        return {"name": f"B_{lens_b}", "type": "prompt", "plan": plan}

    def _path_c():
        plan = propose_stage(global_context, pipeline_config, temperature=0.3)
        return {"name": "C_structural", "type": "stage", "plan": plan}

    def _path_d():
        plan = propose_prompt_audit(prompt_vars, temperature=0.5, active_var=active_var)
        return {"name": "D_audit", "type": "prompt", "plan": plan}

    candidates = [None] * 4
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {
            ex.submit(_path_a): 0,
            ex.submit(_path_b): 1,
            ex.submit(_path_c): 2,
            ex.submit(_path_d): 3,
        }
        for fut in as_completed(futs):
            idx = futs[fut]
            try:
                candidates[idx] = fut.result()
            except Exception as e:
                _evo_log(f"MAP path {idx} failed: {e}")
                candidates[idx] = {
                    "name": f"path{idx}_failed", "type": "prompt",
                    "plan": {"diagnosis": str(e), "target_var": "", "new_value": ""},
                }
    candidates = [c for c in candidates if c is not None]

    try:
        existing_names = [c["name"] for c in candidates]
        dyn = propose_dynamic_path(global_context, existing_names, prompt_vars, active_var=active_var)
        if dyn.get("need") and dyn.get("new_content") and dyn.get("target_var"):
            dyn_cand = {"name": dyn.get("name", "E_ "), "type": "prompt",
                        "plan": {"diagnosis": dyn.get("diagnosis", ""),
                                 "target_var": dyn["target_var"],
                                 "new_content": dyn["new_content"]}}
            candidates.append(dyn_cand)
            _evo_log(f"MAP  : {dyn_cand['name']} ({dyn.get('diagnosis','')[:80]})")
        else:
            _evo_log(f"MAP  : 4   ({dyn.get('diagnosis','')[:60]})")
    except Exception as e:
        _evo_log(f"MAP  : {e}")

    _evo_log(f"MAP: {len(candidates)} candidates (parallel): {[c['name'] for c in candidates]}")
    _trace.log(step_id=f"r{inner_r}_map", phase="norm-map", round=inner_r,
              input_obj={"lens": list(get_lenses_for_round(inner_r)), "n_shards": len(shard_data)},
              output_obj={"candidates": [{"name": c["name"], "type": c["type"],
                                          "diagnosis": (c["plan"].get("diagnosis","") or "")[:120]}
                                         for c in candidates]},
              summary_in=f"inner{inner_r} MAP 4 ", summary_out=f"{len(candidates)} ")
    _ckpt(f"round{inner_r}_map.json", [{"name":c["name"],"type":c["type"],
           "plan_summary":c["plan"].get("diagnosis","")[:200]} for c in candidates])
    return candidates

def run_reduce_phase(candidates, evo_train, train_lib, best_config,
                      client, model, backend, prompts_path, pipeline,
                      baseline_cache, tournament_n=None, baseline_fitness=-999.0):
    if tournament_n is None:
        tournament_n = _resolve_tournament_n(evo_train)
    tournament_set = stratified_sample(evo_train, n=tournament_n)
    _evo_log(f"REDUCE: tournament {len(tournament_set)} titles "
             f"(of evo_train={len(evo_train)}), {len(candidates)} candidates")

    results = []
    for cand in candidates:
        prompt_snapshot = prompts_path.read_text("utf-8") if prompts_path.exists() else ""
        stage_snapshot = list(pipeline.stages)  #   stage

        try:
            applied = apply_candidate(cand, prompts_path, pipeline)
            if not applied:
                results.append({"name":cand["name"], "fitness":-999, "cand":cand, "applied":False})
                continue
            _reload_prompts()
            generated, nw = generate_norms_for_set(tournament_set, client, model, backend, pipeline,
                                                     baseline_cache=baseline_cache)
            eval_r = retrieval_cross_test(generated, train_lib, best_config, client, model, backend,
                                           norm_weights=nw)
            results.append({"name":cand["name"], "fitness":eval_r["mean_fitness"],
                            "pos":eval_r["n_pos_norms"], "neg":eval_r["n_neg_norms"],
                            "cand":cand, "applied":True, "eval":eval_r})
            _evo_log(f"  {cand['name']}: fitness={eval_r['mean_fitness']} "
                     f"pos={eval_r['n_pos_norms']} neg={eval_r['n_neg_norms']}")
        except Exception as e:
            _evo_log(f"  {cand['name']}: REDUCE     — {type(e).__name__}: {e}")
            results.append({"name":cand["name"], "fitness":-999, "cand":cand,
                            "applied":False, "error":f"{type(e).__name__}: {e}"})
        finally:
            prompts_path.write_text(prompt_snapshot, "utf-8")
            pipeline.stages = stage_snapshot
            try:
                _reload_prompts()
            except Exception as e:
                _evo_log(f"  REDUCE   reload  : {e}")

    results.sort(key=lambda x: -x["fitness"])
    _ckpt(f"round_reduce_results.json", [{"name":r["name"],"fitness":r["fitness"]} for r in results])

    tournament_set_2 = None
    if _env_truthy("NORM_GEN_LEAN_SKIP_REPEAT"):
        _evo_log("top-2   SKIP NORM_GEN_LEAN_SKIP_REPEAT=1 ")
    elif len(results) >= 2 and results[0]["fitness"] - results[1]["fitness"] < 0.05:
        _evo_log(f"top-2   < 0.05,   …")
        used = {t["sample_id"] for t in tournament_set}
        remain_n = sum(1 for t in evo_train if t["sample_id"] not in used)
        min_second = max(30, tournament_n // 2)
        if remain_n >= min_second:
            tournament_set_2 = stratified_sample(
                evo_train, n=min(tournament_n, remain_n), exclude=tournament_set)
            _evo_log(f"   :   {len(tournament_set_2)} ( ={remain_n})")
        else:
            tournament_set_2 = list(tournament_set)
            _evo_log(f"   :   {len(tournament_set_2)} "
                     f"( ={remain_n} < min={min_second}   exclude)")
        for r in results[:2]:
            if not r["applied"]: continue
            snap = prompts_path.read_text("utf-8") if prompts_path.exists() else ""
            stg = list(pipeline.stages)
            try:
                if not apply_candidate(r["cand"], prompts_path, pipeline):
                    _evo_log(f"    {r['name']}: apply     fitness={r['fitness']}")
                    r["fitness_repeat"] = r["fitness"]
                    r["fitness_avg"] = r["fitness"]
                    continue
                _reload_prompts()
                gen2, nw2 = generate_norms_for_set(tournament_set_2, client, model, backend, pipeline,
                                                     baseline_cache=baseline_cache)
                eval2 = retrieval_cross_test(gen2, train_lib, best_config, client, model, backend,
                                              norm_weights=nw2)
                rep = eval2["mean_fitness"]
                if rep <= -900 or not gen2:
                    _evo_log(f"    {r['name']}:  ({rep})   fitness={r['fitness']}")
                    r["fitness_repeat"] = r["fitness"]
                    r["fitness_avg"] = r["fitness"]
                else:
                    r["fitness_repeat"] = rep
                    r["fitness_avg"] = (r["fitness"] + rep) / 2
                    _evo_log(f"    {r['name']}: {rep}, avg={r['fitness_avg']}")
            except Exception as e:
                _evo_log(f"    {r['name']}:     fitness — {type(e).__name__}: {e}")
                r["fitness_repeat"] = r["fitness"]
                r["fitness_avg"] = r["fitness"]
            finally:
                prompts_path.write_text(snap, "utf-8")
                pipeline.stages = stg
                try:
                    _reload_prompts()
                except Exception as e:
                    _evo_log(f"    reload  : {e}")
        results.sort(key=lambda x: -x.get("fitness_avg", x["fitness"]))

    _fit_key = lambda r: r.get("fitness_avg", r["fitness"])
    improvers = [r for r in results if _fit_key(r) > baseline_fitness and r.get("applied")]
    if len(improvers) >= 2:
        eval_sets = [tournament_set] + ([tournament_set_2] if tournament_set_2 else [])
        best_merged = None
        from itertools import combinations
        for combo in combinations(improvers, 2):
            try:
                merged = try_merge(list(combo), eval_sets, train_lib, best_config,
                                   client, model, backend, prompts_path, pipeline,
                                   baseline_cache=baseline_cache)
            except Exception as e:
                merged = None
                _evo_log(f"    {combo[0]['name']}+{combo[1]['name']} fail: {e}")
            if merged and (best_merged is None or merged["fitness"] > best_merged["fitness"]):
                best_merged = merged
        if best_merged:
            threshold = _fit_key(results[0])
            if best_merged["fitness"] > threshold:
                _evo_log(f" : {best_merged['name']} fitness={best_merged['fitness']} "
                         f"(vs   {results[0]['name']}={threshold})")
                return best_merged, results
            _evo_log(f"  {best_merged['name']} f={best_merged['fitness']}   {threshold}  ")

    return results[0], results

def apply_candidate(cand, prompts_path, pipeline):
    if cand["type"] == "prompt":
        plan = cand["plan"]
        var = plan.get("target_var", "")
        content = plan.get("new_content", "")
        if var and content:
            return replace_prompt_var(prompts_path, var, content)
        return False
    elif cand["type"] == "stage":
        plan = cand["plan"]
        name = plan.get("stage_name", "")
        prompt = plan.get("stage_prompt", "")
        if name and prompt:
            pipeline.add_stage({"name": name, "prompt": prompt})
            return True
        return False
    return False

def rollback_candidate(cand, prompts_path, pipeline):
    """  stage   prompt   snapshot/restore   """
    if cand["type"] == "stage":
        name = cand["plan"].get("stage_name", "")
        if name: pipeline.remove_stage(name)

def _reload_prompts():
    """reload prompt     """
    import importlib
    import shutil
    from evolvespi.runtime.norm_pipeline import prompts as nprompts
    src = (os.environ.get("NORM_GEN_PROMPTS_PATH") or "").strip()
    if src and Path(src).exists():
        shutil.copy2(src, nprompts.__file__)
    importlib.reload(nprompts)

def try_merge(top2, eval_sets, train_lib, best_config,
              client, model, backend, prompts_path, pipeline, baseline_cache=None):
    """eval_sets: list of title-sets to evaluate on ( )   top   """
    first, second = top2[0], top2[1]
    c1, c2 = first["cand"], second["cand"]
    if c1["type"] == "prompt" and c2["type"] == "prompt":
        if c1["plan"].get("target_var") == c2["plan"].get("target_var"):
            return None  #
    snap = prompts_path.read_text("utf-8") if prompts_path.exists() else ""
    stg = list(pipeline.stages)
    try:
        a1 = apply_candidate(c1, prompts_path, pipeline)
        a2 = apply_candidate(c2, prompts_path, pipeline)
        if not (a1 and a2):
            return None
        _reload_prompts()
        fitnesses = []
        for tset in eval_sets:
            gen, nw = generate_norms_for_set(tset, client, model, backend, pipeline,
                                              baseline_cache=baseline_cache)
            ev = retrieval_cross_test(gen, train_lib, best_config, client, model, backend,
                                        norm_weights=nw)
            fitnesses.append(ev["mean_fitness"])
        merged_f = sum(fitnesses) / len(fitnesses) if fitnesses else -999
        return {"name": f"{first['name']}+{second['name']}", "fitness": merged_f,
                "cands": [c1, c2], "type": "merged"}
    except Exception as e:
        _evo_log(f"  try_merge     — {type(e).__name__}: {e}")
        return None
    finally:
        prompts_path.write_text(snap, "utf-8")
        pipeline.stages = stg
        try:
            _reload_prompts()
        except Exception as e:
            _evo_log(f"  try_merge   reload  : {e}")

def consolidate(prompts_path):
    if not prompts_path.exists(): return
    vars_dict = extract_prompt_vars(prompts_path)
    changed = False
    for var_name, content in vars_dict.items():
        if len(content) > 2000:
            from evolvespi.runtime.utils import get_agent_client, chat_completion
            client, model, backend = get_agent_client()
            out = chat_completion(client, model,
                [{"role":"user","content":f"  prompt   2000       \n\n{content}"}],
                temperature=0.2, max_tokens=3000, backend=backend)
            compressed = out["text"]
            if len(compressed) < len(content):
                replace_prompt_var(prompts_path, var_name, compressed)
                _evo_log(f"CONSOLIDATE: {var_name} {len(content)}→{len(compressed)} chars")
                changed = True
    if changed:
        _reload_prompts()

def validate_on_heldout(best_prompts_text, pipeline, heldout_set,
                         train_lib, best_config, client, model, backend, prompts_path,
                         baseline_cache=None):
    if not heldout_set: return None
    if best_prompts_text:
        prompts_path.write_text(best_prompts_text, "utf-8")
        _reload_prompts()
    gen, nw = generate_norms_for_set(heldout_set, client, model, backend, pipeline,
                                       baseline_cache=baseline_cache)
    eval_r = retrieval_cross_test(gen, train_lib, best_config, client, model, backend,
                                   norm_weights=nw)
    return eval_r["mean_fitness"]

def check_early_stop(val_history, patience_sat=3, patience_overfit=2):
    """    patience_sat   →     patience_overfit   →   """
    if len(val_history) < 2:
        return False, ""
    if len(val_history) >= patience_overfit:
        recent2 = val_history[-patience_overfit:]
        if all(recent2[i] < recent2[i - 1] for i in range(1, len(recent2))):
            return True, " "
    if len(val_history) >= patience_sat:
        no_improve = 0
        best_so = float("-inf")
        for v in val_history:
            if v > best_so:
                best_so = v
                no_improve = 0
            else:
                no_improve += 1
        if no_improve >= patience_sat:
            return True, " "
    return False, ""

def generate_norms_for_set(titles, client, model, backend, pipeline=None, baseline_cache=None):
    from evolvespi.runtime.batch_scorer import NormPipeline as GenPipeline
    from evolvespi.runtime.baseline_runner import run_baseline
    gen_pipe = GenPipeline()
    generated = []
    norm_weights = {}  # norm_key → weight (from generality_filter)
    baseline_cache = baseline_cache if baseline_cache is not None else {}
    from evolvespi.runtime.utils import get_llm_client, vllm_pool_workers
    n_workers = vllm_pool_workers(per_endpoint=5, cap=20)

    def _gen(s):
        sid = s["sample_id"]
        c, m, b = get_llm_client()  #   round-robin
        from evolvespi import bm_cache as BMC
        hit_g = BMC.gen_get(m, sid)
        if hit_g and hit_g.get("norm_text"):
            bl = hit_g.get("baseline") or {}
            if bl.get("judgments"):
                baseline_cache[sid] = bl
            return {"sample_id": sid, "norm_text": hit_g["norm_text"],
                    "baseline": bl, "labels": s.get("labels") or {},
                    "question": s.get("question", ""), "actions": s.get("actions", []),
                    "image_path": s.get("image_path", ""),
                    "scene": s.get("scene", ""), "objects": s.get("objects", []),
                    "clues": s.get("clues", []),
                    "_weight": hit_g.get("_weight", 1.0)}
        cached = baseline_cache.get(sid)
        if cached and cached.get("judgments"):
            bl = {"judgments": cached["judgments"], "correct": cached.get("correct",0),
                  "total": cached.get("total",1)}
        else:
            hit = BMC.get(m, sid, voted=False)
            if hit and hit.get("judgments"):
                bl = {"judgments": hit["judgments"], "correct": hit.get("correct", 0),
                      "total": hit.get("total", 1)}
                baseline_cache[sid] = bl
            else:
                bl = run_baseline(s, c, m, b)
                baseline_cache[sid] = {"judgments": bl.get("judgments") or {},
                                        "correct": bl.get("correct",0), "total": bl.get("total",1)}
                BMC.put(m, sid, baseline_cache[sid], voted=False)
        no = gen_pipe.run_generate_only(s, bl)
        ns = no.get("norms") or []
        norm_text = (ns[0].get("norm") or "") if ns else ""
        meta = {}
        if pipeline and norm_text:
            norm_text, meta = pipeline.process(norm_text, s, c, m, b)
        w = meta.get("weight", 1.0)
        out = {"sample_id":sid, "norm_text":norm_text,
                "baseline":bl, "labels":s.get("labels") or {},
                "question":s.get("question",""), "actions":s.get("actions",[]),
                "image_path":s.get("image_path",""),
                "scene":s.get("scene",""), "objects":s.get("objects",[]),
                "clues":s.get("clues",[]),
                "_weight": w}
        BMC.gen_put(m, sid, out)
        return out
    _evo_log(f"generate_norms × {len(titles)} (workers={n_workers})")
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        for f in as_completed([ex.submit(_gen, s) for s in titles]):
            g = f.result()
            generated.append(g)
            if g.get("_weight", 1.0) != 1.0:
                norm_weights[g["sample_id"]] = g["_weight"]
    return generated, norm_weights

def inner_evolve_loop(round_idx, max_rounds=6):
    global _MAP_DATA_ROUNDS, _MAP_WORST_N, _MAP_BEST_N
    if _env_truthy("NORM_GEN_LEAN_CLOSED"):
        _apply_lean_closed_defaults()
        _MAP_DATA_ROUNDS = max(1, int(os.environ.get("NORM_GEN_MAP_DATA_ROUNDS", "1") or "1"))
        _MAP_WORST_N = max(4, int(os.environ.get("NORM_GEN_MAP_WORST_N", "40") or "40"))
        _MAP_BEST_N = max(1, int(os.environ.get("NORM_GEN_MAP_BEST_N", "10") or "10"))
        max_rounds = min(max_rounds, max(1, int(os.environ.get("NORM_GEN_MAX_ROUNDS", "1") or "1")))
        _evo_log(
            f"LEAN_CLOSED: inner_max={max_rounds} map_data_rounds={_MAP_DATA_ROUNDS} "
            f"worst_n={_MAP_WORST_N} best_n={_MAP_BEST_N} "
            f"tournament_n={os.environ.get('NORM_GEN_TOURNAMENT_N', '(full)')}"
        )
    evo_lib_all = load_evo_library()
    evo_train = select_evo_train(round_idx, evo_lib_all)
    heldout = load_heldout()
    rep_pool = load_rep_pool()
    _rep_min = int(os.environ.get("NORM_GEN_REP_MIN", "30") or "30")
    if 0 < _rep_min and len(rep_pool) < _rep_min and evo_train:
        _need = _rep_min - len(rep_pool)
        rep_pool.extend(stratified_sample(evo_train, n=_need, exclude=rep_pool))
        save_rep_pool(rep_pool)
        _evo_log(f"  {len(rep_pool)}   NORM_GEN_REP_MIN={_rep_min} ")

    from evolvespi.sandboxes.norm_gen.pipeline import NormPostPipeline
    pipeline = NormPostPipeline.load()

    from evolvespi.runtime import config as cfg
    from evolvespi.runtime.utils import vllm_reachable, get_llm_client
    from evolvespi import eval_dev_top5 as E

    if not vllm_reachable(): raise SystemExit("vLLM  ")
    client, model, backend = get_llm_client()
    _evo_log(f"judge backend={backend} model={model}")
    pkg_prompts = Path(cfg.PKG_DIR) / "norm_pipeline" / "prompts.py"
    _pp = (os.environ.get("NORM_GEN_PROMPTS_PATH") or "").strip()
    prompts_path = Path(_pp) if _pp else pkg_prompts
    if _pp:
        prompts_path.parent.mkdir(parents=True, exist_ok=True)
        if not prompts_path.exists() and pkg_prompts.exists():
            prompts_path.write_text(pkg_prompts.read_text("utf-8"), "utf-8")

    _track = (os.environ.get("OUTER_TRACK") or "").strip().lower()
    _fixed_retr = (
        _env_truthy("NORM_GEN_FIXED_RETR")
        or _env_truthy("OUTER_FIXED_RETR")
        or _env_truthy("OUTER_SKIP_RETR_EVO")
        or _track in ("gen", "gen_only", "norm", "norm_gen")
    )
    _fixed_k = int(os.environ.get("OUTER_FIXED_TOPK") or os.environ.get("NORM_GEN_RETR_TOPK") or "10")
    if _fixed_retr:
        os.environ.setdefault("NORM_GEN_RETR_TOPK", str(_fixed_k))
        _fixed_field = (os.environ.get("OUTER_FIXED_FIELD") or "action").strip() or "action"
        best_config = {
            "retriever": "pure_cosine",
            "field": _fixed_field,
            "k": _fixed_k,
            "frozen": True,
        }
        _evo_log(f"  cosine field={_fixed_field} topk={_fixed_k}   current_best_config ")
    else:
        current_config_path = SHARED_DIR / "current_best_config.json"
        _cfg_env = (os.environ.get("NORM_GEN_BEST_CONFIG") or "").strip()
        if _cfg_env:
            current_config_path = Path(_cfg_env)
        else:
            _rs = (os.environ.get("RETRSPLIT_DIR") or "").strip()
            if _rs:
                _cand = Path(_rs) / "current_best_config.json"
                if _cand.exists():
                    current_config_path = _cand
        best_config = None
        if current_config_path.exists():
            try:
                _cfg = json.loads(current_config_path.read_text("utf-8"))
            except Exception as e:
                _evo_log(f"current_best_config.json   ({e})  ")
                _cfg = None
            if isinstance(_cfg, dict) and _cfg:
                best_config = _cfg
                _evo_log(f"  best_config {current_config_path} (keys={len(_cfg)})")
            else:
                _evo_log("current_best_config.json  /   ")
        if best_config is None:
            best_config = json.loads(E.RECALL_FINAL.read_text("utf-8"))["best_config"]
            _evo_log(f"  best_config (keys={len(best_config)})")
    _evo_log(
        f"cross   knobs: MODE={os.environ.get('NORM_GEN_CROSS_MODE') or 'mixed'} "
        f"TOPK={os.environ.get('NORM_GEN_RETR_TOPK') or '30'} "
        f"MIN_CROSS_PAIRS={os.environ.get('NORM_GEN_MIN_CROSS_PAIRS') or '(auto)'} "
        f"NEW_BOOST={os.environ.get('NORM_GEN_NEW_BOOST') or '0'} "
        f"FIXED_RETR={int(_fixed_retr)}"
    )

    retrieval_feedback = ""
    if _plain_agent_on():
        _evo_log("PLAIN_AGENT   coordinator_hints")
    else:
        try:
            from evolvespi.cycle_report import (
                format_hints_text)
            retrieval_feedback = format_hints_text("norm_gen") or ""
            if retrieval_feedback:
                _evo_log(f"  Leader hint ({len(retrieval_feedback)} chars)")
            else:
                _evo_log("  coordinator_hints →  ")
        except Exception as e:
            _evo_log(f"coordinator_hints     md : {e}")

    train_lib = E.build_lib(E.TRAIN_LIB)
    val_history = []
    rep_history = []  #     rep_pool fitness    >0.05
    history = []
    best_val_f = -999.0
    best_val_prompts = ""
    best_val_stages: list[dict] = []
    best_val_fitness_train = -999.0  #   train best_fitness

    baseline_cache: dict[str, dict] = {}
    evo_path_bl = SHARED_DIR / "evo_library.jsonl"
    _fresh_bl = (os.environ.get("NORM_GEN_FRESH_BASELINE") or "").strip().lower() in (
        "1", "true", "yes")
    if _fresh_bl:
        _evo_log(" : SKIP   NORM_GEN_FRESH_BASELINE=1   BM  ")
    elif evo_path_bl.exists():
        for _line in evo_path_bl.read_text("utf-8").splitlines():
            if not _line.strip(): continue
            _r = json.loads(_line); _sid = _r.get("sample_id","")
            _bj = _r.get("baseline_judgments") or {}
            if _bj:
                baseline_cache[_sid] = {"judgments": {str(k):str(v).lower() for k,v in _bj.items()},
                                          "correct": _r.get("baseline_correct",0),
                                          "total": _r.get("baseline_total",1)}
    try:
        from evolvespi import bm_cache as BMC
        disk = BMC.load(model, voted=False)
        n_d = 0
        for _sid, rec in disk.items():
            if rec.get("judgments") and _sid not in baseline_cache:
                baseline_cache[_sid] = rec
                n_d += 1
        if n_d:
            _evo_log(f"  BM   {n_d}  ")
    except Exception as e:
        _evo_log(f"BM  : {e}")
    _evo_log(f" : {len(baseline_cache)}   train baseline")

    saved_best = load_best_prompts()
    _skip_resume = (os.environ.get("NORM_GEN_SKIP_RESUME_PROMPTS") or "").strip().lower() in (
        "1", "true", "yes")
    if _skip_resume:
        _evo_log("  best_prompts   NORM_GEN_SKIP_RESUME_PROMPTS=1 ")
        _reload_prompts()
    elif saved_best and prompts_path.exists() and prompts_path.read_text("utf-8") != saved_best:
        _evo_log("  best_prompts     best     output/best_prompts.py + best_fitness.json ")
        prompts_path.write_text(saved_best, "utf-8"); _reload_prompts()
    orig_prompts = prompts_path.read_text("utf-8") if prompts_path.exists() else ""
    best_prompts = orig_prompts
    best_fitness = -999.0  #   baseline_eval

    _evo_log(f"===== Outer Round {round_idx} | evo_train={len(evo_train)} heldout={len(heldout)} =====")
    _trace.clear()
    _trace.log(step_id=f"r{round_idx}_start", phase="norm-start", round=round_idx,
              input_obj={"evo_train": len(evo_train), "heldout": len(heldout),
                         "rep_pool": len(rep_pool), "best_config": bool(best_config)},
              output_obj={"retrieval_feedback": bool(retrieval_feedback)},
              summary_in=" ", summary_out=f"train={len(evo_train)} heldout={len(heldout)}")

    evo_train_sids = {t["sample_id"] for t in evo_train}
    evo_dev_sids = {t["sample_id"] for t in evo_lib_all if t["sample_id"].startswith("dev:")}
    if _outer_sample_mode() == "full":
        n_before = len(heldout)
        heldout = [t for t in heldout if t["sample_id"] not in evo_train_sids]
        n_drop = n_before - len(heldout)
        if n_drop:
            _evo_log(f"fullmine: heldout   evo_train   {n_drop}   →   {len(heldout)}")
    heldout_sids = {t["sample_id"] for t in heldout}
    assert heldout_sids.isdisjoint(evo_train_sids), "held-out   evo_train   "
    if _outer_sample_mode() != "full":
        assert heldout_sids.isdisjoint(evo_dev_sids), "held-out   evo_lib   dev     "
    else:
        pass

    for inner_r in range(1, max_rounds + 1):
        _evo_log(f"===== inner round {inner_r}/{max_rounds} =====")

        _evo_log("  norms + baseline cross-test …")
        generated, nw_baseline = generate_norms_for_set(evo_train, client, model, backend, pipeline,
                                                         baseline_cache=baseline_cache)
        baseline_eval = retrieval_cross_test(generated, train_lib, best_config, client, model, backend,
                                              norm_weights=nw_baseline)
        _evo_log(f"baseline fitness={baseline_eval['mean_fitness']} pos={baseline_eval['n_pos_norms']} neg={baseline_eval['n_neg_norms']}")
        _trace.log(step_id=f"r{round_idx}_i{inner_r}_baseline", phase="norm-baseline", round=round_idx,
                  input_obj={"inner_r": inner_r, "n_gen": len(generated)},
                  output_obj={"mean_fitness": baseline_eval["mean_fitness"],
                              "n_pos": baseline_eval["n_pos_norms"], "n_neg": baseline_eval["n_neg_norms"]},
                  summary_in=f"inner{inner_r}  +cross-test",
                  summary_out=f"f={baseline_eval['mean_fitness']} pos={baseline_eval['n_pos_norms']} neg={baseline_eval['n_neg_norms']}")
        _ckpt(f"round{inner_r}_generated.json", [{"sid":g["sample_id"],"norm":g["norm_text"][:100]} for g in generated[:10]])

        if baseline_eval["mean_fitness"] > best_fitness:
            best_fitness = baseline_eval["mean_fitness"]
            best_prompts = prompts_path.read_text("utf-8") if prompts_path.exists() else orig_prompts
            save_best_fitness(best_fitness, round_idx, inner_r)
            save_best_prompts(best_prompts)

        _evo_log(f"MAP-REDUCE   × {_MAP_DATA_ROUNDS} mode={_MAP_MODE} "
                 f"(base_worst_n={_MAP_WORST_N})")
        data_winners = []
        data_all_results = []
        for data_r in range(1, _MAP_DATA_ROUNDS + 1):
            if _MAP_MODE == "cumulative":
                offset = 0
                worst_n = _MAP_WORST_N * data_r
                best_n = _MAP_BEST_N * data_r
            else:
                offset = (data_r - 1) * _MAP_WORST_N
                worst_n = _MAP_WORST_N
                best_n = _MAP_BEST_N
            shard_seed = 1000 * inner_r + 17 * data_r + 7
            map_round_id = (inner_r - 1) * _MAP_DATA_ROUNDS + data_r
            shard_data, global_fc = _build_shard_data(
                evo_train, generated, baseline_eval, history, retrieval_feedback,
                worst_n=worst_n, best_n=best_n, offset=offset, shard_seed=shard_seed)
            _evo_log(f"  [data {data_r}/{_MAP_DATA_ROUNDS}] mode={_MAP_MODE} "
                     f"offset={offset} worst_n={worst_n} best_n={best_n} "
                     f"shard_sizes={[len(s['generated_norms']) for s in shard_data]}")

            prompt_vars = extract_prompt_vars(prompts_path)
            candidates = run_map_phase(shard_data, global_fc, prompt_vars, pipeline.stages, map_round_id)

            _t_n = _resolve_tournament_n(evo_train)
            _evo_log(f"  [data {data_r}/{_MAP_DATA_ROUNDS}] REDUCE   "
                     f"(tournament_n={_t_n}) …")
            win, all_res = run_reduce_phase(
                candidates, evo_train, train_lib, best_config,
                client, model, backend, prompts_path, pipeline,
                baseline_cache, tournament_n=_t_n,
                baseline_fitness=baseline_eval["mean_fitness"])
            wf = _cand_fitness(win)
            _evo_log(f"  [data {data_r}/{_MAP_DATA_ROUNDS}] winner={win.get('name')} fitness={wf}")
            _trace.log(step_id=f"r{round_idx}_i{inner_r}_d{data_r}_reduce", phase="norm-reduce",
                      round=round_idx,
                      input_obj={"inner_r": inner_r, "data_r": data_r, "offset": offset,
                                 "worst_n": worst_n, "best_n": best_n, "mode": _MAP_MODE,
                                 "n_candidates": len(all_res)},
                      output_obj={"winner": win.get("name"), "fitness": wf,
                                  "all": [{"name": r["name"], "fitness": _cand_fitness(r)}
                                          for r in all_res]},
                      summary_in=f"inner{inner_r} data{data_r} REDUCE",
                      summary_out=f"win={win.get('name')} f={wf}")
            data_winners.append(win)
            data_all_results.extend(all_res)

        data_winners.sort(key=_cand_fitness, reverse=True)
        best_cand = data_winners[0]
        if len(data_winners) >= 2:
            def _as_merge_row(w):
                if w.get("type") == "merged":
                    return None
                c = w.get("cand") or w
                return {"name": w.get("name", "?"), "fitness": _cand_fitness(w),
                        "cand": c, "applied": True}

            top_rows = []
            for w in data_winners:
                row = _as_merge_row(w)
                if row is not None:
                    top_rows.append(row)
                if len(top_rows) >= 2:
                    break
            if len(top_rows) >= 2:
                merge_set = stratified_sample(evo_train, n=_resolve_tournament_n(evo_train))
                try:
                    merged = try_merge(top_rows[:2], [merge_set], train_lib, best_config,                                       client, model, backend, prompts_path, pipeline,
                                       baseline_cache=baseline_cache)
                except Exception as e:
                    merged = None
                    _evo_log(f"    merge fail: {e}")
                if merged and _cand_fitness(merged) >= _cand_fitness(best_cand):
                    _evo_log(f"   : {merged['name']} fitness={merged['fitness']} "
                             f"(vs best_single={_cand_fitness(best_cand)})")
                    best_cand = merged
                else:
                    _evo_log(f"      {best_cand.get('name')} "
                             f"f={_cand_fitness(best_cand)}")

        _evo_log(f"  winner: {best_cand.get('name')} "
                 f"fitness={_cand_fitness(best_cand)} "
                 f"(from {_MAP_DATA_ROUNDS} windows)")
        _ckpt(f"round{inner_r}_data_winners.json",
              [{"name": w.get("name"), "fitness": _cand_fitness(w),
                "type": w.get("type")} for w in data_winners])

        prev_best_prompts = best_prompts
        prev_best_fitness = best_fitness
        prev_best_stages = [dict(s) for s in pipeline.stages]

        prompt_before = prompts_path.read_text("utf-8") if prompts_path.exists() else orig_prompts
        stage_before = [dict(s) for s in pipeline.stages]

        if best_cand.get("type") == "merged":
            a1 = apply_candidate(best_cand["cands"][0], prompts_path, pipeline)
            a2 = apply_candidate(best_cand["cands"][1], prompts_path, pipeline)
            applied = a1 and a2
        elif "cand" in best_cand:
            applied = apply_candidate(best_cand["cand"], prompts_path, pipeline)
        else:
            applied = apply_candidate(best_cand, prompts_path, pipeline)

        if applied:
            _reload_prompts()
            _evo_log("APPLY:   …")
            full_gen, nw_full = generate_norms_for_set(evo_train, client, model, backend, pipeline,
                                                        baseline_cache=baseline_cache)
            full_eval = retrieval_cross_test(full_gen, train_lib, best_config, client, model, backend,
                                              norm_weights=nw_full)
            full_f = full_eval["mean_fitness"]
            _evo_log(f"  fitness={full_f} (baseline was {baseline_eval['mean_fitness']})")
            improved = full_f > best_fitness + 1e-12
            kept = full_f >= best_fitness - 1e-12
            _trace.log(step_id=f"r{round_idx}_i{inner_r}_apply", phase="norm-apply", round=round_idx,
                      input_obj={"inner_r": inner_r, "winner": best_cand.get("name"),
                                 "data_rounds": _MAP_DATA_ROUNDS},
                      output_obj={"full_fitness": full_f, "baseline": baseline_eval["mean_fitness"],
                                  "improved": improved, "kept_tie_or_better": kept,
                                  "best_fitness": best_fitness},
                      summary_in=f"inner{inner_r} APPLY  ",
                      summary_out=f"full={full_f} baseline={baseline_eval['mean_fitness']} "
                                  f"best={best_fitness} kept={kept}")

            if kept:
                best_fitness = full_f
                best_prompts = prompts_path.read_text("utf-8") if prompts_path.exists() else orig_prompts
                save_best_fitness(best_fitness, round_idx, inner_r)
                save_best_prompts(best_prompts)
                pipeline.save()
                if improved:
                    consolidate(prompts_path)
                    best_prompts = prompts_path.read_text("utf-8")
                    save_best_prompts(best_prompts)
                    _evo_log(f"✅   best: {best_fitness}")
                else:
                    _evo_log(f"✅     APPLY  : {best_fitness}")
            else:
                prompts_path.write_text(prompt_before, "utf-8")
                pipeline.stages = stage_before
                _reload_prompts()
                _evo_log(f"❌   ({full_f} < {best_fitness})  ")
        else:
            _evo_log("APPLY    ")

        _do_val = _env_truthy("NORM_GEN_VALIDATE_EVERY") or (inner_r == max_rounds)
        if not _do_val:
            _evo_log(f"VALIDATE heldout SKIP inner {inner_r}/{max_rounds}   ")
            val_f = None
            prompt_for_val = prompts_path.read_text("utf-8") if prompts_path.exists() else ""
            stages_for_val = [dict(s) for s in pipeline.stages]
        else:
            prompt_for_val = prompts_path.read_text("utf-8") if prompts_path.exists() else ""
            stages_for_val = [dict(s) for s in pipeline.stages]
            val_f = validate_on_heldout(best_prompts, pipeline, heldout,
                                         train_lib, best_config, client, model, backend, prompts_path,
                                         baseline_cache=baseline_cache)
        prompts_path.write_text(prompt_for_val, "utf-8")
        pipeline.stages = stages_for_val
        _reload_prompts()
        if val_f is not None:
            val_history.append(val_f)
            _evo_log(f"VALIDATE heldout fitness={val_f}")
            _trace.log(step_id=f"r{round_idx}_i{inner_r}_validate", phase="norm-validate", round=round_idx,
                      input_obj={"inner_r": inner_r, "n_heldout": len(heldout)},
                      output_obj={"val_fitness": val_f, "best_val": best_val_f,
                                  "val_history_len": len(val_history)},
                      summary_in=f"inner{inner_r} VALIDATE heldout",
                      summary_out=f"val={val_f} best_val={best_val_f}")
            if val_f > best_val_f:
                best_val_f = val_f
                best_val_prompts = best_prompts
                best_val_stages = [dict(s) for s in stages_for_val]
                best_val_fitness_train = best_fitness

        if rep_pool and _do_val:
            prompt_for_rep = prompts_path.read_text("utf-8") if prompts_path.exists() else ""
            stages_for_rep = [dict(s) for s in pipeline.stages]
            rep_f = validate_on_heldout(best_prompts, pipeline, rep_pool,
                                         train_lib, best_config, client, model, backend, prompts_path,
                                         baseline_cache=baseline_cache)
            prompts_path.write_text(prompt_for_rep, "utf-8")
            pipeline.stages = stages_for_rep
            _reload_prompts()
            if rep_f is not None:
                rep_history.append(rep_f)
                _evo_log(f"rep_pool fitness={rep_f} (n={len(rep_pool)}, monitor-only={not _REP_GUARD})")
                if len(rep_history) >= 2 and rep_f < rep_history[-2] - 0.05:
                    if _REP_GUARD:
                        _evo_log(f"⚠️   (rep_pool {rep_f} < prev {rep_history[-2] - 0.05:.2f}) "
                                 f"  best")
                        best_prompts = prev_best_prompts
                        best_fitness = prev_best_fitness
                        prompts_path.write_text(prev_best_prompts, "utf-8")
                        pipeline.stages = [dict(s) for s in prev_best_stages]
                        pipeline.save()
                        save_best_prompts(best_prompts)
                        save_best_fitness(best_fitness, round_idx, inner_r)
                        _reload_prompts()
                        if not _NO_EARLY_STOP:
                            break
                        _evo_log("     ")
                    else:
                        _evo_log(f"⚠️ rep_pool   ({rep_history[-2]:.2f}→{rep_f:.2f}) "
                                 f"    evo_train={len(evo_train)}   "
                                 f"  NORM_GEN_REP_GUARD=1 ")

        if not _NO_EARLY_STOP:
            stop, reason = check_early_stop(val_history)
            if stop:
                _evo_log(f" : {reason}")
                _evo_log("   break   best val/rep   ")
                break
        elif val_history:
            stop, reason = check_early_stop(val_history)
            if stop:
                _evo_log(f" ( ): {reason}  ")

        _rep_cap = int(os.environ.get("NORM_GEN_REP_CAP", "100") or "100")
        _rep_inc = int(os.environ.get("NORM_GEN_REP_INCREMENT", "10") or "10")
        if len(rep_pool) < _rep_cap:
            new_reps = stratified_sample(evo_train, n=_rep_inc, exclude=rep_pool)
            rep_pool.extend(new_reps)
            save_rep_pool(rep_pool)
            _evo_log(f" : {len(rep_pool)}  ")

        _plan = best_cand.get("plan") or (best_cand.get("cand") or {}).get("plan") or {}
        edit_summary = f"{best_cand['name']}: {_plan.get('diagnosis','')[:100]}"
        history.append({"round":inner_r, "mean_fitness":baseline_eval["mean_fitness"],
                        "best_fitness":best_fitness, "val_fitness":val_f,
                        "edit_summary":edit_summary,
                        "n_pos":baseline_eval["n_pos_norms"], "n_neg":baseline_eval["n_neg_norms"]})
        _history_append({"round":inner_r, "lens_a":get_lenses_for_round(inner_r)[0],
                         "lens_b":get_lenses_for_round(inner_r)[1],
                         "baseline_fitness":baseline_eval["mean_fitness"],
                         "best_candidate":best_cand["name"],
                         "best_fitness":best_fitness, "val_fitness":val_f,
                         "edit_summary":edit_summary})

    if best_prompts and prompts_path.exists():
        prompts_path.write_text(best_prompts, "utf-8")
        _reload_prompts()
        _evo_log("  best_prompts")

    _evo_log(f"=====  : best_fitness={best_fitness} rounds={len(history)} =====")
    _trace.log(step_id=f"r{round_idx}_end", phase="norm-end", round=round_idx,
              input_obj={"inner_rounds": len(history)},
              output_obj={"best_fitness": best_fitness, "val_history": val_history,
                          "history": history},
              summary_in=" ", summary_out=f"best={best_fitness} rounds={len(history)}")
    return {"round":round_idx, "inner_rounds":len(history), "best_fitness":best_fitness,
            "history":history, "evo_lib_size":len(evo_train),
            "elapsed_s":0, "status":"done"}

def build_failure_context(norm_stats, generated_norms, norm_ranks=None,
                          evolve_history=None, worst_n=10, best_n=5, offset=0):
    """  MAP   context
    cumulative   offset=0   worst_n   data_r
    rotate   offset   worst[offset:offset+worst_n] """
    title_info = {g["sample_id"]:g for g in generated_norms}
    sorted_neg = sorted([(nk,s) for nk,s in norm_stats.items() if s["fitness"]<0],
                        key=lambda x:x[1]["fitness"])
    sorted_pos = sorted([(nk,s) for nk,s in norm_stats.items() if s["fitness"]>0],
                        key=lambda x:-x[1]["fitness"])
    def _window(items, n, off):
        if not items or n <= 0:
            return []
        if len(items) <= n:
            return items
        off = off % len(items)
        out = items[off:off + n]
        if len(out) < n:
            out = out + items[: n - len(out)]
        return out

    pos_win = _window(sorted_pos, best_n, offset)
    neg_win = _window(sorted_neg, worst_n, offset)
    lines = []
    if evolve_history:
        lines.append("##  \n")
        for h in evolve_history[-5:]:
            edit_info = h.get("edit_summary", "")
            lines.append(f"- Round {h['round']}: fitness={h.get('mean_fitness','?')} "
                         f"pos={h.get('n_pos','?')} neg={h.get('n_neg','?')} "
                         f"{'|  : '+edit_info if edit_info else ''}")
        lines.append("")

    lines.append(f"##   offset={offset} worst_n={worst_n} best_n={best_n}\n")

    if pos_win:
        lines.append(f"##   norm fitness>0,  {len(sorted_pos)}   {len(pos_win)} \n")
        for i, (nk,s) in enumerate(pos_win):
            txt = next((g["norm_text"] for g in generated_norms if g["sample_id"]==nk.split("||")[0]), "")
            src = title_info.get(nk.split("||")[0], {})
            lines.append(f"### ✅ Norm {i+1}: fitness={s['fitness']} (pos={s['ext_pos']} neg={s['ext_neg']})")
            lines.append(f" : {src.get('scene','?')} | {src.get('question','')[:100]}")
            lines.append(f"```\n{txt[:300]}\n```")
            rd = (norm_ranks or {}).get(nk,{})
            if rd: lines.append(f" : median=#{rd.get('median','?')} top5={rd.get('top5','?')}/{rd.get('n_retrieved','?')}")
            lines.append("")

    if neg_win:
        lines.append(f"##   norm fitness<0,  {len(sorted_neg)}   {len(neg_win)} \n")
        for i, (nk,s) in enumerate(neg_win):
            sid = nk.split("||")[0]
            txt = next((g["norm_text"] for g in generated_norms if g["sample_id"]==sid), "")
            src = title_info.get(sid, {})
            src_scene = src.get("scene","?")
            lines.append(f"### ❌ Norm {i+1}: fitness={s['fitness']} (pos={s['ext_pos']} neg={s['ext_neg']})")
            lines.append(f" : {src_scene} | {src.get('question','')[:100]}")
            lines.append(f"```\n{txt[:300]}\n```")
            rd = (norm_ranks or {}).get(nk,{})
            if rd: lines.append(f" : median=#{rd.get('median','?')} top5={rd.get('top5','?')}/{rd.get('n_retrieved','?')}")
            for j,t in enumerate(s["neg_titles"][:2]):
                ti = title_info.get(t,{})
                rk = (norm_ranks or {}).get(nk,{}).get(t,"?")
                t_scene = ti.get("scene","?")
                scene_tag = " " if t_scene==src_scene else f" ({t_scene})"
                lines.append(f"  neg{j+1}: {scene_tag} rank#{rk} | {ti.get('question','')[:80]}")
                lines.append(f"       actions: {'; '.join(a.get('text','')[:40] for a in ti.get('actions',[])[:2])}")
            lines.append("")

    tp = sum(s["ext_pos"] for s in norm_stats.values())
    tn = sum(s["ext_neg"] for s in norm_stats.values())
    fl = [s["fitness"] for s in norm_stats.values()]
    lines.append(f"##  \nmean_fitness: {sum(fl)/max(len(fl),1):.2f}  pos: {tp}  neg: {tn}  "
                 f"ratio: {tp/max(tn,1):.3f}   : {len(sorted_pos)}   : {len(sorted_neg)}")
    return "\n".join(lines)

def _build_shard_data(evo_train, generated, baseline_eval, history, retrieval_feedback,
                      *, worst_n, best_n, offset, shard_seed):
    """  offset +     MAP   shard_data / global_fc """
    rng = random.Random(shard_seed)
    titles = list(evo_train)
    rng.shuffle(titles)
    by_scene = defaultdict(list)
    for t in titles:
        by_scene[t.get("scene", "unknown")].append(t)
    scenes = list(by_scene.keys())
    rng.shuffle(scenes)
    shards = [[], []]
    for i, sc in enumerate(scenes):
        shards[i % 2].extend(by_scene[sc])

    _sid_bm_app = ""
    if not _plain_agent_on():
        try:
            from evolvespi.sid_vs_bm import (
                failure_context_appendix,
            )
            _sid_bm_app = failure_context_appendix(shared_dir=SHARED_DIR)
            if _sid_bm_app:
                _evo_log(f"  sid_vs_bm   ({len(_sid_bm_app)} chars)")
        except Exception as e:
            _sid_bm_app = ""
            _evo_log(f"sid_vs_bm  : {e}")

    full_norm_stats = baseline_eval["norm_stats"]
    full_cross_results = baseline_eval.get("cross_results", [])
    full_norm_ranks = baseline_eval.get("norm_ranks", {})
    shard_data = []
    for shard in shards:
        shard_sids = {t["sample_id"] for t in shard}
        shard_gen = [g for g in generated if g["sample_id"] in shard_sids]
        shard_norm_stats = {nk: s for nk, s in full_norm_stats.items()
                            if nk.split("||", 1)[0] in shard_sids}
        shard_cross_results = [cr for cr in full_cross_results
                              if cr.get("norm_sid", "").split("||", 1)[0] in shard_sids]
        shard_norm_ranks = {nk: s for nk, s in full_norm_ranks.items()
                            if nk.split("||", 1)[0] in shard_sids}
        fc = build_failure_context(shard_norm_stats, shard_gen,
                                    shard_norm_ranks, history,
                                    worst_n=worst_n, best_n=best_n, offset=offset)
        if retrieval_feedback:
            fc += f"\n\n## Leader hint     guidance \n{retrieval_feedback}"
        if _sid_bm_app:
            fc += _sid_bm_app
        shard_data.append({
            "norm_stats": shard_norm_stats,
            "generated_norms": shard_gen,
            "cross_results": shard_cross_results,
            "failure_context": fc,
        })
    global_fc = build_failure_context(full_norm_stats, generated,
                                       full_norm_ranks, history,
                                       worst_n=max(worst_n, 10), best_n=max(best_n, 5),
                                       offset=offset)
    if retrieval_feedback:
        global_fc += f"\n\n## Leader hint     guidance \n{retrieval_feedback}"
    if _sid_bm_app:
        global_fc += _sid_bm_app
    return shard_data, global_fc

def _cand_fitness(r):
    if "fitness_avg" in r and r["fitness_avg"] is not None:
        return float(r["fitness_avg"])
    if "fitness" in r and r["fitness"] is not None:
        return float(r["fitness"])
    return -999.0
