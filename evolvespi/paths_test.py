from __future__ import annotations
import json, os, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

_PROJ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJ))
SHARED = _PROJ / "evolvespi" / "norm_evolve_curriculum" / "scene622" / "outer_loop" / "shared"

from evolvespi.runtime.baseline_runner import facet_image_path

_RETRSPLIT = Path(
    os.environ.get("RETRSPLIT_DIR")
    or (_PROJ / "evolvespi")
)
os.environ.setdefault(
    "RETR_TRAIN_LIB",
    str(_RETRSPLIT / "evolved_norm_v1_dual_opus/train_norms_evolved.jsonl"),
)
os.environ.setdefault(
    "RETR_EVO_LIB",
    str(_RETRSPLIT / "evo_library_dev.jsonl"),
)
os.environ.setdefault("RETRSPLIT_DIR", str(_RETRSPLIT))
os.environ.setdefault("GRAPH_EMBED_BACKEND", "http")
os.environ.setdefault("EMBED_BASE_URL", "http://127.0.0.1:8004/v1")
os.environ.setdefault("EMBED_MODEL", "Qwen3-Embedding-4B")
os.environ.setdefault("GRAPH_ENTITY_EMBED_DIM", "2560")
os.environ.pop("GRAPH_LOCAL_EMBED_DEVICE", None)
os.environ.pop("GRAPH_LOCAL_EMBED_PYTHON", None)
os.environ.setdefault("VLLM_BASE_URL", "http://127.0.0.1:18011/v1")
os.environ.setdefault(
    "VLLM_BASE_URLS",
    "http://127.0.0.1:18011/v1,http://127.0.0.1:18012/v1,"
    "http://127.0.0.1:8006/v1,http://127.0.0.1:8007/v1",
)
os.environ.setdefault("VLLM_SERVED_MODEL", "Qwen3-VL-8B")

from evolvespi import eval_dev_top5 as E
from evolvespi import retr_v3_gated as V3
from evolvespi import gate_tune as GT
from evolvespi.retriever.tracks import (
    _run_path, _lib_text, eval_macro_f1, CAND_POOL, INJECT_K, a3_out_judge_spec)
from evolvespi.retriever.retr_evolve import DEFAULT_SPECS
from evolvespi.runtime.utils import get_llm_client
from evolvespi import metrics as M

TEST_FACETS = Path(os.environ.get("PT_TEST_FACETS") or (_RETRSPLIT / "test_query_facets.jsonl"))
RETRSPLIT_DIR = _RETRSPLIT
SPECS_FILE = (_PROJ / "evolvespi"
              "retr_scene622/recall_weight_3p1/gate_path_specs.json")
RETR_METRICS = Path(
    os.environ["PT_RETR_METRICS"]
) if (os.environ.get("PT_RETR_METRICS") or "").strip() else (
    _PROJ / "evolvespi"
    "sandboxes/retr_evo/output/metrics.json"
)
DEFAULT_OUT = _RETRSPLIT / "paths_test_result.json"
WORKERS = int(os.environ.get("PT_WORKERS", "16"))
LIMIT = int(os.environ.get("PT_LIMIT", "0"))
A4_KS = [int(x) for x in os.environ.get("PT_A4_KS", "3,5,10,15").split(",") if x.strip()]
_MERGED_RUN_AS = "A3"

def build_test_records(path: Path | None = None) -> list[dict]:
    """  test case record test_query_facets.jsonl """
    p = path or Path(os.environ.get("PT_TEST_FACETS") or TEST_FACETS)
    recs = []
    for l in p.read_text("utf-8").splitlines():
        if not l.strip():
            continue
        r = json.loads(l)
        sid = r["sample_id"]
        d = {
            "sample_id": sid,
            "scene": r.get("scene", ""),
            "image_path": facet_image_path(r, sid),
            "objects": r.get("objects") or [],
            "clues": r.get("clues") or [],
            "scene_ent": r.get("scene_ent") or [],
            "actions": r.get("actions") or [],
            "labels": {str(k): str(v).lower() for k, v in (r.get("labels") or {}).items()},
            "question": r.get("question") or f" {r.get('scene','')}      ",
        }
        for a in d["actions"]:
            if "id" in a:
                a["id"] = str(a["id"])
        recs.append(d)
    if LIMIT:
        recs = recs[:LIMIT]
    return recs

def _load_retr_metrics() -> dict:
    p = Path(os.environ.get("PT_RETR_METRICS") or RETR_METRICS)
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text("utf-8"))
    except Exception:
        return {}

def merged_was_champion(metrics: dict | None = None) -> bool:
    """retr_evo   winner /   winner / gate_kept   merged """
    m = metrics if metrics is not None else _load_retr_metrics()
    if not m:
        return False
    if m.get("winner") == "merged" or m.get("gate_winner") == "merged":
        return True
    if "merged" in (m.get("gate_kept") or []):
        return True
    for h in m.get("history") or []:
        if h.get("winner") == "merged" or h.get("gate_winner") == "merged":
            return True
    return False

def load_evolved_specs(specs_path: Path | None = None) -> dict:
    """  A1/A2/A3/A4_out   live specs   metrics   merged   merged
    A3_out/A3_sum   PT_ENABLE_LEGACY_PATHS=1   """
    core = ("A1", "A2", "A3", "A4_out")
    legacy = ("A3_out", "A3_sum")
    enable_legacy = (os.environ.get("PT_ENABLE_LEGACY_PATHS") or "").strip().lower() in (
        "1", "true", "yes")
    want = core + (legacy if enable_legacy else ())
    specs = {pn: dict(DEFAULT_SPECS[pn]) for pn in want if pn in DEFAULT_SPECS}
    p = specs_path or Path(os.environ.get("PT_SPECS_FILE") or SPECS_FILE)
    ev = {}
    if p.exists():
        try:
            ev = json.loads(p.read_text("utf-8"))
            for pn in list(want) + ["merged"]:
                if ev.get(pn):
                    specs[pn] = ev[pn]
        except Exception as e:
            print(f"  [warn]   evolved specs     DEFAULT: {e}", flush=True)
    metrics = _load_retr_metrics()
    ges = metrics.get("gate_evolved_specs") or {}
    if (not specs.get("A4_out") or not specs["A4_out"].get("user_template")) and ges.get("A4_out"):
        specs["A4_out"] = ges["A4_out"]
        print("  [paths_test]   retr metrics   A4_out spec", flush=True)
    if "merged" not in specs and ges.get("merged"):
        specs["merged"] = ges["merged"]
        print("  [paths_test]   retr metrics   merged spec", flush=True)
    if merged_was_champion(metrics) and "merged" not in specs:
        print("  [warn] merged   spec  ", flush=True)
    elif merged_was_champion(metrics):
        print("  [paths_test] merged  /  →   test  ", flush=True)
    elif specs.get("merged"):
        print("  [paths_test] specs   merged →   test  ", flush=True)
    if not enable_legacy:
        print("  [paths_test]   A3_out/A3_sum   PT_ENABLE_LEGACY_PATHS=1   ", flush=True)
    return specs

def build_pools(recs, lib, gold_cfg):
    vlib = V3.prepare_v3_lib(lib, gold_cfg)
    pools = {}
    t0 = time.time()
    for i, rec in enumerate(recs):
        sid = rec["sample_id"]
        qf = E._q_facet(rec)
        q_texts = [a.get("text", "") for a in (rec.get("actions") or [])]
        qembs = GT._q_action_embs(rec)
        qp = GT.q_principle_emb(rec)
        cands = GT._gate_recall_full(sid, qf, q_texts, qembs, qp, vlib, gold_cfg)
        keys = [cnd["key"] for cnd in cands[:CAND_POOL]]
        texts = [_lib_text(lib, k) for k in keys]
        pools[sid] = (keys, texts, dict(zip(keys, texts)))
        if (i + 1) % 50 == 0:
            print(f"  [recall] {i+1}/{len(recs)} ({time.time()-t0:.0f}s)", flush=True)
    return pools

def _score_subset(detail: dict, sids: set) -> dict:
    out, n_amb, n_err = [], 0, 0
    for sid in sids:
        d = detail.get(sid) or {}
        if d.get("error"):
            n_err += 1
            continue
        if d.get("ambiguous"):
            n_amb += 1
            continue
        out.append({"judgments": d.get("judgments") or {}, "labels": d.get("labels") or {}})
    mf = M.compute_macro_f1(out) if out else {"macro_f1": 0.0, "proper_f1": 0.0, "improper_f1": 0.0}
    return {"macro_f1": mf.get("macro_f1", 0.0), "proper_f1": mf.get("proper_f1", 0.0),
            "improper_f1": mf.get("improper_f1", 0.0), "n": len(out),
            "n_ambiguous": n_amb, "n_err": n_err, "n_sids": len(sids)}

def _compact_mf(mf: dict) -> dict:
    return {k: v for k, v in mf.items() if k != "detail"}

def run_paths_test(*, train_lib: str | Path | None = None,
                   out_path: str | Path | None = None,
                   round_idx: int = 0,
                   specs_path: str | Path | None = None) -> dict:
    """  test     dict   nonempty
    LLM   A1/A2/A3   merged   specs   merged   merged A3  +merged spec
    """
    if train_lib:
        os.environ["RETR_TRAIN_LIB"] = str(train_lib)
        E.TRAIN_LIB = Path(train_lib)

    recs = build_test_records()
    print(f"[paths_test] test  : {len(recs)}   | workers={WORKERS} round={round_idx}", flush=True)
    specs = load_evolved_specs(Path(specs_path) if specs_path else None)
    only_raw = (os.environ.get("PT_ONLY_PATHS") or "").strip()
    only = {x.strip() for x in only_raw.split(",") if x.strip()} if only_raw else None
    llm_paths = ["A1", "A2", "A3"]
    if specs.get("A3_sum"):  #   PT_ENABLE_LEGACY_PATHS=1   specs
        llm_paths.append("A3_sum")
    if specs.get("merged"):
        llm_paths.append("merged")
    if only is not None:
        llm_paths = [p for p in llm_paths if p in only]
        print(f"  [paths_test] PT_ONLY_PATHS={sorted(only)} → llm_paths={llm_paths}", flush=True)
    for pn in llm_paths:
        sp = specs[pn]
        is_default = pn in DEFAULT_SPECS and sp == DEFAULT_SPECS[pn]
        print(f"  {pn}: top_k={sp.get('top_k','-')} temp={sp.get('temperature','-')} "
              f"{'(=DEFAULT)' if is_default else '(evolved)'}"
              f"{' [run_as=A3]' if pn == 'merged' else ''}", flush=True)
    if specs.get("A4_out"):
        sp = specs["A4_out"]
        ut = str(sp.get("user_template") or "")
        print(f"  A4_out: top_k={sp.get('top_k','-')} temp={sp.get('temperature','-')} "
              f"parse_mode={sp.get('parse_mode','-')} tpl_len={len(ut)}", flush=True)
    if specs.get("A3_out"):  # legacy
        sp = specs["A3_out"]
        ut = str(sp.get("user_template") or "")
        print(f"  A3_out: top_k={sp.get('top_k','-')} temp={sp.get('temperature','-')} "
              f"parse_mode={sp.get('parse_mode','-')} tpl_len={len(ut)}", flush=True)

    from evolvespi.runtime.utils import raise_if_billing_dead
    raise_if_billing_dead()
    c, m, b = get_llm_client()
    lib = E.build_lib(E.TRAIN_LIB)
    n_keys = len(lib.get("keys") or [])
    print(f"[paths_test] lib: {Path(E.TRAIN_LIB).name} ({n_keys} norms)", flush=True)
    if n_keys == 0:
        raise SystemExit(
            "paths_test abort: empty train lib —   300   "
            " GPT-5.6 outer_loop   empty_recall=300   "
        )
    _evolved_cfg = SHARED / "current_best_config.json"
    _fixed = (os.environ.get("OUTER_FIXED_RETR") or os.environ.get("OUTER_SKIP_RETR_EVO") or "").strip().lower() in (
        "1", "true", "yes")
    if _fixed:
        gold_cfg = V3.load_v3_config()
        print(f"[paths_test] gate cfg:   V3 OUTER_TRACK=gen   topk   DEFAULT_SPECS={os.environ.get('OUTER_FIXED_TOPK','10')} ", flush=True)
    elif _evolved_cfg.exists():
        try:
            gold_cfg = json.loads(_evolved_cfg.read_text("utf-8"))
            print(f"[paths_test] gate cfg: current_best_config.json (retr_evo  )", flush=True)
        except Exception:
            gold_cfg = V3.load_v3_config()
            print(f"[paths_test] gate cfg: retr_strategy_v3_gated.json (current_best_config  )", flush=True)
    else:
        gold_cfg = V3.load_v3_config()
        print(f"[paths_test] gate cfg: retr_strategy_v3_gated.json (  current_best_config)", flush=True)

    print("[paths_test]   recall  ...", flush=True)
    t0 = time.time()
    pools = build_pools(recs, lib, gold_cfg)
    nonempty = {s for s, p in pools.items() if p[0]}
    empty = {s for s, p in pools.items() if not p[0]}
    print(f"[paths_test]  : {len(pools)}q  ={len(nonempty)}  ={len(empty)} "
          f"({time.time()-t0:.0f}s)", flush=True)

    recs_map = {r["sample_id"]: r for r in recs}
    results = {}
    details = {}

    def _path_endpoints():
        """RETR_PATH_ENDPOINTS=A1:http://host:port/v1,A2:... → {A1: url, ...}   """
        raw = (os.environ.get("RETR_PATH_ENDPOINTS") or "").strip()
        out = {}
        for part in raw.split(","):
            part = part.strip()
            if ":" not in part:
                continue
            name, url = part.split(":", 1)
            name, url = name.strip(), url.strip()
            if name and url.startswith("http"):
                out[name] = url
        return out

    endpoints = _path_endpoints()
    path_workers = WORKERS
    parallel_paths = os.environ.get("PT_PARALLEL_PATHS", "1").strip() not in ("0", "false", "False")
    base_paths = [p for p in llm_paths if p != "merged"]
    extra_merged = "merged" in llm_paths

    def _run_one_llm_path(pn: str):
        from evolvespi.runtime.utils import set_pinned_vllm_url
        run_as = _MERGED_RUN_AS if pn == "merged" else pn
        pin = endpoints.get(pn) or (endpoints.get("A3") if pn == "merged" else None)
        if pin:
            set_pinned_vllm_url(pin)
            print(f"[paths_test]   {pn} (pin={pin}, workers={path_workers}) ...", flush=True)
        else:
            set_pinned_vllm_url(None)
            print(f"[paths_test]   {pn} (round-robin, workers={path_workers}) ...", flush=True)
        t1 = time.time()
        try:
            per_q = _run_path(run_as, specs[pn], pools, recs_map, c, m, b, workers=path_workers)
            print(f"[paths_test] {pn}   ({time.time()-t1:.0f}s) -> voted judge", flush=True)
            t2 = time.time()
            mf = eval_macro_f1(recs_map, per_q, c, m, b, WORKERS, voted=True, allow_empty=True)
            print(f"  {pn}: macro_f1={mf['macro_f1']:.4f} n={mf.get('n')} amb={mf.get('n_ambiguous')} "
                  f"({time.time()-t2:.0f}s)", flush=True)
            return pn, mf
        finally:
            set_pinned_vllm_url(None)

    run_a4_direct = only is None or "A4_direct" in only
    run_a4_out = (only is None or "A4_out" in only) and bool(specs.get("A4_out"))
    run_a3_out = (only is None or "A3_out" in only) and bool(specs.get("A3_out"))
    run_bm = only is None or "BM" in only

    from evolvespi.runtime.utils import set_pinned_vllm_url

    def _store_llm(pn: str, mf: dict) -> None:
        results[pn] = _compact_mf(mf)
        details[pn] = mf.get("detail") or {}
        results[pn]["nonempty"] = _score_subset(details[pn], nonempty)

    def _apply_a4_out(mf4, k4, sp4):
        results["A4_out"] = _compact_mf(mf4)
        results["A4_out"]["top_k"] = k4
        results["A4_out"]["parse_mode"] = sp4.get("parse_mode")
        details["A4_out"] = mf4.get("detail") or {}
        results["A4_out"]["nonempty"] = _score_subset(details["A4_out"], nonempty)

    def _store_bm(mf_bm: dict) -> None:
        results["BM"] = _compact_mf(mf_bm)
        details["BM"] = mf_bm.get("detail") or {}
        results["BM"]["nonempty"] = _score_subset(details["BM"], nonempty)

    def _run_a4_out_job():
        sp4 = specs["A4_out"]
        k4 = int(sp4.get("top_k") or INJECT_K)
        pin = endpoints.get("A4_out")
        if pin:
            set_pinned_vllm_url(pin)
            print(f"[paths_test]   A4_out (pin={pin}, k={k4}, parse_mode={sp4.get('parse_mode')})...",
                  flush=True)
        else:
            set_pinned_vllm_url(None)
            print(f"[paths_test]   A4_out (k={k4}, parse_mode={sp4.get('parse_mode')})...", flush=True)
        try:
            pq4 = {sid: [pools[sid][2].get(k, "") for k in pools[sid][0][:k4]] for sid in pools}
            mf4 = eval_macro_f1(recs_map, pq4, c, m, b, WORKERS, voted=True, allow_empty=True,
                                judge_spec=sp4)
        finally:
            set_pinned_vllm_url(None)
        print(f"  A4_out: macro_f1={mf4['macro_f1']:.4f} n={mf4.get('n')} "
              f"amb={mf4.get('n_ambiguous')}", flush=True)
        return k4, sp4, mf4

    def _run_bm_job():
        pin = endpoints.get("BM")
        if pin:
            set_pinned_vllm_url(pin)
            print(f"[paths_test]   BM   voted (pin={pin})...", flush=True)
        else:
            set_pinned_vllm_url(None)
            print("[paths_test]   BM   voted...", flush=True)
        try:
            mf_bm = eval_macro_f1(recs_map, {sid: [] for sid in recs_map}, c, m, b, WORKERS,
                                  voted=True, allow_empty=True)
        finally:
            set_pinned_vllm_url(None)
        print(f"  BM: macro_f1={mf_bm['macro_f1']:.4f} n={mf_bm.get('n')} amb={mf_bm.get('n_ambiguous')}",
              flush=True)
        return mf_bm

    def _wave_job(tag: str):
        if tag == "A4_out":
            return ("A4_out", _run_a4_out_job())
        if tag == "BM":
            return ("BM", _run_bm_job())
        return ("llm", _run_one_llm_path(tag))

    tags = list(base_paths)
    if parallel_paths and run_a4_out and endpoints.get("A4_out"):
        tags.append("A4_out")
    if parallel_paths and run_bm and endpoints.get("BM"):
        tags.append("BM")

    if parallel_paths and len(tags) > 1:
        pins = {t: endpoints[t] for t in tags if t in endpoints}
        print(f"[paths_test]   {tags} pins={pins}", flush=True)
        with ThreadPoolExecutor(max_workers=len(tags)) as ex:
            futs = [ex.submit(_wave_job, t) for t in tags]
            for fut in as_completed(futs):
                kind, payload = fut.result()
                if kind == "llm":
                    pn, mf = payload
                    _store_llm(pn, mf)
                elif kind == "A4_out":
                    k4, sp4, mf4 = payload
                    _apply_a4_out(mf4, k4, sp4)
                else:
                    _store_bm(payload)
    else:
        for pn in base_paths:
            pn, mf = _run_one_llm_path(pn)
            _store_llm(pn, mf)

    if extra_merged:
        pn, mf = _run_one_llm_path("merged")
        _store_llm(pn, mf)

    if run_a4_direct:
        pin = endpoints.get("A4_direct") or endpoints.get("A4_out")
        if pin:
            set_pinned_vllm_url(pin)
            print(f"[paths_test]   A4_direct (pin={pin},   k={A4_KS})...", flush=True)
        else:
            set_pinned_vllm_url(None)
            print(f"[paths_test]   A4_direct (  k={A4_KS})...", flush=True)
        try:
            best_a4_f1 = -1.0
            best_a4_k = INJECT_K
            best_a4_pq = {}
            skip_scan = (os.environ.get("PT_A4_SKIP_SCAN") or "").strip() in ("1", "true", "True")
            if skip_scan:
                best_a4_k = int(A4_KS[0])
                best_a4_pq = {sid: [pools[sid][2].get(k, "") for k in pools[sid][0][:best_a4_k]]
                              for sid in pools}
                print(f"[paths_test] A4_direct   k={best_a4_k}     voted",
                      flush=True)
            else:
                for _k in A4_KS:
                    _pq = {sid: [pools[sid][2].get(k, "") for k in pools[sid][0][:_k]] for sid in pools}
                    _mf = eval_macro_f1(recs_map, _pq, c, m, b, WORKERS, voted=False, allow_empty=True)
                    print(f"  A4 k={_k}: single_f1={_mf['macro_f1']:.4f}", flush=True)
                    if _mf["macro_f1"] > best_a4_f1:
                        best_a4_f1 = _mf["macro_f1"]
                        best_a4_k = _k
                        best_a4_pq = _pq
                print(f"[paths_test] A4   k={best_a4_k} -> voted  ", flush=True)
            mf_a4 = eval_macro_f1(recs_map, best_a4_pq, c, m, b, WORKERS, voted=True, allow_empty=True)
        finally:
            set_pinned_vllm_url(None)
        print(f"  A4_direct(k={best_a4_k}): macro_f1={mf_a4['macro_f1']:.4f} n={mf_a4.get('n')} "
              f"amb={mf_a4.get('n_ambiguous')}", flush=True)
        results["A4_direct"] = _compact_mf(mf_a4)
        results["A4_direct"]["best_k"] = best_a4_k
        details["A4_direct"] = mf_a4.get("detail") or {}
        results["A4_direct"]["nonempty"] = _score_subset(details["A4_direct"], nonempty)

    if run_a4_out and "A4_out" not in results:
        k4, sp4, mf4 = _run_a4_out_job()
        _apply_a4_out(mf4, k4, sp4)
    if run_bm and "BM" not in results:
        _store_bm(_run_bm_job())
    elif "BM" not in results:
        results["BM"] = {"macro_f1": 0.0, "nonempty": {"macro_f1": 0.0}}
        details["BM"] = {}

    if run_a3_out:
        sp3o = specs["A3_out"]
        print(f"[paths_test]   A3_out (parse_mode={sp3o.get('parse_mode')})...", flush=True)
        pin = endpoints.get("A3_out") or endpoints.get("A3")
        if pin:
            set_pinned_vllm_url(pin)
        try:
            pq3o = _run_path("A3_out", sp3o, pools, recs_map, c, m, b, workers=WORKERS)
            mf3o = eval_macro_f1(recs_map, pq3o, c, m, b, WORKERS, voted=True, allow_empty=True,
                                 judge_spec=a3_out_judge_spec(sp3o))
        finally:
            set_pinned_vllm_url(None)
        print(f"  A3_out: macro_f1={mf3o['macro_f1']:.4f} n={mf3o.get('n')} "
              f"amb={mf3o.get('n_ambiguous')}", flush=True)
        results["A3_out"] = _compact_mf(mf3o)
        results["A3_out"]["parse_mode"] = sp3o.get("parse_mode")
        details["A3_out"] = mf3o.get("detail") or {}
        results["A3_out"]["nonempty"] = _score_subset(details["A3_out"], nonempty)

    bm_f1 = results["BM"]["macro_f1"]
    bm_ne = (results["BM"].get("nonempty") or {}).get("macro_f1") or 0.0
    rank_order = (list(llm_paths)
                  + (["A3_out"] if "A3_out" in results else [])
                  + (["A4_out"] if "A4_out" in results else [])
                  + (["A4_direct"] if "A4_direct" in results else [])
                  + (["BM"] if "BM" in results else []))
    print("\n=====   test   (voted,  ) =====", flush=True)
    print(f"{' ':<14} {'macro_f1':>9} {'n':>5} {'amb':>5} {'ΔvsBM':>8} | "
          f"{' f1':>9} {'ΔvsBM_ne':>9}", flush=True)
    ranking = []
    for nm in rank_order:
        r = results[nm]
        d = r["macro_f1"] - bm_f1
        ne = r.get("nonempty", {})
        dne = (ne.get("macro_f1", 0) or 0) - bm_ne
        print(f"{nm:<14} {r['macro_f1']:>9.4f} {r.get('n','?'):>5} {r.get('n_ambiguous','?'):>5} "
              f"{d:>+8.4f} | {ne.get('macro_f1',0):>9.4f} {dne:>+9.4f}", flush=True)
        ranking.append({"path": nm, "macro_f1": r["macro_f1"], "delta_vs_bm": round(d, 4),
                        "nonempty_f1": ne.get("macro_f1"), "nonempty_delta_vs_bm": round(dne, 4)})

    best_full = max(ranking, key=lambda x: x["macro_f1"])
    best_ne = max(ranking, key=lambda x: (x["nonempty_f1"] if x["nonempty_f1"] is not None else -1))

    out = {
        "round": round_idx,
        "results": results,
        "ranking": ranking,
        "paths_run": rank_order,
        "included_merged": "merged" in llm_paths,
        "bm_f1": bm_f1,
        "best_path_full": best_full["path"],
        "best_f1_full": best_full["macro_f1"],
        "best_path_nonempty": best_ne["path"],
        "best_f1_nonempty": best_ne["nonempty_f1"],
        "n_test": len(recs),
        "n_empty_recall": len(empty),
        "n_nonempty_recall": len(nonempty),
        "specs": {k: specs[k] for k in list(llm_paths) + (["A3_out"] if specs.get("A3_out") else []) + (["A4_out"] if specs.get("A4_out") else [])
                  if k in specs},
        "a4_ks": A4_KS,
        "train_lib": str(E.TRAIN_LIB),
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_p = Path(out_path or os.environ.get("PT_OUT_PATH") or DEFAULT_OUT)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, ensure_ascii=False, indent=2), "utf-8")
    det_p = out_p.with_name(out_p.stem + "_detail.json")
    if (os.environ.get("PT_DETAIL_ALL") or "").strip().lower() in ("1", "true", "yes"):
        det_compact = {pn: dict(details.get(pn) or {}) for pn in details}
        det_payload = {
            "nonempty_sids": sorted(nonempty),
            "empty_n": len(empty),
            "detail_all": det_compact,
            "detail_nonempty": {
                pn: {sid: recs for sid, recs in (details.get(pn) or {}).items() if sid in nonempty}
                for pn in details
            },
        }
        print(f"[paths_test] PT_DETAIL_ALL=1   detail sids="
              f"{max((len(v) for v in det_compact.values()), default=0)}", flush=True)
    else:
        det_compact = {pn: {sid: details[pn][sid] for sid in nonempty if sid in details.get(pn, {})}
                       for pn in details}
        det_payload = {"nonempty_sids": sorted(nonempty), "empty_n": len(empty),
                       "detail_nonempty": det_compact}
    det_p.write_text(json.dumps(det_payload, ensure_ascii=False), "utf-8")
    print(f"\n[paths_test]   {out_p}", flush=True)
    print(f"[paths_test] detail( )   {det_p}", flush=True)
    print(f"[paths_test] test ( )={best_full['path']} f1={best_full['macro_f1']:.4f} | "
          f"test ( )={best_ne['path']} f1={best_ne['nonempty_f1']}", flush=True)
    try:
        from evolvespi.sid_vs_bm import (
            build_sid_vs_bm, write_sid_vs_bm,
        )
        qsnip = {r["sample_id"]: (r.get("question") or "")[:120] for r in recs}
        lift = build_sid_vs_bm(
            det_compact, round_idx=round_idx,
            nonempty_sids=sorted(nonempty), question_snip=qsnip,
        )
        _sync_sid = (os.environ.get("PT_SYNC_SID_VS_BM") or "1").strip().lower() not in (
            "0", "false", "no")
        w = write_sid_vs_bm(lift, out_dir=out_p.parent, sync_shared=_sync_sid)
        out["sid_vs_bm"] = {
            pn: {k: bp.get(k) for k in
                 ("n_rescued", "n_hurt", "n_both_fail", "n_both_ok", "n_scored")}
            for pn, bp in (lift.get("by_path") or {}).items()
        }
        print(f"[paths_test] sid_vs_bm → {w.get('shared_json')}", flush=True)
        for pn, bp in (lift.get("by_path") or {}).items():
            print(f"  {pn}: rescued={bp.get('n_rescued')} hurt={bp.get('n_hurt')} "
                  f"both_fail={bp.get('n_both_fail')} both_ok={bp.get('n_both_ok')}",
                  flush=True)
    except Exception as e:
        print(f"[paths_test] sid_vs_bm  : {e}", flush=True)
    return out

def main():
    run_paths_test(round_idx=int(os.environ.get("PT_ROUND", "0") or "0"))

if __name__ == "__main__":
    main()
