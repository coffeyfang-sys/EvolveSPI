from __future__ import annotations
import json, copy, time, os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from evolvespi.runtime.utils import set_pinned_vllm_url
from evolvespi import RETR_SCENE622
from evolvespi.retriever.retr_evolve import (
    DEFAULT_SPECS, PARAM_RANGES, _llm_call, _agent_llm_call, _parse_json_loose, _log,
    _guidance_hint)
from evolvespi.retriever.tracks import (
    _run_path, eval_macro_f1, CAND_POOL, INJECT_K, CLOSE_EPS, a3_out_judge_spec)

import threading as _th
_diag_lock = _th.Lock()      # mutate_diag.jsonl
_path_log_lock = _th.Lock()  #   _log   print

def _path_endpoints():
    """  RETR_PATH_ENDPOINTS=A1:url,A2:url,A3:url → {pn: url}   dict   round-robin   """
    raw = os.environ.get("RETR_PATH_ENDPOINTS", "").strip()
    out = {}
    if not raw:
        return out
    for part in raw.split(","):
        part = part.strip()
        if not part or ":" not in part:
            continue
        pn, url = part.split(":", 1)
        out[pn.strip()] = url.strip()
    return out

PATH_WORKERS = int(os.environ.get("RETR_PATH_WORKERS", "6"))

OUT_DIR = RETR_SCENE622 / "recall_weight_3p1"; OUT_DIR.mkdir(parents=True, exist_ok=True)
ADOPT_MARGIN = 0.005   # variant must beat current by this much to be adopted
N_VARIANTS = 3         # K mutated variants per path per iteration
MUT_TEMPS = [0.4, 0.6, 0.9]
MAX_PATH_ITERS = 8     #
PATH_PATIENCE = 3      #   PATH_PATIENCE   →
PATH_PARAMS = {"A1": ("sys", "top_k", "temperature"),
               "A2": ("sys", "temperature"),
               "A3": ("sys", "top_k", "temperature"),
               "A4_out": ("sys", "user_template", "top_k", "temperature", "parse_mode"),
               "A3_out": ("sys", "top_k", "temperature", "user_template", "parse_mode", "judge_sys"),
               "A3_sum": ("sys", "top_k", "temperature", "sum_sys", "sum_temperature")}
EVOLVABLE_PATHS = ("A1", "A2", "A3", "A4_out")
LEGACY_PATHS = ("A3_out", "A3_sum")
_ALL_KNOWN_PATHS = EVOLVABLE_PATHS + LEGACY_PATHS

def active_evolvable_paths() -> tuple[str, ...]:
    """  A1/A2/A3/A4_out

    RETR_EVO_PATHS=A1,A4_out →     legacy A3_out/A3_sum
    RETR_EVO_ENABLE_LEGACY=1 →   A3_out/A3_sum
    """
    raw = (os.environ.get("RETR_EVO_PATHS") or "").strip()
    enable_legacy = (os.environ.get("RETR_EVO_ENABLE_LEGACY") or "").strip().lower() in (
        "1", "true", "yes")
    base = EVOLVABLE_PATHS + (LEGACY_PATHS if enable_legacy else ())
    if not raw:
        return base
    want = []
    for part in raw.split(","):
        pn = part.strip()
        if pn in _ALL_KNOWN_PATHS and pn not in want:
            want.append(pn)
    if not want:
        _log(f"  [path-evolve] RETR_EVO_PATHS={raw!r}     {list(base)}")
        return base
    return tuple(want)

_MERGE_SYS = ("    A1( )/A2( )/A3( + )   system prompt "
             "  prompt   norm     top-k     "
             "  JSON: {\"sys\": \"  system prompt\", \"reason\": \"...\"} ")

def _merge_paths(specs):
    """  A1/A2/A3   sys prompt   prompt   trace2skill
      {sys, top_k, temperature}   A3     None """
    parts = {pn: (specs[pn].get("sys") or "") for pn in ("A1", "A2", "A3")}
    usr = (f"A1( ) prompt:\n{parts['A1']}\n\nA2( ) prompt:\n{parts['A2']}\n\n"
           f"A3( + ) prompt:\n{parts['A3']}\n\n  prompt   top-k   JSON ")
    out = _agent_llm_call([{"role": "system", "content": _MERGE_SYS}, {"role": "user", "content": usr}],
                          temperature=0.3, max_tokens=1536)
    obj = _parse_json_loose(out)
    if not isinstance(obj, dict) or not (obj.get("sys") and isinstance(obj["sys"], str) and len(obj["sys"]) >= 8):
        return None
    return {"sys": obj["sys"], "top_k": int(specs["A3"].get("top_k") or INJECT_K),
            "temperature": float(specs["A3"].get("temperature") if specs["A3"].get("temperature") is not None else 0.2)}

def _spec_path(track):
    return OUT_DIR / f"{track}_path_specs.json"

def _errors_path(track):
    return OUT_DIR / f"{track}_path_errors.json"

SPECS_ARCHIVE = OUT_DIR / "specs_archive"; SPECS_ARCHIVE.mkdir(parents=True, exist_ok=True)

def _ts():
    return time.strftime("%Y%m%d_%H%M%S")

def archive_specs(track, tag="pre"):
    """    specs/errors   specs_archive/<ts>_<track>_<tag>_*
        live   DEFAULT_SPECS   """
    ts = _ts()
    moved = []
    for src, name in ((_spec_path(track), "specs"), (_errors_path(track), "errors")):
        if src.exists():
            dst = SPECS_ARCHIVE / f"{ts}_{track}_{tag}_{name}.json"
            try:
                src.replace(dst); moved.append(dst.name)
            except Exception as e:
                _log(f"  [archive] {src.name} → {dst.name} fail: {e}")
    if moved:
        _log(f"  [archive] {track}  ({tag}): {moved}")

def snapshot_specs(track, specs, errors=None, tag="final"):
    """    specs/errors   specs_archive/<ts>_<track>_<tag>_*
            """
    ts = _ts()
    out = []
    try:
        dst = SPECS_ARCHIVE / f"{ts}_{track}_{tag}_specs.json"
        dst.write_text(json.dumps(specs, ensure_ascii=False, indent=2), "utf-8"); out.append(dst.name)
    except Exception as e:
        _log(f"  [snapshot] {track} specs fail: {e}")
    if errors is not None:
        try:
            dst = SPECS_ARCHIVE / f"{ts}_{track}_{tag}_errors.json"
            dst.write_text(json.dumps(errors, ensure_ascii=False, indent=2), "utf-8"); out.append(dst.name)
        except Exception as e:
            _log(f"  [snapshot] {track} errors fail: {e}")
    if out:
        _log(f"  [snapshot] {track}  ({tag}): {out}")

def load_specs(track):
    """  track specs   DEFAULT_SPECS

      DEFAULT → RETR_EVO_SEED_SPECS → live `{track}_path_specs.json`
    """
    specs = copy.deepcopy(DEFAULT_SPECS)
    seed = os.environ.get("RETR_EVO_SEED_SPECS")
    paths = []
    if seed:
        paths.append(Path(seed))
    paths.append(_spec_path(track))
    for p in paths:
        if not p.exists():
            continue
        try:
            loaded = json.loads(p.read_text("utf-8"))
            if isinstance(loaded, dict):
                for k, v in loaded.items():
                    if isinstance(v, dict):
                        specs[k] = v
        except Exception:
            pass
    return specs

def save_specs(track, specs):
    _spec_path(track).write_text(json.dumps(specs, ensure_ascii=False, indent=2), "utf-8")

def _clamp_param(name, v):
    lo, hi = PARAM_RANGES[name]
    if name == "top_k":
        return int(max(lo, min(hi, round(float(v)))))
    return round(float(max(lo, min(hi, v))), 3)

def _normalize_spec(path_name, obj):
    """Build a clean spec dict from an LLM-proposed object."""
    spec = {}
    for k in PATH_PARAMS[path_name]:
        if k in ("sys", "judge_sys", "sum_sys"):
            s = obj.get(k)
            if k == "judge_sys":
                if s is None or s == "":
                    spec["judge_sys"] = None
                elif isinstance(s, str) and len(s) >= 8:
                    spec["judge_sys"] = s
            else:
                spec[k] = s if (s and isinstance(s, str) and len(s) >= 8) else None
        elif k == "user_template":
            s = obj.get("user_template")
            if (isinstance(s, str) and len(s) >= 40
                    and "{question}" in s and "{actions_block}" in s and "{norms_block}" in s):
                spec["user_template"] = s
        elif k == "parse_mode":
            pm = str(obj.get("parse_mode") or "").strip().lower()
            if pm in ("judgments", "default", "proper"):
                spec["parse_mode"] = "judgments"
            elif pm in ("benchmark_v1", "bench_v1", " "):
                spec["parse_mode"] = "benchmark_v1"
        elif k in obj and k in PARAM_RANGES:
            spec[k] = _clamp_param(k, obj[k])
    base = DEFAULT_SPECS[path_name]
    for k in PATH_PARAMS[path_name]:
        spec.setdefault(k, base[k])
    return spec

def _wrong_actions(judgments, labels):
    """  [{action, label, pred}] """
    out = []
    jd = judgments or {}; lb = labels or {}
    for aid, gt in lb.items():
        g = str(gt).lower()
        if g not in ("proper", "improper"):
            continue
        p = str(jd.get(str(aid), jd.get(aid, ""))).lower()
        if p not in ("proper", "improper"):
            p = "none"
        if p != g:
            out.append({"action": str(aid), "label": g, "pred": p})
    return out

def load_errors(track):
    p = _errors_path(track)
    if p.exists():
        try:
            return json.loads(p.read_text("utf-8"))
        except Exception:
            pass
    return {}

def save_errors(track, errors):
    _errors_path(track).write_text(json.dumps(errors, ensure_ascii=False, indent=2), "utf-8")

def _extract_errors(path_name, per_q, detail, pools, recs, n=20):
    """  per_q( norm ) + detail( / / )
     : {sid, ctx, cand_head, picked_head, wrong_actions, reason}

      paths_test   BM   hurt/both_fail   BM
              sid_vs_bm   detail
    """
    from evolvespi.retriever.retr_evolve import _qctx

    def _pack(sid, *, tag="", extra=None):
        d = detail.get(sid) or {}
        wa = _wrong_actions(d.get("judgments"), d.get("labels"))
        ks, texts, k2t = pools.get(sid, ([], [], {}))
        picked = per_q.get(sid, [])
        row = {
            "sid": sid,
            "ctx": _qctx(sid, recs)[:320],
            "cand_head": " | ".join(texts[:3])[:200],
            "picked_head": " | ".join(picked[:3])[:200],
            "wrong_actions": wa,
            "reason": (d.get("raw") or "")[:400],
        }
        if tag:
            row["vs_bm_tag"] = tag
        if extra:
            row.update(extra)
        return row

    errs = []
    used = set()
    try:
        from evolvespi.sid_vs_bm import (
            prefer_vs_bm_errors,
        )
        for e in prefer_vs_bm_errors(path_name, n=n):
            sid = e["sid"]
            if sid in used:
                continue
            if sid in detail or sid in per_q or sid in pools:
                row = _pack(sid, tag=e.get("tag", ""),
                            extra={"bm_acc": e.get("bm_acc"), "path_acc_prev": e.get("path_acc")})
            else:
                row = {
                    "sid": sid,
                    "ctx": (e.get("q") or "")[:320],
                    "cand_head": "",
                    "picked_head": "",
                    "wrong_actions": [],
                    "reason": f"vs_bm:{e.get('tag')} bm_acc={e.get('bm_acc')} path_acc={e.get('path_acc')}",
                    "vs_bm_tag": e.get("tag"),
                    "bm_acc": e.get("bm_acc"),
                    "path_acc_prev": e.get("path_acc"),
                }
            errs.append(row)
            used.add(sid)
            if len(errs) >= n:
                return errs
    except Exception:
        pass

    for sid, d in detail.items():
        if sid in used:
            continue
        wa = _wrong_actions(d.get("judgments"), d.get("labels"))
        if not wa:
            continue
        errs.append(_pack(sid))
        used.add(sid)
        if len(errs) >= n:
            break
    return errs

def _samples_from_baseline(path_name, per_q, pools, recs, n=4):
    """  baseline   per_q   (ctx, cand_head, picked_head)     LLM   """
    from evolvespi.retriever.retr_evolve import _qctx
    out = []
    for sid in list(per_q.keys())[:n]:
        ks, texts, k2t = pools.get(sid, ([], [], {}))
        out.append({"ctx": _qctx(sid, recs)[:160],
                    "cand_head": " | ".join(texts[:3])[:200],
                    "picked_head": " | ".join(per_q.get(sid, []))[:200]})
    return out

_PATH_DIAG_SYS = ("    4   A1(rerank top-k) "
                  "A2(rewrite norm) A3(rerank+rewrite) A4_direct(direct inject top-k) "
                  "    baseline     4   "
                  "    need=false     "
                  "  need=true       "
                  "  JSON: {\"need\": true/false, \"diagnosis\": \" \", "
                  "\"suggestion\": \" \"}.")

def _diagnose_paths_coverage(cur_f1, base_errs_by_path, pools, recs, temperature=0.3):
    """4     baseline     4
        prompt   """
    parts = []
    for pn, errs in base_errs_by_path.items():
        if not errs:
            parts.append(f"{pn}:   f1={cur_f1.get(pn, 0):.3f} ")
            continue
        heads = [{"ctx": e.get("ctx", "")[:120], "wrong": e.get("wrong_actions", []),
                  "reason": (e.get("reason") or "")[:120]} for e in errs[:3]]
        parts.append(f"{pn} (f1={cur_f1.get(pn, 0):.3f}): {json.dumps(heads, ensure_ascii=False)}")
    usr = (f"  baseline   \n" + "\n".join(parts) +
           f"\n\n  4  (A1/A2/A3/A4_direct)  "
           f"      JSON only {_guidance_hint()}")
    try:
        out = _agent_llm_call([{"role": "system", "content": _PATH_DIAG_SYS},
                               {"role": "user", "content": usr}],
                              temperature=temperature, max_tokens=768)
        obj = _parse_json_loose(out)
        if isinstance(obj, dict):
            need = obj.get("need", False)
            diag = obj.get("diagnosis", "")
            sug = obj.get("suggestion", "")
            hint = f"##   4  \n : {diag}\n : {sug}"
            _log(f"  [path-diag] need={need} diag={diag[:80]} sug={sug[:80]}")
            return hint if need else ""
    except Exception as e:
        _log(f"  [path-diag]  : {e}")
    return ""

_MUT_SYS = ("You evolve a retrieval LLM-step prompt. Given the path role, the current "
            "system prompt, its hyperparams, a few recent (question, candidate, picked) "
            "examples, and the LAST ROUND'S ERRORS (questions the path got wrong, the norms "
            "it picked, which actions were misjudged [gold label vs prediction], and the "
            "judge's reason), propose ONE improved system prompt + adjusted hyperparams to "
            "fix those errors and raise relevance. Keep the JSON-only output contract. "
            "Output ONLY JSON: {\"sys\": \"...\", \"top_k\": N, \"temperature\": x, \"reason\": \"...\"}. "
            "Omit fields not applicable to the path.")

_MUT_SYS_A3_OUT = (
    "You evolve path A3_out: (1) A3 select/rewrite system prompt (sys, top_k, temperature); "
    "(2) FINAL judge user_template that MUST keep placeholders "
    "{question}, {actions_block}, {norms_block}; optional judge_sys; parse_mode "
    "benchmark_v1 or judgments. "
    "Output ONLY JSON with any of: sys, top_k, temperature, user_template, parse_mode, "
    "judge_sys, reason."
)

_MUT_SYS_A3_SUM = (
    "You evolve path A3_sum: A3 select/rewrite (sys, top_k, temperature) plus a summarizer "
    "prompt (sum_sys) that deepens each selected norm into mechanism/boundary (1-2 sentences). "
    "Keep JSON-only contracts for both steps. "
    "Output ONLY JSON: {\"sys\": \"...\", \"top_k\": N, \"temperature\": x, "
    "\"sum_sys\": \"...\", \"sum_temperature\": y, \"reason\": \"...\"}."
)

_MUT_SYS_A4_OUT = (
    "You evolve the FINAL judge/output prompt for path A4_out. "
    "A4_out injects top-k recalled norm texts directly (no rerank/rewrite LLM step); "
    "only the last-step judge prompt is evolvable. "
    "You MUST keep placeholders {question}, {actions_block}, {norms_block} in user_template. "
    "You may rewrite the prompt from BM  /  (parse_mode=benchmark_v1) to "
    "proper/improper judgments style (parse_mode=judgments), or any clearer variant. "
    "Also tune top_k (how many norms to inject) and temperature. Optional sys (or null). "
    "Output ONLY JSON: {\"user_template\": \"...\", \"sys\": null, \"top_k\": N, "
    "\"temperature\": x, \"parse_mode\": \"benchmark_v1\"|\"judgments\", \"reason\": \"...\"}."
)

def _path_role(path_name):
    return {"A1": "rerank (pick top-k most relevant norms, output JSON {keys,reason})",
            "A2": "rewrite (rewrite each norm more on-topic + more transferable, output JSON {rewrites})",
            "A3": "rerank+rewrite (rewrite then pick top-k, output JSON {items,reason})",
            "A4_out": ("direct top-k inject + evolvable FINAL judge prompt "
                       "(user_template with {question}/{actions_block}/{norms_block})"),
            "A3_out": ("A3 select/rewrite + evolvable FINAL judge prompt "
                       "(sys=select; user_template/parse_mode/judge_sys=judge)"),
            "A3_sum": ("A3 select/rewrite then summarize deep meaning of each norm "
                       "(sum_sys), inject summaries; fixed BM judge)")
            }[path_name]

def _diag_mutate(path_name, temp, cur, usr, out, obj, norm, decision, dt):
    """  _mutate  / / / /    None/==cur """
    import time as _t
    try:
        p = OUT_DIR / "mutate_diag.jsonl"
        rec = {"ts": _t.strftime("%Y-%m-%dT%H:%M:%S"), "path": path_name, "temp": temp,
               "elapsed_s": round(dt, 2),
               "cur_spec": cur,
               "usr_prompt": usr[:2000],
               "raw_out": (out or "")[:2000],
               "raw_out_len": len(out or ""),
               "parsed_obj": obj,
               "normalized": norm,
               "decision": decision}
        with _diag_lock:
            with open(p, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception:
        pass

def _mutate(path_name, cur_spec, samples, errors, temperature, diag_hint=""):
    """samples: [{ctx, cand_head, picked_head}...]. errors:  + baseline
    [{ctx, picked_head, wrong_actions, reason}...]. diag_hint: 4
      spec dict   None """
    role = _path_role(path_name)
    cur = {k: cur_spec.get(k) for k in PATH_PARAMS[path_name]}
    cur_for_prompt = dict(cur)
    ut = cur_for_prompt.get("user_template")
    if isinstance(ut, str) and len(ut) > 1200:
        cur_for_prompt["user_template"] = ut[:600] + "\n...\n" + ut[-400:]
    def _sl(v, n):
        return v[:n] if isinstance(v, str) else ("" if v is None else str(v))
    samp = json.dumps([{k: _sl(v, 160) for k, v in s.items()} for s in samples[:4]],
                      ensure_ascii=False)
    err_str = json.dumps([{k: _sl(v, 200) for k, v in e.items()} for e in errors[:6]],
                         ensure_ascii=False)
    if path_name == "A4_out":
        from evolvespi.runtime.prompts import A4_OUT_NEW_VERSION_USER_TEMPLATE
        mut_sys = _MUT_SYS_A4_OUT
        max_tok = 4096
        usr = (f"Path: {path_name} ({role})\nCurrent spec: {json.dumps(cur_for_prompt, ensure_ascii=False)}\n"
               f"Param ranges: {json.dumps({k: PARAM_RANGES[k] for k in PARAM_RANGES}, ensure_ascii=False)}\n"
               f"Reference NEW-VERSION template (proper/improper, optional jump target):\n"
               f"{A4_OUT_NEW_VERSION_USER_TEMPLATE[:900]}\n"
               f"Recent runs (ctx/cand/picked snippets): {samp}\n"
               f"Last-round ERRORS (ctx / picked norms / wrong actions [label vs pred] / judgment reason): {err_str}\n"
               f"Rewrite user_template (keep placeholders) and/or tune top_k/temperature/parse_mode "
               f"to fix those judge errors. Output JSON only."
               f"{_guidance_hint()}")
    elif path_name == "A3_out":
        from evolvespi.runtime.prompts import A4_OUT_NEW_VERSION_USER_TEMPLATE
        mut_sys = _MUT_SYS_A3_OUT
        max_tok = 4096
        usr = (f"Path: {path_name} ({role})\nCurrent spec: {json.dumps(cur_for_prompt, ensure_ascii=False)}\n"
               f"Param ranges: {json.dumps({k: PARAM_RANGES[k] for k in PARAM_RANGES}, ensure_ascii=False)}\n"
               f"Reference NEW-VERSION judge template:\n{A4_OUT_NEW_VERSION_USER_TEMPLATE[:900]}\n"
               f"Recent runs: {samp}\nLast-round ERRORS: {err_str}\n"
               f"Improve select sys and/or judge user_template (keep placeholders). Output JSON only."
               f"{_guidance_hint()}")
    elif path_name == "A3_sum":
        mut_sys = _MUT_SYS_A3_SUM
        max_tok = 2048
        usr = (f"Path: {path_name} ({role})\nCurrent spec: {json.dumps(cur_for_prompt, ensure_ascii=False)}\n"
               f"Param ranges: {json.dumps({k: PARAM_RANGES[k] for k in PARAM_RANGES}, ensure_ascii=False)}\n"
               f"Recent runs: {samp}\nLast-round ERRORS: {err_str}\n"
               f"Improve A3 select and/or sum_sys to deepen useful mechanisms. Output JSON only."
               f"{_guidance_hint()}")
    else:
        mut_sys = _MUT_SYS
        max_tok = 1536
        usr = (f"Path: {path_name} ({role})\nCurrent spec: {json.dumps(cur_for_prompt, ensure_ascii=False)}\n"
               f"Param ranges: {json.dumps({k: PARAM_RANGES[k] for k in PARAM_RANGES}, ensure_ascii=False)}\n"
               f"Recent runs (ctx/cand/picked snippets): {samp}\n"
               f"Last-round ERRORS (ctx / picked norms / wrong actions [label vs pred] / judgment reason): {err_str}\n"
               f"Improve the prompt to fix those errors and raise relevance. Output JSON only."
               f"{_guidance_hint()}")
    import time as _t
    _t0 = _t.time()
    if diag_hint:
        usr = usr + f"\n{diag_hint}\n"
    out = _agent_llm_call([{"role": "system", "content": mut_sys},
                           {"role": "user", "content": usr}], temperature=temperature, max_tokens=max_tok)
    _dt = _t.time() - _t0
    obj = _parse_json_loose(out)
    if not isinstance(obj, dict):
        _diag_mutate(path_name, temperature, cur, usr, out, None, None, "None(unparseable)", _dt)
        return None
    norm = _normalize_spec(path_name, obj)
    eq = (norm == cur_spec)
    _diag_mutate(path_name, temperature, cur, usr, out, obj, norm,
                 "==cur(unchanged)" if eq else "valid", _dt)
    return norm

def _a4_out_per_q(spec, pools):
    """A4_out   top_k     A1/A2/A3 LLM   """
    k = int(spec.get("top_k") or INJECT_K)
    return {sid: [pools[sid][2].get(key, "") for key in pools[sid][0][:k]]
            for sid in pools}

def _eval_path_f1(path_name, spec, pools, recs, c, m, b, workers, voted=True):
    if path_name == "A4_out":
        per_q = _a4_out_per_q(spec, pools)
        if not per_q:
            return 0.0, per_q, {}
        mf = eval_macro_f1(recs, per_q, c, m, b, workers, voted=voted, judge_spec=spec)
        return mf["macro_f1"], per_q, mf.get("detail", {})
    if path_name == "A3_out":
        per_q = _run_path("A3_out", spec, pools, recs, c, m, b, workers=workers)
        if not per_q:
            return 0.0, per_q, {}
        mf = eval_macro_f1(recs, per_q, c, m, b, workers, voted=voted,
                           judge_spec=a3_out_judge_spec(spec))
        return mf["macro_f1"], per_q, mf.get("detail", {})
    per_q = _run_path(path_name, spec, pools, recs, c, m, b, workers=workers)
    if not per_q:
        return 0.0, per_q, {}
    mf = eval_macro_f1(recs, per_q, c, m, b, workers, voted=voted)
    return mf["macro_f1"], per_q, mf.get("detail", {})

def evolve_track_paths(track, pools, recs, c, m, b, trace, rid, workers=6):
    """Per-track A1/A2/A3/A4_out self-evolution + tournament.

    Flow: baseline(current specs,  + ) -> MAP( , ) -> REDUCE(eval)
    -> adopt -> tournament ->   specs +  ( " ")
    Returns {winner, kept, results, best_macro_f1, per_q, evolved_specs, baseline_f1, adopt_log, errors}.
    """
    t0 = time.time()
    specs = load_specs(track)
    last_errors = load_errors(track)          #
    sids = list(pools.keys())
    evo_paths = active_evolvable_paths()
    _log(f"  [path-evolve {track}] {len(sids)}q; evo_paths={list(evo_paths)}; "
         f"last_errors={ {k: len(v) for k,v in last_errors.items()} }")

    a4_ks = [int(x) for x in os.environ.get("RETR_A4_KS", "3,5,10,15").split(",") if x.strip()]
    best_a4_f1 = -1.0; best_a4_k = INJECT_K; best_a4_pq = {}
    for _k in a4_ks:
        _pq = {sid: [pools[sid][2].get(k, "") for k in pools[sid][0][:_k]] for sid in sids}
        _r = eval_macro_f1(recs, _pq, c, m, b, workers)
        if _r["macro_f1"] > best_a4_f1:
            best_a4_f1 = _r["macro_f1"]; best_a4_k = _k; best_a4_pq = _pq
    base_f1 = best_a4_f1; base_detail = {}
    cur_f1 = {"A4_direct": base_f1}
    cur_pq = {"A4_direct": best_a4_pq}
    cur_detail = {"A4_direct": base_detail}
    _log(f"    base A4_direct: best_k={best_a4_k} f1={base_f1:.4f} (  {a4_ks})")
    for pn in evo_paths:
        f1, pq, det = _eval_path_f1(pn, specs[pn], pools, recs, c, m, b, workers)
        cur_f1[pn] = f1; cur_pq[pn] = pq; cur_detail[pn] = det
        _log(f"    base {pn}: f1={f1:.4f}")
    a0_pq = {sid: [] for sid in sids}
    a0_r = eval_macro_f1(recs, a0_pq, c, m, b, workers, allow_empty=True)
    bm_f1 = a0_r["macro_f1"]
    cur_f1["A0_bare"] = bm_f1; cur_pq["A0_bare"] = a0_pq; cur_detail["A0_bare"] = a0_r.get("detail", {})
    _log(f"    base A0(BM  ): f1={bm_f1:.4f}")
    trace.log(step_id=f"r{rid}_{track}_path_baseline", phase=f"{track}-path-baseline", round=rid,
              input_obj={"specs": {k: (v if k != "A4_out" else {**v, "user_template": (v.get("user_template") or "")[:200] + "..."})
                                   for k, v in specs.items() if k in evo_paths}, "A4_ks": a4_ks,
                         "evo_paths": list(evo_paths)},
              output_obj={**cur_f1, "A4_best_k": best_a4_k},
              summary_in=f"path baseline evo={list(evo_paths)}",
              summary_out=f"A4={base_f1:.4f} k={best_a4_k} BM={bm_f1:.4f}")

    base_voted = {pn: {"f1": cur_f1[pn], "pq": cur_pq[pn], "det": cur_detail[pn],
                       "spec": {k: v for k, v in specs[pn].items()}}
                  for pn in evo_paths}
    base_voted["A4_direct"] = {"f1": base_f1, "pq": best_a4_pq, "det": {}, "spec": None}
    base_voted["A0_bare"] = {"f1": bm_f1, "pq": a0_pq, "det": cur_detail.get("A0_bare", {}), "spec": None}

    adopt_log = {}
    new_errors = {}
    _endpoints = _path_endpoints()

    base_errs_by_path = {pn: _extract_errors(pn, cur_pq[pn], cur_detail[pn], pools, recs)
                         for pn in evo_paths}
    try:
        diag_hint = _diagnose_paths_coverage(cur_f1, base_errs_by_path, pools, recs)
    except Exception as e:
        diag_hint = ""; _log(f"  [path-diag]  : {e}")
    if diag_hint:
        trace.log(step_id=f"r{rid}_{track}_path_diag", phase=f"{track}-path-diag", round=rid,
                  input_obj={"n_paths": len(evo_paths), "errs": {k: len(v) for k, v in base_errs_by_path.items()}},
                  output_obj={"diag_hint": diag_hint[:300]},
                  summary_in="4 ", summary_out=diag_hint[:60])

    def _evolve_one_path(pn, orig_spec, cur_spec, cur_f1_p, cur_pq_p, cur_det_p, last_errs_p, endpoint, diag_hint=""):
        """    endpoint   None   pin   vLLM diag_hint: 4  """
        if endpoint:
            set_pinned_vllm_url(endpoint)
            from openai import OpenAI as _OAI
            c_pn = _OAI(api_key="EMPTY", base_url=endpoint, timeout=180.0)
            _log(f"    [{track} {pn}] pin -> {endpoint} (parallel)")
        else:
            c_pn = c   #     client round-robin
        try:
            best_spec = cur_spec; best_f1 = cur_f1_p; best_pq = cur_pq_p; best_det = cur_det_p
            base_errs = _extract_errors(pn, cur_pq_p, cur_det_p, pools, recs)
            feed_errs = (last_errs_p + base_errs)[:6]
            no_improve = 0
            all_variants_log = []
            it = 0
            for it in range(1, MAX_PATH_ITERS + 1):
                samples = _samples_from_baseline(pn, cur_pq_p, pools, recs)
                it_best_f1 = cur_f1_p; it_best_spec = cur_spec; it_best_pq = cur_pq_p; it_best_det = cur_det_p
                it_variants = []
                for i, temp in enumerate(MUT_TEMPS[:N_VARIANTS]):
                    try:
                        vsp = _mutate(pn, cur_spec, samples, feed_errs, temp, diag_hint=diag_hint)
                    except Exception as e:
                        vsp = None; _log(f"    mutate {pn} it{it} t{i} fail: {e}")
                    if vsp is None or vsp == cur_spec:
                        _log(f"    {pn} it{it} v{i}(t{temp}): SKIP ({'None' if vsp is None else '==cur'}) [  mutate_diag.jsonl]")
                        continue
                    f1, pq, det = _eval_path_f1(pn, vsp, pools, recs, c_pn, m, b, PATH_WORKERS, voted=False)
                    it_variants.append({"temp": temp, "f1": f1})
                    vsp_log = dict(vsp)
                    if isinstance(vsp_log.get("user_template"), str) and len(vsp_log["user_template"]) > 400:
                        vsp_log["user_template"] = vsp_log["user_template"][:200] + "..."
                    trace.log(step_id=f"r{rid}_{track}_path_{pn}_it{it}_v{i}", phase=f"{track}-path-{pn}", round=rid,
                              input_obj={"iter": it, "variant_spec": vsp_log, "feed_errors": feed_errs},
                              output_obj={"macro_f1": f1},
                              summary_in=f"{pn} it{it} variant t{temp}", summary_out=f"f1={f1:.4f}", inline=True)
                    _log(f"    {pn} it{it} v{i}(t{temp}): f1={f1:.4f}")
                    if f1 > it_best_f1 + ADOPT_MARGIN:
                        it_best_f1 = f1; it_best_spec = vsp; it_best_pq = pq; it_best_det = det
                iter_adopted = it_best_spec is not cur_spec
                if iter_adopted:
                    cur_spec = it_best_spec; cur_f1_p = it_best_f1
                    cur_pq_p = it_best_pq; cur_det_p = it_best_det
                    feed_errs = _extract_errors(pn, cur_pq_p, cur_det_p, pools, recs)
                    no_improve = 0
                    _log(f"    {pn} it{it}   → f1={cur_f1_p:.4f} (↑)")
                else:
                    no_improve += 1
                    _log(f"    {pn} it{it}   patience={no_improve}/{PATH_PATIENCE}")
                all_variants_log.append({"iter": it, "variants": it_variants, "adopted": iter_adopted})
                if cur_f1_p > best_f1:
                    best_f1 = cur_f1_p; best_spec = cur_spec; best_pq = cur_pq_p; best_det = cur_det_p
                if no_improve >= PATH_PATIENCE:
                    _log(f"    {pn}   {PATH_PATIENCE}     (best f1={best_f1:.4f})")
                    break
            f1_rob, pq_rob, det_rob = _eval_path_f1(pn, best_spec, pools, recs, c_pn, m, b, PATH_WORKERS, voted=True)
            adopted = best_spec is not orig_spec
            ne = _extract_errors(pn, pq_rob, det_rob, pools, recs)
            trace.log(step_id=f"r{rid}_{track}_path_{pn}_adopt", phase=f"{track}-path-{pn}-adopt", round=rid,
                      input_obj={"n_iters": it, "variants": all_variants_log, "feed_errors": feed_errs},
                      output_obj={"adopted": adopted, "f1": f1_rob, "best_inner_f1": best_f1, "new_errors": len(ne)},
                      summary_in=f"{pn}  ", summary_out=f"iters={it} f1={f1_rob:.4f} best_inner={best_f1:.4f}")
            _log(f"  [{track} {pn}] iters={it} f1(voted)={f1_rob:.4f} best_inner={best_f1:.4f} errs(base/new)={len(base_errs)}/{len(ne)}")
            return {"pn": pn, "best_spec": best_spec, "f1_rob": f1_rob, "pq_rob": pq_rob,
                    "det_rob": det_rob, "adopted": adopted, "best_inner_f1": best_f1,
                    "n_base_errors": len(base_errs), "n_iters": it,
                    "variants": all_variants_log, "new_errors": ne}
        finally:
            if endpoint:
                set_pinned_vllm_url(None)

    with ThreadPoolExecutor(max_workers=max(1, len(evo_paths))) as ex:
        futs = {ex.submit(_evolve_one_path, pn,
                          specs[pn], specs[pn], cur_f1[pn], cur_pq[pn], cur_detail[pn],
                          last_errors.get(pn, []), _endpoints.get(pn), diag_hint): pn for pn in evo_paths}
        for f in as_completed(futs):
            r = f.result()
            pn = r["pn"]
            bf = base_voted[pn]["f1"]
            if r["f1_rob"] >= bf:
                specs[pn] = r["best_spec"]
                cur_f1[pn] = r["f1_rob"]; cur_pq[pn] = r["pq_rob"]; cur_detail[pn] = r["det_rob"]
                rolled_back = False
            else:
                specs[pn] = base_voted[pn]["spec"]
                cur_f1[pn] = bf; cur_pq[pn] = base_voted[pn]["pq"]; cur_detail[pn] = base_voted[pn]["det"]
                rolled_back = True
                _log(f"    [{pn}]   voted={r['f1_rob']:.4f} < baseline voted={bf:.4f} →   baseline spec")
            new_errors[pn] = r["new_errors"]
            adopt_log[pn] = {"adopted": r["adopted"], "cur_f1": cur_f1[pn],
                             "best_inner_f1": r["best_inner_f1"], "n_base_errors": r["n_base_errors"],
                             "n_iters": r["n_iters"], "variants": r["variants"],
                             "baseline_voted_f1": bf, "evolved_voted_f1": r["f1_rob"],
                             "rolled_back_to_baseline": rolled_back}

    save_specs(track, specs)
    save_errors(track, new_errors)   #  " "

    beating = [pn for pn in ("A1", "A2", "A3") if cur_f1.get(pn, 0.0) > bm_f1]
    evolved = [pn for pn in evo_paths if pn in cur_f1]
    best_evolved = max(evolved, key=lambda p: cur_f1[p]) if evolved else None
    best_evolved_f1 = cur_f1[best_evolved] if best_evolved else -1.0
    a4_f1 = cur_f1.get("A4_direct", -1.0)
    if "A4_direct" in cur_f1 and a4_f1 > best_evolved_f1 + 1e-9:
        single_best = "A4_direct"
    else:
        single_best = best_evolved or "A4_direct"
    single_best_f1 = cur_f1[single_best]
    merged_f1 = None; merged_spec = None; merged_pq = {}
    winner = single_best; winner_f1 = single_best_f1; winner_pq = cur_pq[single_best]
    if len(beating) >= 2:
        try:
            merged_spec = _merge_paths(specs)
        except Exception as e:
            _log(f"    merge fail: {e}")
        if merged_spec:
            merged_pq = _run_path("A3", merged_spec, pools, recs, c, m, b, trace=trace, rid=rid, tag=f"{track}_merged", workers=workers)
            mf = eval_macro_f1(recs, merged_pq, c, m, b, workers)
            merged_f1 = mf["macro_f1"]
            trace.log(step_id=f"r{rid}_{track}_merged_eval", phase=f"{track}-merged-eval", round=rid,
                      input_obj={"merged_spec": merged_spec},
                      output_obj={"macro_f1": merged_f1, "vs_single_best": single_best_f1},
                      summary_in="  dev  ", summary_out=f"merged={merged_f1:.4f} vs single={single_best_f1:.4f}")
            _log(f"    merged path: f1={merged_f1:.4f} (vs single best {single_best}={single_best_f1:.4f})")
            if merged_f1 > single_best_f1:
                winner = "merged"; winner_f1 = merged_f1; winner_pq = merged_pq
                specs["merged"] = merged_spec
                save_specs(track, specs)
    lift = winner_f1 - bm_f1
    kept = [winner] + ([single_best] if winner == "merged" and single_best != winner else [])
    res = {nm: {"macro_f1": cur_f1[nm]} for nm in cur_f1}
    bv_keys = list(evo_paths) + ["A4_direct", "A0_bare"]
    res["baseline_voted"] = {pn: base_voted[pn]["f1"] for pn in bv_keys}
    res["evolved_voted"] = {pn: adopt_log.get(pn, {}).get("evolved_voted_f1") for pn in evo_paths}
    res["rolled_back"] = {pn: adopt_log.get(pn, {}).get("rolled_back_to_baseline") for pn in evo_paths}
    if merged_f1 is not None:
        res["merged"] = {"macro_f1": merged_f1}
    trace.log(step_id=f"r{rid}_{track}_path_tour", phase=f"{track}-path-tournament", round=rid,
              input_obj={**res, "beating": beating, "bm_f1": bm_f1},
              output_obj={"winner": winner, "kept": kept, "merged": merged_f1 is not None,
                          "lift_vs_bm": lift, "evolved_specs": specs},
              summary_in=f"{track}  + ", summary_out=f"win={winner} f1={winner_f1:.4f} BM={bm_f1:.4f} lift={lift:.4f} merged={merged_f1 is not None}")
    _log(f"  [path-evolve {track}] win={winner} f1={winner_f1:.4f} BM={bm_f1:.4f} lift={lift:.4f} merged={merged_f1 is not None} ({time.time()-t0:.1f}s)")
    return {"winner": winner, "kept": kept, "results": res,
            "best_macro_f1": winner_f1, "per_q": winner_pq,
            "evolved_specs": specs, "baseline_f1": base_f1, "adopt_log": adopt_log,
            "errors": new_errors,
            "bm_f1": bm_f1, "lift_vs_bm": lift, "merged": merged_f1 is not None,
            "merged_f1": merged_f1, "beating": beating, "single_best": single_best,
            "single_best_f1": single_best_f1,
            "baseline_voted": {pn: base_voted[pn]["f1"] for pn in bv_keys},
            "evo_paths": list(evo_paths)}
