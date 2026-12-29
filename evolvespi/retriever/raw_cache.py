from __future__ import annotations

import json
import os
import re
import threading
from pathlib import Path

_lock = threading.Lock()
_mem: dict[str, dict] = {}

def _model_slug(model: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", (model or "unknown").strip())[:80] or "unknown"

def cache_dir() -> Path:
    raw = (
        os.environ.get("BM_CACHE_DIR")
        or os.environ.get("RETR_EVO_SANDBOX_DIR")
        or os.environ.get("NORM_GEN_SANDBOX_DIR")
        or ""
    ).strip()
    if raw:
        d = Path(raw) / "output" / "bm_cache"
    else:
        d = Path("/tmp/roboteq_bm_cache")
    d.mkdir(parents=True, exist_ok=True)
    return d

def cache_path(model: str, *, voted: bool) -> Path:
    kind = "voted" if voted else "single"
    return cache_dir() / f"a0_{_model_slug(model)}_{kind}.json"

def load(model: str, *, voted: bool) -> dict:
    key = str(cache_path(model, voted=voted))
    with _lock:
        if key in _mem:
            return _mem[key]
        p = cache_path(model, voted=voted)
        data = {}
        if p.exists():
            try:
                data = json.loads(p.read_text("utf-8"))
                if not isinstance(data, dict):
                    data = {}
            except Exception:
                data = {}
        _mem[key] = data
        return data

def get(model: str, sid: str, *, voted: bool) -> dict | None:
    rec = load(model, voted=voted).get(sid)
    return rec if isinstance(rec, dict) and rec.get("judgments") else None

def put(model: str, sid: str, rec: dict, *, voted: bool) -> None:
    if not rec or not rec.get("judgments"):
        return
    p = cache_path(model, voted=voted)
    key = str(p)
    slim = {
        "judgments": rec.get("judgments") or {},
        "labels": rec.get("labels") or {},
        "ambiguous": bool(rec.get("ambiguous")),
        "correct": rec.get("correct", 0),
        "total": rec.get("total", 0),
    }
    with _lock:
        data = _mem.get(key)
        if data is None:
            data = {}
            if p.exists():
                try:
                    data = json.loads(p.read_text("utf-8"))
                    if not isinstance(data, dict):
                        data = {}
                except Exception:
                    data = {}
        data[sid] = slim
        _mem[key] = data
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False), "utf-8")
        tmp.replace(p)

def _bucket_path(name: str, model: str) -> Path:
    return cache_dir() / f"{name}_{_model_slug(model)}.json"

def _bucket_load(name: str, model: str) -> dict:
    p = _bucket_path(name, model)
    key = str(p)
    with _lock:
        if key in _mem:
            return _mem[key]
        data = {}
        if p.exists():
            try:
                data = json.loads(p.read_text("utf-8"))
                if not isinstance(data, dict):
                    data = {}
            except Exception:
                data = {}
        _mem[key] = data
        return data

def _bucket_put(name: str, model: str, item_key: str, rec: dict) -> None:
    if not rec or not item_key:
        return
    p = _bucket_path(name, model)
    k = str(p)
    with _lock:
        data = _mem.get(k)
        if data is None:
            data = {}
            if p.exists():
                try:
                    data = json.loads(p.read_text("utf-8"))
                    if not isinstance(data, dict):
                        data = {}
                except Exception:
                    data = {}
        data[item_key] = rec
        _mem[k] = data
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False), "utf-8")
        tmp.replace(p)

def scene_get(model: str, sid: str) -> str:
    rec = _bucket_load("scene", model).get(sid) or {}
    return str(rec.get("scene_desc") or "")

def scene_put(model: str, sid: str, desc: str) -> None:
    if desc:
        _bucket_put("scene", model, sid, {"scene_desc": desc})

def _norm_key(norm_text: str) -> str:
    import hashlib
    return hashlib.sha1((norm_text or "").encode("utf-8")).hexdigest()[:16]

def prompt_hash() -> str:
    import hashlib
    p = (os.environ.get("NORM_GEN_PROMPTS_PATH") or "").strip()
    path = Path(p) if p else None
    if path is None:
        try:
            from evolvespi.runtime import config as cfg
            path = Path(cfg.PKG_DIR) / "norm_pipeline" / "prompts.py"
        except Exception:
            path = Path("/dev/null")
    if path.exists():
        return hashlib.sha1(path.read_bytes()).hexdigest()[:12]
    return "noprompt"

def gen_get(model: str, sid: str) -> dict | None:
    ph = prompt_hash()
    rec = _bucket_load(f"gen_{ph}", model).get(sid)
    if isinstance(rec, dict) and rec.get("norm_text"):
        return rec
    return None

def gen_put(model: str, sid: str, rec: dict) -> None:
    ph = prompt_hash()
    if rec and rec.get("norm_text"):
        _bucket_put(f"gen_{ph}", model, sid, {
            "norm_text": rec.get("norm_text"),
            "baseline": rec.get("baseline") or {},
            "_weight": rec.get("_weight", 1.0),
        })

def inject_get(model: str, target_sid: str, norm_text: str) -> dict | None:
    rec = _bucket_load("inject", model).get(f"{target_sid}::{_norm_key(norm_text)}")
    if isinstance(rec, dict) and rec.get("judgments"):
        return rec
    return None

def inject_put(model: str, target_sid: str, norm_text: str, judgments: dict) -> None:
    if judgments:
        _bucket_put("inject", model, f"{target_sid}::{_norm_key(norm_text)}",
                    {"judgments": judgments})
