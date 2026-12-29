from __future__ import annotations

import json
import time
from pathlib import Path

OUTER = Path(__file__).resolve().parent
SHARED = OUTER / "shared"

def _q_ok(rec: dict | None) -> bool | None:
    """  ambiguous/error/  labels → None   """
    if not rec or rec.get("ambiguous") or rec.get("error"):
        return None
    labels = rec.get("labels") or {}
    jud = rec.get("judgments") or {}
    if not labels:
        return None
    for aid, lab in labels.items():
        pred = jud.get(str(aid))
        if pred is None:
            pred = jud.get(aid)
        if pred is None or str(pred).lower() != str(lab).lower():
            return False
    return True

def _action_acc(rec: dict | None) -> float | None:
    if not rec or rec.get("ambiguous") or rec.get("error"):
        return None
    labels = rec.get("labels") or {}
    jud = rec.get("judgments") or {}
    if not labels:
        return None
    n = ok = 0
    for aid, lab in labels.items():
        pred = jud.get(str(aid))
        if pred is None:
            pred = jud.get(aid)
        if pred is None:
            continue
        n += 1
        if str(pred).lower() == str(lab).lower():
            ok += 1
    return (ok / n) if n else None

def classify_sid(bm_rec: dict | None, path_rec: dict | None) -> str | None:
    b, p = _q_ok(bm_rec), _q_ok(path_rec)
    if b is None or p is None:
        return None
    if (not b) and p:
        return "rescued"
    if b and (not p):
        return "hurt"
    if (not b) and (not p):
        return "both_fail"
    return "both_ok"

def build_sid_vs_bm(
    detail_nonempty: dict,
    *,
    round_idx: int = 0,
    nonempty_sids: list[str] | None = None,
    question_snip: dict[str, str] | None = None,
) -> dict:
    """  detail_nonempty[path][sid]     BM   """
    dn = detail_nonempty or {}
    bm = dn.get("BM") or dn.get("A0_bare") or {}
    paths = [p for p in dn.keys() if p not in ("BM", "A0_bare")]
    sids = list(nonempty_sids) if nonempty_sids is not None else sorted(
        set(bm.keys()) | {s for p in paths for s in (dn.get(p) or {})}
    )
    qsnip = question_snip or {}
    by_path: dict = {}
    for pn in paths:
        buckets = {"rescued": [], "hurt": [], "both_fail": [], "both_ok": []}
        pdata = dn.get(pn) or {}
        for sid in sids:
            tag = classify_sid(bm.get(sid), pdata.get(sid))
            if tag is None:
                continue
            entry = {
                "sid": sid,
                "bm_ok": _q_ok(bm.get(sid)),
                "path_ok": _q_ok(pdata.get(sid)),
                "bm_acc": _action_acc(bm.get(sid)),
                "path_acc": _action_acc(pdata.get(sid)),
            }
            if sid in qsnip:
                entry["q"] = qsnip[sid][:120]
            buckets[tag].append(entry)
        by_path[pn] = {
            **{k: v for k, v in buckets.items()},
            "n_rescued": len(buckets["rescued"]),
            "n_hurt": len(buckets["hurt"]),
            "n_both_fail": len(buckets["both_fail"]),
            "n_both_ok": len(buckets["both_ok"]),
            "n_scored": sum(len(buckets[k]) for k in buckets),
        }
    return {
        "round": int(round_idx),
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "n_nonempty": len(sids),
        "paths": paths,
        "by_path": by_path,
        "note": "     ",
    }

def load_detail_file(detail_path: Path) -> tuple[dict, list[str]]:
    obj = json.loads(detail_path.read_text("utf-8"))
    dn = obj.get("detail_nonempty") or {}
    sids = obj.get("nonempty_sids") or sorted(
        {s for p in dn.values() for s in (p or {})}
    )
    return dn, list(sids)

def format_brief(payload: dict, *, max_examples: int = 20) -> str:
    """  MAP / guidance     +     20   """
    lines = [
        f"# paths_test vs BM round={payload.get('round')}  ={payload.get('n_nonempty')} ",
        "  rescued=BM path  hurt=BM path  both_fail=    ",
        "",
    ]
    for pn in payload.get("paths") or []:
        bp = (payload.get("by_path") or {}).get(pn) or {}
        lines.append(
            f"## {pn}: rescued={bp.get('n_rescued', 0)} hurt={bp.get('n_hurt', 0)} "
            f"both_fail={bp.get('n_both_fail', 0)} both_ok={bp.get('n_both_ok', 0)} "
            f"(scored={bp.get('n_scored', 0)})"
        )
        for tag, title in (("hurt", "  BM     "),
                           ("both_fail", " "),
                           ("rescued", "  BM     ")):
            items = bp.get(tag) or []
            if not items:
                continue
            lines.append(f"### {title} n={len(items)}")
            for e in items[:max_examples]:
                q = e.get("q") or ""
                lines.append(
                    f"- {e['sid'][:48]} bm_acc={e.get('bm_acc')} path_acc={e.get('path_acc')}"
                    + (f" | {q}" if q else "")
                )
            if len(items) > max_examples:
                lines.append(f"  …  {len(items) - max_examples}     ")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"

def write_sid_vs_bm(
    payload: dict,
    *,
    out_dir: Path | None = None,
    sync_shared: bool = True,
) -> dict:
    """  json + brief   shared/latest """
    written = {}
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        jp = out_dir / "sid_vs_bm.json"
        jp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), "utf-8")
        written["json"] = str(jp)
    brief = format_brief(payload)
    if sync_shared:
        SHARED.mkdir(parents=True, exist_ok=True)
        latest = SHARED / "sid_vs_bm_latest.json"
        latest.write_text(json.dumps(payload, ensure_ascii=False, indent=2), "utf-8")
        bp = SHARED / "sid_vs_bm_brief.md"
        bp.write_text(brief, "utf-8")
        written["shared_json"] = str(latest)
        written["shared_brief"] = str(bp)
    if out_dir is not None:
        (Path(out_dir) / "sid_vs_bm_brief.md").write_text(brief, "utf-8")
        written["brief"] = str(Path(out_dir) / "sid_vs_bm_brief.md")
    return written

def build_and_write_from_detail(
    detail_path: Path,
    *,
    round_idx: int = 0,
    out_dir: Path | None = None,
    sync_shared: bool = True,
) -> dict:
    dn, sids = load_detail_file(detail_path)
    payload = build_sid_vs_bm(dn, round_idx=round_idx, nonempty_sids=sids)
    written = write_sid_vs_bm(
        payload,
        out_dir=out_dir or detail_path.parent,
        sync_shared=sync_shared,
    )
    return {"payload": payload, "written": written}

def load_latest(shared_dir: Path | None = None) -> dict | None:
    p = (shared_dir or SHARED) / "sid_vs_bm_latest.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text("utf-8"))
    except Exception:
        return None

def prefer_vs_bm_errors(path_name: str, n: int = 20, shared_dir: Path | None = None) -> list[dict]:
    """  retr mutator   path   hurt + both_fail   BM /

        n   20
    """
    payload = load_latest(shared_dir)
    if not payload:
        return []
    bp = (payload.get("by_path") or {}).get(path_name) or {}
    out = []
    for tag in ("hurt", "both_fail"):
        for e in bp.get(tag) or []:
            out.append({
                "sid": e["sid"],
                "tag": tag,
                "bm_acc": e.get("bm_acc"),
                "path_acc": e.get("path_acc"),
                "q": e.get("q", ""),
                "source": "sid_vs_bm",
            })
            if len(out) >= n:
                return out
    return out

def failure_context_appendix(max_examples: int = 20, shared_dir: Path | None = None) -> str:
    """  norm_gen MAP failure_context   """
    root = shared_dir or SHARED
    brief_p = root / "sid_vs_bm_brief.md"
    if brief_p.exists():
        txt = brief_p.read_text("utf-8").strip()
        if txt:
            return "\n\n##   paths_test   BM     \n" + txt
    payload = load_latest(root)
    if not payload:
        return ""
    return "\n\n##   paths_test   BM     \n" + format_brief(
        payload, max_examples=max_examples
    )
