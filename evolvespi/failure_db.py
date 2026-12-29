from __future__ import annotations

import json
from pathlib import Path
from collections import defaultdict

SHARED_DIR = Path(__file__).resolve().parent
DB_PATH = SHARED_DIR / "failure_db.jsonl"

def build_failure_db(
    effect_labels_path: Path,
    norm_lib_path: Path,
    output_path: Path | None = None,
    max_per_type: int = 200,
) -> Path:
    """  effect labels + norm

     :
      norm_neg:   norm   ≥2   neg
      baseline_fail:   macro-F1 < 0.5
      norm_divergent:   norm  A pos B neg
    """
    op = Path(output_path) if output_path else DB_PATH

    titles = []
    for line in Path(effect_labels_path).read_text("utf-8").splitlines():
        if not line.strip():
            continue
        titles.append(json.loads(line))

    nk2norm: dict[str, str] = {}
    nk2sid: dict[str, str] = {}
    if norm_lib_path.exists():
        for line in norm_lib_path.read_text("utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            sid = r.get("sample_id", "")
            aid = r.get("action_id", "")
            nk = f"{sid}||{aid}"
            nk2norm[nk] = (r.get("gen_norm") or "")[:200]
            nk2sid[nk] = sid

    norm_pos: dict[str, set] = defaultdict(set)
    norm_neg: dict[str, set] = defaultdict(set)

    for t in titles:
        tid = t["sample_id"]
        for nk in t.get("pos_norms", []):
            norm_pos[nk].add(tid)
        for nk in t.get("neg_norms", []):
            norm_neg[nk].add(tid)

    cases = []
    case_id = 0

    for nk, neg_set in norm_neg.items():
        pos_set = norm_pos.get(nk, set())
        own_sid = nk2sid.get(nk, "")
        ext_neg = {t for t in neg_set if t != own_sid}
        ext_pos = {t for t in pos_set if t != own_sid}
        if len(ext_neg) >= 2 and len(ext_neg) > len(ext_pos):
            case_id += 1
            cases.append({
                "case_id": f"fail-{case_id:04d}",
                "type": "norm_neg",
                "norm_key": nk,
                "gen_norm": nk2norm.get(nk, "")[:200],
                "neg_count": len(ext_neg),
                "pos_count": len(ext_pos),
                "fitness": len(ext_pos) - len(ext_neg),
                "affected_titles": sorted(ext_neg)[:10],
                "pos_titles": sorted(ext_pos)[:5],
            })
        if len(cases) >= max_per_type:
            break

    bl_cases = [t for t in titles
                if (t.get("baseline_correct", 0) / max(t.get("baseline_total", 1), 1)) < 0.5]
    bl_cases.sort(key=lambda t: t.get("baseline_correct", 0) / max(t.get("baseline_total", 1), 1))
    for t in bl_cases[:max_per_type]:
        case_id += 1
        acc = t.get("baseline_correct", 0) / max(t.get("baseline_total", 1), 1)
        cases.append({
            "case_id": f"fail-{case_id:04d}",
            "type": "baseline_fail",
            "sample_id": t["sample_id"],
            "baseline_acc": round(acc, 3),
            "baseline_correct": t.get("baseline_correct", 0),
            "baseline_total": t.get("baseline_total", 1),
            "n_neg_norms": len(t.get("neg_norms", [])),
            "n_pos_norms": len(t.get("pos_norms", [])),
        })

    for nk in set(list(norm_pos.keys()) + list(norm_neg.keys())):
        pos_set = norm_pos.get(nk, set())
        neg_set = norm_neg.get(nk, set())
        own_sid = nk2sid.get(nk, "")
        ext_pos = {t for t in pos_set if t != own_sid}
        ext_neg = {t for t in neg_set if t != own_sid}
        if len(ext_pos) >= 1 and len(ext_neg) >= 1:
            case_id += 1
            cases.append({
                "case_id": f"fail-{case_id:04d}",
                "type": "norm_divergent",
                "norm_key": nk,
                "gen_norm": nk2norm.get(nk, "")[:200],
                "pos_count": len(ext_pos),
                "neg_count": len(ext_neg),
                "pos_titles": sorted(ext_pos)[:5],
                "neg_titles": sorted(ext_neg)[:5],
            })
        if sum(1 for c in cases if c["type"] == "norm_divergent") >= max_per_type:
            break

    seen = set()
    unique = []
    for c in cases:
        key = (c["type"], c.get("norm_key", c.get("sample_id", "")))
        if key not in seen:
            seen.add(key)
            unique.append(c)

    op.write_text(
        "\n".join(json.dumps(c, ensure_ascii=False) for c in unique), "utf-8")
    print(f"[failure_db] {len(unique)}   → {op}")
    print(f"  norm_neg: {sum(1 for c in unique if c['type']=='norm_neg')}")
    print(f"  baseline_fail: {sum(1 for c in unique if c['type']=='baseline_fail')}")
    print(f"  norm_divergent: {sum(1 for c in unique if c['type']=='norm_divergent')}")
    return op

def query_failure_db(
    db_path: Path | None = None,
    case_type: str | None = None,
    max_results: int = 10,
    keyword: str | None = None,
) -> list[dict]:
    """

    case_type: "norm_neg" | "baseline_fail" | "norm_divergent" | None( )
    keyword:   gen_norm/sample_id
    """
    dp = Path(db_path) if db_path else DB_PATH
    if not dp.exists():
        return []

    results = []
    for line in dp.read_text("utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if case_type and r.get("type") != case_type:
            continue
        if keyword:
            text = json.dumps(r, ensure_ascii=False).lower()
            if keyword.lower() not in text:
                continue
        results.append(r)
        if len(results) >= max_results:
            break
    return results

def get_failure_stats(db_path: Path | None = None) -> dict:
        dp = Path(db_path) if db_path else DB_PATH
    if not dp.exists():
        return {"total": 0}

    cases = [json.loads(l) for l in dp.read_text("utf-8").splitlines() if l.strip()]
    by_type = defaultdict(int)
    avg_neg = []
    avg_fitness = []
    for c in cases:
        by_type[c["type"]] += 1
        if "neg_count" in c:
            avg_neg.append(c["neg_count"])
        if "fitness" in c:
            avg_fitness.append(c["fitness"])

    return {
        "total": len(cases),
        "by_type": dict(by_type),
        "avg_neg_count": round(sum(avg_neg) / len(avg_neg), 1) if avg_neg else 0,
        "avg_fitness": round(sum(avg_fitness) / len(avg_fitness), 2) if avg_fitness else 0,
    }

if __name__ == "__main__":
    import sys
    from evolvespi import OUT_PATH, TOTAL_LIB

    build_failure_db(OUT_PATH, TOTAL_LIB)
    stats = get_failure_stats()
    print(f"\n : {json.dumps(stats, ensure_ascii=False, indent=2)}")
