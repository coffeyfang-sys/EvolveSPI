from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from evolvespi import (
    TOTAL_LIB, OUT_PATH as EFFECT_PATH,
)
from evolvespi import RETR_SCENE622

OUT_DIR = RETR_SCENE622 / "outer_loop"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FITNESS_PATH = OUT_DIR / "norm_fitness.json"
FITNESS_SUMMARY_PATH = OUT_DIR / "norm_fitness_summary.json"

def load_norm_sample_map() -> dict[str, str]:
    """norm_key → sample_id   TOTAL_LIB
    norm_key   {sample_id}||{action_id} """
    mapping: dict[str, str] = {}
    for line in TOTAL_LIB.read_text("utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        sid = r.get("sample_id", "")
        aid = r.get("action_id", "")
        if sid and aid:
            nk = f"{sid}||{aid}"
            mapping[nk] = sid
    return mapping

def compute_cross_sample_fitness(
    effect_path: Path | None = None,
) -> dict:
    """  effect labels   norm   fitness

     :
      norm_fitness: {norm_key: {ext_pos, ext_neg, ext_neutral, fitness,
                                pos_titles, neg_titles, self_title}}
      summary: {total_norms, n_pos_any, n_neg_any, fitness_distribution, ...}
    """
    ep = Path(effect_path) if effect_path else EFFECT_PATH
    if not ep.exists():
        raise FileNotFoundError(f"effect labels not found: {ep}")

    titles = []
    for line in ep.read_text("utf-8").splitlines():
        if not line.strip():
            continue
        titles.append(json.loads(line))
    print(f"[norm_quality]   {len(titles)}   effect labels")

    nk2sid = load_norm_sample_map()
    print(f"[norm_quality] norm_key→sample_id  : {len(nk2sid)}  ")

    norm_stat: dict[str, dict[str, set]] = defaultdict(
        lambda: {"pos": set(), "neg": set(), "neu": set()}
    )

    for t in titles:
        tid = t["sample_id"]
        for nk in t.get("pos_norms", []):
            norm_stat[nk]["pos"].add(tid)
        for nk in t.get("neg_norms", []):
            norm_stat[nk]["neg"].add(tid)
        for nk in t.get("neutral_norms", []):
            norm_stat[nk]["neu"].add(tid)

    norm_fitness: dict[str, dict] = {}
    fitness_dist: list[float] = []
    total_ext_pos = total_ext_neg = 0

    for nk, stat in norm_stat.items():
        own_sid = nk2sid.get(nk, "")
        ext_pos = {t for t in stat["pos"] if t != own_sid}
        ext_neg = {t for t in stat["neg"] if t != own_sid}
        ext_neu = {t for t in stat["neu"] if t != own_sid}

        n_pos = len(ext_pos)
        n_neg = len(ext_neg)
        fitness = n_pos - n_neg

        norm_fitness[nk] = {
            "ext_pos": n_pos,
            "ext_neg": n_neg,
            "ext_neutral": len(ext_neu),
            "fitness": fitness,
            "pos_titles": sorted(ext_pos),
            "neg_titles": sorted(ext_neg),
            "self_title": own_sid,
            "raw_pos": len(stat["pos"]),
            "raw_neg": len(stat["neg"]),
        }
        fitness_dist.append(fitness)
        total_ext_pos += n_pos
        total_ext_neg += n_neg

    fitness_sorted = sorted(fitness_dist)
    n = len(fitness_sorted)
    summary = {
        "total_norms_with_effect": len(norm_fitness),
        "total_ext_pos": total_ext_pos,
        "total_ext_neg": total_ext_neg,
        "pos_neg_ratio": round(total_ext_pos / max(total_ext_neg, 1), 4),
        "mean_fitness": round(sum(fitness_dist) / n, 2) if n else 0,
        "median_fitness": fitness_sorted[n // 2] if n else 0,
        "min_fitness": fitness_sorted[0] if n else 0,
        "max_fitness": fitness_sorted[-1] if n else 0,
        "fitness_bins": {
            "<=-5": sum(1 for f in fitness_dist if f <= -5),
            "-4..-1": sum(1 for f in fitness_dist if -4 <= f <= -1),
            "0": sum(1 for f in fitness_dist if f == 0),
            "1..4": sum(1 for f in fitness_dist if 1 <= f <= 4),
            ">=5": sum(1 for f in fitness_dist if f >= 5),
        },
        "n_never_any_effect": sum(
            1 for nk, s in norm_stat.items()
            if len(s["pos"]) + len(s["neg"]) == 0
        ),
    }

    FITNESS_PATH.write_text(json.dumps(norm_fitness, ensure_ascii=False, indent=2), "utf-8")
    FITNESS_SUMMARY_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), "utf-8")
    print(f"[norm_quality] norm_fitness → {FITNESS_PATH} ({len(norm_fitness)}  )")
    print(f"[norm_quality] summary → {FITNESS_SUMMARY_PATH}")

    print(f"\n  === norm fitness   ===")
    print(f"    norm  ( effect): {summary['total_norms_with_effect']}")
    print(f"    ext_pos: {total_ext_pos}    ext_neg: {total_ext_neg}")
    print(f"  pos/neg  : {summary['pos_neg_ratio']}")
    print(f"  mean={summary['mean_fitness']} median={summary['median_fitness']}")
    print(f"  min={summary['min_fitness']} max={summary['max_fitness']}")
    print(f"  bins: {summary['fitness_bins']}")
    print(f"    effect: {summary['n_never_any_effect']}")

    return {"norm_fitness": norm_fitness, "summary": summary,
            "nk2sid": nk2sid, "titles": titles}

def norm_quality_light(lib_path=None, evo_lib_path=None):
    """  norm     effect
     : n_norms / n_distinct_scenes / scene_coverage / mean_len / neg_hit_rate
    neg_hit_rate =   dev   neg_norms   norm
    """
    lib_path = Path(lib_path) if lib_path else TOTAL_LIB
    if not lib_path.exists():
        return {"error": f"lib not found: {lib_path}"}
    norms = []
    for line in lib_path.read_text("utf-8").splitlines():
        if line.strip():
            try:
                norms.append(json.loads(line))
            except Exception:
                pass
    n_norms = len(norms)
    scenes = set()
    lens = []
    for n in norms:
        s = n.get("scene") or n.get("title_scene") or ""
        if s:
            scenes.add(s)
        t = str(n.get("gen_norm") or n.get("norm") or n.get("norm_text") or "")
        lens.append(len(t))
    neg_keys = set()
    if evo_lib_path:
        elp = Path(evo_lib_path)
        if elp.exists():
            for line in elp.read_text("utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                for nk in (r.get("neg_norms") or []):
                    neg_keys.add(nk)
    norm_keys = set()
    for n in norms:
        sid = n.get("sample_id", ""); aid = n.get("action_id", "")
        if sid and aid:
            norm_keys.add(f"{sid}||{aid}")
    neg_hit = (len(norm_keys & neg_keys) / max(len(norm_keys), 1)) if norm_keys else 0.0
    summary = {
        "n_norms": n_norms,
        "n_distinct_scenes": len(scenes),
        "mean_norm_len": round(sum(lens) / len(lens), 1) if lens else 0,
        "n_neg_hit": len(norm_keys & neg_keys),
        "neg_hit_rate": round(neg_hit, 4),
        "lib_path": str(lib_path),
    }
    if evo_lib_path:
        summary["evo_lib_path"] = str(evo_lib_path)
    return summary

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--light", action="store_true", help="    effect   ")
    ap.add_argument("--lib", default=str(TOTAL_LIB))
    ap.add_argument("--evo-lib", default="")
    a = ap.parse_args()
    if a.light:
        print(json.dumps(norm_quality_light(a.lib, a.evo_lib or None), ensure_ascii=False, indent=2))
    else:
        compute_cross_sample_fitness()
