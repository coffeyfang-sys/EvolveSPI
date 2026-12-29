from __future__ import annotations

from typing import Any

from .baseline_runner import resolve_image_path, _optional_image_path, _user_content
from .prompts import (
    SYSTEM_PROMPT,
    A4_OUT_DEFAULT_USER_TEMPLATE,
    build_benchmark_v1_rag_prompt,
    build_bound_action_judge_prompt,
    build_injected_action_judge_prompt,
    build_kb_rag_action_judge_prompt,
    build_prune_prompt,
    parse_benchmark_v1_judgments,
    render_a4_out_user_prompt,
)
from . import config as cfg
from .utils import (
    all_correct,
    chat_completion,
    encode_image,
    extract_json,
    get_llm_client,
    item_accuracy,
)

def run_inject(
    sample: dict[str, Any],
    norms: list[dict[str, Any]],
    client=None,
    model: str | None = None,
    backend: str | None = None,
    max_norms: int | None = None,
    *,
    prompt_style: str = "default",
    max_tokens: int | None = None,
    inject_ablation: str = "plain",
    temperature: float | None = None,
    allow_empty_norms: bool = False,
    judge_spec: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run action judgment with norm injection.

    max_norms:   None =   cfg.MAX_NORMS_INJECT
               0 =   >0 =   C   0   norm
    prompt_style: default=proper/improper benchmark_v1= /    RAG
    inject_ablation: plain | eq | eq_disclaimer | eq_disclaimer_examples
    allow_empty_norms: True   norms   VLM   BM   kb
    judge_spec: A4_out   prompt   user_template
      {question}/{actions_block}/{norms_block}
      parse_mode=benchmark_v1|judgments   sys / temperature
    """
    if not norms and not allow_empty_norms:
        return {
            "judgments": {},
            "error": "no_norms_to_inject",
            "accuracy": 0.0,
            "all_correct": False,
            "norms_used": [],
        }

    if client is None:
        client, model, backend = get_llm_client()

    if max_norms is None:
        cap = cfg.MAX_NORMS_INJECT
    elif max_norms == 0:
        cap = len(norms)  #
    else:
        cap = max_norms
    injected = norms[:cap]

    img_path = _optional_image_path(sample)
    raw_img = str(sample.get("image_path") or "").strip()
    if raw_img and (img_path is None or not img_path.exists()):
        return {
            "judgments": {},
            "error": f"image_not_found:{img_path}",
            "accuracy": 0.0,
            "all_correct": False,
            "norms_used": injected,
        }

    js = judge_spec or {}
    custom_tpl = str(js.get("user_template") or "").strip()
    use_custom = bool(custom_tpl) and all(
        ph in custom_tpl for ph in ("{question}", "{actions_block}", "{norms_block}")
    )
    parse_mode = str(js.get("parse_mode") or "").strip().lower()
    if parse_mode in ("judgments", "default", "proper"):
        parse_mode = "judgments"
    elif parse_mode in ("benchmark_v1", "bench_v1", " "):
        parse_mode = "benchmark_v1"
    else:
        parse_mode = ""

    style = (prompt_style or "default").strip().lower()
    if use_custom and not parse_mode:
        if "option_predictions" in custom_tpl or " " in custom_tpl:
            parse_mode = "benchmark_v1"
        else:
            parse_mode = "judgments"
    if not parse_mode:
        parse_mode = (
            "benchmark_v1" if style in ("benchmark_v1", "bench_v1", " ") else "judgments"
        )
    if use_custom:
        style = "a4_out_custom"

    ab = (inject_ablation or "plain").strip().lower()
    if use_custom:
        prompt = render_a4_out_user_prompt(
            custom_tpl or A4_OUT_DEFAULT_USER_TEMPLATE,
            sample["question"],
            sample["actions"],
            norms=injected,
        )
        sys_txt = js.get("sys")
        if sys_txt and isinstance(sys_txt, str) and len(sys_txt.strip()) >= 8:
            messages = [
                {"role": "system", "content": sys_txt.strip()},
                {"role": "user", "content": _user_content(prompt, img_path)},
            ]
        else:
            messages = [
                {"role": "user", "content": _user_content(prompt, img_path)},
            ]
    elif style in ("benchmark_v1", "bench_v1", " "):
        from .prompts import format_norms_as_reference
        with_ex = ab in ("eq_disclaimer_examples", "a3")
        ref = format_norms_as_reference(injected, with_source_examples=with_ex)
        prompt = build_benchmark_v1_rag_prompt(
            sample["question"], sample["actions"], kb_content=ref, ablation=ab,
        )
        messages = [
            {"role": "user", "content": _user_content(prompt, img_path)},
        ]
    else:
        prompt = build_injected_action_judge_prompt(
            sample["question"],
            sample["actions"],
            norms=injected,
        )
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": _user_content(prompt, img_path)},
        ]

    tok = int(max_tokens) if max_tokens else int(cfg.INFER_MAX_TOKENS)
    temp = temperature
    if temp is None and js.get("temperature") is not None:
        try:
            temp = float(js["temperature"])
        except (TypeError, ValueError):
            temp = None
    try:
        out = chat_completion(
            client,
            model,
            messages,
            temperature=(cfg.INFER_TEMPERATURE if temp is None else temp),
            max_tokens=tok,
            backend=backend or "vllm",
            tag=f"inject_judge_{ab}",
        )
        data = extract_json(out["text"])
        if parse_mode == "benchmark_v1":
            judgments = parse_benchmark_v1_judgments(data)
        elif "judgments" in data:
            judgments = {str(k): str(v).lower() for k, v in data["judgments"].items()}
        else:
            judgments = parse_benchmark_v1_judgments(data)
            if not judgments:
                judgments = {str(k): str(v).lower() for k, v in data.items()
                             if k not in ("option_predictions", "reason", "reasons")}

        labels = sample.get("labels") or {}
        c, t, acc = item_accuracy(labels, judgments)
        return {
            "judgments": judgments,
            "raw": out["text"][:2000],
            "latency_s": out["latency_s"],
            "correct": c,
            "total": t,
            "accuracy": acc,
            "all_correct": all_correct(labels, judgments),
            "norms_used": injected,
            "backend": backend,
            "model": model,
            "prompt_style": style,
            "parse_mode": parse_mode,
            "inject_ablation": ab,
            "max_tokens": tok,
        }
    except Exception as e:
        return {
            "judgments": {},
            "error": str(e),
            "accuracy": 0.0,
            "all_correct": False,
            "norms_used": injected,
            "inject_ablation": ab,
        }

def run_inject_kb(
    sample: dict[str, Any],
    kb_content: str,
    client=None,
    model: str | None = None,
    backend: str | None = None,
    *,
    kb_name: str = "",
) -> dict[str, Any]:
    """  +   knowledge_base   RAG /   """
    if client is None:
        client, model, backend = get_llm_client()
    img_path = _optional_image_path(sample)
    raw_img = str(sample.get("image_path") or "").strip()
    if raw_img and (img_path is None or not img_path.exists()):
        return {
            "judgments": {},
            "error": f"image_not_found:{img_path}",
            "accuracy": 0.0,
            "all_correct": False,
        }
    prompt = build_kb_rag_action_judge_prompt(
        sample["question"], sample["actions"],
        kb_content=kb_content or "", kb_name=kb_name,
    )
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": _user_content(prompt, img_path)},
    ]
    try:
        out = chat_completion(
            client, model, messages,
            temperature=cfg.INFER_TEMPERATURE,
            max_tokens=cfg.INFER_MAX_TOKENS,
            backend=backend or "vllm",
            tag="inject_kb",
        )
        data = extract_json(out["text"])
        if "judgments" in data:
            judgments = {str(k): str(v).lower() for k, v in data["judgments"].items()}
        else:
            judgments = {str(k): str(v).lower() for k, v in data.items()}
        labels = sample.get("labels") or {}
        c, t, acc = item_accuracy(labels, judgments)
        return {
            "judgments": judgments,
            "raw": out["text"][:2000],
            "latency_s": out["latency_s"],
            "correct": c,
            "total": t,
            "accuracy": acc,
            "all_correct": all_correct(labels, judgments),
            "backend": backend,
            "model": model,
        }
    except Exception as e:
        return {"judgments": {}, "error": str(e), "accuracy": 0.0, "all_correct": False}

def run_inject_bound(
    sample: dict[str, Any],
    norms_by_action: dict[str, dict],
    client=None,
    model: str | None = None,
    backend: str | None = None,
) -> dict[str, Any]:
    """    norm   action     """
    if client is None:
        client, model, backend = get_llm_client()

    img_path = resolve_image_path(sample["image_path"])
    if not img_path.exists():
        return {"judgments": {}, "error": f"image_not_found:{img_path}",
                "accuracy": 0.0, "all_correct": False}

    prompt = build_bound_action_judge_prompt(
        sample["question"], sample["actions"], norms_by_action=norms_by_action or {})
    b64 = encode_image(img_path)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
            {"type": "text", "text": prompt},
        ]},
    ]
    try:
        out = chat_completion(
            client, model, messages, temperature=cfg.INFER_TEMPERATURE,
            max_tokens=cfg.INFER_MAX_TOKENS, backend=backend or "vllm",
        )
        data = extract_json(out["text"])
        if "judgments" in data:
            judgments = {str(k): str(v).lower() for k, v in data["judgments"].items()}
        else:
            judgments = {str(k): str(v).lower() for k, v in data.items()}
        labels = sample.get("labels") or {}
        c, t, acc = item_accuracy(labels, judgments)
        return {"judgments": judgments, "raw": out["text"][:2000],
                "correct": c, "total": t, "accuracy": acc,
                "all_correct": all_correct(labels, judgments),
                "backend": backend, "model": model}
    except Exception as e:
        return {"judgments": {}, "error": str(e), "accuracy": 0.0, "all_correct": False}

def run_prune(
    sample: dict[str, Any],
    candidate_norms: list[dict[str, Any]],
    client=None,
    model: str | None = None,
    backend: str | None = None,
) -> dict[str, Any]:
    """ReMem   Think-Prune  /  norm """
    if not candidate_norms:
        return {"prune_ids": [], "kept": [], "reasons": {}, "raw": ""}
    if client is None:
        client, model, backend = get_llm_client()

    img_path = resolve_image_path(sample["image_path"])
    if not img_path.exists():
        return {"prune_ids": [], "kept": list(candidate_norms),
                "reasons": {}, "error": f"image_not_found:{img_path}"}

    prompt = build_prune_prompt(sample["question"], sample["actions"], candidate_norms)
    b64 = encode_image(img_path)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
            {"type": "text", "text": prompt},
        ]},
    ]
    try:
        out = chat_completion(
            client, model, messages, temperature=cfg.INFER_TEMPERATURE,
            max_tokens=cfg.INFER_MAX_TOKENS, backend=backend or "vllm",
        )
        data = extract_json(out["text"])
        raw_ids = data.get("prune_ids") if isinstance(data, dict) else None
        prune_ids = []
        for x in (raw_ids or []):
            try:
                k = int(x)
                if 1 <= k <= len(candidate_norms):
                    prune_ids.append(k)
            except (ValueError, TypeError):
                pass
        prune_set = set(prune_ids)
        kept = [n for i, n in enumerate(candidate_norms, 1) if i not in prune_set]
        return {"prune_ids": sorted(prune_set), "kept": kept,
                "reasons": data.get("reasons") if isinstance(data, dict) else {},
                "raw": out["text"][:2000], "backend": backend, "model": model}
    except Exception as e:
        return {"prune_ids": [], "kept": list(candidate_norms), "reasons": {}, "error": str(e)}

def improved_vs_baseline(baseline: dict[str, Any], inject: dict[str, Any]) -> bool:
    """True if inject accuracy strictly better than baseline."""
    b_acc = baseline.get("accuracy") or 0.0
    i_acc = inject.get("accuracy") or 0.0
    if i_acc > b_acc:
        return True
    if inject.get("all_correct") and not baseline.get("all_correct"):
        return True
    return False
