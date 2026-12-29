from __future__ import annotations

from pathlib import Path
from typing import Any

from . import config as cfg
from .prompts import (
    SYSTEM_PROMPT,
    build_action_judge_prompt,
    build_benchmark_v1_baseline_prompt,
    parse_benchmark_v1_judgments,
)
from .utils import (
    all_correct,
    chat_completion,
    encode_image,
    extract_json,
    get_llm_client,
    item_accuracy,
)

def resolve_image_path(relative: str) -> Path:
    return cfg.ROBOTEQ_IMAGES / relative

def facet_image_path(record: dict[str, Any], sid: str | None = None) -> str:
    """  facet/case   image_path   Robot-EQ

    -   image_path →
    -   sample_id   Robot-EQ   train:idx:images/xxx.jpg
       ** **    "" SocialIQA
      sid     inject   image_not_found
    """
    raw = str(record.get("image_path") or "").strip()
    if raw:
        return raw
    sid = sid if sid is not None else str(record.get("sample_id") or "")
    if sid.count(":") < 2:
        return ""
    guess = sid.split(":", 2)[-1].strip()
    if not guess:
        return ""
    gl = guess.lower()
    if "/" not in guess and not gl.endswith(
        (".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp")
    ):
        return ""
    p = Path(guess)
    if p.is_file():
        return guess
    p2 = resolve_image_path(guess)
    return guess if p2.is_file() else ""

def _optional_image_path(sample: dict[str, Any]) -> Path | None:
    """  image_path →   SocialIQA     → None   """
    raw = str(sample.get("image_path") or "").strip()
    if not raw:
        return None
    p = Path(raw)
    if p.is_file():
        return p
    p2 = resolve_image_path(raw)
    return p2 if p2.is_file() else p2  # may not exist

def _user_content(prompt: str, img_path: Path | None) -> list[dict[str, Any]]:
    if img_path is not None and img_path.exists():
        return [
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{encode_image(img_path)}"},
            },
            {"type": "text", "text": prompt},
        ]
    return [{"type": "text", "text": prompt}]

def run_baseline(
    sample: dict[str, Any],
    client=None,
    model: str | None = None,
    backend: str | None = None,
    *,
    prompt_style: str = "default",
    max_tokens: int | None = None,
) -> dict[str, Any]:
    """Run hard inference on one sample. Returns judgments + accuracy."""
    if client is None:
        client, model, backend = get_llm_client()

    raw_img = str(sample.get("image_path") or "").strip()
    img_path = _optional_image_path(sample)
    if raw_img and (img_path is None or not img_path.exists()):
        return {
            "judgments": {},
            "error": f"image_not_found:{img_path}",
            "accuracy": 0.0,
            "all_correct": False,
        }

    style = (prompt_style or "default").strip().lower()
    if style in ("benchmark_v1", "bench_v1", " "):
        prompt = build_benchmark_v1_baseline_prompt(sample["question"], sample["actions"])
        messages = [
            {
                "role": "user",
                "content": _user_content(prompt, img_path),
            },
        ]
    else:
        prompt = build_action_judge_prompt(sample["question"], sample["actions"])
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": _user_content(prompt, img_path),
            },
        ]

    tok = int(max_tokens) if max_tokens else int(cfg.INFER_MAX_TOKENS)
    try:
        out = chat_completion(
            client,
            model,
            messages,
            temperature=cfg.INFER_TEMPERATURE,
            max_tokens=tok,
            backend=backend or "vllm",
        )
        data = extract_json(out["text"])
        if style in ("benchmark_v1", "bench_v1", " "):
            judgments = parse_benchmark_v1_judgments(data)
        elif "judgments" in data:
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
            "prompt_style": style,
            "max_tokens": tok,
        }
    except Exception as e:
        return {
            "judgments": {},
            "error": str(e),
            "accuracy": 0.0,
            "all_correct": False,
            "prompt_style": style,
        }
