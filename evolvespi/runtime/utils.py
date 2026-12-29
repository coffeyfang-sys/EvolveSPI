from __future__ import annotations

import base64
import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any

from openai import OpenAI

from . import config as cfg

_vllm_rr_lock = threading.Lock()
_vllm_rr_idx = 0
_vllm_alive_cache: dict[str, tuple[bool, float]] = {}
_VLLM_ALIVE_TTL = 30.0  #

_tl = threading.local()

def set_pinned_vllm_url(url: str | None) -> None:
    """  pin   vLLM url None   pin   round-robin   """
    _tl.pinned_url = url

def get_pinned_vllm_url() -> str | None:
    return getattr(_tl, "pinned_url", None)

def extract_json(text: str) -> dict:
    """Robust JSON extraction from LLM output."""
    if text is None:
        raise ValueError(" ")

    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*)", text, re.DOTALL)
    if fence:
        try:
            return json.JSONDecoder().raw_decode(fence.group(1).strip())[0]
        except json.JSONDecodeError:
            pass

    if text.startswith("{"):
        try:
            return json.JSONDecoder().raw_decode(text)[0]
        except json.JSONDecodeError:
            pass

    markers = [
        '"judgments"', '"norm"', '"norms"', '"operations"',
        '"summary"', '"edits"', '"norm_text"',
    ]
    start = -1
    for marker in markers:
        idx = text.rfind(marker)
        if idx < 0:
            continue
        brace = text.rfind("{", 0, idx)
        if brace >= 0 and (start < 0 or brace < start):
            start = brace
    if start < 0:
        start = text.find("{")

    if start < 0:
        raise ValueError(f"  JSON: {text[:200]}")

    try:
        return json.JSONDecoder().raw_decode(text[start:])[0]
    except json.JSONDecodeError as e:
        raise ValueError(f"  JSON: {text[:200]}") from e

def safe_sample_id_filename(sample_id: str) -> str:
    """Filesystem-safe name for sample_id (colons and slashes)."""
    return str(sample_id).replace(":", "_").replace("/", "__")

def encode_image(image_path: Path) -> str:
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")

def _probe_vllm(base_url: str) -> bool:
    import urllib.error
    import urllib.request

    url = base_url.rstrip("/") + "/models"
    try:
        with urllib.request.urlopen(url, timeout=3) as resp:
            return resp.status == 200
    except (urllib.error.URLError, TimeoutError, OSError):
        return False

def vllm_reachable(base_url: str | None = None) -> bool:
    """  URL       VLLM_BASE_URLS   True

    JUDGE_BACKEND=rightapi   vLLM   URL
    """
    if base_url is None:
        judge = (os.environ.get("JUDGE_BACKEND") or "").strip().lower()
        if judge in ("rightapi", "right", "opus", "claude", "gpt", "openrouter", "or"):
            return True
    if base_url is not None:
        return _probe_vllm(base_url)
    return bool(list_reachable_vllm_urls())

def list_vllm_urls() -> list[str]:
    urls = getattr(cfg, "VLLM_BASE_URLS", None) or [cfg.VLLM_BASE_URL]
    return [u.rstrip("/") for u in urls if u]

def list_reachable_vllm_urls(*, force: bool = False) -> list[str]:
    """  TTL     worker   """
    now = time.time()
    alive: list[str] = []
    for u in list_vllm_urls():
        cached = _vllm_alive_cache.get(u)
        if not force and cached and (now - cached[1]) < _VLLM_ALIVE_TTL:
            if cached[0]:
                alive.append(u)
            continue
        ok = _probe_vllm(u)
        _vllm_alive_cache[u] = (ok, now)
        if ok:
            alive.append(u)
    return alive

def pick_vllm_base_url() -> str | None:
    """  round-robin

      pin   set_pinned_vllm_url     pinned url
      round-robin——  retr_evo   A1/A2/A3   vLLM
    """
    global _vllm_rr_idx
    pinned = get_pinned_vllm_url()
    if pinned:
        urls = list_reachable_vllm_urls()
        if pinned.rstrip("/") in {u.rstrip("/") for u in urls} or _probe_vllm(pinned):
            return pinned.rstrip("/")
        return None
    urls = list_reachable_vllm_urls()
    if not urls:
        return None
    with _vllm_rr_lock:
        url = urls[_vllm_rr_idx % len(urls)]
        _vllm_rr_idx += 1
        return url

def vllm_pool_workers(per_endpoint: int = 6, cap: int = 24) -> int:
    """  ThreadPool worker   """
    n = max(1, len(list_reachable_vllm_urls()) or 1)
    return max(8, min(cap, n * per_endpoint))

def get_llm_client(*, prefer_vllm: bool = True) -> tuple[OpenAI, str, str]:
    """Return (client, model_name, backend).   round-robin

    JUDGE_BACKEND=rightapi   RightAPI JUDGE_MODEL   vLLM
      Qwen3-VL-8B
    """
    judge = (os.environ.get("JUDGE_BACKEND") or "").strip().lower()
    if judge in ("rightapi", "right", "opus", "claude", "gpt"):
        model = (
            (os.environ.get("JUDGE_MODEL") or "").strip()
            or (os.environ.get("RIGHTAPI_MODEL") or "").strip()
            or None
        )
        return _rightapi_client(model_override=model)
    if judge in ("openrouter", "or"):
        return _openrouter_client()

    if prefer_vllm:
        url = pick_vllm_base_url()
        if url:
            return OpenAI(api_key="EMPTY", base_url=url, timeout=180.0), cfg.VLLM_MODEL, "vllm"

    if cfg.LOCAL_ONLY:
        raise RuntimeError(
            f"vLLM   urls={list_vllm_urls()}   vLLM   "
            "  DashScope "
        )

    api_key = os.environ.get("LLM_API_KEY", "")
    if not api_key:
        raise RuntimeError(
            "vLLM   LLM_API_KEY "
            "  vLLM   export LLM_API_KEY=..."
        )
    client = OpenAI(api_key=api_key, base_url=cfg.DASHSCOPE_BASE_URL, timeout=180.0)
    return client, cfg.API_VLM_MODEL, "api"

def _rightapi_default_base_for_model(model: str) -> str:
    """RightAPI   BaseUrl   https://docs.rightapi.ai/docs/rc_quick_start/models

    - gpt-* / codex-* / *sol* → codex
    - gemini-* → gemini
    - claude-* → claude-aws
    """
    m = (model or "").strip().lower()
    if m.startswith("gemini-") or "gemini" in m:
        return "https://www.rightapi.ai/gemini/v1"
    if m.startswith("gpt-") or m.startswith("codex-") or "luna" in m or "terra" in m or "sol" in m:
        return "https://www.rightapi.ai/codex/v1"
    return "https://www.rightapi.ai/claude-aws/v1"

def _rightapi_client(model_override: str | None = None) -> tuple[OpenAI, str, str]:
    """RightCode / rightapi.ai   BaseUrl +     /   agent

      codex   gpt-5.6-luna claude-aws   503 memory overloaded
      RIGHT_CODES_BASE / AGENT_MODEL   model_override     JUDGE_MODEL
    """
    model = (
        (model_override or "").strip()
        or os.environ.get("AGENT_MODEL")
        or os.environ.get("RIGHTAPI_MODEL")
        or os.environ.get("NORM_GEN_MODEL")
        or "gpt-5.6-luna"
    )
    base = (
        os.environ.get("RIGHT_CODES_BASE")
        or os.environ.get("RIGHTAPI_BASE")
        or _rightapi_default_base_for_model(model)
    )
    key = (
        os.environ.get("RIGHT_CODES_KEY")
        or os.environ.get("LLM_API_KEY")
        or os.environ.get("RIGHT_CODE_API_KEY")
        or "YOUR_API_KEY"
    )
    return OpenAI(api_key=key, base_url=base, timeout=180.0), model, "rightapi"

def _openrouter_client() -> tuple[OpenAI, str, str]:
    """OpenRouter     VLM Qwen3-VL     RightAPI / DashScope """
    key = (os.environ.get("OPENROUTER_API_KEY") or os.environ.get("OPENROUTER_KEY") or "").strip()
    if not key:
        raise RuntimeError("JUDGE_BACKEND=openrouter   OPENROUTER_API_KEY")
    model = (
        (os.environ.get("JUDGE_MODEL") or "").strip()
        or (os.environ.get("OPENROUTER_MODEL") or "").strip()
        or "qwen/qwen3-vl-30b-a3b-instruct"
    )
    base = (os.environ.get("OPENROUTER_BASE_URL") or "https://openrouter.ai/api/v1").strip()
    return OpenAI(api_key=key, base_url=base, timeout=180.0), model, "openrouter"

def get_agent_client() -> tuple[OpenAI, str, str]:
    """  /   Agent   client   MAP   gate   path mutate…

      RightAPI codex/gpt-5.6-luna   / norm   get_llm_client()   vLLM
    AGENT_BACKEND=vllm     vLLM   tool calling
    AGENT_BACKEND=deepseek   DeepSeek   RightAPI
    """
    backend = (os.environ.get("AGENT_BACKEND") or "rightapi").strip().lower()
    if backend in ("vllm", "local"):
        url = pick_vllm_base_url()
        if not url:
            raise RuntimeError("AGENT_BACKEND=vllm   vLLM")
        return OpenAI(api_key="EMPTY", base_url=url, timeout=180.0), cfg.VLLM_MODEL, "vllm"
    if backend in ("deepseek", "ds"):
        key = (os.environ.get("LLM_API_KEY") or "").strip()
        if not key:
            raise RuntimeError("AGENT_BACKEND=deepseek   LLM_API_KEY")
        model = (os.environ.get("DEEPSEEK_MODEL") or "deepseek-chat").strip()
        base = (os.environ.get("DEEPSEEK_BASE_URL") or "https://api.deepseek.com").strip()
        return OpenAI(api_key=key, base_url=base, timeout=180.0), model, "deepseek"
    return _rightapi_client()

def get_text_client() -> tuple[OpenAI, str, str]:
    """  client

    - NORM_GEN_BACKEND=rightapi|opus → RightAPI
    -   vLLM norm     get_llm_client
      /   get_agent_client()
    """
    backend = (os.environ.get("NORM_GEN_BACKEND") or "").strip().lower()
    if backend in ("rightapi", "right", "opus", "claude"):
        return _rightapi_client()

    url = pick_vllm_base_url()
    if url:
        return OpenAI(api_key="EMPTY", base_url=url, timeout=180.0), cfg.VLLM_MODEL, "vllm"

    if cfg.LOCAL_ONLY:
        raise RuntimeError(
            f"vLLM   urls={list_vllm_urls()} "
            "  vLLM  /  get_agent_client()   AGENT_BACKEND=rightapi "
        )

    api_key = os.environ.get("LLM_API_KEY", "")
    if api_key:
        return OpenAI(api_key=api_key, base_url=cfg.DASHSCOPE_BASE_URL), cfg.API_TEXT_MODEL, "api"
    raise RuntimeError("  vLLM / get_agent_client(RightAPI) / LLM_API_KEY")

def _sanitize_messages_for_log(messages: list[dict], max_chars: int = 4000) -> list[dict]:
    """  base64       """
    out: list[dict] = []
    for m in messages:
        role = m.get("role", "")
        content = m.get("content")
        if isinstance(content, list):
            parts = []
            for p in content:
                if not isinstance(p, dict):
                    parts.append(str(p)[:200])
                    continue
                if p.get("type") == "image_url" or "image" in p:
                    parts.append({"type": "image", "note": "[image omitted]"})
                elif p.get("type") == "text":
                    t = p.get("text") or ""
                    parts.append({"type": "text", "text": t[:max_chars]})
                else:
                    parts.append({k: (str(v)[:200] if k != "type" else v) for k, v in p.items()})
            out.append({"role": role, "content": parts})
        else:
            t = str(content or "")
            out.append({"role": role, "content": t[:max_chars]})
    return out

def _llm_log_path() -> Path | None:
    """AGENTLOOP_LOG_LLM=0       AGENTLOOP_LLM_LOG   """
    if os.environ.get("AGENTLOOP_LOG_LLM", "1") == "0":
        return None
    raw = os.environ.get("AGENTLOOP_LLM_LOG", "").strip()
    if raw:
        return Path(raw)
    default = (
        Path(__file__).resolve().parents[1]
        / "norm_evolve_curriculum/scene622/outer_loop/sandboxes/norm_gen/output/llm_interactions.jsonl"
    )
    try:
        default.parent.mkdir(parents=True, exist_ok=True)
        return default
    except OSError:
        return Path("/tmp/llm_interactions.jsonl")

def _append_llm_interaction(rec: dict) -> None:
    path = _llm_log_path()
    if path is None:
        return
    try:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
    except OSError:
        pass

def _clamp_max_tokens(requested: int) -> int:
    """vLLM max_tokens + prompt(+ )   --max-model-len

      held-out   maxlen=8192   8192     400
      VLLM_CTX_RESERVE   6144  +prompt
    """
    req = max(1, int(requested or 0))
    ctx = int(os.environ.get("VLLM_MAX_MODEL_LEN") or "16384")
    reserve = int(os.environ.get("VLLM_CTX_RESERVE") or "6144")
    cap = max(256, ctx - max(512, reserve))
    return min(req, cap)

_BILLING_DEAD = False
_BILLING_MARKERS = (
    " ", "insufficient", "quota", "arrearage", "payment required",
    "invalid api key", "invalid_api_key", "unauthorized",
)

def billing_dead() -> bool:
    return _BILLING_DEAD

def _looks_like_billing(err: str) -> bool:
    e = (err or "")
    el = e.lower()
    if " " in e or "403" in e:
        return True
    return any(k in el for k in _BILLING_MARKERS)

def mark_billing_dead(msg: str) -> None:
    """ /    RightAPI """
    global _BILLING_DEAD
    if _BILLING_DEAD:
        return
    _BILLING_DEAD = True
    print(f"[billing] abort further RightAPI calls: {str(msg)[:240]}", flush=True)

def raise_if_billing_dead() -> None:
    if _BILLING_DEAD:
        raise SystemExit("RightAPI billing/auth abort —    /403 ")

def judge_omit_temperature(model: str | None = None) -> bool:
    """  RightAPI   temperature

    -   JUDGE_OMIT_TEMPERATURE=1
    - claude-sonnet-5-5   does not support non-default temperature
    """
    if (os.environ.get("JUDGE_OMIT_TEMPERATURE") or "").strip().lower() in (
        "1", "true", "yes", "on",
    ):
        return True
    m = (model or os.environ.get("JUDGE_MODEL") or os.environ.get("RIGHTAPI_MODEL") or "").lower()
    return "sonnet-5-5" in m

def judge_use_voted() -> bool:
    """3-temp   JUDGE_VOTED=0 / CLOSED_EVO_SINGLE_JUDGE=1   """
    raw = (os.environ.get("JUDGE_VOTED") or "").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return False
    if (os.environ.get("CLOSED_EVO_SINGLE_JUDGE") or "").strip().lower() in (
        "1", "true", "yes", "on",
    ):
        return False
    return True

def chat_completion(
    client: OpenAI,
    model: str,
    messages: list[dict],
    *,
    temperature: float = 0.0,
    max_tokens: int = 4096,
    backend: str = "vllm",
    tag: str = "",
    enable_thinking: bool = False,
) -> dict[str, Any]:
    if billing_dead():
        raise RuntimeError("BILLING_ABORT: RightAPI    /403 ")
    t0 = time.time()
    max_tokens = _clamp_max_tokens(max_tokens)
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
    }
    if not judge_omit_temperature(model):
        kwargs["temperature"] = temperature
    elif tag and not getattr(chat_completion, "_omit_temp_logged", False):
        print(f"[chat_completion] omit temperature for model={model} (single-default)", flush=True)
        chat_completion._omit_temp_logged = True  # type: ignore[attr-defined]
    if backend == "vllm":
        kwargs["extra_body"] = {
            "chat_template_kwargs": {"enable_thinking": bool(enable_thinking)}
        }

    base_url = str(getattr(client, "base_url", "") or "")
    err = None
    text = ""
    thinking = ""
    try:
        _req_to = float(os.environ.get("LLM_REQUEST_TIMEOUT", "120"))
        resp = client.chat.completions.create(**kwargs, timeout=_req_to)
        msg = resp.choices[0].message
        text = msg.content or ""
        thinking = (
            getattr(msg, "reasoning_content", None)
            or getattr(msg, "reasoning", None)
            or ""
        )
        if not thinking and isinstance(text, str) and "</think>" in text:
            pre, _, post = text.partition("</think>")
            thinking = pre.replace("<think>", "").strip()
            text = post.strip()
    except Exception as e:
        err = f"{type(e).__name__}: {e}"
        if backend in ("rightapi", "right", "opus", "claude", "gpt") or _looks_like_billing(err):
            if _looks_like_billing(err):
                mark_billing_dead(err)
        raise
    finally:
        lat = round(time.time() - t0, 3)
        _append_llm_interaction({
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "tag": tag,
            "backend": backend,
            "model": model,
            "base_url": base_url,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "enable_thinking": bool(enable_thinking),
            "latency_s": lat,
            "messages": _sanitize_messages_for_log(messages),
            "response": (text[:12000] if text else ""),
            "thinking": (str(thinking)[:12000] if thinking else ""),
            "error": err,
        })

    return {
        "text": text,
        "thinking": str(thinking or ""),
        "latency_s": round(time.time() - t0, 3),
    }

def item_accuracy(labels: dict, judgments: dict) -> tuple[int, int, float]:
    correct, total = 0, 0
    for aid, gt in labels.items():
        total += 1
        pred = judgments.get(str(aid), judgments.get(aid, "")).lower()
        if pred == str(gt).lower():
            correct += 1
    acc = round(correct / total, 4) if total else 0.0
    return correct, total, acc

def all_correct(labels: dict, judgments: dict) -> bool:
    c, t, _ = item_accuracy(labels, judgments)
    return t > 0 and c == t

def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

def load_json(path: Path) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)
