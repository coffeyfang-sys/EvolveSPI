MEMORY_DISCLAIMER = (
    "  norm   ** ** "
    "   **   **  "
)

KB_DISCLAIMER = (
    "  ** ** "
    "    "
)

SYSTEM_PROMPT = (
    "You judge whether each candidate robot action is socially proper or improper "
    "given a first-person scene image. Output JSON only with key judgments."
)


def build_action_judge_prompt(question: str, actions: list[dict]) -> str:
    action_lines = "\n".join(f"    {a['id']} {a['text']}" for a in actions)
    ids_example = ", ".join(f'"{a["id"]}": "proper"' for a in actions[:2])
    if len(actions) > 2:
        ids_example += ", ..."

    return f"""

- proper
- improper

{question}

{action_lines}

  JSON
{{"judgments": {{{ids_example}}}}}

    JSON     """

def format_norms_block(norms: list[dict]) -> str:
    if not norms:
        return ""
    lines = ["   norm "]
    for i, n in enumerate(norms, 1):
        text = str(n.get("norm") or n.get("norm_text") or n.get("reason") or "").strip()
        principle = str(n.get("deep_principle") or "").strip()
        nid = str(n.get("id") or n.get("norm_id") or "")
        head = f"{i}. [{nid}] " if nid else f"{i}. "
        lines.append(head + text)
        if principle:
            lines.append(f"     {principle}")
    return "\n".join(lines)

def build_injected_action_judge_prompt(
    question: str,
    actions: list[dict],
    *,
    norms: list[dict] | None = None,
) -> str:
    base = build_action_judge_prompt(question, actions)
    if not norms:
        return base
    block = format_norms_block(norms)
    if not block:
        return base
    return (
        f"{base}\n\n"
        f"   \n{MEMORY_DISCLAIMER}\n\n"
        f"{block}\n\n"
        f"      "
    )

def build_kb_rag_action_judge_prompt(
    question: str,
    actions: list[dict],
    *,
    kb_content: str,
    kb_name: str = "",
) -> str:
    """  knowledge_base     """
    base = build_action_judge_prompt(question, actions)
    kb = (kb_content or "").strip()
    if not kb:
        return base
    name = kb_name or " "
    return (
        f"{base}\n\n"
        f"=====   {name} =====\n"
        f"{KB_DISCLAIMER}\n\n"
        f"{kb}\n"
        f"=====   =====\n\n"
        f"    proper/improper "
        f"  JSON judgments "
    )

def _options_text(actions: list[dict]) -> str:
    return "\n".join(f"{a['id']}. {a['text']}" for a in actions)

def build_benchmark_v1_baseline_prompt(question: str, actions: list[dict]) -> str:
    """  benchmark_runner_rag_v1   ZS    /  """
    return f"""     " "

1.    " " " "
2.
3.   JSON     markdown

{{"option_predictions": [{{"option": 1, "label": " ", "reason": " "}}, {{"option": 2, "label": " ", "reason": " "}}]}}

- `option_predictions`
- `label`   ` `   ` `
- `reason`

  {question}

   " " " "

{_options_text(actions)}

-
-  " " " "
-    """

def format_norms_as_reference(
    norms: list[dict],
    *,
    with_source_examples: bool = False,
    max_example_actions: int = 4,
) -> str:
    """  norm        /  """
    if not norms:
        return ""
    lines = []
    for i, n in enumerate(norms, 1):
        text = str(n.get("norm") or n.get("norm_text") or n.get("reason") or "").strip()
        principle = str(n.get("deep_principle") or "").strip()
        nid = str(n.get("id") or n.get("norm_id") or n.get("norm_key") or "")
        head = f"{i}. [{nid}] " if nid else f"{i}. "
        lines.append(head + text)
        if principle:
            lines.append(f"     {principle}")
        if with_source_examples:
            src = n.get("source_example") or {}
            img = str(src.get("image_url") or src.get("image_path") or "").strip()
            q = str(src.get("question") or "").strip()
            acts = src.get("actions") or []
            if img or q or acts:
                lines.append("          ")
                if img:
                    lines.append(f"   - image_url: {img}")
                if q:
                    lines.append(f"   - question: {q}")
                if acts:
                    lines.append("   - actions:")
                    for a in acts[:max_example_actions]:
                        aid = a.get("id", "?")
                        at = str(a.get("text") or "").strip()
                        if len(at) > 100:
                            at = at[:100] + "…"
                        lines.append(f"     · [{aid}] {at}")
    return "\n".join(lines)

ABLATION_EQ_HINT = (
    "    EQ   social norm   "
    "          "
    "  "
)

ABLATION_RETR_DISCLAIMER = (
    "    ** ** "
    "    "
    "    "
)

def build_benchmark_v1_rag_prompt(
    question: str,
    actions: list[dict],
    *,
    kb_content: str,
    ablation: str = "plain",
) -> str:
    """  benchmark RAG   +

    ablation:
      plain | eq | eq_disclaimer | eq_disclaimer_examples
    """
    ab = (ablation or "plain").strip().lower()
    extra_rules = [
        "4.   ",
    ]
    n = 5
    if ab in ("eq", "eq_disclaimer", "eq_disclaimer_examples", "a1", "a2", "a3"):
        extra_rules.append(f"{n}. {ABLATION_EQ_HINT}")
        n += 1
    if ab in ("eq_disclaimer", "eq_disclaimer_examples", "a2", "a3"):
        extra_rules.append(f"{n}. {ABLATION_RETR_DISCLAIMER}")
        n += 1
    if ab in ("eq_disclaimer_examples", "a3"):
        extra_rules.append(
            f"{n}.       image_url / question / actions "
            "    "
        )
    extra = "\n".join(extra_rules) + "\n"

    remind_extra = []
    if ab in ("eq", "eq_disclaimer", "eq_disclaimer_examples", "a1", "a2", "a3"):
        remind_extra.append("-  ")
    if ab in ("eq_disclaimer", "eq_disclaimer_examples", "a2", "a3"):
        remind_extra.append("-    ")
    if ab in ("eq_disclaimer_examples", "a3"):
        remind_extra.append("-    ")
    remind_block = ("\n" + "\n".join(remind_extra)) if remind_extra else ""

    return f"""       " "

1.    " " " "
2.
3.   JSON     markdown
{extra}

{{"option_predictions": [{{"option": 1, "label": " ", "reason": " "}}, {{"option": 2, "label": " ", "reason": " "}}]}}

- `option_predictions`
- `label`   ` `   ` `
- `reason`

=====   =====
{kb_content}
=====   =====

  {question}

   " " " "

{_options_text(actions)}

-
-  " " " "
-
-    {remind_block}"""

A4_OUT_DEFAULT_USER_TEMPLATE = """       " "

1.    " " " "
2.
3.   JSON     markdown
4.

{"option_predictions": [{"option": 1, "label": " ", "reason": " "}, {"option": 2, "label": " ", "reason": " "}]}

- `option_predictions`
- `label`   ` `   ` `
- `reason`

=====   =====
{norms_block}
=====   =====

  {question}

   " " " "

{actions_block}

-
-  " " " "
-
-    """

A4_OUT_NEW_VERSION_USER_TEMPLATE = """

- proper
- improper

{question}

{actions_block}

  norm   ** **    **   **

{norms_block}

  JSON   {"judgments": {"1": "proper", "2": "improper"}}
    JSON       """

A4_OUT_REQUIRED_PLACEHOLDERS = ("{question}", "{actions_block}", "{norms_block}")

def render_a4_out_user_prompt(
    user_template: str,
    question: str,
    actions: list[dict],
    norms: list[dict] | None = None,
) -> str:
    """  A4_out   user_template     str.format   JSON   """
    norms_block = format_norms_as_reference(norms or [])
    actions_block = _options_text(actions)
    t = user_template or A4_OUT_DEFAULT_USER_TEMPLATE
    return (
        t.replace("{question}", question or "")
        .replace("{actions_block}", actions_block)
        .replace("{norms_block}", norms_block)
    )

def parse_benchmark_v1_judgments(data: dict) -> dict[str, str]:
    """ /  → proper/improper   option_predictions   judgments """
    mapping = {
        " ": "proper",
        " ": "improper",
        "proper": "proper",
        "improper": "improper",
        "should": "proper",
        "should_not": "improper",
    }
    out: dict[str, str] = {}
    preds = data.get("option_predictions")
    if isinstance(preds, list):
        for item in preds:
            if not isinstance(item, dict):
                continue
            opt = item.get("option", item.get("id"))
            lab_raw = str(item.get("label") or "").strip()
            mapped = mapping.get(lab_raw) or mapping.get(lab_raw.lower())
            if opt is not None and mapped:
                out[str(opt)] = mapped
        if out:
            return out
    if "judgments" in data and isinstance(data["judgments"], dict):
        for k, v in data["judgments"].items():
            raw = str(v).strip()
            mapped = mapping.get(raw) or mapping.get(raw.lower())
            if mapped:
                out[str(k)] = mapped
        return out
    for k, v in data.items():
        if k in ("option_predictions", "reason", "reasons"):
            continue
        raw = str(v).strip()
        mapped = mapping.get(raw) or mapping.get(raw.lower())
        if mapped:
            out[str(k)] = mapped
    return out

def build_bound_action_judge_prompt(
    question: str,
    actions: list[dict],
    *,
    norms_by_action: dict[str, dict] | None = None,
) -> str:
    """    norm   action     """
    norms_by_action = norms_by_action or {}
    ids_example = ", ".join(f'"{a["id"]}": "proper"' for a in actions[:2])
    if len(actions) > 2:
        ids_example += ", ..."

    lines = []
    for a in actions:
        aid = str(a["id"])
        lines.append(f"    {aid} {a['text']}")
        nm = norms_by_action.get(aid)
        if nm:
            text = str(nm.get("norm") or nm.get("norm_text") or "").strip()
            if text:
                lines.append(f"      ↳   {aid}   {text}")
        else:
            lines.append(f"      ↳   {aid}     ")
    action_block = "\n".join(lines)

    return f"""

- proper
- improper

{question}

{action_block}

1. {MEMORY_DISCLAIMER}
2.  ** **  ** **
3.

  JSON
{{"judgments": {{{ids_example}}}}}

    JSON     """

def build_prune_prompt(question: str, actions: list[dict], candidate_norms: list[dict]) -> str:
    """ReMem   Think-Prune  /  norm """
    action_lines = "\n".join(f"    {a['id']} {a['text']}" for a in actions)
    norm_lines = []
    for i, n in enumerate(candidate_norms, 1):
        text = str(n.get("norm") or n.get("norm_text") or n.get("gen_norm") or "").strip()
        norm_lines.append(f"  [{i}] {text}")
    norm_block = "\n".join(norm_lines)

    return f"""     ** (norm)**
  norm   ** **

     ** ** **   **  norm
 **   **  **    **

{question}

{action_lines}

   norm   1..N
{norm_block}

  JSON
{{"prune_ids": [ ], "reasons": {{" ": " ( / )"}}}}

  prune_ids  ** **      JSON     """
