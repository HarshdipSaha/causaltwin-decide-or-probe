"""Verdict card: structured JSON first, prose second. Prose is written by Groq but must pass checks in code
(every number must exist in the verdict) and falls back to a template."""
from __future__ import annotations

import re

from .llm import groq_chat


def verdict_card(case: dict) -> dict:
    d = case["decision"]
    return {
        "kind": d["kind"],
        "fix": d["fix_text"],
        "failure_before": round(case["p_nothing"], 2),
        "failure_after_model": round(d["p_weighted"], 2),
        "worst_world": round(d["p_worst"], 2),
        "worlds_ok": f'{d["k_ok"]}/{d["n_worlds"]}',
        "probes": case["probes"],
        "note": case.get("note_text"),
        "note_target_guess": case.get("note_guess"),
        "veto": case.get("veto"),
    }


def template_text(v: dict) -> str:
    if v["kind"] == "ABSTAIN":
        return ("No fix I can trust yet. The rack is likely to fail (about "
                f'{v["failure_before"]:.0%} if nothing changes) and no candidate passed the model checks.')
    tag = (" Model checks use weighted risk across all worlds and worst-risk/no-harm checks for worlds with at least 5% weight "
           "(all worlds if none reaches that cutoff). This is not a safety guarantee."
           if v["kind"] == "DECIDE" else " This did not pass the model checks; treat it as an uncertain best guess.")
    probe = f' I ran {len(v["probes"])} short test(s) first.' if v["probes"] else ""
    return (f'{v["fix"]}. Failure risk goes from about {v["failure_before"]:.0%} to about {v["failure_after_model"]:.0%} '
            f'(worst checked explanation: {v["worst_world"]:.0%}).{probe}{tag}')


def _numbers(text):
    return set(re.findall(r"\d+(?:\.\d+)?", text))


def narrate(v: dict) -> tuple[str, bool]:
    """Returns (text, used_llm). Falls back to the template if the LLM adds a number that is not in the card."""
    base = template_text(v)
    allowed = _numbers(str(v)) | _numbers(base) | {str(round(x * 100)) for x in (v["failure_before"], v["failure_after_model"], v["worst_world"])}
    try:
        txt = groq_chat("Rewrite this control-room verdict as 2 short plain sentences for an operator. Keep every number "
                        "exactly as given, add no new numbers and no new claims.\n\n" + base, temperature=0.3, max_tokens=400,
                        tag="narrate")
    except Exception:
        return base, False
    if not txt or not _numbers(txt) <= allowed:
        return base, False
    return txt.strip(), True
