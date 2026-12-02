"""Maintenance notes: written by Groq from the true event, read by Jev (and by baseline readers)."""
from __future__ import annotations

import re

import numpy as np

from .llm import groq_chat, jev_ask
from .plant import MAINT_TARGETS, NODES, TARGET_NODE

DESC = {
    "chiller": "the chiller plant (condenser, evaporator, refrigerant, compressor)",
    "pump": "a chilled-water pump (impeller, seal, drive, differential pressure)",
    "fan": "a CRAH/CRAC air-handler fan (belts, bearings, filters, blower)",
    "heat_exchange": "rack-side airflow or a cooling coil (blanking panels, containment, coil fouling, floor tiles)",
}
OTHER = {k: [v for kk, v in DESC.items() if kk != k] for k in DESC}
STYLES = ["plain", "plain", "plain", "plain", "jargon", "jargon", "second", "second", "vague", "wrong"]
STYLE_TEXT = {
    "plain": "Write it plainly, naming the equipment and what you did.",
    "jargon": "Use abbreviations and shop-floor jargon (e.g. CH-2, P-1, dP, VFD, CRAH, EC, approach, delta-T).",
    "second": "Also mention in passing a second, unrelated piece of equipment that you only looked at and did NOT work on.",
    "vague": "Be vague: say that routine maintenance was carried out on the cooling plant, without naming the equipment.",
    "wrong": "Make a slip: name a different piece of equipment than the one you actually worked on (as a tired technician might).",
}
KEYS = ["chiller", "pump", "fan", "heat_exchange", "none_or_unclear"]


def style_for(seed):
    return STYLES[int(np.random.default_rng(seed + 31337).integers(0, len(STYLES)))]


def write_note(seed, target):
    """Groq writes the log entry from the true event only (it never sees the plant or any graph)."""
    style = style_for(seed)
    extra = ""
    if style in ("second", "wrong"):
        extra = f" The other equipment type to mention: {np.random.default_rng(seed).choice(OTHER[target])}."
    prompt = (f"You are a data-centre technician writing a short log entry (1-2 sentences, plain text, no markdown, "
              f"no quotes). Today you completed work on {DESC[target]}. {STYLE_TEXT[style]}{extra} "
              f"Do not mention sensors, causes or temperatures trends. Output only the log entry.")
    return groq_chat(prompt, temperature=0.9, max_tokens=500, tag=f"note{seed}"), style


# ----------------------------------------------------------------------------------------------- readers
def _pi_from_probs(pt: dict, p_done: float = 1.0):
    """pt: probabilities over KEYS. Returns pi over NODES + 'none'."""
    pi = {n: 0.0 for n in NODES + ["none"]}
    for k in MAINT_TARGETS:
        pi[TARGET_NODE[k]] += p_done * pt.get(k, 0.0)
    unclear = p_done * pt.get("none_or_unclear", 0.0)
    pi["none"] += 1.0 - p_done
    # unclear: spread across the 4 real targets and none
    for k in MAINT_TARGETS:
        pi[TARGET_NODE[k]] += unclear / 5
    pi["none"] += unclear / 5
    s = sum(pi.values())
    return {k: v / s for k, v in pi.items()}


def read_uniform(note=None):
    return {n: 1.0 / len(NODES + ["none"]) for n in NODES + ["none"]}


def read_true(target):
    return _pi_from_probs({target: 1.0})


KW = {
    "chiller": r"chiller|condenser|evaporator|refrigerant|compressor|\bCH-?\d|chilled water plant|leaving water",
    "pump": r"pump|impeller|seal|\bP-?\d\b|differential|\bdP\b|strainer",
    "fan": r"\bfan|crah|crac|belt|blower|bearing|air handler|filter",
    "heat_exchange": r"coil|blanking|containment|tile|airflow|rack|fouled|curtain|grille",
}


def read_keyword(note):
    c = {k: len(re.findall(v, note, flags=re.I)) for k, v in KW.items()}
    tot = sum(c.values())
    if tot == 0:
        return _pi_from_probs({"none_or_unclear": 1.0})
    return _pi_from_probs({k: v / tot for k, v in c.items()})


def read_groq(note):
    q = ("A data-centre log entry follows. Which part of the cooling plant did the completed work change? "
         "Answer with exactly one word from: chiller, pump, fan, heat_exchange, none. Use 'none' if no work was "
         "actually carried out or it cannot be told.\n\nLog entry: " + note)
    try:
        a = groq_chat(q, temperature=0.0, max_tokens=300, tag="reader").strip().lower()
    except RuntimeError:
        return read_uniform()
    t = next((k for k in MAINT_TARGETS if k in a), None)
    if t is None:
        return _pi_from_probs({"none_or_unclear": 1.0})
    return _pi_from_probs({k: (0.85 if k == t else 0.05) for k in MAINT_TARGETS})


JEV_CRITERIA = {
    "chiller": "The chiller plant: condenser, evaporator, refrigerant, compressor, chilled-water production",
    "pump": "Chilled-water pumps: impeller, seal, drive, loop differential pressure, strainers on the pump loop",
    "fan": "CRAH/CRAC air-handler fans: belts, bearings, filters, blower, fan speed controller",
    "heat_exchange": "Rack-side airflow or cooling coils: blanking panels, containment, floor tiles, coil fouling, cabling blocking airflow",
    "none_or_unclear": "No listed part, or the note does not say which part was worked on",
}


def read_jev(note):
    state = {"log_entry": note}
    qs = {
        "done": {"type": "noul", "instructions": "Was physical work or a setting change actually carried out on the plant "
                                                  "(not merely planned, postponed, inspected, delivered or reported)?"},
        "target": {"type": "choice", "instructions": "Which part of the plant did the completed work change?",
                   "criteria": JEV_CRITERIA},
    }
    try:
        ans = jev_ask(state, qs, tag="note")
    except Exception:
        return read_uniform()
    pd_ = float(ans["done"]["noul"])
    probs = ans["target"]["probabilities"]
    return _pi_from_probs({k: float(probs.get(k, 0.0)) for k in KEYS}, p_done=pd_)


def argmax_target(pi):
    inv = {v: k for k, v in TARGET_NODE.items()}
    best = max(pi, key=pi.get)
    return inv.get(best, "none")
