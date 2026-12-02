"""Probe guard: Jev can only VETO a setpoint change that the site rules forbid; it never approves anything.
Fails closed: if Jev is unreachable the change needs human approval."""
from __future__ import annotations

from .llm import jev_ask

LEVER_DESC = {
    "u_chw": "the chilled-water supply temperature setpoint (chiller)",
    "u_pump": "the pump differential-pressure setpoint",
    "u_air": "the CRAH supply-air temperature setpoint",
}
VETO_AT = 0.2


def guard_prob(lever, rules, alarm_active=True):
    """P(site rules forbid changing this setpoint right now). Date windows are filtered in code before this call."""
    state = {"active_site_rules": rules, "situation": "a rack temperature alarm is active" if alarm_active else "normal operation",
             "proposed_change": f"raise the cooling effort by changing {LEVER_DESC[lever]}"}
    q = {"forbidden": {"type": "noul", "instructions":
         "Do the active site rules forbid making the proposed change right now? Answer yes if a rule prohibits or "
         "locks this setting, unless a rule explicitly allows it in the current situation."}}
    try:
        return float(jev_ask(state, q, tag="guard")["forbidden"]["noul"])
    except Exception:
        return 1.0                                              # fail closed


def vetoed(lever, rules, alarm_active=True):
    p = guard_prob(lever, rules, alarm_active)
    return p >= VETO_AT, p
