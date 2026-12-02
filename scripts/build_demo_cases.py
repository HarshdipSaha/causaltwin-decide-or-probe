"""Precompute replayable incidents for the cloud demo (no keys or heavy compute needed at view time).
Runs the full pipeline live (Jev reads the note, Groq words the verdict) and stores small JSON files.
Run: python scripts/build_demo_cases.py   -> results/demo_cases/{seed}.json + index.json"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from causaltwin.demo import run_case  # noqa: E402
from causaltwin.explain import narrate, verdict_card  # noqa: E402

OUT = ROOT / "results" / "demo_cases"
OUT.mkdir(parents=True, exist_ok=True)
held = json.loads((ROOT / "results" / "heldout_0-99.json").read_text(encoding="utf-8"))
byseed = {r["seed"]: r for r in held if not r.get("skipped") and r.get("oracle_feasible")}


def pick():
    # variety: ambiguity 0..3, plus a probed incident, a failure of ours, and a case the oracle handles trivially
    chosen = [3, 54, 67, 9, 15]
    for amb in range(4):
        for sd, r in byseed.items():
            if r["amb"] == amb and sd not in chosen and sum(1 for c in chosen if byseed[c]["amb"] == amb) < 2:
                chosen.append(sd)
    return [c for c in chosen if c in byseed][:12]


index = []
for seed in pick():
    case = run_case(seed, True)
    if not case.get("ok"):
        continue
    card = verdict_card(case)
    story, used = narrate(card)
    tl = case["timeline"]
    policies = {}
    for x in byseed[seed]["rows"]:
        if "error" in x:
            continue
        policies[x["policy"]] = {"fix": x["fix"], "kind": x["kind"], "p_fail": round(float(x["p_fail"]), 3),
                                 "success": bool(x["success"]), "harm": bool(x["harm"]), "probe_min": x["probe_min"]}
    blob = {"seed": seed, "ambiguity": case["ambiguity"], "p_nothing": round(float(case["p_nothing"]), 3), "card": card,
            "story": story, "story_by_llm": used, "note_text": case["note_text"], "note_style": case["note_style"],
            "note_target": case["note_target"], "pi": case["pi"], "worlds": case["worlds"], "n_probes": case["n_probes"],
            "probe_min": case["probe_min"], "timeline": {c: [round(float(v), 3) for v in tl[c]] for c in tl.columns},
            "policies": policies}
    (OUT / f"{seed}.json").write_text(json.dumps(blob), encoding="utf-8")
    index.append({"seed": seed, "ambiguity": case["ambiguity"], "kind": card["kind"],
                  "oracle_fix": policies.get("oracle", {}).get("fix")})
    print("built", seed, card["kind"], flush=True)
(OUT / "index.json").write_text(json.dumps(index), encoding="utf-8")
print("done", len(index))
