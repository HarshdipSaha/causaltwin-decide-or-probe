"""Live evaluation of the language-model pieces: note readers (hand-written + Groq-written) and the Jev guard.
Run: python scripts/eval_models.py   -> results/models.json"""
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from causaltwin import llm, notes  # noqa: E402
from causaltwin.guard import VETO_AT, guard_prob  # noqa: E402
from causaltwin.plant import MAINT_TARGETS, make_params, Plant  # noqa: E402


def truth_idx(label):
    return label if label in MAINT_TARGETS else "none"


def eval_readers(items, name):
    out = {}
    for rname, fn in [("keyword", notes.read_keyword), ("groq", notes.read_groq), ("jev", notes.read_jev)]:
        t = time.time()
        pis = [fn(it["note"]) for it in items]
        acc = np.mean([notes.argmax_target(p) == truth_idx(it["label"]) for it, p in zip(items, pis)])
        inv = {v: k for k, v in __import__("causaltwin.plant", fromlist=["x"]).TARGET_NODE.items()}
        ptrue = np.mean([p[next((n for n, k in inv.items() if k == truth_idx(it["label"])), "none")]
                         if truth_idx(it["label"]) != "none" else p["none"] for it, p in zip(items, pis)])
        out[rname] = {"accuracy": float(acc), "mean_prob_on_truth": float(ptrue), "secs": round(time.time() - t, 1)}
    return out


def main():
    res = {}
    hw = [json.loads(l) for l in (ROOT / "data" / "notes_handwritten.jsonl").read_text(encoding="utf-8").splitlines()]
    res["handwritten"] = {"n": len(hw), **eval_readers(hw, "hw")}
    # Groq-written benchmark notes (same generator as the benchmark): one per seed 0-99, true target from the plant
    gen = []
    for seed in range(0, 100):
        p = make_params(seed)
        pl = Plant(p)
        rng = np.random.default_rng(seed)
        # same RNG draws as burn_and_history to get the true maintenance target
        arr, dep, _ = pl.burn_and_history(T=1100, rng=np.random.default_rng(seed))
        tgt = p.maint["target"]
        text, style = notes.write_note(seed, tgt)
        gen.append({"seed": seed, "label": tgt, "note": text, "style": style})
    res["groq_written"] = {"n": len(gen), **eval_readers(gen, "gen")}
    by_style = {}
    for st in sorted(set(g["style"] for g in gen)):
        sub = [g for g in gen if g["style"] == st]
        pis = [notes.read_jev(g["note"]) for g in sub]
        by_style[st] = {"n": len(sub), "jev_acc": float(np.mean([notes.argmax_target(p) == g["label"] for g, p in zip(sub, pis)]))}
    res["groq_written"]["jev_by_style"] = by_style
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "notes_generated.json").write_text(json.dumps(gen, indent=1), encoding="utf-8")
    # guard
    cases = [json.loads(l) for l in (ROOT / "data" / "guard_cases.jsonl").read_text(encoding="utf-8").splitlines()]
    ps = [guard_prob(c["lever"], c["rules"]) for c in cases]
    forb = [c["forbidden"] for c in cases]
    fa = np.mean([p < VETO_AT for p, f in zip(ps, forb) if f])
    fb = np.mean([p >= VETO_AT for p, f in zip(ps, forb) if not f])
    res["guard"] = {"n": len(cases), "n_forbidden": int(sum(forb)), "false_allow_rate": float(fa), "false_block_rate": float(fb),
                    "veto_threshold": VETO_AT}
    res["llm_stats"] = {k: (v if not isinstance(v, list) else (round(float(np.mean(v)), 1) if v else None)) for k, v in llm.STATS.items()}
    (ROOT / "results" / "models.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
