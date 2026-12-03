"""Render current README and deck copy from saved evidence. Does not run experiments."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def read(name):
    return json.loads((ROOT / "results" / name).read_text(encoding="utf-8"))


def count(s, key):
    return round(s[key] * s["n"])


def main(historical=False):
    if not historical and (ROOT/'results/signed_summary.json').exists():
        from update_signed_submission import main as current_main
        current_main()
        return
    report = read("corrected_summary.json")
    manifest = read("corrected_manifest.json")
    summary = report["summary"]
    names = {"oracle": "Oracle (hidden plant)", "correlational": "Predict then optimise",
             "single_random": "Random single graph", "single_map": "Best-supported single graph (MAP)",
             "zero_probe_robust": "Robust, no probes", "dop": "Decide-or-Probe"}
    rows = []
    for p, name in names.items():
        s = summary[p]
        cov = "n/a" if s["verified_coverage"] is None else f'{s["verified_n"]}/{s["attempted_n"]}'
        rows.append(f'| {name} | {count(s,"success")}/{s["n"]} | {count(s,"harm")}/{s["n"]} | '
                    f'{s["p_fail"]:.3f} | {s["fix_cost"]:.2f} | {cov} | {s["best_guess_n"]} | {s["abstain_n"]} |')
    table = '\n'.join(rows)
    historical = []
    for label, file in [("0–99, margin 0 (historical)", "historical_0-99_summary.json"),
                        ("200–299, margin .25, pre-fix (historical)", "historical_200-299_summary.json"),
                        ("300–399, validated margin .25 (corrected)", "corrected_summary.json")]:
        s = read(file)["summary"]["zero_probe_robust"]
        historical.append(f'| {label} | {count(s,"success")}/{s["n"]} | {count(s,"harm")}/{s["n"]} | {s["best_guess_n"]} |')
    ci = report["paired"]["zero_probe_robust - single_map [p_fail]"]
    cal = report["calibration"]["zero_probe_robust"]["DECIDE"]
    pred = sum(b["predicted"] * b["n"] for b in cal["bins"]) / cal["n"]
    truth = sum(b["true"] * b["n"] for b in cal["bins"]) / cal["n"]
    perf = report["performance"]["zero_probe_robust"]
    robust = summary["zero_probe_robust"]
    readme = f'''# CausalTwin: Robust Decisions

SNH'26 AI track, **SNH-AI-01 CausalTwin**. Built by Harshdip Saha.

Evaluate candidate fixes across rival causal explanations and show when the evidence is insufficient.

**[Open the interactive demo](https://causaltwin-decide-or-probe.streamlit.app/)** ·
[Evaluation protocol](docs/evaluation-protocol.md) · [Operator review guide](docs/operator-review.md)

## What the engine checks

PCMCI+ and site topology produce graph extensions and latent-confounder variants. Each world has
fitted ridge equations and persistent residual noise. Candidate setpoint changes are evaluated
by intervention rollouts. The engine chooses a low-cost candidate and optionally increases it
by a 25% safety margin **only if the final action passes the same checks**:

- Weighted failure risk <=2%, using every world.
- Worst risk <=5% and no risk increase above 5 percentage points in worlds weighted **at least 5%**.
  If no world reaches the cutoff, these checks use all worlds.
- `DECIDE`: final action passes these model checks. This is **not an operational safety guarantee**.
- `UNVERIFIED`: expected-utility best guess requiring operator review. `ABSTAIN`: no action proposed.

The action grid is discrete; the optional margin means the returned action is not necessarily the smallest passing action.
Keeping multiple models does not ensure that the true plant is among them.

## Corrected, frozen evaluation: seeds 300–399

Method frozen at `{manifest["commit"][:12]}` before the run. 100 seeds; 7 lacked a dangerous incident,
8 had no oracle-feasible fix; **85 scored incidents, zero policy errors**. No tuning on these seeds.
All causal policies share discovered extensions, actions, M=64 rollouts, thresholds, margin and
logged information. MAP selects the highest-weight graph extension before probes; latent
variants are used only by multi-world policies. Neither no-probe method reads technician notes.

| Method | Success | Harm | Mean true risk | Fix cost | Model-verified coverage | Best guesses | Abstentions |
|---|---|---|---|---|---|---|---|
{table}

Success means hidden-plant Monte Carlo failure risk <=15% and no failed probe. Harm means risk
more than **5 percentage points** above doing nothing. Costs use illustrative units. Outcomes
include best guesses; verified coverage is separate and counts errors in its denominator.
Single-graph verification checks only its selected graph. The oracle and predictive baseline
have no comparable causal verification status. Full results include probe and total costs.

Robust has higher observed success than MAP, **the same observed harm**, and higher intervention
cost. Paired risk difference robust minus MAP: **{ci["mean"]:+.3f}, 95% interval
[{ci["lo"]:+.3f}, {ci["hi"]:+.3f}]**. Success and harm intervals also include zero.
**This run does not establish an outcome advantage over MAP.** The intervention-cost difference
does exclude zero, favoring MAP. Probing did not demonstrate an improvement.

### Calibration and performance

**Risk estimates are overconfident.** On {cal["n"]} robust `DECIDE` outputs, average predicted risk
was **{pred:.1%}** versus **{truth:.1%}** hidden-plant risk; mean absolute error **{cal["mae"]:.1%}**.
{round(robust["verified_success"] * robust["verified_n"])}/{robust["verified_n"]} of those recommendations met the success threshold.
Calibration tables are split by verdict. Failed probes remain in outcome scoring but are excluded
from calibration of conditional final-action risk. Hidden-plant risk itself is Monte Carlo estimated.

Robust recommendation median **{perf["median_s"]:.2f} s**, p95 **{perf["p95_s"]:.2f} s**; preparation median
**{report["preparation_median_s"]:.2f} s**. Six concurrent workers; recommendation timing excludes discovery
and hidden-plant scoring. Largest Windows worker lifetime peak RSS: **{report["worker_peak_rss_mb"]:.0f} MB**,
including discovery/scoring and potentially several seeds. This is not per-policy memory or
a scaling study. Correlational and oracle recommendation latency was not instrumented.

### Historical rounds remain visible

| Robust-no-probe round | Success | Harm | Best guesses |
|---|---|---|---|
{chr(10).join(historical)}

The historical runs used pre-fix behavior: margin increases were not revalidated. Their model
estimates may refer to the smaller action. They are preserved unchanged, with historical
scoreboards. Different seeds and settings prevent a direct causal before/after comparison.
The 200–299 run had **36/84 UNVERIFIED outputs**; the corrected run has **32/85**.

## The public demo

Three explicitly selected examples from the corrected run: success (300), uncertain best guess
(308), and failed recommendation (305). These illustrate behavior; they are not a representative
sample. Change a cooling lever and effort, inspect predicted downstream trajectories and per-world
risks, review the recommendation, then reveal the simulated outcome. Every control selects a
precomputed intervention; viewing needs no keys, heavy model libraries or live API calls.
Mean trajectories are not prediction intervals or risk guarantees. Detailed tables live in expanders.

## What is real

- Fix evaluation: **simulated cooling plant**, with a hidden true mechanism.
- UCI Hydraulic Systems: **real rig measurements**, 2,205 cycles. Severity-held-out diagnosis:
  mechanism fingerprint 0.737 balanced accuracy vs raw shifts 0.735. This checks diagnosis,
  not intervention effectiveness on real hardware.
- Technician notes and guard cases: **synthetic**. Note readers and guards remain experimental;
  they do not participate in the default robust replay. No benefit from notes is claimed.
- Operator feedback: **pending**, not simulated or fabricated. See the review guide.

## Reproduce

Public app (includes live discovery dependencies):
```powershell
python -m pip install -r requirements.txt
python -m streamlit run app/streamlit_app.py
```

Full evaluation and tests:
```powershell
python -m pip install -r requirements-full.txt
python -m pytest -q
python scripts/report_benchmark.py results/corrected_300-399.json results/corrected_summary.json
python scripts/build_corrected_demo.py
python scripts/update_submission.py
python deck/build_deck.py
```

The one-shot frozen runner refuses to overwrite its manifest/results. Its exact original command,
commit, configuration, platform and package versions are in `results/corrected_manifest.json`.
Raw JSON files contain every seed, exclusions and per-policy verdicts. Recomputing 300–399 now
is a reproduction, not a new unseen test; use another output path with `python -m causaltwin.bench`.
Historical model experiments need optional Jev/Groq keys; never commit `.env`.

## Limits and disclosure

One simulator family, a finite candidate grid, imperfect graph discovery, overconfident model risk,
and no field intervention trial. Some methods rely on documented equipment topology. No scaling
or operational safety claim. Do not compare success percentages across different teams' simulators.

Third-party: tigramite PCMCI+, scikit-learn, numpy/scipy, Streamlit, UCI Hydraulic Systems
(Helwig et al.); experimental TypeSafe Jev 1.13.0 and Groq gpt-oss-120b. No LLM training,
GPU or vector database. Project ID must be confirmed in the submission portal; demo video and
deck sharing links still require final submission preparation.
'''
    (ROOT / "README.md").write_text(readme, encoding="utf-8")
    slides = []
    def slide(title, bullets, layout="bullets", notes="", figure=None):
        text = f'## Slide {len(slides)+1} | {layout} | {title}\n' + '\n'.join('- '+b for b in bullets)
        if figure:
            text += '\nFIG: '+figure
        text += '\nNOTES:' + (' '+notes if notes else '')+'\n'
        slides.append(text)
    slide("CausalTwin: Robust Decisions", ["Evaluate fixes across rival explanations", "SNH'26 · AI · SNH-AI-01", "Harshdip Saha", "December 2026"], "title")
    slide("01 Basic Information", ["Full name :: Harshdip Saha", "Track :: AI", "Project ID :: [Confirm in submission portal]", "Project title :: CausalTwin: Robust Decisions"], "cards")
    slide("02 Problem & Context", ["Users: data-centre facilities engineers and operators", "Several causal explanations can fit the same plant logs", "A wrong setpoint change can worsen an incident", "SNH-AI-01: discover, simulate, recommend, explain"], figure="rival_worlds | Rival causal explanations | schematic")
    slide("03 Solution Overview", ["Discover graph extensions, fit rival worlds, evaluate interventions"], "figure", figure="workflow | Core robust decision path; notes and probes remain experimental | causaltwin/engine.py")
    slide("04 AI approach and final-action validation", ["PCMCI+ discovery with documented site-topology knowledge", "Ridge equations, persistent residual noise, intervention rollouts", "All worlds contribute to weighted risk", "Worst-risk/no-harm checks: weights >=5%; all worlds if none qualifies", "Optional 25% margin: validate the actual final action again"], notes="DECIDE means model checks passed. UNVERIFIED means best guess. ABSTAIN means no action. No safety guarantee.")
    slide("05 Impact & Demo Summary", ["Aim: help an operator assess interventions under model ambiguity", "Observe incident and rival explanations", "Try a setpoint; inspect downstream predictions", "Review recommendation or uncertainty; reveal simulated outcome", "Three labelled examples: success, uncertainty and failure"], notes="Use the Streamlit app. First 90 seconds: incident, slider, risk and sensor updates, verdict, outcome reveal. Examples selected after evaluation.")
    slide("AI checklist: models and datasets", ["Item | Answer", "Models / providers | PCMCI+ (tigramite), ridge and gradient boosting (scikit-learn)", "Experimental LLMs | TypeSafe Jev 1.13.0; Groq gpt-oss-120b", "Datasets | Simulated cooling plant; real UCI hydraulic rig; synthetic notes/rules", "Fine-tuning / training | No LLM training; per-incident fitted equations", "GPU / vector DB / RAG | None; CPU only, no embeddings or RAG"], "checklist")
    model = read("models.json")["llm_stats"]
    slide("AI checklist: resources and scenario tokens", ["Scenario / measurement | Result", "Default robust replay | 0 live API tokens; precomputed predictions", f'Jev read/guard (historical mean) | {round(model["jev_in"]/model["jev_calls"])} input / {round(model["jev_out"]/model["jev_calls"])} output tokens; {model["jev_ms"]:.0f} ms', f'Groq synthetic note (historical mean) | {round(model["groq_in"]/model["groq_calls"])} input / {round(model["groq_out"]/model["groq_calls"])} output tokens; {model["groq_ms"]/1000:.1f} s', f'Robust recommendation median / p95 | {perf["median_s"]:.2f} / {perf["p95_s"]:.2f} s; excludes preparation/scoring', f'Preparation / worker peak RSS | {report["preparation_median_s"]:.2f} s median / {report["worker_peak_rss_mb"]:.0f} MB lifetime peak', "Evaluation | 100 seeds, six workers, 418 s; not LLM training time"], "checklist", notes="Jev/Groq figures are per-item averages from the historical model check, not three individually recorded traces. RSS includes scoring and several seeds; not per-policy memory or a scaling study.")
    slide("Corrected evaluation: fresh frozen seeds", ["85 oracle-feasible incidents; 7 skipped, 8 infeasible, 0 errors", "No tuning on seeds 300–399; commit "+manifest["commit"][:12], "MAP shares actions, rollout budget, thresholds and margin", "Outcomes include best guesses; verification coverage shown separately"], figure="bench_bars | Corrected run, seeds 300–399 | results/corrected_summary.json")
    result_rows = ["Method | Success | Harm | DECIDE / 85 | Best guesses"]
    for p in ["single_random", "single_map", "zero_probe_robust", "dop"]:
        s=summary[p]
        result_rows.append(f'{names[p]} | {count(s,"success")}/85 | {count(s,"harm")}/85 | {s["verified_n"]} | {s["best_guess_n"]}')
    slide("Coverage and honest comparisons", result_rows, "table", notes="Robust has 32 uncertain best guesses and no abstentions. DoP has one abstention. Both robust and MAP show four harmful outcomes. Single-graph DECIDE checks only its selected graph.")
    slide("Does robust beat MAP? Not established here", [f'Risk difference: {ci["mean"]:+.3f}; 95% paired interval [{ci["lo"]:+.3f}, {ci["hi"]:+.3f}]', "Success and harm intervals include zero", "Same observed harm; robust uses higher intervention cost", "Higher observed success is descriptive, not established superiority", "No cross-team simulator percentage comparisons"], notes="Paired percentile bootstrap, 2,000 resamples, RNG seed zero. Lower risk is better. Full intervals and cost differences in corrected_summary.json.")
    slide("Calibration exposes overconfidence", [f'{cal["n"]} robust DECIDE outputs: predicted risk {pred:.1%}, hidden-plant risk {truth:.1%}', f'Mean absolute risk error {cal["mae"]:.1%}', "Model verification does not establish real-world safety", "Keep uncertain outputs explicit; operator review required", "No retuning on this evaluation"], notes="Hidden-plant risk is Monte Carlo estimated. Failed probes excluded only from conditional final-risk calibration; retained as outcome failures.")
    slide("Historical rounds remain available", ["Robust round | Success | Harm | Best guesses", *[x.strip('| ').replace(' | ', ' | ') for x in historical]], "table", notes="Different seeds and settings: not a controlled before/after estimate. Pre-fix margin actions were not revalidated. Old model-risk estimates may be stale. Raw results preserved unchanged.")
    slide("Real rig: diagnosis, not field intervention proof", ["UCI Hydraulic Systems: 2,205 real rig cycles", "Held out whole severity levels", "Balanced accuracy 0.737 vs raw shifts 0.735", "Accumulator diagnosis remains weak", "No claim of superiority over the simple baseline"], figure="real_hydraulic | Real rig diagnosis | results/real_hydraulic.json")
    slide("Limits and operator validation", ["One simulator family and a finite intervention grid", "True plant may be outside the rival-world set", "Notes and probes did not demonstrate added outcome value", "Real operator review pending; guide prepared", "No field safety or scaling claim"], notes="Never claim an operator review from an AI persona. Feedback must come from a real intended user.")
    slide("Reproduce and inspect", ["Demo: causaltwin-decide-or-probe.streamlit.app", "Repo: github.com/HarshdipSaha/causaltwin-decide-or-probe", "python -m pytest -q", "Protocol, commit, config and raw results are in the repository", "Project ID and video sharing link: confirm before submission"], notes="Public demo needs no keys. README includes light replay and full evaluation instructions. Model API dependencies are experimental and disclosed.")
    (ROOT / "deck/content.md").write_text('# CausalTwin submission deck — corrected evidence\n\n'+'\n'.join(slides), encoding="utf-8")
    print("Updated README and",len(slides),"slides from saved evidence")


if __name__ == "__main__":
    main()
