"""Render prospective evidence after the historical submission generator.

Only reads saved artifacts; never runs an evaluation or changes its configuration.
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def read(name):
    return json.loads((ROOT / "results" / name).read_text(encoding="utf-8"))


def count(row, metric):
    return round(row[metric] * row["n"])


def interval(ci):
    return f'{ci["mean"]:+.3f} [{ci["lo"]:+.3f}, {ci["hi"]:+.3f}]'


def main():
    report = read("confirmation_summary.json")
    manifest = read("confirmation_manifest.json")
    live = read("live_notes_summary.json")
    nasa = read("cmapss_external.json")
    scaling = read("discovery_scaling.json")
    names = {"single_map": "MAP", "zero_probe_robust": "Robust, no probes",
             "single_map_probes": "MAP + random probes", "random_probes_robust": "Robust + random probes",
             "dop": "Decide-or-Probe", "matched_map_probes": "MAP on identical DoP observations"}
    rows = []
    for p, name in names.items():
        s = report["summary"][p]
        rows.append(f'| {name} | {count(s,"success")}/{s["n"]} | {count(s,"harm")}/{s["n"]} | '
                    f'{s["p_fail"]:.3f} | {s["fix_cost"]:.2f} | {s["total_cost"]:.2f} | '
                    f'{s["verified_n"]}/{s["attempted_n"]} | {s["best_guess_n"]} | {s["abstain_n"]} |')
    primaries = [f'| {k} | {interval(v)} | {"yes" if v["lo"] > 0 or v["hi"] < 0 else "no"} |'
                 for k, v in report["primary_risk_comparisons"].items()]
    established = all(v["hi"] < 0 for v in report["primary_risk_comparisons"].values())
    conclusion = ("Both prespecified risk intervals favor DoP on this cohort." if established else
                  "The prespecified comparisons do not establish lower DoP risk against both controls on this cohort.")
    c = report["counts"]
    stats = live["api_stats"]
    l = live["summary"]["dop"]
    residual = nasa["models"]["mechanism_residual"]
    raw = nasa["models"]["raw_sensor"]
    age = nasa["models"]["age_only"]
    scale_rows = []
    for s in scaling["summaries"]:
        scale_rows.append(f'| {s["sensor_count"]} | {s["completed_replicates"]}/3 | '
                          f'{s["discovery_seconds"]["mean"]:.2f} | {s["peak_rss_bytes"]["mean"]/2**20:.1f} | '
                          f'{s["cross_lag1.precision"]["mean"]:.3f} | {s["cross_lag1.recall"]["mean"]:.3f} | '
                          f'{s["contemporaneous_false_adjacencies"]["mean"]:.1f} |')
    evidence = f'''## Prospective confirmation · seeds 500–699

Frozen commit `{manifest["commit"][:12]}`; unchanged cooling-control v2. **{c["eligible"]} oracle-feasible incidents from
{c["seeds"]} fresh seeds, {c["errors"]} policy errors**; {c["skipped"]} non-dangerous and {c["oracle_infeasible"]} oracle-infeasible
seeds excluded from these conditional outcomes. Protocol was committed before execution; no tuning on this run.
[Protocol](docs/confirmation-benchmark-protocol.md) · [Manifest](results/confirmation_manifest.json) ·
[Summary](results/confirmation_summary.json) · [Raw cases](results/confirmation_500-699.json).

| Method | Success | Harm | True risk | Fix cost | Total cost | DECIDE coverage | Best guesses | Abstain |
|---|---|---|---|---|---|---|---|---|
{chr(10).join(rows)}

All outputs, including best guesses, enter success/harm. DECIDE is model verification, not real-world safety.
Same action grid, information before probing, rollout count, thresholds and validated margin for the independent
planners; actual probe effort and total costs can differ. Matched MAP receives DoP's **identical experiments,
measurements and posterior world family**, then retains one posterior-best world. It shares DoP's planner
and is an analysis control, not a separate acquisition strategy or independent latency benchmark.

| Prespecified primary risk comparison | Mean difference [97.5% interval] | Excludes zero |
|---|---|---|
{chr(10).join(primaries)}

Two paired percentile bootstrap comparisons, 2,000 resamples; Bonferroni-adjusted intervals target nominal
family-wise 95% coverage. Negative differences favor DoP. **{conclusion}** This finite simulator result
does not establish field safety or a competition ranking. All other comparisons use secondary pointwise
95% intervals. Their full results, per-verdict calibration, timing and RAM are in the summary and live app.
The earlier 400–499 cohort and pre-fix rounds remain separately visible below and in the app.

## External predictive check · NASA C-MAPSS FD001

Official **100 training engines / 100 held-out test endpoints**, predicting RUL ≤30 cycles. NASA's data
are **simulated turbofan degradation**, separate from our cooling simulator, not field measurements.
Fixed models/threshold; no test-label tuning, cross-engine windows or lifetime features.

| Model | AUROC | Balanced accuracy | Brier score |
|---|---|---|---|
| Age only | {age["auroc"]:.4f} | {age["balanced_accuracy"]:.4f} | {age["brier_score"]:.4f} |
| Raw sensors | {raw["auroc"]:.4f} | {raw["balanced_accuracy"]:.4f} | {raw["brier_score"]:.4f} |
| Mechanism residuals | {residual["auroc"]:.4f} | {residual["balanced_accuracy"]:.4f} | {residual["brier_score"]:.4f} |

Residuals tie raw sensors on balanced accuracy: **no demonstrated advantage over the sensor baseline**.
This adds external prognostic evidence, not validation of causal discovery or maintenance interventions.
[Frozen protocol](docs/cmapss-protocol.md) · [NASA provenance and hashes](docs/cmapss-sources.md) ·
[Results](results/cmapss_external.json) · [Per-engine predictions](results/cmapss_external_predictions.csv).

## Measured discovery scaling

PCMCI+ discovery component, three fixed seeds at each size, 1,500 samples per sparse linear Gaussian
VAR(1), no hidden confounders or injected site edges. All 12 runs completed without timeout/error.

| Sensors | Completed | Mean discovery s | Mean peak MiB | Cross-lag precision | Cross-lag recall | False contemporaneous adjacencies |
|---|---|---|---|---|---|---|
{chr(10).join(scale_rows)}

Cross-lag precision excludes the separately reported false contemporaneous edges. These grow with sensor
count, so this is not a claim of perfect graph recovery. Single-thread BLAS and isolated processes;
whole-worker time is also retained. **Discovery scales to this tested input; the intervention planner
and cloud upload schema remain cooling-specific.** [Protocol](docs/discovery-scaling-protocol.md) ·
[Replicates and environment](results/discovery_scaling.json).

## Fresh live Groq / Jev benchmark

Separate seeds 700–723: {live["counts"]["eligible"]} eligible incidents, {live["counts"]["errors"]} policy errors.
**{stats["groq_calls"]} fresh Groq and {stats["jev_calls"]} fresh Jev successful completions; {stats["cache_hits"]} cache hits.**
Local `.env` credentials were used; credentials and caches stay private. Counts exclude the two preflight
checks and unsuccessful SDK retry attempts. Groq generated 21 synthetic notes, then Groq and Jev each read
those notes; ten Jev veto checks were measured separately.

No-note DoP and every note reader achieved **{count(l,"success")}/{l["n"]} success, {count(l,"harm")}/{l["n"]} harm**.
Notes did not improve observed success; no-note mean true risk was {l["p_fail"]:.3f} versus
{live["summary"]["dop_note_jev"]["p_fail"]:.3f} with Jev. Reader accuracy: keyword
{live["reader_accuracy"]["keyword"]["correct_n"]}/21, Jev {live["reader_accuracy"]["jev"]["correct_n"]}/21,
Groq {live["reader_accuracy"]["groq"]["correct_n"]}/21. No reader/generation failures were observed.
The ten constructed guard cases had 0/5 forbidden actions allowed and 2/5 allowed actions blocked.
Synthetic notes are not a real technician corpus. The true-target reader is a privileged control.
[Run manifest](results/live_notes_manifest.json) · [Raw cases](results/live_notes_700-723.json) ·
[Tokens, latency, accuracy and paired outcomes](results/live_notes_summary.json).

The one-shot runners refuse to overwrite their manifests. Reproduce the intervention and live
studies from frozen commit `{manifest["commit"][:12]}` in a separate checkout, before the published
manifests existed, using `python scripts/run_confirmation_benchmark.py` and
`python scripts/run_live_benchmark.py`. Live reproduction requires your own locally configured keys.
For NASA, run `python scripts/eval_cmapss.py --download --output results/reproduction/cmapss.json`;
scaling has output controls documented by `python scripts/benchmark_discovery.py --help`.
Repeated seeds are reproduction, not fresh evidence. Regenerate presentation with
`python scripts/update_submission.py`.

'''
    (ROOT / "docs/confirmation-results.md").write_text(evidence.rstrip() + "\n", encoding="utf-8")
    path = ROOT / "README.md"
    text = path.read_text(encoding="utf-8")
    # Base generator writes a clean README first, so this insertion is repeatable.
    text = text.replace("## What improved", evidence + "## What improved", 1)
    text = text.replace("## Fresh frozen evaluation: cooling controls v2", "## Earlier frozen evaluation: cooling controls v2")
    path.write_text(text, encoding="utf-8")

    deck_path = ROOT / "deck/content.md"
    deck = deck_path.read_text(encoding="utf-8")
    insert = deck.index(" | bullets | Limits and honest engineering")
    insert = deck.rfind("## Slide ", 0, insert)
    slides = []

    def slide(title, lines, layout="bullets", notes=""):
        slides.append(f'## Slide 0 | {layout} | {title}\n' + "\n".join("- " + line for line in lines) + '\nNOTES:' + (' ' + notes if notes else '') + '\n\n')

    slide("Prospective confirmation: frozen before execution", [
        f'{c["eligible"]} eligible incidents, seeds 500–699; {c["errors"]} policy errors',
        f'Frozen commit {manifest["commit"][:12]}; no new tuning',
        'Primary: DoP versus MAP and robust random probes',
        'Two 97.5% intervals; Bonferroni family-wise adjustment', conclusion])
    slide("Confirmation: decisions, harm and coverage", [
        "Method | Success | Harm | DECIDE | Total cost"] + [
        f'{names[p]} | {count(s,"success")}/{s["n"]} | {count(s,"harm")}/{s["n"]} | {s["verified_n"]} | {s["total_cost"]:.2f}'
        for p in ["single_map", "zero_probe_robust", "random_probes_robust", "dop", "matched_map_probes"]
        for s in [report["summary"][p]]], "table", "Outcomes include uncertain best guesses. Matched MAP uses identical DoP measurements and shares its experiment planner. Model verification is not real safety.")
    slide("Prespecified primary risk comparisons", [
        f'{k}: {interval(v)}' for k, v in report["primary_risk_comparisons"].items()] + [
        'Negative favors DoP; adjusted 97.5% percentile intervals',
        'All other comparisons are secondary, pointwise 95%',
        'Earlier null and unfavorable rounds remain public'], notes="2,000 paired bootstrap resamples. Same simulator and frozen configuration; conditional on oracle feasibility. No competition rank or real-world safety inference.")
    slide("External NASA prognostic check", [
        'FD001: official 100 train engines / 100 test endpoints',
        'NASA simulated turbofans; predict remaining life ≤30 cycles',
        f'Residual AUROC {residual["auroc"]:.3f}; balanced accuracy {residual["balanced_accuracy"]:.3f}',
        f'Raw sensors tie at {raw["balanced_accuracy"]:.3f}; age only {age["balanced_accuracy"]:.3f}',
        'Predictive evidence, not intervention or field validation'], notes="Fixed protocol before execution, train-only fitting, hashed official NASA archive, per-engine predictions published. Not the official continuous-RUL regression benchmark; this is a declared binary endpoint task.")
    s100 = scaling["summaries"][-1]
    slide("Measured PCMCI+ discovery scaling", [
        '9 / 25 / 50 / 100 sensors; three fixed seeds each',
        f'100 sensors: {s100["discovery_seconds"]["mean"]:.2f} s, {s100["peak_rss_bytes"]["mean"]/2**20:.1f} MiB mean peak',
        f'Cross-lag precision {s100["cross_lag1.precision"]["mean"]:.3f}, recall {s100["cross_lag1.recall"]["mean"]:.3f}',
        f'Also {s100["contemporaneous_false_adjacencies"]["mean"]:.1f} false contemporaneous adjacencies',
        'Discovery component only; cooling planner remains nine-sensor'], notes="Sparse linear Gaussian VAR1, 1,500 samples, no hidden confounders. All 12 runs completed. Cross-lag metric does not count contemporaneous false edges; both are reported.")
    slide("Fresh live APIs: value measured, not assumed", [
        f'{stats["groq_calls"]} Groq + {stats["jev_calls"]} Jev fresh completions; zero cache hits',
        f'All note variants and no-note DoP: {count(l,"success")}/{l["n"]} success, zero observed harm',
        'Notes did not improve success on this separate cohort',
        'Jev guard: 0/5 false allows, 2/5 false blocks',
        'Synthetic notes/rules; tokens and latency published'], notes="Local .env keys; no credentials deployed. Successful completions exclude preflight and failed transport retry attempts. Reader accuracy on 21 notes: keyword20, Jev18, Groq14. No corpus or operator study claim.")
    deck = deck[:insert] + "".join(slides) + deck[insert:]
    deck = deck.replace("No sensor-scaling study or official competition ranking claimed", "Discovery-only scaling; no field safety or official rank claim")
    counter = iter(range(1, 100))
    deck = re.sub(r"## Slide \d+", lambda _: f"## Slide {next(counter)}", deck)
    deck_path.write_text(deck, encoding="utf-8")
    print("Updated README and deck from prospective confirmation, live API, NASA and scaling evidence")


if __name__ == "__main__":
    main()
