"""Generate the current submission from frozen v2 evidence; retain earlier rounds."""
import json
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parent.parent


def load(name):
    return json.loads((ROOT/'results'/name).read_text(encoding='utf-8'))


def main():
    from update_submission import main as old_main
    old_main(historical=True)
    report=load('signed_summary.json')
    manifest=load('signed_manifest.json')
    S=report['summary']; counts=report['counts']; n=counts['eligible']
    names={'single_map':'MAP, cooling-only','zero_probe_robust':'Robust, cooling-only',
           'legacy_single_map':'MAP, bidirectional grid','legacy_robust':'Robust, bidirectional grid',
           'single_random':'Random graph, cooling-only','dop':'Decide-or-Probe, cooling-only'}
    def number(s,k): return round(s[k]*s['n'])
    table=[]
    for p,name in names.items():
        s=S[p]
        table.append(f'| {name} | {number(s,"success")}/{s["n"]} | {number(s,"harm")}/{s["n"]} | {s["p_fail"]:.3f} | '
                     f'{s["fix_cost"]:.2f} | {s["verified_n"]}/{s["attempted_n"]} | {s["best_guess_n"]} |')
    ci=report['paired']['zero_probe_robust - single_map [p_fail]']
    rule_ci=report['paired']['zero_probe_robust - legacy_robust [p_fail]']
    cal=report['calibration']['zero_probe_robust'].get('DECIDE')
    pred=sum(b['predicted']*b['n'] for b in cal['bins'])/cal['n']
    actual=sum(b['true']*b['n'] for b in cal['bins'])/cal['n']
    perf=report['performance']['zero_probe_robust']
    legacy_perf=report['performance']['legacy_robust']
    probe_ci=report['paired']['dop - zero_probe_robust [p_fail]']
    verdict=('The paired risk interval excludes zero.' if ci['lo']>0 or ci['hi']<0 else
             'The paired risk interval includes zero; outcome superiority over MAP is not established.')
    current=f'''# CausalTwin: Robust Decisions

SNH'26 · AI · SNH-AI-01 · Harshdip Saha

**[Open the app](https://causaltwin-decide-or-probe.streamlit.app/)** · [Live-input guide](docs/live-input.md) ·
[Frozen v2 protocol](docs/signed-evaluation-protocol.md) · [Operator review](docs/operator-review.md)

## What improved

The app now runs causal discovery and intervention analysis on supplied cooling logs in the cloud.
It requires the documented nine-sensor schema, topology and units, not arbitrary-domain data.
The included 1,906-row CSV is **simulated**. No simulator, oracle or external model API is called
for uploads; no real counterfactual outcome is invented. Inputs and results stay in session memory.

The engine uses the site's documented cooling-effort signs: thermal-incident actions increase
cooling rather than propose reductions. This rule applies to MAP and robust methods equally.
It is domain knowledge, not a newly discovered causal sign or an operational safety guarantee.
Graph enumeration and tie breaks are deterministic, with versioned caches. Invalid forecasts
fail closed. Healthy uploaded periods prefer no action if the no-change baseline passes checks.

Thermal coefficient bounds were tested and **rejected** after a validation regression. Both
development batches and all variants remain in `results/dev_signed_*.json`. We did not add
datasets just to increase a count, or claim that another team's simulator is comparable.

### New: check the twin before trusting the change

Live uploads now reserve later time blocks **before** graph discovery and model fitting.
The readiness panel reports held-out forecast MAE against persistence, observed coverage of
nominal 90% model bands, and proposed settings/current context outside training ranges.
Failed or unavailable audits and unsupported settings prevent a numerical DECIDE verdict
from being displayed as model-verified. The original numerical verdict is retained in JSON.
The model is not refitted on the reserved rows. A short record returns audit unavailable.

These are heuristic observational model-criticism checks, **not causal certification or
conformal guarantees**. They are motivated by [Causal Falsification of Digital Twins,
JMLR 2026](https://jmlr.org/papers/v27/24-1752.html) and work on nonstationary time-series
uncertainty. [Primary-source research and boundaries](docs/research-2026-12-03-reliability.md).
The frozen intervention benchmark is unchanged; this feature does not claim higher fix success.

## Fresh frozen evaluation: cooling controls v2, seeds 400–499

Frozen commit `{manifest['commit'][:12]}`; model `{manifest['model_version']}`. {counts['seeds']} seeds,
{counts['skipped']} without dangerous incidents, {counts['oracle_infeasible']} without an oracle-feasible
cooling-only fix; **{n} scored incidents, {counts['errors']} policy errors**. Run once without tuning on these seeds.
Legacy controls use the prior bidirectional action grid with the same deterministic worlds,
isolating the operating rule. All other information, rollouts, thresholds and margin are shared.

| Method | Success | Harm | Mean true risk | Fix cost | Model-verified coverage | Best guesses |
|---|---|---|---|---|---|---|
{chr(10).join(table)}

Outcomes include uncertain best guesses. Success = hidden-plant Monte Carlo risk ≤15%; harm =
more than 5 percentage points worse than doing nothing. Verification is a model check, not real
plant safety. The complete scoreboard also reports abstentions, action coverage and total costs.

Robust minus MAP risk difference: **{ci['mean']:+.3f}, paired 95% interval
[{ci['lo']:+.3f}, {ci['hi']:+.3f}]**. {verdict}
Robust cooling-only minus robust bidirectional risk: **{rule_ci['mean']:+.3f}
[{rule_ci['lo']:+.3f}, {rule_ci['hi']:+.3f}]**. Full paired success/harm/cost intervals are published.
The action-rule benefit must not be presented as a unique advantage of the robust algorithm.
In this cohort both cooling-only methods returned the same actions and outcomes as their
bidirectional controls: no outcome gain from the rule was demonstrated.

The secondary probing comparison showed mean risk {S['dop']['p_fail']:.1%} versus robust's
{S['zero_probe_robust']['p_fail']:.1%}; pointwise paired risk interval
[{probe_ci['lo']:+.3f}, {probe_ci['hi']:+.3f}]. This is a secondary result on this simulator
cohort, not proof of universal benefit; earlier rounds did not show a probing advantage.

### Calibration and measured runtime

Across {cal['n']} robust DECIDE outputs, mean predicted risk was **{pred:.1%}** versus **{actual:.1%}**
estimated hidden-plant risk; mean absolute error **{cal['mae']:.1%}**. These model probabilities
remain uncalibrated for field use. Calibration is split by verdict and shown in the app.

Robust recommendation median **{perf['median_s']:.2f} s**, p95 **{perf['p95_s']:.2f} s**;
preparation median **{report['preparation_median_s']:.2f} s**; maximum worker lifetime peak RSS
**{report['worker_peak_rss_mb']:.0f} MB**. Six workers; recommendation timing excludes preparation
and hidden-plant scoring. RSS is not per-policy memory. This is not a sensor-scaling study.
On the same cohort the bidirectional-grid robust control had median **{legacy_perf['median_s']:.2f} s**
and p95 **{legacy_perf['p95_s']:.2f} s**, with identical actions/outcomes. The cooling-only
grid evaluates 90 rather than 180 actions. Concurrent scheduling affects wall-clock timing.

## Run and reproduce the current version

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app/streamlit_app.py
# Full tests / evidence tools:
python -m pip install -r requirements-full.txt
python -m pytest -q
python scripts/report_benchmark.py results/signed_400-499.json results/signed_summary.json
python scripts/build_current_demo.py
python scripts/update_submission.py
python deck/build_deck.py
```

The one-shot runner refuses to overwrite its manifest or raw results. Exact versions and command
are in `results/signed_manifest.json`. Reproduction is not a new unseen evaluation.
Earlier artifacts remain unchanged. Rebuild earlier methods only from their recorded commits.

## Remaining limits

One simulated intervention domain; a finite candidate grid; imperfect model calibration; strong
site assumptions; no field intervention trial; no real operator review yet. UCI Hydraulic is a
real **diagnostic** check and ties a simple baseline (0.737 vs 0.735), not proof of intervention
performance. Example uploads are synthetic. Project ID, video and submission sharing links
still need final portal preparation. No official competition rank is asserted.

## Earlier version evidence (preserved)

The sections below describe the earlier corrected v1 engine and seeds 300–399. They are not
performance claims for the v2 engine. Older rounds remain separately selectable in the app.

'''
    old=(ROOT/'README.md').read_text(encoding='utf-8')
    old=old[old.index('## What the engine checks'):]
    old=old.replace('python scripts/build_corrected_demo.py','python scripts/build_current_demo.py')
    checks=load('readiness_checks.json') if (ROOT/'results/readiness_checks.json').exists() else None
    if checks:
        evidence=['\n## Fixed synthetic readiness checks\n',
                  'Declared criteria were not tuned on these results. All cases use the downloadable simulated development log, not field intervention data.\n',
                  '| Input | Forecast MAE | Persistence MAE | Band coverage | Readiness |',
                  '|---|---|---|---|---|']
        for case in checks['cases']:
            a=case['audit']
            mae=f'{a["mae"]:.2f}°C' if a['available'] else 'n/a'
            base=f'{a["persistence_mae"]:.2f}°C' if a['available'] else 'n/a'
            cov=f'{a["empirical_pointwise_coverage"]:.1%}' if a['available'] else 'n/a'
            evidence.append(f'| {case["case"]} | {mae} | {base} | {cov} | {case["readiness"]["status"]} |')
        evidence.append('\nPassing the forecast check does not override missing support. The nominal bands are model-dependent and the 80% review threshold is a declared heuristic. Full evidence: `results/readiness_checks.json`.\n')
        current=current.replace('## Fresh frozen evaluation:', '\n'.join(evidence)+'\n## Fresh frozen evaluation:',1)
    video=ROOT/'deck/demo/CausalTwin_Walkthrough.mp4'
    if video.exists():
        recording=json.loads((ROOT/'deck/demo/recording.json').read_text(encoding='utf-8'))
        video_text=f'\n## Recorded walkthrough\n\n[Watch or download the captioned walkthrough](deck/demo/CausalTwin_Walkthrough.mp4) ({recording["scenes"][-1]["end"]:.0f} seconds). Recorded from the public app; silent with visible captions. Replay and example CSV are simulated, while CSV analysis runs live. [Transcript](deck/demo/walkthrough.md). Confirm the portal accepts the chosen hosting URL before submission.\n\n'
        current=current.replace('## Remaining limits',video_text+'## Remaining limits',1)
    (ROOT/'README.md').write_text(current+old,encoding='utf-8')
    olddeck=(ROOT/'deck/content.md').read_text(encoding='utf-8')
    chunks=re.split(r'(?=## Slide \d+ \|)',olddeck)
    prefix=chunks[:9] # header plus required sections/checklists, slides 1–8
    text=''.join(prefix)
    text=text.replace('Optional 25% margin: validate the actual final action again',
                      'Positive cooling effort; validate the actual margin-adjusted action')
    text=text.replace('Three labelled examples: success, uncertainty and failure',
                      'Live CSV analysis plus labelled success, uncertainty and failure replays')
    oldperf=load('corrected_summary.json')['performance']['zero_probe_robust']
    text=text.replace(f'{oldperf["median_s"]:.2f} / {oldperf["p95_s"]:.2f}',f'{perf["median_s"]:.2f} / {perf["p95_s"]:.2f}')
    text=text.replace('12.19 s median / 197 MB lifetime peak',
                      f'{report["preparation_median_s"]:.2f} s median / {report["worker_peak_rss_mb"]:.0f} MB lifetime peak')
    text=text.replace('100 seeds, six workers, 418 s; not LLM training time',
                      '100 fresh seeds, six workers; manifest records versions and command')
    i=8
    def slide(title,bullets,layout='bullets',notes='',figure=None):
        nonlocal text,i
        i+=1
        text+=f'\n## Slide {i} | {layout} | {title}\n'+'\n'.join('- '+b for b in bullets)+'\n'
        if figure: text+='FIG: '+figure+'\n'
        text+='NOTES:'+(' '+notes if notes else '')+'\n'
    slide('Fresh frozen evaluation: cooling controls v2',
          [f'{n} oracle-feasible incidents; {counts["errors"]} errors',f'Frozen commit {manifest["commit"][:12]}, seeds 400–499',
           'Cooling direction rule applies to MAP and robust equally','Legacy grid controls isolate the operating rule'],
          figure='bench_bars | Simulated plant, frozen seeds 400–499 | results/signed_summary.json')
    tab=['Method | Success | Harm | DECIDE | Best guesses']
    for p in ['single_map','zero_probe_robust','legacy_single_map','legacy_robust']:
        s=S[p]; tab.append(f'{names[p]} | {number(s,"success")}/{n} | {number(s,"harm")}/{n} | {s["verified_n"]} | {s["best_guess_n"]}')
    slide('Paired methods: outcomes and coverage',tab,'table',notes='All outcomes include best guesses. Same prepared worlds, M=64, thresholds and validated margin. No operational safety guarantee.')
    slide('What the intervals support',[f'Robust minus MAP risk: {ci["mean"]:+.3f} [{ci["lo"]:+.3f}, {ci["hi"]:+.3f}]',verdict,
           f'Robust cooling-only minus bidirectional: {rule_ci["mean"]:+.3f} [{rule_ci["lo"]:+.3f}, {rule_ci["hi"]:+.3f}]',
           'Operating-rule benefit is shared domain knowledge','Paired bootstrap: 2,000 resamples; all older rounds preserved'])
    slide('Useful progress, with its limits',[
          f'Same actions/outcomes; robust median {perf["median_s"]:.2f} s vs legacy grid {legacy_perf["median_s"]:.2f} s',
          '90 candidates instead of 180; concurrent timing is workload-specific',
          f'Secondary: probing risk {S["dop"]["p_fail"]:.1%} vs no-probe {S["zero_probe_robust"]["p_fail"]:.1%}',
          f'Paired risk interval [{probe_ci["lo"]:+.3f}, {probe_ci["hi"]:+.3f}]',
          'Earlier cohorts did not establish a probing benefit'],notes='No multiple-comparison correction; pointwise secondary interval. Do not claim a universal probing advantage or an outcome improvement from the action rule.')
    slide('Calibration remains a limitation',[f'{cal["n"]} robust DECIDE outputs: predicted {pred:.1%}, hidden-plant risk {actual:.1%}',
          f'Mean absolute risk error {cal["mae"]:.1%}','Model verification is not field safety','No recalibration or tuning on this fresh run'])
    hist=['Robust-no-probe round | Success | Harm | Best guesses']
    for label,file in [('0–99, v0 historical','historical_0-99_summary.json'),('200–299, pre-fix historical','historical_200-299_summary.json'),('300–399, corrected v1','corrected_summary.json'),('400–499, cooling controls v2','signed_summary.json')]:
        s=load(file)['summary']['zero_probe_robust']; hist.append(f'{label} | {number(s,"success")}/{s["n"]} | {number(s,"harm")}/{s["n"]} | {s["best_guess_n"]}')
    slide('Every evaluation round remains visible',hist,'table',notes='Different seeds and methods. These are not direct before/after causal estimates. The fresh paired controls isolate the candidate-grid rule.')
    real=next(c for c in chunks if c.startswith('## Slide 14 '))
    real=re.sub(r'^## Slide 14',f'## Slide {i+1}',real); text+='\n'+real; i+=1
    slide('Analyse supplied cooling logs in the cloud',['Validate the documented nine-sensor schema, cadence and units',
          'Discover graphs, fit rival worlds, predict interventions','No hidden simulator or external model API','Show no action when the baseline already passes checks',
          '1,906-row example is simulated; field outcomes are unknown'])
    slide('Check the twin before trusting the change',[
          'Hold out later blocks before discovery, coefficients, residuals and weights',
          'Compare forecast MAE with persistence and inspect empirical model-band coverage',
          'Flag context and final settings outside observed training ranges',
          'Failed or unavailable checks downgrade numerical DECIDE to uncertain',
          'Observational checks cannot certify intervention validity'],notes='Inspired by JMLR 2026 causal falsification and recent time-series uncertainty research. This is a heuristic audit, not either paper’s formal algorithm or guarantee. Benchmark methods/results unchanged.')
    if checks:
        base,shift,short=checks['cases']
        slide('Fixed synthetic checks: warnings earn their place',[
              f'Example: forecast MAE {base["audit"]["mae"]:.2f}°C vs persistence {base["audit"]["persistence_mae"]:.2f}°C',
              f'Nominal 90% model bands: observed coverage {base["audit"]["empirical_pointwise_coverage"]:.1%}',
              f'Injected +8°C shift: coverage {shift["audit"]["empirical_pointwise_coverage"]:.1%}; audit fails',
              'Example action still lacks training-range support; no automatic green light',
              '400-row record: insufficient held-out evidence'],notes='All examples are synthetic development-log fixtures; not a causal benchmark or real field trial. Criteria fixed before measurement. Source: results/readiness_checks.json.')
    if video.exists():
        slide('Recorded public-app walkthrough',[
              f'{recording["scenes"][-1]["end"]:.0f}-second silent captioned browser recording',
              'Simulated incident, counterexample, frozen scoreboard, live CSV analysis',
              'Held-out audit, unsupported settings and downloadable evidence',
              'Video: deck/demo/CausalTwin_Walkthrough.mp4',
              'No fabricated voice, user review or intervention outcome'])
    slide('Limits and honest engineering',['Thermal coefficient bounds rejected after a development regression',
          'Risk estimates remain imperfect; no field safety claim','Operator feedback and field intervention trial still pending',
          'No sensor-scaling study or official competition ranking claimed'])
    slide('Reproduce and inspect',['Demo: causaltwin-decide-or-probe.streamlit.app','Repo: github.com/HarshdipSaha/causaltwin-decide-or-probe',
          'python -m pytest -q','Versions, command, protocol and raw results are published','Confirm Project ID and video sharing link before submission'])
    (ROOT/'deck/content.md').write_text(text,encoding='utf-8')
    print('Updated current README and',i,'slides from frozen v2 evidence')
    if (ROOT/'results/confirmation_summary.json').exists():
        from update_confirmation_submission import main as confirmation_main
        confirmation_main()


if __name__ == '__main__': main()
