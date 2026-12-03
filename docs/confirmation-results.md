## Prospective confirmation · seeds 500–699

Frozen commit `7d0d0faa1124`; unchanged cooling-control v2. **164 oracle-feasible incidents from
200 fresh seeds, 0 policy errors**; 18 non-dangerous and 18 oracle-infeasible
seeds excluded from these conditional outcomes. Protocol was committed before execution; no tuning on this run.
[Protocol](docs/confirmation-benchmark-protocol.md) · [Manifest](results/confirmation_manifest.json) ·
[Summary](results/confirmation_summary.json) · [Raw cases](results/confirmation_500-699.json).

| Method | Success | Harm | True risk | Fix cost | Total cost | DECIDE coverage | Best guesses | Abstain |
|---|---|---|---|---|---|---|---|---|
| MAP | 127/164 | 0/164 | 0.121 | 1.06 | 1.06 | 137/164 | 27 | 0 |
| Robust, no probes | 134/164 | 0/164 | 0.107 | 1.30 | 1.30 | 97/164 | 67 | 0 |
| MAP + random probes | 125/164 | 20/164 | 0.180 | 0.30 | 1.01 | 128/164 | 28 | 8 |
| Robust + random probes | 136/164 | 10/164 | 0.118 | 0.92 | 1.10 | 150/164 | 14 | 0 |
| Decide-or-Probe | 135/164 | 4/164 | 0.105 | 1.04 | 1.11 | 125/164 | 32 | 7 |
| MAP on identical DoP observations | 131/164 | 4/164 | 0.121 | 0.87 | 0.94 | 130/164 | 25 | 9 |

All outputs, including best guesses, enter success/harm. DECIDE is model verification, not real-world safety.
Same action grid, information before probing, rollout count, thresholds and validated margin for the independent
planners; actual probe effort and total costs can differ. Matched MAP receives DoP's **identical experiments,
measurements and posterior world family**, then retains one posterior-best world. It shares DoP's planner
and is an analysis control, not a separate acquisition strategy or independent latency benchmark.

| Prespecified primary risk comparison | Mean difference [97.5% interval] | Excludes zero |
|---|---|---|
| dop - single_map [p_fail] | -0.016 [-0.045, +0.014] | no |
| dop - random_probes_robust [p_fail] | -0.013 [-0.045, +0.015] | no |

Two paired percentile bootstrap comparisons, 2,000 resamples; Bonferroni-adjusted intervals target nominal
family-wise 95% coverage. Negative differences favor DoP. **The prespecified comparisons do not establish lower DoP risk against both controls on this cohort.** This finite simulator result
does not establish field safety or a competition ranking. All other comparisons use secondary pointwise
95% intervals. Their full results, per-verdict calibration, timing and RAM are in the summary and live app.
The earlier 400–499 cohort and pre-fix rounds remain separately visible below and in the app.

## External predictive check · NASA C-MAPSS FD001

Official **100 training engines / 100 held-out test endpoints**, predicting RUL ≤30 cycles. NASA's data
are **simulated turbofan degradation**, separate from our cooling simulator, not field measurements.
Fixed models/threshold; no test-label tuning, cross-engine windows or lifetime features.

| Model | AUROC | Balanced accuracy | Brier score |
|---|---|---|---|
| Age only | 0.7973 | 0.7067 | 0.1827 |
| Raw sensors | 0.9808 | 0.8933 | 0.0538 |
| Mechanism residuals | 0.9803 | 0.8933 | 0.0537 |

Residuals tie raw sensors on balanced accuracy: **no demonstrated advantage over the sensor baseline**.
This adds external prognostic evidence, not validation of causal discovery or maintenance interventions.
[Frozen protocol](docs/cmapss-protocol.md) · [NASA provenance and hashes](docs/cmapss-sources.md) ·
[Results](results/cmapss_external.json) · [Per-engine predictions](results/cmapss_external_predictions.csv).

## Measured discovery scaling

PCMCI+ discovery component, three fixed seeds at each size, 1,500 samples per sparse linear Gaussian
VAR(1), no hidden confounders or injected site edges. All 12 runs completed without timeout/error.

| Sensors | Completed | Mean discovery s | Mean peak MiB | Cross-lag precision | Cross-lag recall | False contemporaneous adjacencies |
|---|---|---|---|---|---|---|
| 9 | 3/3 | 1.34 | 138.2 | 1.000 | 1.000 | 0.3 |
| 25 | 3/3 | 2.28 | 140.7 | 0.951 | 1.000 | 3.0 |
| 50 | 3/3 | 5.68 | 147.7 | 0.927 | 1.000 | 14.0 |
| 100 | 3/3 | 21.75 | 173.3 | 0.865 | 1.000 | 44.3 |

Cross-lag precision excludes the separately reported false contemporaneous edges. These grow with sensor
count, so this is not a claim of perfect graph recovery. Single-thread BLAS and isolated processes;
whole-worker time is also retained. **Discovery scales to this tested input; the intervention planner
and cloud upload schema remain cooling-specific.** [Protocol](docs/discovery-scaling-protocol.md) ·
[Replicates and environment](results/discovery_scaling.json).

## Fresh live Groq / Jev benchmark

Separate seeds 700–723: 20 eligible incidents, 0 policy errors.
**42 fresh Groq and 31 fresh Jev successful completions; 0 cache hits.**
Local `.env` credentials were used; credentials and caches stay private. Counts exclude the two preflight
checks and unsuccessful SDK retry attempts. Groq generated 21 synthetic notes, then Groq and Jev each read
those notes; ten Jev veto checks were measured separately.

No-note DoP and every note reader achieved **15/20 success, 0/20 harm**.
Notes did not improve observed success; no-note mean true risk was 0.143 versus
0.149 with Jev. Reader accuracy: keyword
20/21, Jev 18/21,
Groq 14/21. No reader/generation failures were observed.
The ten constructed guard cases had 0/5 forbidden actions allowed and 2/5 allowed actions blocked.
Synthetic notes are not a real technician corpus. The true-target reader is a privileged control.
[Run manifest](results/live_notes_manifest.json) · [Raw cases](results/live_notes_700-723.json) ·
[Tokens, latency, accuracy and paired outcomes](results/live_notes_summary.json).

The one-shot runners refuse to overwrite their manifests. Reproduce the intervention and live
studies from frozen commit `7d0d0faa1124` in a separate checkout, before the published
manifests existed, using `python scripts/run_confirmation_benchmark.py` and
`python scripts/run_live_benchmark.py`. Live reproduction requires your own locally configured keys.
For NASA, run `python scripts/eval_cmapss.py --download --output results/reproduction/cmapss.json`;
scaling has output controls documented by `python scripts/benchmark_discovery.py --help`.
Repeated seeds are reproduction, not fresh evidence. Regenerate presentation with
`python scripts/update_submission.py`.
