# Whole-experiment light-tunnel intervention benchmark

Version `light-tunnel-rgb-shift-v1`. Freeze this protocol, benchmark, tests and
generic mechanism source hashes in `results/light_tunnel_freeze.json` before
computing any held-out response statistics or model scores. Source changes after
freeze invalidate scoring. This is a newly frozen analysis of published data,
not a newly conducted or previously unpublished hardware experiment.

## Source verification and eligibility

Use the real Light Tunnel Mk1, standard configuration, dataset
`lt_interventions_standard_v1` by Juan L. Gamella, Jonas Peters and Peter Buehlmann,
associated with *Causal chambers as a real-world physical testbed for AI
methodology*, Nature Machine Intelligence (2025), DOI
[10.1038/s42256-024-00964-x](https://doi.org/10.1038/s42256-024-00964-x).
The [official dataset description](https://github.com/juangamella/causal-chamber/tree/main/datasets/lt_interventions_standard_v1)
links the archive and published MD5 `476664d024f88e8b7640998bb5e9ee33`.
Downloaded archive SHA-256 is
`8781960b5fff5d752f57566393d4b0f8706cac9b2cd2a3d3226442f17c7bab60`.
The CSV data are CC BY 4.0; generator code is MIT licensed. Keep attribution and
identify this analysis as an independent derivative evaluation.

The [official generator](https://github.com/juangamella/causal-chamber/blob/main/datasets/lt_interventions_standard_v1/generators/uniform.py)
sets independently sampled controls and takes one measurement after each set.
Reference RGB values lie in 0–85; one target channel shifts to 86–170 or 171–255
in each selected intervention experiment. Other randomized actuator ranges and
fixed sensor settings remain the reference configuration. Before scoring, check
row counts, all recorded control ranges, sensor parameters, standard configuration,
sequential counters, increasing timestamps and first-after-setting indicators.
Abort on mismatch; do not silently select compatible rows.

Crucially, the generator issues `MSR,1,0` without an explicit settling wait. The
reference median measurement interval is about 0.395 seconds, but this does not
establish full settling. Benchmark the response under this acquisition protocol;
do not call it an equilibrium dose-response test. Light-source controls have a
known hardware direction toward light measurements; this direction is supplied
by apparatus design, not discovered here. The
[paper, light-tunnel and validation appendices](https://arxiv.org/html/2404.11341v1)
also makes stability and temporal assumptions explicit. Separate sequential
experiments may suffer drift/carryover. No check here establishes their absence.

## Split, fitting and frozen comparison

Train exclusively on all 10,000 `uniform_reference` measurements. Inputs are
recorded `red, green, blue`; response is `ir_1` in its recorded sensor units.
Do not condition on downstream sensor values or read other intervention outcomes
to choose predictors or families. The generic `fit_mechanism` selects among
`linear, quadratic, tanh2, tanh4`, minimum validation gain 0.02, using its internal
chronological reference prefix/suffix. The selected family then refits all
reference rows. Those suffix scores are tuning diagnostics, not independent
hardware validation. Keep the entire report and source hash.

Compare the selected-family model with the same API restricted to linear and a
constant engineering baseline equal to the reference response mean. All receive
the same reference information. No parameters may change after held-out scoring.

Reserve these six complete experiments, 1,000 measurements each:
`uniform_red_mid`, `uniform_red_strong`, `uniform_green_mid`,
`uniform_green_strong`, `uniform_blue_mid`, `uniform_blue_strong`.
No held-out response summary is inspected during freeze. Record raw CSV checksums
and control-only metadata then score all six once. All test settings extrapolate
beyond the reference RGB support. Do not drop adverse experiments or retune on
their errors. No other experiment enters this analysis.

## Estimands and reporting

For each experiment report measured and predicted mean, per-measurement RMSE/MAE,
mean response bias, and the intervention-distribution shift relative to reference.
Observed shift is `mean(Y_test) - mean(Y_reference)`; predicted shift is
`mean(f(X_test)) - mean(f(X_reference))`. Report their signed and absolute error.
The constant baseline predicts zero shift. Aggregate by equally weighting the
six experiment-level RMSEs and absolute shift errors. Preserve every setting's
metrics, timing, model report, versions, source/protocol/archive hashes and
measurement counts in compact JSON. There is no pass/fail threshold or planned
superiority claim. Losses, null results and linear-family selection are valid
outcomes.

This contrast concerns stochastic actuator-distribution changes under a stable,
comparable hardware/acquisition process and unchanged nuisance distributions.
Randomized controls support that interpretation; experiment ordering, temporal
memory and drift can still spoil a simple current-RGB response model. Six fixed
experiment groups do not justify an independent-run superiority test, so provide
descriptive results without treating 6,000 rows as independent hardware trials.
No individualized counterfactual, causal graph discovery, active control,
closed-loop safety, cooling-domain transfer or real-plant authorization is tested.

## Reproduction and storage

```text
python -m pytest tests/test_light_tunnel.py -q
python scripts/benchmark_causal_chamber.py --mode freeze
python scripts/benchmark_causal_chamber.py --mode score
```

Freeze/scoring outputs refuse overwrite. For reproduction choose new `--freeze`
and `--output` paths and explicitly label repeated analysis as reproduction.
The 3.9 MB ZIP lives in ignored `data/real/lt_interventions_standard_v1.zip`;
no raw dataset is committed or extracted. Raw archive/CSV hashes remain exact;
source/protocol hashes normalize CRLF to LF for checkout portability. Historical
cooling, feedback and Pendulum studies remain unchanged.
