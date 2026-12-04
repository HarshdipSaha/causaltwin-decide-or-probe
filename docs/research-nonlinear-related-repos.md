# Nonlinear model-family research and related repositories

Research date: 4 December 2026. Local starting point: `725369c`. Scope: primary project documentation, pinned author-owned source, and a published physical-data benchmark. This note contains recommendations, not measured model improvements. No external source was copied into production, no external package was installed, and no benchmark or hardware experiment was run during this research task.

## Recommendation

Build a separate, versioned nonlinear additive-noise mechanism family while retaining a fitted linear baseline. Give every mechanism explicit prediction, noise-inference and noise-evaluation operations. Select hyperparameters with chronological validation; evaluate recursively generated trajectories separately from one-step predictions using observed parents. Keep intervention commands outside the target node's natural equation, and propagate the natural residual state through command hold/release.

The immediate CPU-feasible candidate is regularized linear regression plus a small, generic nonlinear basis per parent. Candidate bases can include saturating transforms whose scales are selected from training-only quantities and a bounded number of parent interactions. Retain linear features so the representation does not force every relationship to saturate. A small tree ensemble is a useful strong prediction comparator, but its behavior outside training support must be displayed and tested. Do not encode the hidden simulator's exact nonlinear function, saturation constant, coefficients or mechanism-change multipliers in the fitted adapter.

This recommendation targets a genuine missing model class: [engine.py](../causaltwin/engine.py), `fit_node`, currently fits affine equations. The prior case-550 diagnosis found hidden-plant conditional risk outside essentially the entire fitted-family envelope; changing weights within that envelope could not repair it. Source: [trajectory-diagnosis.md](trajectory-diagnosis.md). A nonlinear family may reduce function misspecification. It cannot by itself identify hidden confounding, justify extrapolation or discover an unobserved post-history change.

## Inspected repositories and provenance

Commit IDs and licenses below were checked against the GitHub API and the pinned license files, rather than inferred from a package name. These are inspection snapshots, not dependency pins or claims that the projects have been reproduced.

| Repository | Inspected commit | License source |
| --- | --- | --- |
| [py-why/dowhy](https://github.com/py-why/dowhy) | [`45de9a90623bae166e32790a6bb5a77827ef91cd`](https://github.com/py-why/dowhy/commit/45de9a90623bae166e32790a6bb5a77827ef91cd), 17 November 2026 | [MIT](https://github.com/py-why/dowhy/blob/45de9a90623bae166e32790a6bb5a77827ef91cd/LICENSE) |
| [jakobrunge/tigramite](https://github.com/jakobrunge/tigramite) | [`ff3ff13e1481073b8c5833a6fde1c304627a208e`](https://github.com/jakobrunge/tigramite/commit/ff3ff13e1481073b8c5833a6fde1c304627a208e), 14 January 2026 | [GPL v3](https://github.com/jakobrunge/tigramite/blob/ff3ff13e1481073b8c5833a6fde1c304627a208e/license.txt); its README specifies v3 or later |
| [juangamella/causal-chamber](https://github.com/juangamella/causal-chamber) | [`c2b307036446b8d3ca173e9f41ff465b7111819a`](https://github.com/juangamella/causal-chamber/commit/c2b307036446b8d3ca173e9f41ff465b7111819a), 24 November 2026 | [Repository license](https://github.com/juangamella/causal-chamber/blob/c2b307036446b8d3ca173e9f41ff465b7111819a/LICENSE.txt); individual dataset READMEs distinguish **CC BY 4.0 data** from **MIT software** |
| [juangamella/causal-chamber-paper](https://github.com/juangamella/causal-chamber-paper) | [`52f418837cf56b474fc4d9704f0c41c3d1dbd7dd`](https://github.com/juangamella/causal-chamber-paper/commit/52f418837cf56b474fc4d9704f0c41c3d1dbd7dd), 9 November 2026 | [MIT](https://github.com/juangamella/causal-chamber-paper/blob/52f418837cf56b474fc4d9704f0c41c3d1dbd7dd/LICENSE.txt) |
| [juangamella/causal-chamber-package](https://github.com/juangamella/causal-chamber-package) | [`087725404b9bad99df3160a2b3bd7da250f44fe3`](https://github.com/juangamella/causal-chamber-package/commit/087725404b9bad99df3160a2b3bd7da250f44fe3), 19 November 2026 | [MIT](https://github.com/juangamella/causal-chamber-package/blob/087725404b9bad99df3160a2b3bd7da250f44fe3/LICENSE.txt) |

Use these as conceptual references. If source is later reused, identify the exact copied material and preserve the applicable attribution and license requirements. In particular, do not treat Tigramite's GPL source as MIT material. Dataset attribution and software attribution are separate.

## Patterns worth adapting

### DoWhy GCM: mechanism objects, noise inversion and interventions

Pinned [causal_mechanisms.py](https://github.com/py-why/dowhy/blob/45de9a90623bae166e32790a6bb5a77827ef91cd/dowhy/gcm/causal_mechanisms.py) separates `FunctionalCausalModel.evaluate(parent_samples, noise_samples)` from noise sampling, and adds `estimate_noise` for invertible mechanisms. `AdditiveNoiseModel` permits nonlinear prediction and reconstructs noise as observed output minus fitted prediction. Its parent-independent-noise assumption is explicit. This is a useful interface pattern, not evidence that cooling residuals actually satisfy that assumption.

Pinned [whatif.py](https://github.com/py-why/dowhy/blob/45de9a90623bae166e32790a6bb5a77827ef91cd/dowhy/gcm/whatif.py) distinguishes interventional sampling from counterfactual sampling. The latter reconstructs noise before propagating interventions in topological order, requiring invertibility when noise is inferred from observations. A hard intervention replaces the target's output; conditioning on a naturally observed target value is a different operation.

For this project, adapt the interface rather than replacing the dynamic residual model with an i.i.d. static sampler. Persist parent ordering, preprocessing parameters, model version and training rows. Infer ordinary natural residuals only where the corresponding equation was observed. A forced node's value is a command, not an observation of its natural disturbance. Updating downstream state during a hold and releasing that hold must use the same mechanism/noise convention as planning.

DoWhy's [model evaluation guide](https://www.pywhy.org/dowhy/main/user_guide/modeling_gcm/model_evaluation.html) describes mechanism comparisons and assumptions checks. However, pinned [model_evaluation.py](https://github.com/py-why/dowhy/blob/45de9a90623bae166e32790a6bb5a77827ef91cd/dowhy/gcm/model_evaluation.py) uses shuffled `KFold` for mechanism evaluation, and [auto.py](https://github.com/py-why/dowhy/blob/45de9a90623bae166e32790a6bb5a77827ef91cd/dowhy/gcm/auto.py) uses shuffled model-selection folds. Do not transplant those default splits into dependent cooling histories. Keep all scaler/basis selection, residual fitting and model selection on the allowed chronological prefix.

### Tigramite: nonlinear discovery is separate from nonlinear effect estimation

The pinned [README](https://github.com/jakobrunge/tigramite/blob/ff3ff13e1481073b8c5833a6fde1c304627a208e/README.md) states that ParCorr assumes linear dependencies/Gaussian noise; GPDC handles additive dependencies; CMIknn accommodates more general continuous dependencies through permutation tests. PCMCI+ still assumes causal stationarity and no hidden variables, in addition to Markov/faithfulness conditions. LPCMCI relaxes the hidden-variable restriction but returns a PAG, not an identified fully directed SCM.

Pinned [causal_effects.py](https://github.com/jakobrunge/tigramite/blob/ff3ff13e1481073b8c5833a6fde1c304627a208e/tigramite/causal_effects.py) estimates effects through graphical adjustment under a supplied graph. It supports linear and nonparametric estimators and selected DAG/ADMG graph types. The source's supported-type list does not include PAGs. Therefore an ambiguous discovery result cannot simply be passed in as if it identified one effect.

For this iteration, hold discovery and candidate graph construction constant while changing mechanism fitting, so the experiment isolates a model-class change. A nonlinear conditional-independence discovery ablation can follow with its own budget and graph-accuracy evidence. It should not be advertised as a free fix for confounding or mechanism drift. The [GPDC source](https://github.com/jakobrunge/tigramite/blob/ff3ff13e1481073b8c5833a6fde1c304627a208e/tigramite/independence_tests/gpdc.py) fits Gaussian-process regressions, while [CMIknn](https://github.com/jakobrunge/tigramite/blob/ff3ff13e1481073b8c5833a6fde1c304627a208e/tigramite/independence_tests/cmiknn.py) performs a nearest-neighbor conditional-mutual-information/shuffle test. They are not drop-in nonlinear transition simulators.

## External physical evidence: Causal Chambers

Gamella, Peters and Bühlmann's published paper is *Causal chambers as a real-world physical testbed for AI methodology*, Nature Machine Intelligence 7:107-118 (2025), [DOI](https://doi.org/10.1038/s42256-024-00964-x). The [author preprint](https://arxiv.org/abs/2404.11341) describes two computer-controlled physical systems, interventions and empirically checked ground-truth causal models. These datasets are actual laboratory measurements; running a package simulator is a distinct source of evidence.

The [package README](https://github.com/juangamella/causal-chamber-package/blob/087725404b9bad99df3160a2b3bd7da250f44fe3/README.md) supplies dataset loading, simulator access and ground-truth graphs. Its graph helper is explicitly for the original **Mk1** prototypes. Do not silently use those graphs for Mk2 data, mix chamber configurations, or allow evaluation-only graphs/mechanistic parameters into a claimed discovered model.

### Most feasible bounded dataset

Use [lt_interventions_standard_v1](https://github.com/juangamella/causal-chamber/tree/c2b307036446b8d3ca173e9f41ff465b7111819a/datasets/lt_interventions_standard_v1), which has independently randomized actuator reference measurements and single-target distribution shifts. Its README documents 10,000 `uniform_reference` observations; RGB levels 0-85 in reference, 86-170 in `*_mid`, and 171-255 in `*_strong`, with 1,000 observations in each shifted experiment. Polarizer interventions provide nonlinear angular shifts. The published ZIP MD5 is `476664d024f88e8b7640998bb5e9ee33`; record an additional SHA-256 if downloaded. Data are CC BY 4.0 and accompanying scripts MIT. These shifts are not all fixed-value `do(X=x)` interventions.

The pinned paper [ood_sensors.ipynb](https://github.com/juangamella/causal-chamber-paper/blob/52f418837cf56b474fc4d9704f0c41c3d1dbd7dd/case_studies/ood_sensors.ipynb) uses `ir_1` as response, reference data for fitting, shifted experiments for OOD assessment, and compares predictor sets including RGB and other sensors. That is an OOD regression example; reproducing it alone does not validate individual counterfactuals or a closed-loop controller. Its reference split uses random row sampling, so it is also not a ready-made cooling time-series protocol.

Avoid choosing [wt_pressure_control_v1](https://github.com/juangamella/causal-chamber/tree/c2b307036446b8d3ca173e9f41ff465b7111819a/datasets/wt_pressure_control_v1) just because it mentions PID: its documented experiment is `hatch_0`, with other exogenous controls fixed and fan loads set by an existing PID. That record does not itself provide varied randomized actuator interventions for evaluating a new policy.

### Proposed external protocol, separate from cooling control

Before loading test outcomes, declare actuator variables, target sensor, allowed causal parents, preprocessing, mechanism candidates, development interventions and complete held-out intervention experiments. Fit on reference data; use a declared subset of shifted experiments for development only if needed. Keep different whole intervention settings for final evaluation. If the benchmark is intended as extrapolation, preserve the explicit reference-versus-strong range separation; report the unsupported range rather than allowing a support screen to erase the entire test.

For structural prediction, provide the held intervention's commanded inputs and propagate only its allowed ancestor mechanisms. Do not feed post-intervention descendants or the outcome back into an alleged intervention prediction. If the task instead uses measured parents or other sensors, label it conditional/OOD prediction and give every comparator the identical information.

Report both per-experiment prediction error and the predicted versus observed change in target mean relative to reference, with sampling uncertainty and reference-measurement reuse accounted for. A distribution-shift mean difference is not an individual causal effect. Include mean/persistence where applicable, linear regression on the same inputs, a nonlinear predictor on those inputs, and the nonlinear SCM. This distinguishes nonlinear capacity from causal factorization. Publish all prespecified shifts, including sensor-parameter interventions that change the measurement mechanism and may invalidate an invariant target mechanism.

This is an offline laboratory intervention-generalization benchmark. It provides neither live hardware control by CausalTwin nor cooling-domain transfer, human operator feedback, field safety, or competition superiority.

## Implementation and evaluation acceptance

1. Introduce the new mechanism family behind a versioned module; preserve historical frozen source paths and artifacts. An adapter must keep interventions, residual inference, residual innovation draws and recursive rollouts consistent across all candidate mechanisms.
2. Reserve chronological model-selection blocks before discovery/fitting for sufficiently long histories. Purge forecast horizons at boundaries; do not let a future parent observation enter a recursive forecast. Keep development model selection separate from the final prospective cohort.
3. Publish one-step MAE/RMSE, recursive rack error, horizon-maximum/failure-event error and risk calibration separately. Better teacher-forced prediction does not prove better intervention outcomes. Compare unchanged linear worlds, nonlinear worlds and an equally informed noncausal nonlinear forecast/controller where applicable.
4. Fit the same declared residual-state family to each mechanism, with out-of-sample residual diagnostics. Report residual autocorrelation, cross-node dependence and dependence on parent context. Do not describe empirically resampled correlated disturbances as independent exogenous noises or claim nonlinear fitting removed a hidden common driver.
5. Keep model selection, action selection, validation Monte Carlo and hidden-plant scoring streams separate. Validate that loading, holding, changing and releasing a command do not inject its displacement into the natural residual. Test saturation/extrapolation stress and compare full-horizon actions under the same menu and runtime budget.
6. Freeze model choices and evaluation settings before new incidents. Retain null/adverse cases and unmodeled-family flags. The acceptance criterion is a correct, reproducible model extension with honest evidence; promote it over the linear baseline only when the declared comparisons support doing so.

No nonlinear regression family can certify its own causal graph from observational fit, guarantee coverage of absent mechanisms, or predict arbitrary future structural changes. Those remain explicit model limits rather than problems solved by adding another risk guard.
