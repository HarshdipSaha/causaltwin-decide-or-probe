# Nonlinear model criticism and intervention validation

> **For agentic workers:** Use subagent-driven-development for the independent mechanism and external benchmark tasks. Preserve frozen historical implementations and results.

**Goal:** Test and expose whether a richer fitted mechanism family reduces the current model's confidence errors, without assuming observational accuracy proves intervention safety.

**Architecture:** A generic additive-noise regression module fits linear, quadratic and saturating candidates on a chronological prefix and chooses by reserved suffix error. A separate cooling world adapter preserves graph alternatives, residual persistence and joint empirical innovations. The existing production controller remains the reference until a prospective intervention evaluation supports promotion. Real hardware validation reserves whole experimental settings.

**Tech stack:** Python, NumPy, existing PCMCI+ discovery, Streamlit, pytest; published Causal Chamber CSV data.

## Tasks

- [ ] Research primary code/documentation for DoWhy GCM, Tigramite and Causal Chamber; record licenses, assumptions and useful patterns in `docs/research-nonlinear-related-repos.md`.
- [ ] Create `causaltwin/mechanisms.py` with generic, serializable fit/predict/noise-inversion and support reporting. Write independent synthetic linear/nonlinear/time-split tests before implementation. Candidate scales derive from training observations only; no hidden plant parameters.
- [ ] Create `causaltwin/nonlinear.py`: fit existing graph worlds using the generic mechanisms, retain the linear family separately, joint innovation bootstrap and lag-correct conditioning. Report per-node held-out one-step error separately from risk calibration. Do not alter `engine.py`, `confidence.py`, `trajectory.py` or `feedback.py`.
- [ ] Create `scripts/nonlinear_study.py`: compare linear versus fitted nonlinear worlds on development seeds 51000–51011, then freeze protocol/source hashes before running fresh seeds 52000–52039. Use four declared strata, identical candidate sets and information. Report all attempted cases, exclusions/errors, true simulator risk and model-risk error, successful resolution/harm/action coverage/cost; pair differences by seed. No truth in selection. An inconclusive or adverse outcome stays published.
- [ ] Independently evaluate the generic mechanism on Causal Chamber whole intervention experiments, fit from reference measurements, reserve interventions before scoring. Compare linear regression and simple observational predictors. Disclose randomized controls, measured outcomes, dynamic/setting assumptions and non-identifiability limits. If data cannot support the intended experiment, publish that limitation instead.
- [ ] Integrate live observational mechanism criticism in `observed.py` and the log-analysis UI: show selected families, withheld prediction comparison and command extrapolation. Keep existing risk estimates explicitly tied to their linear reference model. Never silently convert observational fit gains into validated safety.
- [ ] Run focused tests, complete suite, prospective studies once, browser QA, independent code review. Correct defects, document actual results in README, commit and push authorized main. Do not claim #1 from these changes alone.

## Acceptance and interpretation

Chronological model selection cannot consume reserved test observations. Linear candidates remain available. Predictions must be finite or fail explicitly. Forced inputs replace their equations; their observed displacement must not become a hidden residual after release. No accepted improvement based solely on refusal: every attempted incident and coverage/cost must remain visible. Promotion is contingent on fresh paired intervention evidence; otherwise ship diagnostics and a clearly experimental comparison.

The sample of 40 fresh incidents is a bounded pilot, not powered evidence for a small superiority claim. Report paired bootstrap intervals descriptively and no winner based on overlapping intervals or secondary endpoints. The old 537/545/550/614 cases and prior 500–699,30000,42000 cohorts are development/historical, never fresh.

## Development amendment before fresh execution

The first 12-seed development pilot (7 eligible) rejected automatic nonlinear replacement: true risk and missed recoverable incidents worsened. Preserve its source at commit `1a9439f` and all v1 artifacts. Add a third policy, `family_robust`, retaining both fitted families. Its objective is cost + 30 times the maximum family-weighted risk, with no change competing at zero command cost. A model-passing choice must satisfy weighted <=2%, checked-world <=5%, and no harm in both families. All fallbacks remain UNVERIFIED and are executed/scored. The same 18-command grid and observations apply to all policies. Run development again, then freeze code before the 40-case fresh pilot. Do not promote this selector merely because it retains more models.
