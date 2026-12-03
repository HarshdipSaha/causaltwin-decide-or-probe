# Frozen external C-MAPSS FD001 protocol

Frozen on 2026-12-03 before fitting models or examining held-out labels or
predictions. This is one small, external predictive benchmark. NASA generated
these turbofan degradation trajectories with C-MAPSS: they are simulated data,
external to CausalTwin's plant simulator, not field measurements. It does not
evaluate maintenance actions, causal graph recovery, counterfactual validity,
safe intervention choice, or a production deployment.

## Population, endpoints, and target

- Use only the original `train_FD001.txt`, `test_FD001.txt`, and `RUL_FD001.txt`
  from the archive linked by NASA PCoE or an authoritative NASA-attributed
  archival copy if that link cannot be downloaded. Record actual URLs and hashes.
- Keep the official train/test engine split. The numeric engine IDs restart in
  each file; identities therefore include the official split. Reject identical
  train/test file contents, duplicate cycles, and noncontiguous trajectories.
- Use every training cycle from cycle 20 onwards as a supervised endpoint.
  Training RUL is the engine's final training cycle minus the endpoint cycle.
  This future lifetime is used only to construct labels, never input features.
- Use exactly one endpoint per test engine: its final observed cycle. Ground
  truth is the official RUL vector, ordered by test engine ID. Require at least
  20 observations per engine rather than silently changing the window.
- The binary target is `RUL <= 30 cycles`, including exactly 30. This is a
  prediction of proximity to simulated failure, not an observed failure at the
  endpoint. Report counts and prevalence for both train endpoints and test engines.

## Three fixed baselines

All sensor summaries use the latest five observed cycles, inclusive of the
endpoint, within that engine. All use the same three observed operating settings
(five-cycle means) when applicable. Do not select sensors from held-out results.

1. **Age only:** the observed endpoint cycle number.
2. **Raw sensors:** observed age, five-cycle means of all 21 sensors, and
   five-cycle means of the three operating settings.
3. **Mechanism residual:** observed age, five-cycle means of 21 signed sensor
   residuals, and five-cycle means of the same three operating settings. For each
   sensor, predict its standardized value from the other 20 standardized sensors
   and all three standardized settings using ridge regression (`alpha=1`,
   intercept fitted). Fit all 21 regressions on only the first 20 cycles of every
   training engine. Standardization for those regressions is also fitted only on
   that early training reference. Zero-variance reference channels use scale 1.

The early training reference is not a verified healthy population. These are
learned contemporaneous observational sensor relationships, not identified
physical structural equations. Residuals may remove useful shared degradation;
FD001 has only one operating condition, so a residual advantage is not assumed.
The residual model uses no engine ID, lifetime, RUL, or age as a parent variable.
Observed age is explicitly available to all classifiers for an equal comparison.

For each baseline, fit a separate `StandardScaler` on its training endpoint
features and a logistic classifier with `C=1`, `class_weight='balanced'`, L2
penalty, `solver='lbfgs'`, `max_iter=2000`, and `random_state=0`. All preprocessing
and classifier parameters come from the official training engines only. No
validation tuning, test normalization, threshold optimization, calibration,
sensor selection, model selection, or reranking from the test set is permitted.
Use a probability threshold of 0.5 for classification. Class balancing can harm
probability calibration; Brier score is reported without post-hoc calibration.

## One held-out run and required reporting

Write this protocol and meaningful synthetic-data tests first; evaluate the
official test endpoints once after tests pass. Preserve all baseline results,
including unfavorable ones. Record protocol and implementation SHA-256, dataset
SHA-256, package versions, timestamp, fixed configuration, endpoint/engine/sample
counts, class counts, AUROC, balanced accuracy, Brier score, confusion counts,
and all fit warnings in `results/cmapss_external.json`. Save compact per-engine
predictions for independent metric checking. No bootstrap or exploratory repeat
is planned. A changed implementation after the run requires a declared amendment
and disclosure of the original result, not replacement presented as a first run.

The official test set contains only 100 independent engines; training endpoints
within an engine are correlated and longer engines have more training weight.
There is a train/test endpoint-distribution difference (all training endpoints
versus official truncated test endpoints). Do not pool this benchmark with the
plant's intervention benchmark, infer causal benefits, claim field validation, or
compare its scores with papers using a different RUL task, threshold, or split.

Reproduce with `python scripts/eval_cmapss.py --download` after installing
`requirements-full.txt`. Raw archives and extracted data must stay ignored.

Sources and download provenance are recorded in [cmapss-sources.md](cmapss-sources.md).
