# Live cooling-log analysis

Open **Analyse logs** in https://causaltwin-decide-or-probe.streamlit.app/ .
Choose the downloadable **simulated** example or upload a CSV (up to 2 MB).
Confirm the topology and units, then click Discover and analyse. Predictions are fitted
from that data in the session; they are not a stored benchmark replay.

Required columns: `load,u_chw,u_pump,u_air,s_chw,s_pump,s_air,fn,rk`.
300–5,000 rows at one-minute cadence. Optional `timestamp` must be strictly ordered and
regular; otherwise the operator must confirm cadence. Temperatures are deviations from
nominal; rack nominal is 26°C, its failure threshold is 32°C. Levers are cooling effort,
with positive meaning more cooling and range 12 units. The three local sensors lie on
their corresponding cooling paths to the rack. `load` is an external input. These are
site assumptions, not relationships discovered from an arbitrary upload.

Optional event metadata: numeric `ev_deploy`; `ev_maint` is 0 then 1 for one maintenance
event. Each maintenance regime needs enough varying observations. Without a recorded
maintenance transition the fit assumes a single regime. Nonfinite, missing, constant or
irregular inputs fail validation. Nonfinite forecasts never become zero-risk outputs.

The same discovery, world fitting, candidate grid, margin validation and risk checks as
the deployed engine are used, with a chronological training prefix for sufficiently long logs.
Four to twelve nonoverlapping final 30-minute windows are held out before fitting discovery,
equations, residuals and weights. Rolling forecasts can use previously observed history at each
origin; their future observations never enter that forecast or model fitting. The model is not
refitted on the reserved rows. If there is insufficient prefix or post-maintenance history,
the audit is marked unavailable. If doing nothing already passes the model checks, the
live-input path prefers no action. You can try a cooling change, inspect forecasts and
per-world predictions, and download the analysis as JSON.

The readiness panel compares held-out rack forecast MAE with last-value persistence and
measures pointwise coverage of the model's nominal 90% mixture bands. Its declared heuristic
requires at least 80% observed coverage and MAE no worse than persistence. These temporally
dependent forecasts are not calibrated hypothesis tests or conformal prediction guarantees.
The numerical `DECIDE` verdict is downgraded to `UNVERIFIED` when the audit is unavailable or
fails, or when current context/final absolute lever setting leaves the training-regime min/max.
The original numerical verdict is retained in the export. Inside marginal ranges does not
establish joint support, causal overlap, or a valid intervention effect. Trial changes are also
flagged when they extrapolate. All benchmark methods/results remain unchanged.

This design is motivated by [Causal Falsification of Digital Twins (JMLR, 2026)](https://jmlr.org/papers/v27/24-1752.html)
and recent work on time-series uncertainty. It does not implement that paper's test, whose
i.i.d.-trajectory assumptions do not apply automatically to one dependent sensor log.
See the [research note](research-2026-12-03-reliability.md) for primary sources and limitations.

No simulator, oracle or external model API is used in this path. No field fix-success,
harm or actual counterfactual outcome can be reported from an uploaded observational
record. These risks are uncalibrated for the upload and require operator review. This
feature does not establish support for unrelated domains or large sensor counts.

Uploads/results stay in Streamlit session memory; the app does not write them to the
repository or a shared result cache. The hosting service necessarily receives the upload.
No operator feedback or field intervention trial has been performed.

## Operator next steps and structured export

Every completed live analysis now includes an `operator_explanation` object in
the downloadable analysis JSON. The Incident replay renders the same explanation
format and offers a separate download. The schema version is `operator-review-v1`.
This deterministic explanation layer reads model estimates and observed context;
it never reads a replay's hidden outcomes or changes the numerical policy verdict.
The **Analyse logs** flow still evaluates immediate actions; it does not run the
new complete-trajectory selector on an upload. The **Trajectory policy** tab is a
separate, clearly simulated replay of that selector's saved incident/branch results.
It compares immediate action, a probe then fix, stabilization during a probe, and
escalation; whole-sequence model estimates appear before simulator outcomes are
revealed. A model-only explanation download omits hidden outcomes. The full
simulated incident download becomes available when the outcome is revealed.

**Scoreboard** presents complete-trajectory operational risk, exclusions/errors,
coverage, harm, costs, paired intervals and model-versus-simulator confidence
diagnostics separately from the earlier frozen benchmarks. Its development panel
labels historical inspected cases and development calibration explicitly. The
reporting-adjustment validation split was held out of isotonic fitting but also
used in residual-scale selection, so it is not an independent fresh test. None
of these development adjustments calibrates risks for uploaded data. The independent
Pendulum panel uses a separate learned adapter, reports its adverse fallback and
does not establish cooling-engine transfer.

The explanation includes:

- `original_verdict`: the original numerical verdict and the displayed verdict after
  observational readiness checks. A held-out forecast check is observational only.
- `recommended_action`: the next operator step and the model candidate, if any.
  `execution_authorized` is always false. `DECIDE` requests review of the model
  action. `UNVERIFIED` requests escalation and investigation. `ABSTAIN` requests
  continued existing controls and monitoring only when the no-change baseline passes
  the numerical thresholds; otherwise it also requests escalation. A latest measured
  rack reading above 32°C takes priority in the explanation and requests immediate
  site escalation. This never changes the stored numerical verdict.
- `assumptions`: topology, units, cadence, signed effort, regime and model-family scope.
- `rejected_alternatives`: each unselected grid action and the no-change alternative,
  with model risk, worst checked-world risk, world-specific harm flags and reasons.
  Numerical failures name weighted risk above 2%, checked-world risk above 5%, or
  an increase above five percentage points versus no change in a checked world.
  A passing unselected action is described as unselected by the existing cost/margin
  rule or live no-change preference, without calling it unsafe. Checked worlds use
  the configured weight cutoff, falling back to all worlds if none qualifies.
- `uncertainty`: model-estimated probabilities, observational forecast readiness,
  checked worlds and limitations. Empirical intervention safety is unavailable.
  An observed forecast-coverage percentage is not an intervention-success rate.
- `evidence_that_would_change_recommendation`: evidence to verify site constraints,
  validate or falsify intervention effects, resolve range extrapolation, or obtain
  a missing/failed forecast audit. Each request states what it could change and its
  remaining limitations. Passing one item never automatically authorizes execution.
- `monitoring` and `escalation`: inspect rack/local sensors, achieved actuator settings
  and load at each one-minute sample, with faster monitoring when site rules require it.
  Reassess before the 30-minute modeled horizon ends. Escalate on a threshold breach,
  adverse/reversed actuator response, forecast disagreement, stale readings, or an
  approaching site deadline without a reviewed action. The operator supplies the
  responsible contact and follows the site's stabilization and rollback procedures.
- `operator_review`: `PENDING_REAL_HUMAN_REVIEW`, with `feedback_recorded: false`.

No universal fallback setpoint is inferred from a refusal. The app cannot validate
equipment-specific operating limits or execute, approve, roll back, or escalate a
plant action. The next steps are a review checklist for the responsible operator.
