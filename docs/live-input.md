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
