# Reliability and demonstration plan

Research-backed direction: use observational data to criticise the twin, not certify causal safety.
Sources: JMLR 2026, Causal Falsification of Digital Twins; NeurIPS 2025, Conformal Prediction
for Time-series Forecasting with Change Points. We implement neither paper's formal algorithm
and claim no conformal or causal validity guarantee.

1. Preserve all benchmark engines/results. This change targets live-upload readiness, not
   simulator-score tuning. Record current research/competitor claims with primary-source links.
2. Reserve 4–12 nonoverlapping final 30-minute windows before fitting. At least 400 training
   rows and sufficient post-maintenance data must remain; otherwise report audit unavailable.
   Fit graph discovery, coefficients, residuals and weights on the prefix only. Do not refit
   using held-out values. Later validation history can condition the next forecast, as in
   rolling deployment; no future observations enter the current forecast.
3. Audit 30-minute no-intervention rack forecasts: mean absolute error vs last-value persistence,
   empirical pointwise coverage of the model's nominal 90% mixture bands. Report window count,
   temporal dependence and lack of intervention evidence. Operational readiness rule (heuristic,
   fixed before evaluation): coverage >=80% and MAE no worse than persistence. This is not a test
   with calibrated type-I error, a conformal method or a field safety certificate.
4. Flag current context and proposed absolute lever setting outside observed training-regime
   min/max. Inside univariate ranges does not establish joint support or causal overlap.
   A DECIDE output becomes UNVERIFIED when audit is unavailable/fails or support is absent;
   preserve the raw numerical verdict and values for audit. ABSTAIN remains no action.
5. Add readiness evidence and held-out forecast plot to live UI/export. Keep analysis session-only;
   invalidate old results by analysis version. Display Monte Carlo budget/resolution separately
   from confidence. No new real-data or intervention claim.
6. Test leakage boundaries, weighted bands, drift fixtures, support flags, no hidden simulator
   calls, and live browser interactions. Validate fixed sample and development-log stress cases,
   record all outcomes; do not tune the criteria against the results.
7. Use Playwright to test the public app (tabs, live analysis, malformed uploads, exports, mobile)
   and record a short subtitled walkthrough as a submission artifact. Clearly label replay,
   simulated example CSV and live computation. No real operator-review claim or fabricated audio.
8. Update README/deck, run checks, review, and push separate commits. No new synthetic seeds
   are needed for this upload-only change; benchmark outcomes remain exactly as published.

Completed: research note with 2024?2026 primary sources; chronological audit and final-action
support warning shipped at 626ab80; cloud rolling-module contract fixed at 942541d.
53 tests pass, including leakage, mixture weighting, short/maintenance records, post-margin
support and downgrade behavior. Playwright passed the actual CSV upload, malformed input,
JSON export and 390px layout on both local and public app. Fixed diagnostic results preserve
0.73?C MAE vs 0.89?C persistence, 85.3% nominal-band coverage; +8?C shift drops coverage to
1.7%. These are synthetic checks, not intervention outcome improvements. The actual public
walkthrough is 84.4 seconds, silent/captioned, and its MP4 frames were inspected. All frozen
benchmark raw files and engine policy code remain unchanged. Real operator feedback and
submission portal/hosting preparation remain external tasks.
