# Trajectory and confidence diagnosis, 3 December 2026

The four inspected confirmation failures are development cases, not a new holdout. Historical raw results and frozen policy settings remain intact. The new planner has its own version, protocol and prospective cohort.

## Root causes and corrections

1. Original EVSI reused the pre-experiment action-utility matrix. It did not price the final action at each evolved endpoint. New scoring includes absorbing prefix failure, elapsed observations, posterior, remaining horizon, and selected continuation action.
2. Relative probe non-harm was insufficient: doing nothing could already be highly dangerous. New prefixes must meet an absolute model-Monte-Carlo limit and an immediate-action comparison. These are model checks, not field safety guarantees.
3. A forced lever's observed displacement could be interpreted as persistent natural-equation noise when the command ended. New explicit residual context avoids this artificial, uncharged continuation of actuator effort. Synthetic outer paths carry their sampled innovation state exactly. During inference on actual observations, forced-node residuals are unobserved and are marginalized from their pre-intervention AR state, without conditioning on downstream observations; that remains an approximation.
4. Independent review found that selected delayed actions had not received the independent Monte Carlo validation used for immediate action. Both now receive it. The outer generating world scores the selected action; a tempered posterior selects actions but cannot replace the generating mechanism in outcome scoring.
5. A lag-three residual requires four history rows. New trajectory likelihoods and endpoints retain `TAU+1` observations.

Frozen policies use the existing default rollout behavior. New optional residual arguments enable the versioned planner without rewriting historical evidence.

## Three uncertainty questions

Posterior mass means conditional belief within the supplied family, not true-world coverage. A joint Student-t innovation likelihood includes estimated AR persistence and shrinkage residual covariance. Temperature 0.1 and a cumulative log-relative-odds budget of 4 prevent a short probe from eliminating every rival. These are declared sensitivity controls, not identification guarantees.

Monte Carlo error is separate. Even zero failures in 64 fixed-action draws has a one-sided 95% exact upper bound of about 4.57%. The new planner independently validates its selected action with 512 draws per world and rechecks weighted risk, worst checked-world risk and no-harm. Its bound covers sampling within fitted worlds, not causal/model error. The prefix limit uses per-world fixed-action bounds, not a calibrated family-wise search guarantee.

Model error remains material. In case 550, after the identical historical probe transcript, the fitted-world conditional risk envelope was roughly 0–0.008 versus a hidden-plant estimate around 0.356. Reweighting that family cannot repair this error. In case 614, bounded joint-innovation updating reduced maximum posterior mass from 1.0 to about 0.211 and raised the prediction, but still substantially understated hidden-plant risk. The numerical diagnostic reselects actions, so values need not exactly match the historical final-action row.

## Development comparisons and rejected remedies

Separate development seeds 12000–12023 yielded 22 eligible incidents. Residual-scale variants 1, 1.5 and 2 had mean absolute risk errors about 0.058, 0.075 and 0.144. Scale 1 was selected by the declared minimum-development-MAE criterion. Larger scales sometimes selected more conservative actions with lower simulator risk, but worsened calibration and did not meet this selection objective. No residual inflation was adopted.

An isotonic reporting adjustment fitted on the earlier development portion worsened MAE on the last eight cases, from about 0.079 to 0.113. Those eight were not withheld from residual-scale selection, so this is an internal development check, not independent confirmation. The adjustment is retained as a rejected diagnostic and is not applied to uploads or operational risks.

These ablations predate independent-review corrections to residual release and nested validation; they compare confidence hypotheses, not the final planner's prospective performance. `trajectory_execution_precision*` is also explicitly developmental and predates those corrections. `trajectory_regressions.json` replays the four known failures after corrections, using a different policy/scoring RNG; it is useful for debugging and cannot establish generalization.

## Final review limitations recorded after the prospective freeze

Read-only, outcome-blind review approved the implementation at `2b771fd` with no additional blocking defects. Simulated and executed endpoint controllers use the same algorithm and candidate grid but different Monte Carlo screening seeds; sequence forecasts therefore approximate the executed numerical action map. Sparse nested observation paths can miss harmful histories. No exact sequence-risk calibration, empirical non-harm guarantee or true-world posterior coverage is claimed. The committed implementation and prospective protocol were not altered during the run in response to this review or to fresh outcomes.

## Evaluation and product boundaries

The prospective protocol freezes 80 fresh requested incident seeds, four controlled strata and repeated observation branches before execution. Publish positive, null and adverse outcomes, requested-seed denominators, action and final-action coverage, missed recoverable cases, error counts and incident-cluster intervals. Escalation assumes no hidden human rescue.

The Streamlit Trajectory policy tab replays saved simulator results. Live uploads continue to run the existing immediate-action model with observational readiness checks and the new operator explanation. The independent Pendulum adapter has a separate protocol and demonstrated no reliability gain over its PD comparator; it does not validate cooling-engine transfer. Actual human operator review remains pending.
