# Prospective trajectory reliability protocol

This protocol evaluates trajectory-selector-v1 separately from frozen cooling-positive-ordered-v2. Development includes inspected historical seeds 537/545/550/614 and separate seeds 12000–19999. The already-read 500–699 confirmation cohort is not fresh evidence. No human operator review is counted until a real participant supplies it.

## Freeze and cohort

Commit the implementation and this protocol before running `scripts/eval_reliability.py --mode freeze`. Freeze writes a new manifest containing commit, source hashes, package versions, legacy settings, trajectory configuration, seeds, branches, scoring sample count and bootstrap count. Source verification hashes normalize physical CRLF/CR newlines to LF for portability across Git checkouts; raw source hashes are additionally retained for provenance. No source or historical artifact is rewritten by hashing. Fresh execution refuses changed normalized source/configuration and refuses overwriting artifacts. The freeze manifest and run artifacts must also be retained. No fresh outcomes may inform configuration, sample count, exclusions or outcome selection.

The fresh cohort is **80 requested seeds 30000–30079**, interleaved equally across four strata. Before any fresh execution, development runtime and paired risk variability may justify increasing the fixed count to **160 seeds 30000–30159**; that decision is recorded in the freeze manifest. No outcome-dependent stopping. The incident is the independent sampling unit. The simulator's existing dangerous-incident construction is retained; all failed construction attempts remain in the requested-seed table, with reasons.

1. Low ambiguity: zero state-responsive levers; no extra latent confounder; 30-minute horizon.
2. High ambiguity: three state-responsive levers; no extra latent confounder; 30-minute horizon.
3. Latent confounding: three state-responsive levers; extra hidden pump/rack driver; 30-minute horizon.
4. Changed mechanism and short deadline: same ambiguity/confounding as stratum 3, then hidden chiller effectiveness multiplied by 0.5 and pump effectiveness by 0.7 **after the observed history**; 10-minute horizon. This is a combined stress stratum, so it does not isolate mechanism-change from deadline effects.

These are controlled synthetic strata, not prevalence estimates for deployment. Incident construction itself uses the historical 30-minute dangerous-incident rule; risk at the explicit evaluation deadline is reported separately. Excluded seeds are not replaced selectively.

## Policies and execution

All policies share observed histories, fitted world family, residual inflation, tempered/capped posterior updates, positive-cooling candidate grid, continuation sample count, fresh action validation and explicit remaining horizon. The hidden plant is unavailable to planning; only the execution/evaluation layer reads it. No hidden maintenance parameter, true outcome or oracle recoverability enters selection.

- **Full:** compare immediate action, one probe, stabilization plus probe, and escalation using modeled complete sequence risk and cost. Absolute prefix MC limits and immediate-action comparisons apply. At most one probe, lasting two or four minutes and leaving positive continuation time.
- **MAP:** select the initial maximum-weight world and act immediately.
- **Robust:** use all worlds and act immediately, with the same confidence remedy and action rule.
- **Random:** select randomly among delayed alternatives passing the same absolute and relative prefix-safety filters, without requiring the full policy's expected utility gain. If none passes, use immediate action/escalation. Report the actual eligible set and selected action. It is a safety-filtered random acquisition control, not an unconditional random experiment.
- **Matched MAP:** consume the full policy's exact recorded observations, forced absolute lever values, elapsed time, prefix failure, endpoint and cost. Update the same full family, then use only its maximum-weight world for the final action. This is an analysis control sharing acquisition; no independent acquisition or latency claim.

Stabilization and probe commands remain simultaneously active throughout the prefix and are released before the final selected action. If both would force the same lever, the sequence is invalid. Charge the complete stabilization action effort plus probe duration/effort and final action effort, matching the declared model objective; costs are illustrative units, not energy or currency. Escalation receives no simulated human rescue: unattended evolution is scored, with no assumed success. Record ABSTAIN/UNVERIFIED distinctly from DECIDE.

For each adaptive policy, execute **four independent actual observation branches per incident**. Initial acquisition plans are fixed before those branches; observations determine branch-specific posterior and final action. Immediate MAP and robust controls require one branch each, with continuation Monte Carlo. Independent execution RNGs are fixed by incident and branch. Matched MAP shares its source prefix exactly. Scoring continuation noise is separate from planning noise. Pair comparisons by incident; no claim of perfectly matched environmental innovations across policies with different command durations.

Retain at least four observed history rows (maximum lag plus the current row) when propagating endpoints. On release of forced controls, the fitted model's residual state excludes equation displacement caused by those interventions; it must not interpret a commanded lever jump as an unexplained persistent disturbance. The controller marginalizes unknown forced-node AR innovations from the pre-intervention natural residual and prefix duration. It does not condition those latent innovations on downstream measurements, a declared approximation. Nested final actions undergo the same independent action validation as immediate actions. A synthetic observation generated in world `i` is scored using its selected continuation action in that same generating world, retaining the generating world's exact simulated prefix innovation state; the action itself is selected using the posterior over the family.

## Outcomes and uncertainty

Primary outcome is complete sequence hidden-plant failure risk, averaged within each incident before across-incident inference. Each branch has risk 1 if any prefix minute exceeds rack failure temperature; otherwise use **160 independent continuation rollouts** at the remaining deadline. Prefix failure is absorbing. A fixed branch's continuation estimate is conditional on its actual observed prefix; averaging four independent branches approximates the adaptive policy's unconditional risk. Four branches can leave substantial sampling error and miss rare dangerous observation histories.

Primary comparisons are full minus MAP and full minus robust. Report paired percentile bootstrap intervals over incident means with **2,000 resamples, RNG 0, 97.5% intervals for each of the two comparisons** (Bonferroni nominal family-wise 95%). Comparisons to random and matched MAP, per-stratum differences, success, harm, costs and calibration are secondary, with pointwise 95% intervals where supplied. Percentile bootstrap intervals are finite-sample approximations, not exact safety guarantees. Publish null and adverse results.

All requested seeds form the primary operational denominator. Record preparation errors, generator exclusions, policy errors and missing branches. The conservative operational risk metric assigns unavailable/excluded/error outcomes risk 1, and labels that convention explicitly; it is not an observed-failure claim. Also report empirical risk on successfully executed branches, separate exclusion/error counts, verified coverage, action coverage, prefix failures, success (risk ≤0.15), harm (risk greater than initial no-action risk by >0.05), effort/cost, elapsed minutes and timing. Cost and timing average actual executions only; missing costs are not imputed zero.

Evaluation-only oracle recoverability means at least one action in the declared positive one-lever grid has estimated hidden-plant 160-rollout risk ≤0.15 at this horizon. This finite, selected-grid estimate is imperfect and is never used to exclude primary outcomes. Report conditional recoverable risk and missed-recoverable incidents additionally. It does not establish global feasibility or optimality.

Report uncertainty in separate fields:

- Raw fitted-model sequence/final risk and posterior mass; conditional on a limited model family.
- Independent selected-action validation MC upper bound; covers simulation sampling conditional on fitted worlds, not model error. Final risk calibration excludes failed prefixes explicitly.
- Hidden-plant continuation MC upper bound for each branch, with no full-policy or field-safety claim.
- Empirical complete-sequence model-minus-outcome bias, conditional final-action bias, coverage, and incident-cluster sampling intervals. Residual inflation/tempering are sensitivity remedies, not proof that missing causal mechanisms have been repaired.

## Precision and bounded computation

This is a precision-oriented finite evaluation, not a powered field-safety certification. With incident paired-difference SD `s`, an approximate primary-interval half-width is `2.24*s/sqrt(n)`: at `s=0.4`, 80 incidents give roughly 0.10 and 160 roughly 0.071. The distribution-free maximum SD for a bounded difference in [-1,1] is 1, giving much wider bounds (about 0.25 at 80). Record development SD and observed per-incident runtime before freezing 80 versus 160; if the compute cap precludes desired precision, publish that limitation rather than claiming adequate power.

Compute is bounded by the manifest's incident count, four branches, fixed planner menu/samples, 160 continuation samples, candidate grid and worker count. Do not silently reduce samples or drop hard seeds during the fresh run. A crash leaves a partial append-only incident journal and incomplete run manifest; partial results must be labeled incomplete. Initial acquisition planning is performed once and reported separately as shared planning time; per-branch timing includes execution/scoring. Neither is production response latency, and matched MAP has no independent acquisition timing.

External-simulator evaluation has its own adapter, source provenance and controls. Its results must not be pooled with cooling-plant risk or described as generic cooling-engine transfer.
