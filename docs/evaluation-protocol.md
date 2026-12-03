# Corrected evaluation: frozen before the run

Seeds: **300–399**, evaluated once after the protocol commit. No tuning based on this run.
Historical runs 0–99 and 200–299 remain unchanged and are labelled pre-fix.
The corrected run is not a direct before/after estimate: it uses different seeds.

Policies: oracle, correlational, single_random, single_map, zero_probe_robust, dop.
No note models or network inference calls. MAP selects the highest-weight `ext` world
before any probes; latent variants remain available only to the multi-world methods.
All non-oracle causal policies share prepared data, discovered graph extensions, fitted equations,
candidate actions, M=64 rollouts, risk thresholds (weighted <=.02, worst <=.05),
5% world cutoff, 5 percentage point no-harm tolerance, and validated 25% optional margin.
The generator and methods are unchanged after this protocol is committed.

Success: hidden-plant Monte Carlo risk <=.15 and no failed probe. Harm: risk more than
5 percentage points above doing nothing. These are simulated outcomes, not field guarantees.
Primary comparison: robust without probes versus MAP. Also report random graph and probing.
Paired percentile bootstrap: 2,000 resamples of eligible seeds, bootstrap RNG seed 0.
Do not claim established superiority if the interval includes zero.

Report all exclusions/errors, all verdicts, action and model-verified recommendation coverage,
success/harm/risk, intervention and total costs. Oracle-feasible incidents are the primary cohort;
publish the raw data for every seed, including infeasible incidents.

Calibration is model risk versus estimated hidden-plant risk, split by verdict. It is not a
field calibration claim. Exclude failed-probe paths from final conditional-risk calibration,
but include their failures in outcome scoring. Historical model estimates may be stale
because of the fixed bug; label them accordingly.

Performance: wall-clock recommendation time excludes discovery and hidden-plant scoring;
probing includes simulated probe execution. Report preparation separately. Windows peak RSS
is the worker process lifetime peak, includes discovery/scoring, may span multiple seeds,
and is not a per-policy memory measurement or deployment capacity estimate. Runs use six
workers; concurrent CPU contention affects timings. Preparation cache is empty for fresh seeds.

Run:
```
python -m causaltwin.bench --seeds 300-399 --jobs 6 --policies oracle,correlational,single_random,single_map,zero_probe_robust,dop --out results/corrected_300-399.json
python scripts/report_benchmark.py results/corrected_300-399.json results/corrected_summary.json
```

The run manifest records the frozen commit, configuration, platform, and package versions.
