# Frozen cooling-control evaluation: seeds 400–499

Chosen from development only: the three control inputs are documented **cooling effort**.
During a thermal incident, the deployed action grid only increases that effort. This is an
explicit site operating rule, not a learned causal sign or a guarantee of total plant safety.
It applies to MAP, random single graph, robust, probing, predictive baseline and oracle alike.

Rejected experiment: bounding fitted thermal coefficients did not improve the second
development batch (1032–1099); it is not shipped. All dev variants remain published.
Ordering correction: sort graph orientations, tie breaks, confounder edge ordering and
topological traversal. Cache version `ordered1` prevents reuse of the prior unordered models.
No other fitting or risk-threshold changes. No coefficient bounds, calibrator or new LLM.

Run once on **400–499** after committing this protocol. No tuning on these seeds. Methods:
oracle, correlational, single_random, single_map, zero_probe_robust, dop,
legacy_single_map and legacy_robust. The legacy controls use the old bidirectional candidate
grid but share the new deterministic prepared worlds; they isolate the operating rule, not
every historical code change. Oracle feasibility uses the deployed positive-cooling grid.

Primary comparisons: new robust vs new MAP; new vs legacy candidate grids within each method.
Same observations, graph fits/weights, M=64, 2% weighted / 5% worst-risk thresholds, 5%-weight
cutoff, 5-point no-harm tolerance and validated 25% optional margin. No note API calls.
All outcomes, including uncertain guesses, count. Report action/verified coverage, success,
harm (>5-point increase), risk, costs, exclusions/errors and 2,000-resample paired intervals.
Publish calibration by verdict and timing without claiming field safety or a scaling study.
Keep all previous evaluation rounds unchanged, visible and labelled with their versions.

Cloud input uses only observed CSVs under the same cooling topology and units. It does not
invoke the simulator, make field-outcome claims or claim to support arbitrary domains.
Example CSV is explicitly synthetic. Operator feedback remains pending.
