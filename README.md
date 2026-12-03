# CausalTwin: Robust Decisions

SNH'26 · AI · SNH-AI-01 · Harshdip Saha

**[Open the app](https://causaltwin-decide-or-probe.streamlit.app/)** · [Live-input guide](docs/live-input.md) ·
[Frozen v2 protocol](docs/signed-evaluation-protocol.md) · [Operator review](docs/operator-review.md)

## What improved

The app now runs causal discovery and intervention analysis on supplied cooling logs in the cloud.
It requires the documented nine-sensor schema, topology and units, not arbitrary-domain data.
The included 1,906-row CSV is **simulated**. No simulator, oracle or external model API is called
for uploads; no real counterfactual outcome is invented. Inputs and results stay in session memory.

The engine uses the site's documented cooling-effort signs: thermal-incident actions increase
cooling rather than propose reductions. This rule applies to MAP and robust methods equally.
It is domain knowledge, not a newly discovered causal sign or an operational safety guarantee.
Graph enumeration and tie breaks are deterministic, with versioned caches. Invalid forecasts
fail closed. Healthy uploaded periods prefer no action if the no-change baseline passes checks.

Thermal coefficient bounds were tested and **rejected** after a validation regression. Both
development batches and all variants remain in `results/dev_signed_*.json`. We did not add
datasets just to increase a count, or claim that another team's simulator is comparable.

### New: check the twin before trusting the change

Live uploads now reserve later time blocks **before** graph discovery and model fitting.
The readiness panel reports held-out forecast MAE against persistence, observed coverage of
nominal 90% model bands, and proposed settings/current context outside training ranges.
Failed or unavailable audits and unsupported settings prevent a numerical DECIDE verdict
from being displayed as model-verified. The original numerical verdict is retained in JSON.
The model is not refitted on the reserved rows. A short record returns audit unavailable.

These are heuristic observational model-criticism checks, **not causal certification or
conformal guarantees**. They are motivated by [Causal Falsification of Digital Twins,
JMLR 2026](https://jmlr.org/papers/v27/24-1752.html) and work on nonstationary time-series
uncertainty. [Primary-source research and boundaries](docs/research-2026-12-03-reliability.md).
The frozen intervention benchmark is unchanged; this feature does not claim higher fix success.


## Fixed synthetic readiness checks

Declared criteria were not tuned on these results. All cases use the downloadable simulated development log, not field intervention data.

| Input | Forecast MAE | Persistence MAE | Band coverage | Readiness |
|---|---|---|---|---|
| example_simulated_csv | 0.73°C | 0.89°C | 85.3% | OUT_OF_SUPPORT |
| same_csv_with_8C_heldout_shift | 5.54°C | 1.26°C | 1.7% | OUT_OF_SUPPORT |
| short_400_row_prefix | n/a | n/a | n/a | LIMITED |

Passing the forecast check does not override missing support. The nominal bands are model-dependent and the 80% review threshold is a declared heuristic. Full evidence: `results/readiness_checks.json`.

## Fresh frozen evaluation: cooling controls v2, seeds 400–499

Frozen commit `08b44e3bc886`; model `cooling-positive-ordered-v2`. 100 seeds,
12 without dangerous incidents, 5 without an oracle-feasible
cooling-only fix; **83 scored incidents, 0 policy errors**. Run once without tuning on these seeds.
Legacy controls use the prior bidirectional action grid with the same deterministic worlds,
isolating the operating rule. All other information, rollouts, thresholds and margin are shared.

| Method | Success | Harm | Mean true risk | Fix cost | Model-verified coverage | Best guesses |
|---|---|---|---|---|---|---|
| MAP, cooling-only | 67/83 | 0/83 | 0.107 | 0.92 | 75/83 | 8 |
| Robust, cooling-only | 67/83 | 0/83 | 0.104 | 1.21 | 52/83 | 31 |
| MAP, bidirectional grid | 67/83 | 0/83 | 0.107 | 0.92 | 75/83 | 8 |
| Robust, bidirectional grid | 67/83 | 0/83 | 0.104 | 1.21 | 52/83 | 31 |
| Random graph, cooling-only | 66/83 | 0/83 | 0.108 | 1.11 | 69/83 | 13 |
| Decide-or-Probe, cooling-only | 71/83 | 0/83 | 0.078 | 0.87 | 69/83 | 12 |

Outcomes include uncertain best guesses. Success = hidden-plant Monte Carlo risk ≤15%; harm =
more than 5 percentage points worse than doing nothing. Verification is a model check, not real
plant safety. The complete scoreboard also reports abstentions, action coverage and total costs.

Robust minus MAP risk difference: **-0.003, paired 95% interval
[-0.038, +0.028]**. The paired risk interval includes zero; outcome superiority over MAP is not established.
Robust cooling-only minus robust bidirectional risk: **+0.000
[+0.000, +0.000]**. Full paired success/harm/cost intervals are published.
The action-rule benefit must not be presented as a unique advantage of the robust algorithm.
In this cohort both cooling-only methods returned the same actions and outcomes as their
bidirectional controls: no outcome gain from the rule was demonstrated.

The secondary probing comparison showed mean risk 7.8% versus robust's
10.4%; pointwise paired risk interval
[-0.049, -0.009]. This is a secondary result on this simulator
cohort, not proof of universal benefit; earlier rounds did not show a probing advantage.

### Calibration and measured runtime

Across 52 robust DECIDE outputs, mean predicted risk was **0.7%** versus **7.7%**
estimated hidden-plant risk; mean absolute error **7.3%**. These model probabilities
remain uncalibrated for field use. Calibration is split by verdict and shown in the app.

Robust recommendation median **0.91 s**, p95 **1.47 s**;
preparation median **8.23 s**; maximum worker lifetime peak RSS
**201 MB**. Six workers; recommendation timing excludes preparation
and hidden-plant scoring. RSS is not per-policy memory. This is not a sensor-scaling study.
On the same cohort the bidirectional-grid robust control had median **2.07 s**
and p95 **3.13 s**, with identical actions/outcomes. The cooling-only
grid evaluates 90 rather than 180 actions. Concurrent scheduling affects wall-clock timing.

## Run and reproduce the current version

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app/streamlit_app.py
# Full tests / evidence tools:
python -m pip install -r requirements-full.txt
python -m pytest -q
python scripts/report_benchmark.py results/signed_400-499.json results/signed_summary.json
python scripts/build_current_demo.py
python scripts/update_submission.py
python deck/build_deck.py
```

The one-shot runner refuses to overwrite its manifest or raw results. Exact versions and command
are in `results/signed_manifest.json`. Reproduction is not a new unseen evaluation.
Earlier artifacts remain unchanged. Rebuild earlier methods only from their recorded commits.


## Recorded walkthrough

[Watch or download the captioned walkthrough](deck/demo/CausalTwin_Walkthrough.mp4) (84 seconds). Recorded from the public app; silent with visible captions. Replay and example CSV are simulated, while CSV analysis runs live. [Transcript](deck/demo/walkthrough.md). Confirm the portal accepts the chosen hosting URL before submission.

## Remaining limits

One simulated intervention domain; a finite candidate grid; imperfect model calibration; strong
site assumptions; no field intervention trial; no real operator review yet. UCI Hydraulic is a
real **diagnostic** check and ties a simple baseline (0.737 vs 0.735), not proof of intervention
performance. Example uploads are synthetic. Project ID, video and submission sharing links
still need final portal preparation. No official competition rank is asserted.

## Earlier version evidence (preserved)

The sections below describe the earlier corrected v1 engine and seeds 300–399. They are not
performance claims for the v2 engine. Older rounds remain separately selectable in the app.

## What the engine checks

PCMCI+ and site topology produce graph extensions and latent-confounder variants. Each world has
fitted ridge equations and persistent residual noise. Candidate setpoint changes are evaluated
by intervention rollouts. The engine chooses a low-cost candidate and optionally increases it
by a 25% safety margin **only if the final action passes the same checks**:

- Weighted failure risk <=2%, using every world.
- Worst risk <=5% and no risk increase above 5 percentage points in worlds weighted **at least 5%**.
  If no world reaches the cutoff, these checks use all worlds.
- `DECIDE`: final action passes these model checks. This is **not an operational safety guarantee**.
- `UNVERIFIED`: expected-utility best guess requiring operator review. `ABSTAIN`: no action proposed.

The action grid is discrete; the optional margin means the returned action is not necessarily the smallest passing action.
Keeping multiple models does not ensure that the true plant is among them.

## Corrected, frozen evaluation: seeds 300–399

Method frozen at `16f376a903f4` before the run. 100 seeds; 7 lacked a dangerous incident,
8 had no oracle-feasible fix; **85 scored incidents, zero policy errors**. No tuning on these seeds.
All causal policies share discovered extensions, actions, M=64 rollouts, thresholds, margin and
logged information. MAP selects the highest-weight graph extension before probes; latent
variants are used only by multi-world policies. Neither no-probe method reads technician notes.

| Method | Success | Harm | Mean true risk | Fix cost | Model-verified coverage | Best guesses | Abstentions |
|---|---|---|---|---|---|---|---|
| Oracle (hidden plant) | 81/85 | 0/85 | 0.084 | 0.59 | n/a | 0 | 0 |
| Predict then optimise | 6/85 | 15/85 | 0.659 | 0.18 | n/a | 26 | 0 |
| Random single graph | 63/85 | 7/85 | 0.199 | 1.10 | 60/85 | 25 | 0 |
| Best-supported single graph (MAP) | 64/85 | 4/85 | 0.159 | 0.98 | 72/85 | 13 | 0 |
| Robust, no probes | 68/85 | 4/85 | 0.138 | 1.16 | 53/85 | 32 | 0 |
| Decide-or-Probe | 63/85 | 6/85 | 0.149 | 1.00 | 63/85 | 21 | 1 |

Success means hidden-plant Monte Carlo failure risk <=15% and no failed probe. Harm means risk
more than **5 percentage points** above doing nothing. Costs use illustrative units. Outcomes
include best guesses; verified coverage is separate and counts errors in its denominator.
Single-graph verification checks only its selected graph. The oracle and predictive baseline
have no comparable causal verification status. Full results include probe and total costs.

Robust has higher observed success than MAP, **the same observed harm**, and higher intervention
cost. Paired risk difference robust minus MAP: **-0.021, 95% interval
[-0.065, +0.024]**. Success and harm intervals also include zero.
**This run does not establish an outcome advantage over MAP.** The intervention-cost difference
does exclude zero, favoring MAP. Probing did not demonstrate an improvement.

### Calibration and performance

**Risk estimates are overconfident.** On 53 robust `DECIDE` outputs, average predicted risk
was **0.7%** versus **9.8%** hidden-plant risk; mean absolute error **9.4%**.
44/53 of those recommendations met the success threshold.
Calibration tables are split by verdict. Failed probes remain in outcome scoring but are excluded
from calibration of conditional final-action risk. Hidden-plant risk itself is Monte Carlo estimated.

Robust recommendation median **2.97 s**, p95 **4.77 s**; preparation median
**12.19 s**. Six concurrent workers; recommendation timing excludes discovery
and hidden-plant scoring. Largest Windows worker lifetime peak RSS: **197 MB**,
including discovery/scoring and potentially several seeds. This is not per-policy memory or
a scaling study. Correlational and oracle recommendation latency was not instrumented.

### Historical rounds remain visible

| Robust-no-probe round | Success | Harm | Best guesses |
|---|---|---|---|
| 0–99, margin 0 (historical) | 73/91 | 1/91 | 31 |
| 200–299, margin .25, pre-fix (historical) | 71/84 | 1/84 | 36 |
| 300–399, validated margin .25 (corrected) | 68/85 | 4/85 | 32 |

The historical runs used pre-fix behavior: margin increases were not revalidated. Their model
estimates may refer to the smaller action. They are preserved unchanged, with historical
scoreboards. Different seeds and settings prevent a direct causal before/after comparison.
The 200–299 run had **36/84 UNVERIFIED outputs**; the corrected run has **32/85**.

## The public demo

Three explicitly selected examples from the corrected run: success (300), uncertain best guess
(308), and failed recommendation (305). These illustrate behavior; they are not a representative
sample. Change a cooling lever and effort, inspect predicted downstream trajectories and per-world
risks, review the recommendation, then reveal the simulated outcome. Every control selects a
precomputed intervention; viewing needs no keys, heavy model libraries or live API calls.
Mean trajectories are not prediction intervals or risk guarantees. Detailed tables live in expanders.

## What is real

- Fix evaluation: **simulated cooling plant**, with a hidden true mechanism.
- UCI Hydraulic Systems: **real rig measurements**, 2,205 cycles. Severity-held-out diagnosis:
  mechanism fingerprint 0.737 balanced accuracy vs raw shifts 0.735. This checks diagnosis,
  not intervention effectiveness on real hardware.
- Technician notes and guard cases: **synthetic**. Note readers and guards remain experimental;
  they do not participate in the default robust replay. No benefit from notes is claimed.
- Operator feedback: **pending**, not simulated or fabricated. See the review guide.

## Reproduce

Public app (includes live discovery dependencies):
```powershell
python -m pip install -r requirements.txt
python -m streamlit run app/streamlit_app.py
```

Full evaluation and tests:
```powershell
python -m pip install -r requirements-full.txt
python -m pytest -q
python scripts/report_benchmark.py results/corrected_300-399.json results/corrected_summary.json
python scripts/build_current_demo.py
python scripts/update_submission.py
python deck/build_deck.py
```

The one-shot frozen runner refuses to overwrite its manifest/results. Its exact original command,
commit, configuration, platform and package versions are in `results/corrected_manifest.json`.
Raw JSON files contain every seed, exclusions and per-policy verdicts. Recomputing 300–399 now
is a reproduction, not a new unseen test; use another output path with `python -m causaltwin.bench`.
Historical model experiments need optional Jev/Groq keys; never commit `.env`.

## Limits and disclosure

One simulator family, a finite candidate grid, imperfect graph discovery, overconfident model risk,
and no field intervention trial. Some methods rely on documented equipment topology. No scaling
or operational safety claim. Do not compare success percentages across different teams' simulators.

Third-party: tigramite PCMCI+, scikit-learn, numpy/scipy, Streamlit, UCI Hydraulic Systems
(Helwig et al.); experimental TypeSafe Jev 1.13.0 and Groq gpt-oss-120b. No LLM training,
GPU or vector database. Project ID must be confirmed in the submission portal; demo video and
deck sharing links still require final submission preparation.
