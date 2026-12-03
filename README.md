# CausalTwin: Robust Decisions

SNH'26 AI track, **SNH-AI-01 CausalTwin**. Built by Harshdip Saha.

Evaluate candidate fixes across rival causal explanations and show when the evidence is insufficient.

**[Open the interactive demo](https://causaltwin-decide-or-probe.streamlit.app/)** ·
[Evaluation protocol](docs/evaluation-protocol.md) · [Operator review guide](docs/operator-review.md)

## New: analyse supplied cooling logs

The **Analyse logs** tab accepts a CSV and runs discovery, model fitting and intervention
analysis in the cloud. It requires the documented nine-sensor cooling schema and units;
it is not an arbitrary-domain uploader. The downloadable 1,906-row example is simulated.
No hidden simulator or external model API is called, and no known field outcome is claimed.
Uploads/results stay in session memory. [Input guide](docs/live-input.md).

The current engine uses documented positive cooling-effort controls during thermal incidents,
and deterministic graph enumeration/tie breaks. Fitted thermal coefficient bounds were rejected
because they regressed on the second development batch. The frozen 400?499 comparison will
report the operating-rule effect with paired legacy-grid controls. The 300?399 results below
remain a preserved earlier version, not evidence for the new controls. [Protocol](docs/signed-evaluation-protocol.md).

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
python scripts/build_corrected_demo.py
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
