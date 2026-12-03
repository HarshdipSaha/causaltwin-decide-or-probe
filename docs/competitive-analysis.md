> Current update: live cooling-log CSV discovery is deployed (strict schema, no hidden outcome).
> Cooling controls v2 freezes graph ordering and evaluates 90 rather than 180 actions. The fresh
> 400?499 run has 83 eligible incidents; robust and MAP each succeed on 67 with zero observed harm.
> Both match their paired bidirectional controls here. Robust median timing is 0.91s versus 2.07s
> for its paired larger-grid control. No superiority over MAP or official competition rank is
> established. See README and signed_summary.json; the comparison below remains historical.

> Update, 3 Dec 2026: the comparison below is a historical public-README snapshot, not a ranking.
> Current demo: https://causaltwin-decide-or-probe.streamlit.app/ . Corrected evaluation now includes
> a best-supported single-graph (MAP) baseline, verdict coverage, risk calibration and measured
> recommendation latency/worker peak RSS. On 85 fresh eligible incidents, robust achieves 68
> successes versus MAP's 64; both have four harmful outcomes. Paired outcome intervals include
> zero, and robust costs more. Overconfidence remains a material limitation. See README and
> results/corrected_summary.json. No operator review, field safety or scaling claim.

# CausalTwin entries (SNH-AI-01): how we compare

Snapshot: 2 Dec 2026, public GitHub only. 16 other repos use the CausalTwin name; about 12 are non-empty. I read the
READMEs (and some docs) of the 11 largest. **Everything below about other entries is self-reported in their READMEs;
I did not run their code.** Private repos and renamed projects are invisible to me.

## Correction to an earlier claim
I said none of the rivals did anything like probing. That was wrong: my search looked for the word "probe" only.
`Benzene071106/causaltwin` designs its own experiments: a switchback test sized from data for 90% power, used to refute
a look-alike sensor when a confounder is hidden (8 of 10 decoys refuted, 0 of 10 wrongly confirmed; its own stress test
shows 4 wrong verdicts among 30 real-lever tests and an average real cut moving from 36% to 40%).

## The field

| Entry | What it shows (self-reported) | Real data | Hidden confounder | Live app | Honest limits section |
|---|---|---|---|---|---|
| `Benzene071106/causaltwin` | 200-machine head-to-head vs correlation, Granger, SHAP (200/200 best lever); 90% intervals (47/49 covered); drift caught 99/100; 100-sensor scaling; experiment design | AI4I 2020 (282/287 fixed on published rules); Tennessee Eastman (7/12 root causes in top 3) | Yes, with experiments | Yes (onrender) | Yes ("this is our simulator, and it is linear") |
| `rah-ul6958/Casual-Twin` | 30-case "correlation trap": 28/30 reach target vs 15/30 for predict-then-optimise, 0 made worse vs 3; calibration table; drift; load test; second (cloud) domain | AI4I 2020; Tennessee Eastman | No ("no hidden confounders" stated) | Deployment config | Yes, detailed |
| `neevmodh/causaltwin-hvac` | One simulated room on **BOPTEST** (standard building emulator), predeclared transfer check, SHA-256 manifests, smallest tested setpoint (25 C) | Emulator, not field data | No | Yes (static site) | Yes |
| `DeepMehta06/CausalTwin` | 200 episodes, three regimes, one held out; failure avoided 26% vs correlation 0% vs SHAP 31% (SHAP better on that metric); confounder residual check with measured power | Synthetic plant | Detects it (15% to 100% power by sample size) | Slides, docs | Yes |
| `vedantdubey2407/causaltwin` | Hidden-truth simulator, DoWhy/PCMCI, regime shift and hidden-confounder cases ("no method exceeds 1/10" there) | CMAPSS mention | Yes, reported as unsolved | No | Yes |
| `rudrapatel0661/causaltwin` | Streamlit app, 300 Monte Carlo futures, hidden-fault detector | Synthetic | Detector | Yes (streamlit.app) | Yes |
| `dptel22/CausalTwin` | Large stack (LangGraph, Llama copilot, React P&ID UI); self-evaluation schema/recall 1.00 | Bundled factory data | No | UI planned | No |
| Others (`imrohit44`, `nayanjain24`, `Anurag0018`, `VJenish`) | Standard PCMCI/DoWhy pipelines, unit tests, synthetic benchmarks | CMAPSS / synthetic | Mentioned | No | Partial |

## Where we stand

What the strongest entries have that we do not:
- a deployed, clickable demo;
- real tabular benchmarks beyond one rig (AI4I, Tennessee Eastman);
- calibration reporting and scaling numbers;
- drift detection and a second domain.

What we have that none of them describe (from their READMEs):
- a plant with **unorientable same-step control loops** (the supervisor reacts faster than the 1-minute log), so a single learned graph is genuinely ambiguous and often wrong;
- a world set over those orientations plus latent-confounder variants, and a **smallest fix that is safe in every world with a no-harm rule**;
- time pressure (an incident with minutes to failure) and a safety rule for tests;
- measured on 91 held-out incidents with paired intervals, including the result that **probing and note evidence did not help**.

Honest read of the headline numbers: their success rates (93%, 200/200) come from simulators that are easier than ours
(no hidden confounder, or linear and identifiable). Ours is 80% on a harder plant, so the numbers are not comparable.
A judge who only skims will see theirs as higher.

## Rubric view (SNH weights)
| Criterion | Weight | Our position |
|---|---|---|
| Technical implementation | 25 | Solid and tested (11 tests, held-out run, live model checks); comparable to the top 3, fewer real datasets |
| Innovation and originality | 20 | Distinct angle (rival worlds under unorientable loops); the probing idea is not unique (Benzene) and ours is not yet better than no probing |
| Problem solving and impact | 20 | Clear, honest; harder benchmark; smaller headline numbers |
| User experience | 15 | Streamlit app works locally; no public URL yet: **our biggest visible gap** |
| Scalability and feasibility | 10 | CPU-only, about 46 s per incident; no scaling study: **gap** |
| Presentation and demo | 10 | Deck done; demo video not yet recorded: **gap** |

## What follows from this
1. Make probing earn its keep or say plainly that it does not (experiments on fresh dev seeds, then fresh held-out seeds).
2. Report calibration of the model's own predicted failure risk against the true plant.
3. Close visible gaps: a recorded demo video, and a scaling number.
4. Keep every claim to what the result files support.
