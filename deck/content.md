# CausalTwin: Decide-or-Probe | SNH'26 AI-track deck copy (v2)

Format notes for the builder
- Per slide: `## Slide N | layout | Title`, then `- bullet` lines, `FIG: name | caption | source`, `FIGSPEC:` detail, `NOTES: ...` (to end of block).
- Markers: **bold**, ==orange==. `[TBD-xxx]` = truly unmeasured, render as yellow chip.
- cards: each `- Card title :: card text`. table/checklist: each `- col1 | col2 | col3` line, first line is the header row.
- Figures: rival_worlds, decision_logic, architecture, plant, jev_note, demo_panels (use deck/figs/app_live.png if present), bench_bars (held-out), ci_forest, real_hydraulic, incident_timeline, repro.
- Data files: H:\augsepthacks\PAID SPEC HACK\results\*.json. Code in causaltwin\. Cite the file in each figure caption.
- Everything synthetic is labelled "synthetic" or "simulated" on the slide. Keep those words.
- Voice register: harshdip-casual.

## Slide 1 | title | CausalTwin: Decide-or-Probe
- Keep the rival explanations. Fix only what's safe in all of them.
- SpectoV National Hackathon (SNH'26) · AI Track · SNH-AI-01
- Harshdip Saha · Reg. ID 9228182636 · [Project ID from SNH portal]
- Submission deck · December 2026
NOTES: Hi, I'm Harshdip. This is CausalTwin, my entry for SNH-AI-01. It's a tool for data-centre cooling that keeps several explanations alive instead of betting on one. Fair warning: half of what I built didn't help, and I'll show you which half.

## Slide 2 | bullets | Outline
- 01 Basic Information
- 02 Problem & Context
- 03 Solution Overview
- 04 Track-specific guidance (AI)
- 05 Impact & Demo Summary
- AI-track checklist, results: what worked and what didn't
NOTES: The organisers gave a fixed format, so I follow it in order. Judges can tick things off as we go. Results come after the checklist, and they include the bad news.

## Slide 3 | section | 01 Basic Information
- SNH'26 · AI Track
NOTES: Quick one.

## Slide 4 | cards | 01 Basic Information
- Full name :: Harshdip Saha
- Track Name :: AI
- Project ID :: [Project ID from SNH portal]
- Project Title :: CausalTwin: Decide-or-Probe
- Registration ID :: 9228182636 (registered phone number)
NOTES: Solo project. My registration ID is my registered phone number, which the SNH email says I can use in its place. The email doesn't give a Project ID, so that stays a placeholder.

## Slide 5 | section | 02 Problem & Context
- Why one confident answer is risky
NOTES: Now the problem.

## Slide 6 | bullets | Problem statement
- Plant logs fit **several** cause-and-effect stories equally well
- Most tools pick one story and recommend a fix
- If the story is wrong, the fix can make things ==worse==
- Racks fail fast: inlet above 32 C within 30 min
- Few tools say "the data can't decide"
FIG: rival_worlds | Same logs, three explanations | drawn schematic, no data file
FIGSPEC: three small graphs side by side with nodes Pump, Zone sensor, Rack temp. Arrow Pump->Sensor in one, Sensor->Pump in another, a hidden Weather node driving both in the third. Label under all: "fits the logs equally well".
NOTES: Say a pump and a zone sensor move together. Did the pump cause the sensor, or the other way round? A supervisor controller reacts inside a minute, so 1-minute logs can't tell. Most tools just pick one graph and sound sure.

## Slide 7 | cards | Users, stakes, mapped challenge
- Target users / stakeholders :: Data-centre operators, SREs, facility managers who sign off setpoint changes
- Why this problem matters :: A wrong change in a hot hall means outages. In my simulated incidents, doing nothing fails about 70-90% of the time
- Mapped hackathon challenge :: SNH-AI-01 CausalTwin
NOTES: The users are the people who touch the setpoints. Their problem isn't a lack of dashboards, it's that every fix is a bet. The 70-90% is how I calibrated my simulated incidents, not a field statistic, so please read it that way.

## Slide 8 | figure | Keep every plausible world
- Keep the rival explanations ("worlds"). Pick the smallest fix that is safe in all of them.
FIG: decision_logic | Decide-or-Probe loop | drawn schematic
FIGSPEC: left "Plant logs" -> "Worlds W1..Wn with weights". Fork. Top: "Worlds agree on a safe fix -> DECIDE: smallest fix safe in every world (no-harm rule)". Bottom: "Worlds disagree -> PROBE: small safe test -> reweight worlds -> DECIDE". Grey tag on the PROBE branch: "built, did not beat deciding straight away (slide 22)". Small dashed input arrow into the weights: "Technician note (tried, slide 15)". Orange accent on the DECIDE-in-all-worlds path.
NOTES: This is the whole idea. Keep several worlds, not one. Choose the smallest fix that is safe in all of them. I also built the probing step and the note reading. The held-out numbers say the first part is what works, and I'll show that honestly.

## Slide 9 | section | 03 Solution Overview
- What I built and what it runs on
NOTES: On to the build.

## Slide 10 | figure | Solution architecture / workflow
- Logs in. Worlds out. Fix or probe out.
FIG: architecture | Workflow. Code: causaltwin/engine.py, pipeline.py, guard.py | causaltwin/
FIGSPEC: left to right: [Logs + site point list (P&ID)] -> [PCMCI+ discovery, tigramite] -> [World set: orientation worlds + latent-confounder variants, BIC weights] -> [Per-world ridge equations, AR(1) residuals] -> [do() Monte Carlo rollouts] -> two boxes [Robust smallest-fix search] and [EVSI probe selection] -> [Jev guard, veto only] -> [Operator]. Side inputs into World set: [Maintenance notes via Jev], [Probe data].
NOTES: Left to right. Discovery gives candidate graphs, I keep them all with weights and simulate any fix in every world. The robust search picks the fix. Probe selection and notes are the optional extras, and they're the parts that didn't pay off.

## Slide 11 | cards | Technologies, and what I built
- Key technologies :: Python, tigramite 5.2 (PCMCI+, ParCorr), ridge regression, TypeSafe Jev 1.13.0, Groq gpt-oss-120b
- Built in the hackathon :: Plant simulator, world engine, EVSI probes, CausalTwin-Bench, note reader, rule guard, held-out run on seeds 0-99
- Still open :: Repo link [TBD-GitHub URL], peak RAM [TBD-peak RAM]
NOTES: All of this was written during the hackathon. The benchmark and the held-out run are done. The only open items are the repo link and peak RAM.

## Slide 12 | bullets | A plant the engine never sees inside
- Simulated cooling plant, hidden from the engine
- 3 levers: chilled-water, pump dP, air supply
- One zone sensor per lever; supervisor reacts in the same minute
- Hidden weather confounds everything; IT load varies
- Failure: rack inlet above 32 C within 30 min
FIG: plant | Simulated plant (causaltwin/plant.py) | causaltwin/plant.py
FIGSPEC: 3 lever boxes -> 3 zone sensors -> rack inlet. Looped arrow sensor->lever labelled "supervisor, same minute". Cloud "Weather (hidden)" with dashed arrows into sensors and rack. "IT load" into rack. Red dashed line at 32 C.
NOTES: Why simulate? You can't score a fix on recorded data, because no dataset records what would have happened under a different fix. So I wrote a plant where I can apply any fix and see what really happens. The supervisor reacts inside the same minute, so a 1-minute log can't show which way a lever and its sensor are linked. That makes the ambiguity real, not staged.

## Slide 13 | section | 04 Track-specific guidance (AI)
- AI approach and AI-powered components
NOTES: Where the AI is, and where it isn't.

## Slide 14 | table | AI approach and AI-powered components
- Component | Approach | Model
- World discovery | Causal discovery | PCMCI+ (ParCorr)
- World dynamics | Statistical model | Ridge equations, AR(1)
- Probe choice | Decision theory | EVSI
- Note reader | NLP, typed decision model | TypeSafe Jev 1.13.0
- Rule guard (veto only) | NLP rule check | TypeSafe Jev 1.13.0
- Benchmark notes, narration | GenAI | Groq gpt-oss-120b
- Baseline | Correlational ML | Gradient boosting
NOTES: Honest picture: the core is causal discovery plus simulation, not a chatbot. The loop is agent-style (decide, probe, reweight, decide) but no LLM calls tools. No RAG, vision or speech. I'd rather say what I didn't use than pretend.

## Slide 15 | bullets | Notes as evidence: what I tried, what it measured
- Idea: a technician note is a free experiment someone already ran
- Jev reads a note into typed evidence: which part changed
- On my synthetic notes Jev reads well; on vague or wrong ones it doesn't
- On the held-out benchmark, notes did ==not help==
- Risk after fix: 0.15 with Jev notes vs 0.14 without (slightly worse)
FIG: jev_note | What I tried and what it measured | results/models.json; results/heldout_summary.json
FIGSPEC: left: note card -> Jev box -> typed card. Middle: bar chart "reading accuracy, ALL NOTES SYNTHETIC": 50 notes written by me (an AI): Jev 1.00, keyword 0.74, Groq 0.60. 100 notes written by Groq from the true event: Jev 0.84, keyword 0.91, Groq 0.77. Right: Jev accuracy by style on the 100: plain 1.00 (n=29), jargon 1.00 (26), second-part 1.00 (21), vague 0.42 (12), deliberately wrong 0.25 (12). Bottom line: "Held-out: Decide-or-Probe 0.79 / harm 0.03 / risk 0.14; with Jev notes 0.75 / 0.03 / 0.15. Notes minus no notes, failure risk +0.034 [+0.004, +0.075]." Second small table, held-out Decide-or-Probe variants | success | harm | risk: no notes (robust, no probes) 0.80 / 0.01 / 0.12; Decide-or-Probe 0.79 / 0.03 / 0.14; with Jev notes 0.75 / 0.03 / 0.15; with TRUE target given 0.74 / 0.03 / 0.16. Footer: "No real technician-note corpus found: the public NIST/excavator host is offline."
NOTES: Honest slide. None of these notes are from real technicians. 50 I wrote myself, with AI help, and 100 Groq wrote from the true event. Jev is perfect on the 50, but on Groq's notes plain keyword rules beat it, and when a note is vague or deliberately wrong, Jev falls apart. I looked hard for real technician notes and the public NIST/excavator host was offline. In the benchmark the notes slightly hurt, so I'm not claiming they help.

## Slide 16 | section | 05 Impact & Demo Summary
- Value, what's new, what to watch
NOTES: Last content section.

## Slide 17 | cards | Impact and differentiators
- Expected impact or value :: Fewer harmful fixes. Standard ML made things worse in 19% of simulated incidents; robust-over-worlds in 1%
- Key differentiator 1 :: Rival worlds: orientation ambiguity from fast control loops, kept instead of collapsed
- Key differentiator 2 :: Robust decisions: smallest fix that is safe in every world, with a no-harm rule
- What didn't add value :: EVSI probing and Jev note evidence (slides 15 and 22)
NOTES: Impact in one line: the fix is safe in every plausible world. On held-out seeds, picking the smallest fix that's safe across worlds made things worse in 1% of incidents, against 19% for the standard ML pipeline. Probing and notes were my other two ideas. They don't show a benefit, so they aren't on the differentiator list.

## Slide 18 | figure | Demo flow overview: what to watch
- Alarm first: doing nothing fails about 89% of the time here
- Then the worlds: rival explanations, each with its own risk
- The fix must survive all of them (22 of 22 on this seed)
- If no fix does, it says so instead of guessing
- Jev reads the note, Groq words it, code checks the numbers
FIG: demo_panels | Live Streamlit app, seed 3 (simulated plant) | app/streamlit_app.py
FIGSPEC: 4 screens: 1 Incident + risk of doing nothing; 2 World list with weights; 3 Recommended fix with "safe in every world" check; 4 What-if setpoint slider with predicted rack_inlet fan chart across worlds. Note: simulated plant data, label on screen.
NOTES: This is the live app on seed 3 of the simulated plant. Watch the alarm, then the world list, then the fix getting checked against every world. If nothing is safe in all of them, the card says UNVERIFIED or ABSTAIN instead of guessing. Everything on screen is simulated plant data.

## Slide 19 | section | AI-track checklist
- Models, data, tokens, latency, hardware
NOTES: Every item answered, even the "none" ones.

## Slide 20 | checklist | AI-track checklist (1/2)
- Item | Answer
- Models used | PCMCI+ (ParCorr), ridge equations, gradient boosting (baseline), Jev 1.13.0, gpt-oss-120b
- Model / provider | tigramite 5.2 and scikit-learn (local); TypeSafe (Jev); Groq (gpt-oss-120b)
- Dataset(s) | Simulated plant (seeds 0-99 held out); 50 notes I wrote and 100 Groq-written notes (all synthetic); 60 constructed guard cases; UCI Hydraulic Systems rig (real)
- Fine-tuning details | None
- Training time | No LLM training. Held-out run: 768 s for 100 seeds on 6 workers
- GPU used + VRAM / memory | None. CPU only, 12-core laptop. Peak RAM [TBD-peak RAM]
- Embedding / Vector DB | None
- RAG / Agent / Multimodal | No RAG, no multimodal. Decide-probe-reweight loop, no LLM tool calls
NOTES: No GPU, no vector DB, no fine-tuning. It all runs on my laptop CPU, which is a feasibility point in itself. LLM responses are cached on disk so runs replay offline. I don't have a peak RAM number, so it stays blank.

## Slide 21 | checklist | AI-track checklist (2/2): tokens, latency, guard
- Scenario | Model | Tokens in / out | Latency
- Jev reads or guards one item (average of 115 calls) | Jev 1.13.0 | about 459 / 48 | 453 ms mean
- Groq writes a synthetic benchmark note (198 calls, benchmark-time only) | gpt-oss-120b | about 160 / 57 | 7.3 s mean
- Whole run, totals | Jev / Groq | 52,776 / 5,486 and 31,777 / 11,350 | n/a
- End-to-end, one incident (discovery + all policies) | CPU, no GPU | no LLM in the base loop | about 46 s CPU
- Guard, veto only: 60 constructed cases | Jev, threshold 0.2 | false-allow 4.5% (1 of 22), false-block 13.2% (5 of 38) | fails closed
FIG: none | Source: results/models.json; end-to-end from results/heldout.log run (768 s, 100 seeds, 6 workers) | results/models.json
NOTES: These are measured over the whole run, not guesses. Jev calls are cheap and fast, about half a second. Groq is a reasoning model, so it's slow at 7.3 seconds a call, but it only writes the synthetic notes for the benchmark and isn't in the decision loop. The guard let 1 of 22 forbidden changes through and blocked 5 of 38 allowed ones, on cases I constructed myself. 46 seconds per incident is CPU time including PCMCI+ discovery and every policy.

## Slide 22 | figure | Held-out results: what worked, what didn't
- Simulated plant: fixes can't be scored on recorded data
- 91 incidents with a feasible oracle fix, seeds 0-99, never tuned on
- Standard ML: 3% success, makes it worse in ==19%==
- Robust over worlds, no probes: 80% success, harm 1%, risk 0.12
- Probing didn't add value; Decide-or-Probe was slightly worse
FIG: bench_bars | Held-out seeds 0-99, 91 oracle-feasible incidents (7 seeds had no dangerous incident, 2 had no feasible fix) | results/heldout_0-99.json, results/heldout_summary.json
FIGSPEC: grouped bars or table, policy x (fix success / harm / true failure risk after fix / cost / probe min): oracle 0.97/0.00/0.08/0.69/0; standard ML (gradient boosting) 0.03/0.19/0.72/0.16/0; single graph 0.74/0.07/0.18/1.14/0; single graph + 3 random probes, MAP 0.77/0.14/0.19/0.87/9.1; Decide-or-Probe (EVSI probes) 0.79/0.03/0.14/1.20/0.6; robust + random probes 0.79/0.05/0.16/1.21/1.9; robust, NO probes 0.80/0.01/0.12/1.30/0; Decide-or-Probe + Jev notes 0.75/0.03/0.15/1.21/0.5. Highlight "robust, no probes" in orange; Decide-or-Probe outlined. Harm = worse than doing nothing.
NOTES: One sentence on why simulated: no recorded dataset tells you what would have happened under a different fix. These 91 incidents are on seeds I never tuned on. The part that works is keeping rival explanations and picking a fix that's safe in all of them. That beats a single graph and crushes standard ML, which made things worse in 19% of incidents. The probing and the notes didn't add value here, and that's the honest result.

## Slide 23 | figure | How sure am I? Paired bootstrap, 91 incidents
- Robust vs single graph: risk -0.063, harm -0.055 (supported)
- Robust vs standard ML: risk -0.605, harm -0.176 (supported, huge)
- Decide-or-Probe vs no probes: risk +0.024, harm +0.022 (probing no help)
- Decide-or-Probe vs MAP with probes: harm -0.110 (supported)
- Jev notes vs no notes: risk +0.034 (notes slightly hurt)
FIG: ci_forest | Differences with 95% paired bootstrap CIs; negative is better for the first-named policy | results/heldout_summary.json (paired)
FIGSPEC: forest plot, one row per comparison, point and 95% CI, zero line. Rows: robust-no-probes minus single graph, failure risk -0.063 [-0.116, -0.015]; same, harm -0.055 [-0.110, -0.011]; robust-no-probes minus standard ML, failure risk -0.605 [-0.669, -0.540]; harm -0.176 [-0.253, -0.099]; Decide-or-Probe minus no-probes, failure risk +0.024 [-0.001, +0.057]; harm +0.022 [0.000, +0.055]; Decide-or-Probe minus single-graph-MAP-with-probes, harm -0.110 [-0.187, -0.033]; Jev notes minus no notes, failure risk +0.034 [+0.004, +0.075]. Colour CIs not crossing zero.
NOTES: The intervals say which results to trust. Robust-over-worlds beats a single graph and standard ML, and the intervals stay on one side of zero. Probing is the opposite: Decide-or-Probe is a touch worse than just deciding, with the interval grazing zero. Jev notes slightly raised failure risk. I'm not going to spin that.

## Slide 24 | figure | A real rig: UCI Hydraulic Systems
- Real test-rig data, 2205 cycles; faults set by the experimenters
- Fit each sensor's equation on 21 healthy cycles
- Do the broken equations point to the faulty component?
- Balanced accuracy 0.737 vs 0.735 for raw sensor shifts (chance 0.25)
- Cooler and pump found; accumulator weak (0.31)
FIG: real_hydraulic | Held-out whole severity levels. Recall per component | results/real_hydraulic.json
FIGSPEC: grouped bars, component x (mechanism fingerprint recall, raw sensor shifts recall): cooler 0.975/0.971; valve 0.667/0.667; pump 1.000/1.000; accumulator 0.305/0.301. Dashed line at chance 0.25. Title note: "Balanced accuracy 0.737 vs 0.735".
NOTES: This is the one real-data check. It's a real hydraulic rig, with faults the experimenters set. The method works and finds cooler and pump faults. But it's no better than just looking at raw sensor shifts, and it's weak on the accumulator. So it shows the idea runs on real measurements, not that it beats a simple baseline.

## Slide 25 | bullets | What's weak, and what broke
- Simulated plant only, one plant design
- Probing and notes didn't add value in my benchmark
- All notes are synthetic; no real technician corpus found
- Guard tested on 60 cases I constructed
- First plant was too easy: PCMCI+ got it right by luck
FIG: incident_timeline | Build log: three things that broke | none
FIGSPEC: 3-step timeline: too easy plant -> supervisor faster than log interval; weak sensor-rack links missed -> P&ID topology as background knowledge; wrong-direction forecast -> AR(1) residuals for slow hidden weather.
NOTES: My first plant was too easy, so there was nothing to be unsure about. I made the supervisor faster than the log interval. Then PCMCI+ couldn't see weak links through the control loops, so I gave it the equipment topology. Then the forecast cooled while the plant heated, because I'd washed out the slow weather. Each was a real bug. The limits on the slide are real too, and I'd rather you hear them from me.

## Slide 26 | bullets | Reproduce it
- Repo: [TBD-GitHub URL]
- Held-out run: results/heldout_0-99.json, 768 s on 6 workers
- Summary and CIs: results/heldout_summary.json
- LLM answers cached in results/model_cache/, replays offline
- Demo: Streamlit app (app/streamlit_app.py); video link [TBD-video link]
FIG: repro | Everything runs on CPU | none
FIGSPEC: QR placeholder "[TBD-repo]" and a terminal box "[TBD-README repro command]".
NOTES: Everything replays offline from cached model responses, so you don't need keys to check my numbers. The repo link and the one-line command go in once the README is final.

## Slide 27 | title | Thank you
- Keep the rival explanations
- Pick the smallest fix that is safe in all of them
- Questions?
- Harshdip Saha · Reg. ID 9228182636 · [Project ID from SNH portal]
NOTES: Two things to remember: keep the rival explanations, and only pick a fix that's safe in all of them. Probing and notes didn't earn their place yet. Happy to take questions, including the awkward ones.

---

## Judging-weight map (not a slide)
Technical 25: slides 10-12, 14, 20-24. Innovation 20: 8, 17. Problem and impact 20: 6, 7, 17, 22, 23. UX 15: 18. Feasibility 10: 20, 21 (CPU only). Presentation and demo 10: all.

## Open TBDs
Project ID (email gives none); peak RAM; repo URL and repro command; demo video link.

## Changelog
- v2: held-out results (slides 22-23), real hydraulic slide (24), models.json numbers (15, 20, 21); retitled to what worked / didn't; probing and notes no longer claimed as wins; dev-seed preview removed; pitch line "every other tool" removed; wrong-note injection figures dropped (not traceable to a cited file); Registration ID added.
- v1.2: notes shown as tried-and-measured. v1.1: dev_grid numbers. v1: first draft.
