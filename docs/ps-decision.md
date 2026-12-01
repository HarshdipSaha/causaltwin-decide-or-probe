# SNH'26 AI track: problem statement decision (1 Dec 2026)

**REVISED 1 Dec: user has no hardware. Pick: SNH-AI-01 CausalTwin, "Decide-or-Probe".** (Original SenseFusion pick kept below for reference.)

## CausalTwin idea: Decide-or-Probe
Data alone rarely pins down one causal graph; several graphs fit equally well. Every public competitor picks one graph and optimises on it.
1. Keep every plausible graph (equivalence class + bootstrap), not one.
2. Recommend a fix only if it prevents the failure in ALL plausible graphs ("works in 12/12 worlds").
3. If no such fix exists, propose the smallest safe probe experiment that best splits the graphs; run it in the twin, prune, repeat.
4. Scoreboard on a simulator with a hidden true graph: fix success rate for correlational (feature importance)
   vs single-graph causal vs Decide-or-Probe, including a hidden-confounder scenario.
Checked 1 Dec: 7 public CausalTwin READMEs mention bootstrap or hidden confounders, none mention equivalence class or probe experiments.
Prior art to cite (not new): IDA, Maathuis et al. 2009 (effects across equivalence class); 2106.07635 (Bayesian over graphs); experimental design for causal discovery.

---
Original (hardware) pick: **SNH-AI-04 SenseFusion.**

## Event facts (read from snh.hiringspectov.com)
- Solo only. Build 1-6 Dec, evaluation 7-13 Dec, winners 14 Dec. No cut-off hour is published for 6 Dec.
- Registration: 250/250 filled, closed 30 Nov. Submission needs Registration ID and Project ID.
- Judging: technical 25, innovation 20, impact 20, UX 15, scalability 10, presentation 10.
- Prizes: 2L / 1L / 50k, plus top 10 per track at 10k. Internship is conditional.
- Submit: problem statement, solution, tech list, PPT (Drive link), GitHub repo, demo video (max 5 min).
- PPT (AI): models, provider, datasets, training details and time, token usage for 2-3 scenarios,
  end-to-end latency, GPU/VRAM, vector DB, pipeline details. Format: /submission/format/
- Disclose third-party models, APIs, datasets. Must be able to explain the code.

## Competition (public GitHub, 1 Dec ~21:00 IST; approximate, name-based)
| PS | Likely competing repos |
|---|---|
| AI-02 NeuroRoute | ~13 |
| AI-05 TrustChain | ~10 (generic name, noisiest) |
| AI-03 MemoryMesh | ~8 |
| AI-01 CausalTwin | ~7 |
| AI-04 SenseFusion | 1 (empty repo) |

Private repos and differently named projects are invisible. Counts will grow.

## Idea: a monitor that never passes off a guess as a reading
Rig: table fan; laptop webcam (vision) + laptop mic (audio) + phone resting on the same table (vibration).
States: off, speed 1, speed 2, airflow blocked, loose/rattling base. Keep the fan grille on.

1. Provenance ledger: every value is OBSERVED, INFERRED or UNKNOWN. Inferred values never re-enter as observations.
2. Silent-failure detection: each modality predicted from the others; large residual = frozen frame,
   covered lens or muffled mic, even though data still arrives.
3. Reconstruction + conformal intervals / state prediction sets, calibrated per sensor-availability mask.
4. Recoverability map: measured per (missing sensor, quantity). Not recoverable -> UNKNOWN.
5. Blackout self-grading: on sensor return, score the guesses made while blind, update the threshold
   (adaptive conformal inference). Show the report card live.

Public benchmark: UCI Hydraulic Systems (id 447; 2205 cycles; pressure, flow, temperature, vibration, power).
Do NOT use the Mendeley DC-motor set (g28trvywnx) for reconstruction: its sensors were recorded separately.

## Do not claim as new
Mask-keyed conformal coverage already exists: arXiv 2608.07183, 2608.07795, 2512.14221.
Cite also: 2106.00170 (ACI), 2609.16314 (cross-modal reconstruction), 2611.23886 (what is correctable),
2409.07825 (missing-modality survey). Only abstracts were read.
The new part is the combination in a live system: provenance, silent-failure detection, refusal, self-grading.

## Gate (do first, before any UI)
- Phone accelerometer streams at a usable rate (browser DeviceMotion needs HTTPS; else log with an app).
- Record >= 3 separate sessions; split by session, never by window.
- On a held-out session, with each sensor removed in turn: beat majority-class and last-value-hold,
  and report coverage against a 90% target. If one sensor cannot be recovered, show that as UNKNOWN.
- Session shift breaks exchangeability: report measured coverage, do not promise a guarantee.

## Plan
- 1 Dec: gate + recording script. 2 Dec: data, features, baselines. 3 Dec: reconstruction, conformal, fault detection.
- 4 Dec: live dashboard. 5 Dec: benchmark, tests, PPT, video. 6 Dec: buffer, submit early.
