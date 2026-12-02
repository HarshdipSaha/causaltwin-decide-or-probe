# CausalTwin: Decide-or-Probe

SpectoV National Hackathon (SNH'26), AI track, challenge **SNH-AI-01 CausalTwin**.

> Data from a plant usually fits several cause-and-effect explanations equally well. Most tools pick one and
> recommend a fix. CausalTwin keeps all the plausible explanations ("worlds") and picks the smallest fix that is safe
> in every likely one, or says it can't decide.

CPU only. No GPU, no fine-tuning, no vector database.

## What is real and what is simulated
| Part | Data | Real or simulated |
|---|---|---|
| Fix benchmark (CausalTwin-Bench) | Hidden data-centre cooling plant, 1-min logs, designed incidents | **Simulated.** Scoring a fix needs to know what would have happened under that fix, which no recorded dataset has. |
| Mechanism-fingerprint check | UCI Hydraulic Systems rig, 2205 real cycles with experimenter-set component faults | **Real** (`scripts/real_hydraulic.py`) |
| Maintenance notes (benchmark) | Written by Groq from the true event | **Synthetic** |
| Maintenance notes (hand set) | 50 notes written by the author's AI assistant | **Synthetic.** No real technician-note corpus was reachable (the public NIST excavator host is offline). |
| Site rules / guard cases | 60 constructed rule and change cases | **Synthetic** |

## Results

### Held-out benchmark (simulated plant, seeds 0-99, never used for tuning)
91 incidents where an oracle fix exists (7 seeds had no dangerous incident, 2 had no feasible fix). Each method's fix
is applied to the hidden plant; same noise for every method.

| Method | Fix success | Harm (worse than nothing) | True failure risk after fix | Probe minutes |
|---|---|---|---|---|
| Oracle (true plant) | 0.97 | 0.00 | 0.08 | 0 |
| Standard ML (gradient boosting) | 0.03 | 0.19 | 0.72 | 0 |
| Single graph, random orientation | 0.74 | 0.07 | 0.18 | 0 |
| Single graph + 3 random probes, MAP | 0.77 | 0.14 | 0.19 | 9.1 |
| Decide-or-Probe (value-of-information probes) | 0.79 | 0.03 | 0.14 | 0.6 |
| Robust over worlds + random probes | 0.79 | 0.05 | 0.16 | 1.9 |
| **Robust over worlds, no probes** | **0.80** | **0.01** | **0.12** | 0 |
| Decide-or-Probe + Jev-read notes | 0.75 | 0.03 | 0.15 | 0.5 |

Paired 95% bootstrap intervals (`results/heldout_summary.json`):
- Robust over worlds vs single graph: failure risk -0.063 [-0.116, -0.015], harm -0.055 [-0.110, -0.011].
- Robust over worlds vs standard ML: failure risk -0.605 [-0.669, -0.540].
- Probing vs no probing: failure risk +0.024 [-0.001, +0.057]. **Probing did not help.**
- Jev-read notes vs no notes: failure risk +0.034 [+0.004, +0.075]. **Notes slightly hurt.**

**What worked:** keeping rival explanations and choosing the smallest fix that is safe in all of them, with a no-harm
rule. **What didn't:** the probing step and the note evidence added no value in this benchmark. Seeds 0-99 are now
seen; any further change is evaluated on fresh seeds.

### Real rig (UCI Hydraulic Systems)
Each sensor's equation is fitted on 21 healthy cycles; the pattern of broken equations is used to identify the degraded
component, holding out whole severity levels: balanced accuracy **0.737** (raw sensor shifts: 0.735, chance 0.25).
Recall: cooler 0.98, pump 1.00, valve 0.67, accumulator 0.31. It works on real hardware but is no better than raw shifts.

### Language-model pieces (live calls, `results/models.json`)
- Jev 1.13.0 reading maintenance notes: 1.00 on the 50 hand-set notes (keyword rules 0.74, Groq 0.60); 0.84 on 100
  Groq-written notes (keyword 0.91, Groq 0.77). Weak on vague notes (0.42).
- Jev guard (veto only, fails closed) on 60 constructed cases: false-allow 4.5%, false-block 13.2%.
- 115 Jev calls: 52,776 input / 5,486 output tokens, mean 453 ms. Groq: 198 calls, 31,777 in / 11,350 out, mean 7.3 s.

## Run it
```
python -m venv .venv && .venv\Scripts\pip install numpy scipy pandas scikit-learn tigramite matplotlib streamlit joblib pytest typesafe-sdk groq python-dotenv
copy .env.example .env             # add TYPESAFE_API_KEY and GROQ_API_KEY
python -m pytest tests -q
python -m causaltwin.bench --seeds 0-99 --jobs 6 --out results/heldout_0-99.json
python scripts/eval_models.py      # live Jev / Groq checks
python scripts/real_hydraulic.py   # needs data/real/hydraulic (UCI dataset 447)
streamlit run app/streamlit_app.py
```
Responses from Groq and Jev are cached in `results/model_cache/` so runs replay offline.

## Layout
`causaltwin/` plant, graph logic, engine (PCMCI+ discovery, worlds, rollouts, decision, probes), pipeline, bench, notes,
guard, explain · `app/` Streamlit demo · `scripts/` live and real-data checks · `docs/` spec, design review, decisions ·
`deck/` submission deck.

## Disclosure
Third-party: tigramite (PCMCI+), scikit-learn, TypeSafe Jev 1.13.0, Groq gpt-oss-120b, UCI Hydraulic Systems dataset
(Helwig et al.). Registration ID: 9228182636 (registered phone number).
