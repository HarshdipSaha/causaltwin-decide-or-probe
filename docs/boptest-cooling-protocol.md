# Matched cooling probe on BOPTEST BESTEST Air

This study implements the council's test on IBPSA's independently authored building emulator. It measures simulator performance in a single-zone office with an idealized fan-coil unit. It does not represent a physical trial or data-center validation.

## Implementation plan

1. Run the documented BESTEST Air case. Verify version, sensor units, actuator limits, time advancement and repeatable prefixes.
2. Collect two fixed follow-up branches per development scenario with the same three-day baseline warmup and the same first cooling command. Fit the blind and reading policies on the same training branches. Evaluate crossover and out-of-day performance before freezing.
3. If the pilot passes, freeze the sources, learned policy, endpoints and scenario split. Execute the policies once on all reserved days. Compare with immediate engineering feedback and retain all failures and exclusions as specified.

## Initial pilot design

Each scenario starts at 11:00 local simulation time with three days of baseline warmup and one hour of no forced airflow to represent interruption. Apply a moderate fan-coil pulse for 15 minutes. Both staged arms see the same pre-pulse measurements and use the same candidate commands. The reading arm also sees the zone temperature after the pulse. The next command stays in effect for 60 minutes. The engineering reference can act immediately with the same command menu and use feedback every 15 minutes. Neither arm can read calendar time or outcomes from the alternative branch.

We evaluate reaching and holding 22–25 °C at the final two 15-minute checkpoints within a total post-interruption HVAC energy budget of 0.028 kWh/m², including the pulse. Any sampled value above 28 °C or below 20 °C from the start of the decision window is a breach and fails the target. Temperature breaches between samples are outside this endpoint. Exact HVAC energy comes from the emulator's cumulative KPI difference. Sensor readings and energy are retained separately.

Development days are 146–153 and 282–289, in the typical and peak cool periods. Reserved days are 167–182 and 298–313, with a gap for the three-day warmup. Each branch resets the emulator independently to reproduce the starting temperatures, weather and warmup. A day must be matched with all policies and errors are retained. The pilot proceeds only if the reading-aware policy has at least two additional successful held-out development decisions, no additional breaches relative to same-prefix blind, and no worse mean HVAC energy. Use leave-one-day-out predictions with identical regularized action models. Report all pilot days, including days on which neither or both continuations work. A failed gate ends the study before the reserved windows are touched.

The comparison on 32 reserved days is a pilot-sized prospective estimate with descriptive paired intervals. The primary comparison is reading versus blind, with immediate engineering feedback as the practical reference. Report target attainment with both discordant counts, plus observed temperature breaches, energy and discomfort. The 32 days come from one weather file, so intervals do not establish generalization to new buildings or seasons.

The documented REST runtime is the preferred route. If it cannot allocate a worker, run the [upstream v0.9.0 co-simulation FMU](https://raw.githubusercontent.com/ibpsa/project1-boptest/v0.9.0/testcases/bestest_air/models/wrapped.fmu) directly with FMPy 0.3.26 on Linux x86-64. The archive used for the local run has SHA-256 `158008fa3b635280a67dfed8bab5804d1f9a96d218b467dfebab77e5cbf8b86a`. This keeps the released dynamics and weather. The local runner substitutes a 60-second right endpoint integration of the electric and gas power signals listed in the FMU KPI map, normalized by the 48 m² floor area. This approximation replaces the official KPI in local runs. Both policies and the engineering baseline use the same backend. The freeze records which backend actually ran.

For a local run, install FMPy 0.3.26 and NumPy, then run:

```bash
python scripts/eval_boptest_probe.py smoke --fmu /path/to/wrapped.fmu --fmu-sha256 158008fa3b635280a67dfed8bab5804d1f9a96d218b467dfebab77e5cbf8b86a
python scripts/eval_boptest_probe.py pilot --fmu /path/to/wrapped.fmu --fmu-sha256 158008fa3b635280a67dfed8bab5804d1f9a96d218b467dfebab77e5cbf8b86a
```

If the pilot passes, `freeze` writes the source hashes and both policies, then `fresh` runs the reserved cohort using the same backend. By default outputs go to `results/`. Use a new `--output-dir` for a reproduction.

## Follow-up development design

The temperature pilot changed zero choices despite eight days with different follow-up outcomes. The original source is commit `d91fee6` and its reserved days stay unused. A separate design, `--design airflow`, tests a diagnostic measurement under explicit actuator tracking faults. The emulator is unchanged. The test harness either caps achieved fan command at 0.34 or floors achieved supply temperature at 20 °C. Each weather day has both faults. The controller receives neither the label nor commanded-achieved discrepancies from before the pulse.

The interruption is shortened to 30 minutes because the one-hour interruption often crossed the breach threshold before a decision. The common pulse commands fan 0.55 and supply temperature 18 °C. The reading arm gets one actual supply airflow measurement. The menu contrasts lower airflow with colder supply (0.33, 12.5 °C) against higher airflow with milder supply (0.70, 18.5 °C). Both arms receive the same independent starting measurements, staged commands, thresholds, and outcome evaluation. The reference follows room-temperature feedback with the same menu and hidden limits.

The new development days are 194–199 and 255–260. Reserved days are 214–221 and 270–277. Leave out both fault variants of each development day together. Keep the original gate, success and breach definitions. If the gate passes, bootstrap paired effects by weather day for the separate prospective comparison. This task tests sensing under designed actuator constraints and supports no claim about their field prevalence.

[BESTEST Air case](https://ibpsa.github.io/project1-boptest/docs-testcases/bestest_air/index.html) · [BOPTEST API](https://ibpsa.github.io/project1-boptest/docs-userguide/api.html)
