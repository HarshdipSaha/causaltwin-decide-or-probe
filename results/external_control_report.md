# Independent simulator intervention result

The learned Pendulum adapter executed real control commands in Gymnasium. On the
80 fresh paired test seeds, it matched the basic PD controller's **1/80 failure
count**, reduced mean actuation effort, and required substantially more compute.
It did not establish a reliability advantage. One shared failed episode dominates
the mean effort difference. This evidence does not validate cooling-engine
transfer, causal discovery or probe selection.

The prospective implementation/protocol freeze is
`cff0ce548f59d28a90620ab19ebc4dcfd300e36f`, committed before the single test run.
Evaluation ran from 2026-12-03 10:56:18 to 10:57:23 UTC: 240 episodes, 24,000
actual simulator steps, 64.69 seconds total. No evaluation seeds were excluded,
no test-time refitting occurred, and no controller settings were changed after
the development run or after seeing test outcomes.

| Outcome, all 80 seeds per policy | Learned MPC | Fixed PD | Zero torque |
|---|---:|---:|---:|
| Failure: safety breach or failed final recovery | 1/80 | 1/80 | 80/80 |
| Failure Wilson 95% interval | 0.22%–6.75% | 0.22%–6.75% | 95.42%–100% |
| Safety breaches, absolute angle above 0.75 | 1 | 1 | 80 |
| Final 20 observations all within recovery bounds | 80 | 80 | 0 |
| Mean squared-torque sum | 12.905 | 14.538 | 0 |
| Mean absolute-torque sum | 10.217 | 13.099 | 0 |
| Mean native simulator cost | 2.097 | 2.207 | 300.590 |
| Mean decision time per 100-step episode, seconds | 0.7357 | 0.00269 | 0.000285 |

Learned-minus-PD paired mean squared-effort difference was −1.633, with the
predeclared percentile-bootstrap 95% interval [−4.565, −0.151]. The paired native
cost difference was −0.111 [−0.274, −0.027]. These descriptive intervals are
unadjusted for multiple outcomes. There were no discordant failures; the resulting
degenerate paired failure bootstrap interval is not proof of equivalent
reliability. Per-policy Wilson intervals show the remaining uncertainty.

## The adverse episode and sensitivity

Both active controllers failed on seed **3758075407**, beginning at observed
angle 0.34442 and angular velocity 0.32737. Maximum absolute angles were 3.0572
for learned MPC and 3.0656 for PD, well outside the 0.75 safety bound. Both
eventually recovered within the final 20 observations; the all-seed failure
definition correctly retains the earlier breach.

The learned controller found no feasible plan at the first decision and predicted
a maximum angle near 3.066. Its frozen least-violation fallback applied zero
torque for steps 0–4, then −2, and the actual safety threshold was crossed at
step 6. It continued an unsafe trajectory after predicting a constraint breach.
This adapter has no safe refusal/escalation mechanism; the result does not
justify calling its fallback safe. The known-bad behavior is preserved, with
per-step infeasibility and predictions in the public CSV, rather than repaired
using the test episode.

That shared failed episode used squared-effort sums 100.183 (learned MPC) versus
216.986 (PD), and accounts for most of the overall mean difference. As explicitly
**post hoc sensitivity descriptions**, the median paired effort difference over
all 80 seeds was −0.1416; the mean difference among the other 79 seeds was
−0.1748. These are not replacement primary endpoints or exclusions. Learned
effort was lower on 77 seeds and slightly higher on 3 (largest excess 0.000643).
Development's paired effort SD 0.1548 badly understated test SD 13.0402 because
it missed this tail event; the pilot precision projection did not hold.

Of 8000 learned decisions, 33 (0.4125%) had no feasible candidate: 29 on the
failed seed and 4 on seed 987005172, which ultimately remained safe. Feasibility
is a model diagnostic, not a calibrated risk probability or a demonstrated safe
fallback. Decision time was approximately 273 times the simple PD computation
on this machine; absolute timing depends on concurrent load and policy order.

## What this establishes and what it does not

The adapter's model received only logged public cos/sin/velocity observations and
applied random-control torque; the executor called the external simulator for
every scored action. The training log contains 3200 transitions, 3099 retained
for fitting and 101 omitted near velocity saturation. Fitted coefficients and all
original transitions are preserved.

This is a favorable identification setting: fully observed deterministic
dynamics and an explicit sinusoidal feature basis that matches the plant very
closely. Bootstrap worlds nearly coincide; their unanimity does not test
mechanism uncertainty, hidden confounding or calibrated reliability. Reset
selection restricts the task to near-upright recovery instead of the environment's
default swing-up task. The fixed PD baseline is intentionally basic and may be
improved; beating its effort is not a best-controller comparison. The cooling
planner, discovery pipeline, operator usability and real equipment remain
untested by these results.

## Evidence and verification

The installed simulator source exactly matches the pinned official v1.2.3
source bytes at
`https://raw.githubusercontent.com/Farama-Foundation/Gymnasium/v1.2.3/gymnasium/envs/classic_control/pendulum.py`.
Both SHA-256 hashes are
`ff7149cbcd2e1d196bced43f664b1dde0ea3580c8144ed0393bda3dcc0d554b9`.
The manifest records Gymnasium 1.2.3, NumPy 2.5.5, Python/platform, freeze commit,
timestamps, complete seeds, artifact hashes and implementation hashes. All raw
artifact hashes and LF-normalized hashes were independently checked after the
run. LF-normalized hashes support Git checkouts with different newline settings.

- `external_control_test.json`: full fresh-test manifest and summaries.
- `external_control_test_episodes.csv`: 240 full episode records.
- `external_control_test_steps.csv`: 24,000 real action/reward/observation records.
- `external_control_test_training.csv`: every random-control training transition.
- `external_control_test_model.json`: fitted bootstrap-world coefficients.
- `external_control_dev*`: preserved development evidence, separate from test.
- `docs/external-control-protocol.md`: prospective task, metrics and limitations.

Test-first verification observed 7 failing tests before the adapter existed,
then 7 passing; runner/export additions first yielded 3 failures, then 10 passing;
newline hashing first failed, then the complete suite passed. Final targeted run:

```text
python -m pytest tests/test_external_control.py -q
...........                                                              [100%]
11 passed in 3.45s
```

Run reproduction commands from the frozen protocol with a new output prefix.
Reusing the fixed test seeds is a reproduction, not a new prospective cohort.
